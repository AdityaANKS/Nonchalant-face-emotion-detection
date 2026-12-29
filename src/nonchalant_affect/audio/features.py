"""Subtle vocal micro-acoustics with adaptive noise floor and audio-visual self-speech gate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Tuple

import numpy as np
from scipy.fft import dct

from nonchalant_affect.config import AudioConfig


def _hz_to_mel(hz: float) -> float:
    return float(2595.0 * np.log10(1.0 + hz / 700.0))


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = 26,
    fmin: float = 80.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Build triangular Mel filterbank matrix ``(n_mels, n_fft // 2 + 1)``."""
    nyquist = sample_rate * 0.5
    hi = min(nyquist, fmax if fmax is not None else nyquist)
    mel_pts = np.linspace(_hz_to_mel(fmin), _hz_to_mel(hi), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sample_rate).astype(int)
    n_bins = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_bins), dtype=np.float64)

    for m in range(1, n_mels + 1):
        left = int(np.clip(bins[m - 1], 0, n_bins - 1))
        center = int(np.clip(bins[m], 0, n_bins - 1))
        right = int(np.clip(bins[m + 1], 0, n_bins - 1))
        if center > left:
            for k in range(left, center):
                fbank[m - 1, k] = (k - left) / float(center - left)
        if right > center:
            for k in range(center, right):
                fbank[m - 1, k] = (right - k) / float(right - center)
    return fbank


@dataclass(slots=True)
class VocalMetrics:
    """Acoustic biomarkers extracted from subtle speech dynamics."""

    timestamp: float
    is_speech: bool              # Raw acoustic VAD above noise floor
    is_self_speech: bool         # True when acoustic VAD aligns with user lip movement
    audio_source_label: str      # "silent" | "self_speech" | "surround_voice" | "audio_only"
    mic_level_norm: float        # [0, 1] live microphone energy meter for HUD feedback
    noise_floor_rms: float
    speech_ratio: float
    pause_ratio: float
    rms_db: float
    pitch_hz: float | None
    pitch_std_hz: float | None
    jitter_pct: float | None
    shimmer_pct: float | None
    hnr_db: float | None
    spectral_centroid_hz: float
    spectral_flux: float
    vocal_tension_score: float
    mfcc: Tuple[float, ...] = field(default_factory=tuple)
    mfcc_delta_norm: float = 0.0
    spectral_tilt_db: float | None = None
    h1_h2_db: float | None = None


class SubtleVocalAnalyzer:
    """Real-time and offline extractor for subtle voice stress/suppression cues."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.cfg = config or AudioConfig()
        max_samples = int(round(self.cfg.window_seconds * self.cfg.sample_rate))
        self._samples: np.ndarray = np.zeros(0, dtype=np.float32)
        self._max_samples = max(1600, max_samples)
        self._prev_mag: np.ndarray | None = None
        self._pitch_history: Deque[Tuple[float, float]] = deque()
        self._lip_active_until: float = -1e9
        self._noise_floor_rms: float = self.cfg.vad_rms_threshold * 0.45
        self._last_timestamp: float = 0.0
        self._mel_cache: Tuple[int, int, np.ndarray] | None = None

    def reset(self) -> None:
        """Clear audio ring buffer, noise floor, and pitch history."""
        self._samples = np.zeros(0, dtype=np.float32)
        self._prev_mag = None
        self._pitch_history.clear()
        self._lip_active_until = -1e9
        self._noise_floor_rms = self.cfg.vad_rms_threshold * 0.45
        self._last_timestamp = 0.0

    def push_chunk(self, chunk: np.ndarray, timestamp_s: float | None = None) -> None:
        """Append mono float audio samples in ``[-1, 1]``."""
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if len(arr) == 0:
            return
        if len(arr) >= self._max_samples:
            self._samples = arr[-self._max_samples :].copy()
        else:
            combined = np.concatenate([self._samples, arr])
            if len(combined) > self._max_samples:
                combined = combined[-self._max_samples :]
            self._samples = combined
        if timestamp_s is not None:
            self._last_timestamp = float(timestamp_s)

    def _estimate_frame_f0_hnr(
        self, frame: np.ndarray, sr: int
    ) -> Tuple[float | None, float | None, float | None]:
        """Normalized autocorrelation F0 + HNR with Boersma correction & MLR octave check."""
        centered = frame - np.mean(frame)
        energy = float(np.dot(centered, centered))
        if energy <= 1e-10:
            return None, None, None

        hann = np.hanning(len(centered))
        win = centered * hann
        n_fft = 1 << int(np.ceil(np.log2(len(win) * 2)))
        spec = np.fft.rfft(win, n=n_fft)
        acf = np.fft.irfft(np.abs(spec) ** 2, n=n_fft)[: len(win)]
        if acf[0] <= 1e-12:
            return None, None, None
        acf_norm = acf / acf[0]

        win_spec = np.fft.rfft(hann, n=n_fft)
        win_acf = np.fft.irfft(np.abs(win_spec) ** 2, n=n_fft)[: len(win)]
        win_acf_norm = np.maximum(win_acf / max(win_acf[0], 1e-12), 0.15)
        acf_norm = np.clip(acf_norm / win_acf_norm, -1.0, 1.0)

        min_lag = max(1, int(sr / self.cfg.f0_max_hz))
        max_lag = min(len(acf_norm) - 1, int(sr / self.cfg.f0_min_hz))
        if max_lag <= min_lag + 1:
            return None, None, None

        search = acf_norm[min_lag : max_lag + 1]
        best_rel = int(np.argmax(search))
        best_lag = min_lag + best_rel
        r_max = float(acf_norm[best_lag])

        if r_max < 0.42:
            return None, None, None

        def _refine_lag(lag_idx: int) -> float:
            rel = lag_idx - min_lag
            if 0 < rel < len(search) - 1:
                y0, y1, y2 = search[rel - 1], search[rel], search[rel + 1]
                denom = 2.0 * (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-12:
                    delta = float(np.clip((y0 - y2) / denom, -0.5, 0.5))
                    return lag_idx + delta
            return float(lag_idx)

        best_lag_f = _refine_lag(best_lag)
        f0 = float(sr / max(best_lag_f, 1.0))

        # Spectral harmonic lookup for H1-H2 & monotone likelihood-ratio octave check (Lemma 4.3)
        mag_spec = np.abs(spec)
        freqs_fft = np.fft.rfftfreq(n_fft, d=1.0 / sr)

        def _harm_amp(freq_hz: float) -> float:
            if freq_hz >= sr * 0.5:
                return 0.0
            bin_f = freq_hz * n_fft / float(sr)
            b0 = max(0, int(np.floor(bin_f)) - 1)
            b1 = min(len(mag_spec), int(np.ceil(bin_f)) + 2)
            return float(np.max(mag_spec[b0:b1])) if b1 > b0 else float(np.interp(freq_hz, freqs_fft, mag_spec))

        def _harmonic_metrics(cand_f0: float) -> Tuple[float, float]:
            a1 = _harm_amp(cand_f0)
            a2 = _harm_amp(2.0 * cand_f0)
            a3 = _harm_amp(3.0 * cand_f0)
            a4 = _harm_amp(4.0 * cand_f0)
            p_sum = a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4
            rho_2_1 = (a2 * a2 + a3 * a3) / max(p_sum, 1e-12)
            h1_h2 = float(20.0 * np.log10(max(a1, 1e-8) / max(a2, 1e-8)))
            return h1_h2, float(rho_2_1)

        h1_h2_db, rho_2_1 = _harmonic_metrics(f0)
        if rho_2_1 >= 0.50 and (2.0 * f0) <= self.cfg.f0_max_hz:
            half_lag = int(round(best_lag_f * 0.5))
            if min_lag <= half_lag <= max_lag and float(acf_norm[half_lag]) >= 0.42:
                best_lag_f = _refine_lag(half_lag)
                f0 = float(sr / max(best_lag_f, 1.0))
                r_max = float(acf_norm[half_lag])
                h1_h2_db, _ = _harmonic_metrics(f0)

        hnr_db = float(
            10.0
            * np.log10(
                np.clip(r_max, 1e-4, 0.9999) / (1.0 - np.clip(r_max, 1e-4, 0.9999))
            )
        )
        return f0, hnr_db, h1_h2_db

    def analyze(
        self,
        timestamp_s: float | None = None,
        lip_motion: float | None = None,
        face_visible: bool = True,
        lip_motion_threshold: float = 0.015,
    ) -> VocalMetrics:
        """Compute vocal metrics + audio-visual gate separating user voice from surround noise."""
        ts = float(self._last_timestamp if timestamp_s is None else timestamp_s)
        sr = self.cfg.sample_rate
        buf = self._samples
        frame_len = max(320, int(round(0.040 * sr)))
        hop_len = max(160, int(round(0.020 * sr)))

        if lip_motion is not None and lip_motion >= lip_motion_threshold:
            self._lip_active_until = ts + 0.55

        if len(buf) < frame_len:
            return VocalMetrics(
                timestamp=ts,
                is_speech=False,
                is_self_speech=False,
                audio_source_label="silent",
                mic_level_norm=0.0,
                noise_floor_rms=self._noise_floor_rms,
                speech_ratio=0.0,
                pause_ratio=0.0,
                rms_db=-80.0,
                pitch_hz=None,
                pitch_std_hz=None,
                jitter_pct=None,
                shimmer_pct=None,
                hnr_db=None,
                spectral_centroid_hz=0.0,
                spectral_flux=0.0,
                vocal_tension_score=0.0,
            )

        # Live mic level meter from last 150ms of audio so user sees mic sensitivity immediately
        tail_samples = buf[-min(len(buf), int(0.15 * sr)) :]
        tail_rms = float(np.sqrt(np.mean(tail_samples**2)))
        tail_db = float(20.0 * np.log10(max(tail_rms, 1e-5)))
        mic_level_norm = float(np.clip((tail_db + 55.0) / 45.0, 0.0, 1.0))

        # Dynamic VAD threshold combines base floor and adaptive room noise estimate
        vad_thresh = max(
            self.cfg.vad_rms_threshold,
            self._noise_floor_rms * self.cfg.adaptive_noise_multiplier,
        )

        speech_flags: List[bool] = []
        rms_vals: List[float] = []
        f0_vals: List[float] = []
        voiced_amp: List[float] = []
        hnr_vals: List[float] = []
        centroids: List[float] = []
        flux_vals: List[float] = []
        mfcc_frames: List[np.ndarray] = []
        tilt_vals: List[float] = []
        h1_h2_vals: List[float] = []

        freqs = np.fft.rfftfreq(frame_len, d=1.0 / sr)
        hann = np.hanning(frame_len)
        low_band = (freqs >= 100.0) & (freqs < 1000.0)
        high_band = (freqs >= 1000.0) & (freqs <= min(4000.0, sr * 0.48))

        if (
            self._mel_cache is None
            or self._mel_cache[0] != sr
            or self._mel_cache[1] != frame_len
        ):
            fbank = build_mel_filterbank(
                sample_rate=sr,
                n_fft=frame_len,
                n_mels=self.cfg.n_mels,
            )
            self._mel_cache = (sr, frame_len, fbank)
        else:
            fbank = self._mel_cache[2]

        for start in range(0, len(buf) - frame_len + 1, hop_len):
            fr = buf[start : start + frame_len]
            rms = float(np.sqrt(np.mean(fr**2)))
            rms_vals.append(rms)

            zcr = float(np.mean(np.abs(np.diff(np.signbit(fr)))))
            active = (rms >= vad_thresh) and (0.005 <= zcr <= 0.45)
            speech_flags.append(active)

            if active:
                mag = np.abs(np.fft.rfft((fr - np.mean(fr)) * hann))
                mag_sum = float(np.sum(mag))
                if mag_sum > 1e-8:
                    centroids.append(float(np.sum(freqs * mag) / mag_sum))
                    pwr = mag**2
                    mel_e = np.dot(fbank, pwr)
                    log_mel = np.log(np.maximum(mel_e, 1e-10))
                    coeffs = dct(log_mel, type=2, norm="ortho")[: self.cfg.n_mfcc]
                    mfcc_frames.append(coeffs)

                    e_low = float(np.sum(pwr[low_band])) + 1e-10
                    e_high = float(np.sum(pwr[high_band])) + 1e-10
                    tilt_vals.append(float(10.0 * np.log10(e_high / e_low)))
                if self._prev_mag is not None and len(self._prev_mag) == len(mag):
                    flux_vals.append(float(np.sqrt(np.mean((mag - self._prev_mag) ** 2))))
                self._prev_mag = mag

                f0, hnr, h1_h2 = self._estimate_frame_f0_hnr(fr, sr)
                if f0 is not None:
                    f0_vals.append(f0)
                    voiced_amp.append(rms)
                    if hnr is not None:
                        hnr_vals.append(hnr)
                    if h1_h2 is not None:
                        h1_h2_vals.append(h1_h2)

        speech_ratio = float(np.mean(speech_flags)) if speech_flags else 0.0
        tail_n = max(1, min(len(speech_flags), 16))
        is_speech = float(np.mean(speech_flags[-tail_n:])) >= 0.25

        # Update adaptive room noise floor slowly during quiet windows
        if not is_speech:
            self._noise_floor_rms = 0.96 * self._noise_floor_rms + 0.04 * min(tail_rms, 0.05)

        # Audio-Visual Self-Speech Gate: require lip movement when face is visible
        if not is_speech:
            is_self_speech = False
            audio_source_label = "silent"
        elif lip_motion is not None and face_visible:
            if ts <= self._lip_active_until:
                is_self_speech = True
                audio_source_label = "self_speech"
            else:
                is_self_speech = False
                audio_source_label = "surround_voice"
        else:
            is_self_speech = True
            audio_source_label = "audio_only"

        pause_ratio = 0.0
        if speech_ratio >= 0.12:
            pause_ratio = float(1.0 - speech_ratio)

        mean_rms = float(np.mean(rms_vals)) if rms_vals else 1e-5
        rms_db = float(20.0 * np.log10(max(mean_rms, 1e-5)))

        pitch_hz = float(np.median(f0_vals)) if f0_vals else None
        if pitch_hz is not None and is_self_speech:
            self._pitch_history.append((ts, pitch_hz))
        while self._pitch_history and (ts - self._pitch_history[0][0]) > 20.0:
            self._pitch_history.popleft()

        pitch_std_hz = (
            float(np.std([p for _, p in self._pitch_history]))
            if len(self._pitch_history) >= 5
            else (float(np.std(f0_vals)) if len(f0_vals) >= 4 else None)
        )

        jitter_pct: float | None = None
        shimmer_pct: float | None = None
        if len(f0_vals) >= 4:
            periods = 1.0 / np.asarray(f0_vals, dtype=np.float64)
            mean_p = float(np.mean(periods))
            if mean_p > 1e-6:
                jitter_pct = float(np.clip(100.0 * np.mean(np.abs(np.diff(periods))) / mean_p, 0.0, 15.0))
            amps = np.asarray(voiced_amp, dtype=np.float64)
            mean_a = float(np.mean(amps))
            if mean_a > 1e-6:
                shimmer_pct = float(np.clip(100.0 * np.mean(np.abs(np.diff(amps))) / mean_a, 0.0, 30.0))

        hnr_db = float(np.median(hnr_vals)) if hnr_vals else None
        centroid_hz = float(np.mean(centroids)) if centroids else 0.0
        flux = float(np.mean(flux_vals)) if flux_vals else 0.0

        mfcc_tuple: Tuple[float, ...] = ()
        mfcc_delta_norm = 0.0
        if mfcc_frames:
            mfcc_mat = np.stack(mfcc_frames, axis=0)
            mfcc_tuple = tuple(round(float(v), 5) for v in np.mean(mfcc_mat, axis=0))
            if len(mfcc_mat) >= 2:
                diffs = np.diff(mfcc_mat, axis=0)
                mfcc_delta_norm = float(np.clip(np.mean(np.linalg.norm(diffs, axis=1)) / 8.0, 0.0, 1.0))

        spectral_tilt_db = float(np.median(tilt_vals)) if tilt_vals else None
        h1_h2_db = float(np.median(h1_h2_vals)) if h1_h2_vals else None

        jitter_term = float(np.clip((jitter_pct - 1.2) / 3.5, 0.0, 1.0)) if jitter_pct is not None else 0.0
        hnr_term = float(np.clip((12.0 - hnr_db) / 10.0, 0.0, 1.0)) if hnr_db is not None else 0.0
        pause_term = float(np.clip((pause_ratio - 0.35) / 0.45, 0.0, 1.0)) if is_self_speech else 0.0
        tilt_term = (
            float(np.clip((spectral_tilt_db + 8.0) / 16.0, 0.0, 1.0))
            if (is_self_speech and spectral_tilt_db is not None)
            else 0.0
        )
        vocal_tension = (
            float(
                np.clip(
                    0.42 * jitter_term + 0.25 * hnr_term + 0.23 * pause_term + 0.10 * tilt_term,
                    0.0,
                    1.0,
                )
            )
            if is_self_speech
            else 0.0
        )

        return VocalMetrics(
            timestamp=ts,
            is_speech=is_speech,
            is_self_speech=is_self_speech,
            audio_source_label=audio_source_label,
            mic_level_norm=mic_level_norm,
            noise_floor_rms=self._noise_floor_rms,
            speech_ratio=speech_ratio,
            pause_ratio=pause_ratio,
            rms_db=rms_db,
            pitch_hz=pitch_hz,
            pitch_std_hz=pitch_std_hz,
            jitter_pct=jitter_pct,
            shimmer_pct=shimmer_pct,
            hnr_db=hnr_db,
            spectral_centroid_hz=centroid_hz,
            spectral_flux=flux,
            vocal_tension_score=vocal_tension,
            mfcc=mfcc_tuple,
            mfcc_delta_norm=mfcc_delta_norm,
            spectral_tilt_db=spectral_tilt_db,
            h1_h2_db=h1_h2_db,
        )
