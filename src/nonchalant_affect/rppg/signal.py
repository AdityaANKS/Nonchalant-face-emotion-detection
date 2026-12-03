"""Remote Photoplethysmography (rPPG) signal extraction and spectral filtering.

Implements:
- YCgCo green-chrominance extraction + FFT zero-padding + iFFT pulse reconstruction
  (inspired by Park & Hong, Sensors 2022, PMC9735565).
- Plane-Orthogonal-to-Skin (POS, Wang et al., IEEE TBME 2017) for motion robustness.
- Chrominance-based rPPG (CHROM, De Haan & Jeanne, IEEE TBME 2013).
- Hybrid quality-gated fusion across facial ROIs with spline resampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np
from scipy import interpolate, signal as sp_signal

from nonchalant_affect.config import RPPGConfig


@dataclass(slots=True)
class PulseWaveResult:
    """Cleaned rPPG pulse waveform, spectral cardiac metrics, and liveness checks."""

    timestamps: np.ndarray
    waveform: np.ndarray
    sample_rate_hz: float
    bpm_fft: float | None
    snr_db: float
    method_used: str
    frequencies_hz: np.ndarray
    spectrum_power: np.ndarray
    green_ac_std: float = 0.0
    roi_coherence: float = 1.0
    liveness_ok: bool = True
    liveness_reason: str = "ok"


def resample_uniform(
    timestamps: np.ndarray,
    values: np.ndarray,
    target_hz: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Resample possibly jittered camera timestamps onto a uniform grid."""
    t = np.asarray(timestamps, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if len(t) < 4:
        return t, y, target_hz

    # Enforce strictly increasing timestamps for interpolation
    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    t = t[keep]
    y = y[keep]
    if len(t) < 4:
        return t, y, target_hz

    duration = t[-1] - t[0]
    if duration <= 0.1:
        return t, y, target_hz

    n_samples = max(4, int(round(duration * target_hz)) + 1)
    t_uniform = np.linspace(t[0], t[-1], n_samples)

    kind = "cubic" if len(t) >= 8 else "linear"
    if y.ndim == 1:
        fn = interpolate.interp1d(t, y, kind=kind, fill_value="extrapolate")
        y_uniform = fn(t_uniform)
    else:
        cols = []
        for col_idx in range(y.shape[1]):
            fn = interpolate.interp1d(t, y[:, col_idx], kind=kind, fill_value="extrapolate")
            cols.append(fn(t_uniform))
        y_uniform = np.column_stack(cols)

    actual_hz = (n_samples - 1) / duration
    return t_uniform, y_uniform, float(actual_hz)


def extract_ycgco_cg(rgb_seq: np.ndarray) -> np.ndarray:
    """Compute the YCgCo green-chrominance (Cg) pulse proxy: Cg = -0.25R + 0.5G - 0.25B."""
    rgb = np.asarray(rgb_seq, dtype=np.float64)
    return -0.25 * rgb[:, 0] + 0.5 * rgb[:, 1] - 0.25 * rgb[:, 2]


def extract_pos_signal(rgb_seq: np.ndarray, fs: float, window_sec: float = 1.6) -> np.ndarray:
    """Extract pulse proxy using Plane-Orthogonal-to-Skin (POS) overlap-add."""
    rgb = np.asarray(rgb_seq, dtype=np.float64)
    n = len(rgb)
    if n < 8:
        return extract_ycgco_cg(rgb)

    win_len = max(8, int(round(window_sec * fs)))
    win_len = min(win_len, n)
    out = np.zeros(n, dtype=np.float64)

    for start in range(0, n - win_len + 1):
        end = start + win_len
        seg = rgb[start:end]
        means = np.mean(seg, axis=0)
        means = np.where(np.abs(means) > 1e-6, means, 1.0)
        c_norm = seg / means - 1.0

        s1 = c_norm[:, 1] - c_norm[:, 2]
        s2 = c_norm[:, 1] + c_norm[:, 2] - 2.0 * c_norm[:, 0]
        std_s2 = float(np.std(s2))
        alpha = float(np.std(s1)) / std_s2 if std_s2 > 1e-8 else 0.0
        p = s1 + alpha * s2
        p = p - np.mean(p)
        out[start:end] += p

    # Normalize overlap counts at edges
    counts = np.zeros(n, dtype=np.float64)
    for start in range(0, n - win_len + 1):
        counts[start : start + win_len] += 1.0
    counts = np.where(counts > 0, counts, 1.0)
    return out / counts


def extract_chrom_signal(rgb_seq: np.ndarray, fs: float, window_sec: float = 1.6) -> np.ndarray:
    """Extract pulse proxy using CHROM (chrominance-based) overlap-add."""
    rgb = np.asarray(rgb_seq, dtype=np.float64)
    n = len(rgb)
    if n < 8:
        return extract_ycgco_cg(rgb)

    win_len = max(8, int(round(window_sec * fs)))
    win_len = min(win_len, n)
    out = np.zeros(n, dtype=np.float64)

    for start in range(0, n - win_len + 1):
        end = start + win_len
        seg = rgb[start:end]
        means = np.mean(seg, axis=0)
        means = np.where(np.abs(means) > 1e-6, means, 1.0)
        c_norm = seg / means - 1.0

        x_s = 3.0 * c_norm[:, 0] - 2.0 * c_norm[:, 1]
        y_s = 1.5 * c_norm[:, 0] + c_norm[:, 1] - 1.5 * c_norm[:, 2]
        std_y = float(np.std(y_s))
        alpha = float(np.std(x_s)) / std_y if std_y > 1e-8 else 0.0
        s = x_s - alpha * y_s
        s = s - np.mean(s)
        out[start:end] += s

    counts = np.zeros(n, dtype=np.float64)
    for start in range(0, n - win_len + 1):
        counts[start : start + win_len] += 1.0
    counts = np.where(counts > 0, counts, 1.0)
    return out / counts


def fft_zero_pad_bandpass(
    raw_signal: np.ndarray,
    fs: float,
    low_hz: float = 0.72,
    high_hz: float = 3.00,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Detrend, zero-phase Butterworth prefilter, zero-pad FFT bins, and iFFT reconstruct.

    Applying a zero-phase Butterworth bandpass before FFT suppresses < 0.72 Hz breathing/sway
    and lighting-drift 1/f spectral leakage that can otherwise produce false ~54 BPM peaks.
    """
    sig = np.asarray(raw_signal, dtype=np.float64)
    n = len(sig)
    if n < 8:
        return sig.copy(), np.array([0.0]), np.array([0.0])

    detrended = sp_signal.detrend(sig, type="linear")
    detrended = detrended - np.mean(detrended)

    # Zero-phase IIR prefilter when sequence is long enough for sosfiltfilt padding
    nyq = 0.5 * fs
    if n >= 32 and nyq > high_hz + 0.1:
        lo_n = max(1e-3, low_hz / nyq)
        hi_n = min(0.98, high_hz / nyq)
        if lo_n < hi_n:
            sos = sp_signal.butter(3, [lo_n, hi_n], btype="bandpass", output="sos")
            detrended = sp_signal.sosfiltfilt(sos, detrended)

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spec = np.fft.rfft(detrended)

    in_band = (freqs >= low_hz) & (freqs <= high_hz)
    filtered_spec = np.where(in_band, spec, 0.0 + 0.0j)
    reconstructed = np.fft.irfft(filtered_spec, n=n)

    # Compute high-resolution zero-padded spectrum for accurate BPM peak picking
    n_fft = max(2048, 1 << int(np.ceil(np.log2(n * 4))))
    windowed = detrended * np.hanning(n)
    freqs_hr = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power_hr = np.abs(np.fft.rfft(windowed, n=n_fft)) ** 2
    in_band_hr = (freqs_hr >= low_hz) & (freqs_hr <= high_hz)
    return reconstructed, freqs_hr[in_band_hr], power_hr[in_band_hr]


def estimate_spectral_bpm_and_snr(
    freqs_hz: np.ndarray,
    power: np.ndarray,
    harmonic_half_width_hz: float = 0.15,
    snr_band_high_hz: float = 2.60,
) -> Tuple[float | None, float]:
    """Estimate dominant heart rate (BPM) and in-band cardiac SNR (dB) with sway guard."""
    if len(freqs_hz) == 0 or len(power) == 0 or float(np.sum(power)) <= 1e-18:
        return None, -20.0

    eval_mask = freqs_hz <= snr_band_high_hz
    if not np.any(eval_mask):
        eval_mask = np.ones_like(freqs_hz, dtype=bool)

    eval_freqs = freqs_hz[eval_mask]
    eval_power = power[eval_mask]
    if float(np.sum(eval_power)) <= 1e-18:
        return None, -20.0

    peak_idx = int(np.argmax(eval_power))
    peak_freq = float(eval_freqs[peak_idx])
    peak_power = float(eval_power[peak_idx])
    bpm = peak_freq * 60.0

    # Guard against low-frequency breathing/body-sway locking onto < 58 BPM when a
    # genuine physiological peak exists in 58–135 BPM (0.97–2.25 Hz).
    if bpm < 58.0:
        core_mask = (eval_freqs >= 0.97) & (eval_freqs <= 2.25)
        if np.any(core_mask):
            core_freqs = eval_freqs[core_mask]
            core_power = eval_power[core_mask]
            core_idx = int(np.argmax(core_power))
            core_peak_p = float(core_power[core_idx])
            if core_peak_p >= 0.50 * peak_power:
                peak_freq = float(core_freqs[core_idx])
                bpm = peak_freq * 60.0

    fundamental_mask = np.abs(eval_freqs - peak_freq) <= harmonic_half_width_hz
    harmonic_mask = np.abs(eval_freqs - 2.0 * peak_freq) <= harmonic_half_width_hz
    signal_mask = fundamental_mask | harmonic_mask

    signal_energy = float(np.sum(eval_power[signal_mask]))
    noise_energy = float(np.sum(eval_power[~signal_mask]))
    if noise_energy <= 1e-18:
        snr_db = 20.0
    elif signal_energy <= 1e-18:
        snr_db = -20.0
    else:
        snr_db = float(10.0 * np.log10(signal_energy / noise_energy))
    return bpm, snr_db


def compute_pulse_wave(
    timestamps: np.ndarray,
    rgb_seq: np.ndarray,
    config: RPPGConfig | None = None,
    method: Literal["hybrid", "pos", "ycgco_cg", "chrom"] | None = None,
    forehead_rgb_seq: np.ndarray | None = None,
    cheek_rgb_seq: np.ndarray | None = None,
    bg_rgb_seq: np.ndarray | None = None,
) -> PulseWaveResult:
    """Convert raw ROI RGB sequence + timestamps into cleaned pulse wave, BPM, and liveness."""
    cfg = config or RPPGConfig()
    chosen = method or cfg.method

    t_uni, rgb_uni, fs = resample_uniform(
        timestamps, rgb_seq, target_hz=cfg.target_resample_hz
    )

    if chosen == "ycgco_cg":
        raw = extract_ycgco_cg(rgb_uni)
        wave, freqs, power = fft_zero_pad_bandpass(raw, fs, cfg.band_low_hz, cfg.band_high_hz)
        bpm, snr_db = estimate_spectral_bpm_and_snr(
            freqs, power, snr_band_high_hz=cfg.snr_band_high_hz
        )
        used = "ycgco_cg"
    elif chosen == "pos":
        raw = extract_pos_signal(rgb_uni, fs)
        wave, freqs, power = fft_zero_pad_bandpass(raw, fs, cfg.band_low_hz, cfg.band_high_hz)
        bpm, snr_db = estimate_spectral_bpm_and_snr(
            freqs, power, snr_band_high_hz=cfg.snr_band_high_hz
        )
        used = "pos"
    elif chosen == "chrom":
        raw = extract_chrom_signal(rgb_uni, fs)
        wave, freqs, power = fft_zero_pad_bandpass(raw, fs, cfg.band_low_hz, cfg.band_high_hz)
        bpm, snr_db = estimate_spectral_bpm_and_snr(
            freqs, power, snr_band_high_hz=cfg.snr_band_high_hz
        )
        used = "chrom"
    else:
        raw_pos = extract_pos_signal(rgb_uni, fs)
        wave_pos, freqs_pos, pow_pos = fft_zero_pad_bandpass(
            raw_pos, fs, cfg.band_low_hz, cfg.band_high_hz
        )
        bpm_pos, snr_pos = estimate_spectral_bpm_and_snr(
            freqs_pos, pow_pos, snr_band_high_hz=cfg.snr_band_high_hz
        )

        raw_cg = extract_ycgco_cg(rgb_uni)
        wave_cg, freqs_cg, pow_cg = fft_zero_pad_bandpass(
            raw_cg, fs, cfg.band_low_hz, cfg.band_high_hz
        )
        bpm_cg, snr_cg = estimate_spectral_bpm_and_snr(
            freqs_cg, pow_cg, snr_band_high_hz=cfg.snr_band_high_hz
        )

        if snr_pos >= snr_cg:
            wave, freqs, power, bpm, snr_db = wave_pos, freqs_pos, pow_pos, bpm_pos, snr_pos
            used = "hybrid:pos"
        else:
            wave, freqs, power, bpm, snr_db = wave_cg, freqs_cg, pow_cg, bpm_cg, snr_cg
            used = "hybrid:ycgco_cg"

    # --- Biological Liveness & Screen-Flicker Rejection ---
    g_band, _, _ = fft_zero_pad_bandpass(rgb_uni[:, 1], fs, cfg.band_low_hz, cfg.band_high_hz)
    green_ac_std = float(np.std(g_band))
    roi_coherence = 1.0
    liveness_ok = True
    liveness_reason = "ok"

    if green_ac_std < cfg.min_green_ac_std:
        liveness_ok = False
        liveness_reason = "insufficient_skin_perfusion"
    elif green_ac_std > cfg.max_green_ac_std:
        liveness_ok = False
        liveness_reason = "excessive_flicker_or_motion"

    # Check forehead vs cheek coherence only as an extreme incoherence diagnostic
    if liveness_ok and forehead_rgb_seq is not None and cheek_rgb_seq is not None and len(forehead_rgb_seq) == len(rgb_seq):
        _, f_uni, _ = resample_uniform(timestamps, forehead_rgb_seq, target_hz=cfg.target_resample_hz)
        _, c_uni, _ = resample_uniform(timestamps, cheek_rgb_seq, target_hz=cfg.target_resample_hz)
        if np.std(f_uni[:, 1]) > 1e-4 and np.std(c_uni[:, 1]) > 1e-4:
            fw, _, _ = fft_zero_pad_bandpass(extract_pos_signal(f_uni, fs), fs, cfg.band_low_hz, cfg.band_high_hz)
            cw, _, _ = fft_zero_pad_bandpass(extract_pos_signal(c_uni, fs), fs, cfg.band_low_hz, cfg.band_high_hz)
            if np.std(fw) > 1e-10 and np.std(cw) > 1e-10:
                best_corr = -1.0
                for lag in (-3, -2, -1, 0, 1, 2, 3):
                    if lag < 0:
                        a, b = fw[-lag:], cw[: len(cw) + lag]
                    elif lag > 0:
                        a, b = fw[:-lag], cw[lag:]
                    else:
                        a, b = fw, cw
                    if len(a) >= 8 and np.std(a) > 1e-10 and np.std(b) > 1e-10:
                        best_corr = max(best_corr, float(np.corrcoef(a, b)[0, 1]))
                roi_coherence = float(best_corr)
                if roi_coherence < cfg.min_roi_coherence:
                    liveness_ok = False
                    liveness_reason = "incoherent_roi_signals"

    # Reject only severe direct screen/room flicker where background swings strongly at the exact peak
    if liveness_ok and bg_rgb_seq is not None and len(bg_rgb_seq) == len(rgb_seq) and np.std(bg_rgb_seq[:, 1]) > 1e-4:
        _, bg_uni, _ = resample_uniform(timestamps, bg_rgb_seq, target_hz=cfg.target_resample_hz)
        bg_wave, bg_f, bg_p = fft_zero_pad_bandpass(bg_uni[:, 1], fs, cfg.band_low_hz, cfg.band_high_hz)
        bg_ac_std = float(np.std(bg_wave))
        bg_bpm, bg_snr = estimate_spectral_bpm_and_snr(bg_f, bg_p, snr_band_high_hz=cfg.snr_band_high_hz)
        if (
            bpm is not None
            and bg_bpm is not None
            and abs(bpm - bg_bpm) <= 3.0
            and bg_snr >= 3.0
            and bg_ac_std >= 0.85 * max(green_ac_std, 0.25)
        ):
            liveness_ok = False
            liveness_reason = "common_mode_screen_or_light_flicker"

    return PulseWaveResult(
        timestamps=t_uni,
        waveform=wave,
        sample_rate_hz=fs,
        bpm_fft=bpm,
        snr_db=snr_db,
        method_used=used,
        frequencies_hz=freqs,
        spectrum_power=power,
        green_ac_std=green_ac_std,
        roi_coherence=roi_coherence,
        liveness_ok=liveness_ok,
        liveness_reason=liveness_reason,
    )
