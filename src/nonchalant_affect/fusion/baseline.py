"""Per-subject resting baseline calibration tolerant of natural asymmetry and eye differences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from nonchalant_affect.audio.features import VocalMetrics
from nonchalant_affect.config import CalibrationConfig
from nonchalant_affect.face.action_units import AU_NAMES, FacialDynamicsSample
from nonchalant_affect.rppg.hrv import HRVMetrics


@dataclass(slots=True)
class SubjectBaseline:
    """Resting facial, ocular, physiological, and vocal baseline for a single subject."""

    au_mean: np.ndarray
    au_std: np.ndarray
    blink_rate_mean: float
    hr_bpm_mean: float
    hr_bpm_std: float
    rmssd_ms_mean: float | None = None
    sdnn_ms_mean: float | None = None
    calibrated: bool = False
    sample_count: int = 0

    # Personal ocular & natural facial asymmetry offsets (handles misaligned / closed eyes)
    asymmetry_mean: float = 0.0
    asymmetry_std: float = 0.03
    gaze_mean: float = 0.0
    blink_left_mean: float = 0.0
    blink_right_mean: float = 0.0

    # Speaker-specific resting vocal baseline (learned lazily during normal speech)
    pitch_hz_mean: float | None = None
    pitch_hz_std: float = 12.0
    jitter_pct_mean: float | None = None
    shimmer_pct_mean: float | None = None
    hnr_db_mean: float | None = None
    vocal_calibrated: bool = False

    @classmethod
    def uncalibrated(cls) -> "SubjectBaseline":
        """Create a conservative uncalibrated default baseline."""
        return cls(
            au_mean=np.zeros(len(AU_NAMES), dtype=np.float64),
            au_std=np.full(len(AU_NAMES), 0.04, dtype=np.float64),
            blink_rate_mean=15.0,
            hr_bpm_mean=72.0,
            hr_bpm_std=4.0,
            rmssd_ms_mean=None,
            sdnn_ms_mean=None,
            calibrated=False,
            sample_count=0,
        )

    def au_z_scores(self, au_vector: np.ndarray) -> np.ndarray:
        """Compute per-AU z-scores relative to this subject's resting baseline."""
        safe_std = np.maximum(self.au_std, 0.03)
        return (np.asarray(au_vector, dtype=np.float64) - self.au_mean) / safe_std

    def adapt_calm(
        self,
        au_vector: np.ndarray,
        hr_bpm: float | None,
        alpha: float = 0.002,
    ) -> None:
        """Slowly track gradual drift during verified calm/neutral moments."""
        if not self.calibrated:
            return
        self.au_mean = (1.0 - alpha) * self.au_mean + alpha * au_vector
        if hr_bpm is not None and 45.0 <= hr_bpm <= 160.0:
            self.hr_bpm_mean = (1.0 - alpha) * self.hr_bpm_mean + alpha * hr_bpm


class BaselineCalibrator:
    """Accumulates resting samples during calibration and lazily calibrates speech baseline."""

    def __init__(self, config: CalibrationConfig | None = None) -> None:
        self.cfg = config or CalibrationConfig()
        self._start_time: float | None = None
        self._au_samples: List[np.ndarray] = []
        self._asym_samples: List[float] = []
        self._gaze_samples: List[float] = []
        self._blink_l_samples: List[float] = []
        self._blink_r_samples: List[float] = []
        self._blink_rates: List[float] = []
        self._hr_samples: List[Tuple[float, float]] = []
        self._rmssd_samples: List[float] = []
        self._sdnn_samples: List[float] = []

        self._pitch_samples: List[float] = []
        self._jitter_samples: List[float] = []
        self._shimmer_samples: List[float] = []
        self._hnr_samples: List[float] = []

    def reset(self) -> None:
        """Clear accumulated calibration data."""
        self._start_time = None
        self._au_samples.clear()
        self._asym_samples.clear()
        self._gaze_samples.clear()
        self._blink_l_samples.clear()
        self._blink_r_samples.clear()
        self._blink_rates.clear()
        self._hr_samples.clear()
        self._rmssd_samples.clear()
        self._sdnn_samples.clear()
        self._pitch_samples.clear()
        self._jitter_samples.clear()
        self._shimmer_samples.clear()
        self._hnr_samples.clear()

    def elapsed_seconds(self, now: float) -> float:
        """Return elapsed calibration duration in seconds."""
        if self._start_time is None:
            return 0.0
        return max(0.0, float(now) - self._start_time)

    def progress(self, now: float) -> float:
        """Return normalized calibration progress in ``[0.0, 1.0]``."""
        if self.cfg.duration_seconds <= 0:
            return 1.0
        return float(np.clip(self.elapsed_seconds(now) / self.cfg.duration_seconds, 0.0, 1.0))

    def add_sample(
        self,
        face_sample: FacialDynamicsSample,
        hrv: HRVMetrics | None = None,
        max_head_motion: float = 0.03,
    ) -> None:
        """Record one clean resting frame (skipping excessive head motion)."""
        if self._start_time is None:
            self._start_time = face_sample.timestamp

        if face_sample.head_motion <= max_head_motion:
            self._au_samples.append(face_sample.au_vector.copy())
            self._asym_samples.append(face_sample.asymmetry_index)
            self._gaze_samples.append(face_sample.gaze_aversion_score)
            self._blink_l_samples.append(face_sample.blink_left)
            self._blink_r_samples.append(face_sample.blink_right)
            self._blink_rates.append(face_sample.blink_rate_per_min)

        if hrv is not None and hrv.is_valid:
            hr = hrv.bpm_ibi if hrv.bpm_ibi is not None else hrv.bpm_fft
            if hr is not None and 48.0 <= hr <= 155.0:
                self._hr_samples.append((float(hr), float(hrv.snr_db)))
            if hrv.rmssd_ms is not None and hrv.rmssd_ms > 1.0:
                self._rmssd_samples.append(float(hrv.rmssd_ms))
            if hrv.sdnn_ms is not None and hrv.sdnn_ms > 1.0:
                self._sdnn_samples.append(float(hrv.sdnn_ms))

    def add_vocal_sample(self, vocal: VocalMetrics | None, baseline: SubjectBaseline) -> None:
        """Lazily learn the speaker's resting voice baseline from verified self-speech."""
        if vocal is None or baseline.vocal_calibrated or not vocal.is_self_speech:
            return
        if vocal.pitch_hz is not None:
            self._pitch_samples.append(float(vocal.pitch_hz))
        if vocal.jitter_pct is not None:
            self._jitter_samples.append(float(vocal.jitter_pct))
        if vocal.shimmer_pct is not None:
            self._shimmer_samples.append(float(vocal.shimmer_pct))
        if vocal.hnr_db is not None:
            self._hnr_samples.append(float(vocal.hnr_db))

        if len(self._pitch_samples) >= 12:
            p_arr = np.asarray(self._pitch_samples, dtype=np.float64)
            baseline.pitch_hz_mean = float(np.median(p_arr))
            baseline.pitch_hz_std = max(5.0, float(np.std(p_arr)))
            baseline.jitter_pct_mean = (
                float(np.median(self._jitter_samples)) if self._jitter_samples else None
            )
            baseline.shimmer_pct_mean = (
                float(np.median(self._shimmer_samples)) if self._shimmer_samples else None
            )
            baseline.hnr_db_mean = (
                float(np.median(self._hnr_samples)) if self._hnr_samples else None
            )
            baseline.vocal_calibrated = True

    def is_ready(self, now: float) -> bool:
        """True once calibration duration and minimum samples are met."""
        return (
            self.elapsed_seconds(now) >= self.cfg.duration_seconds
            and len(self._au_samples) >= min(self.cfg.min_valid_samples, max(10, len(self._au_samples)))
            and len(self._au_samples) >= 15
        )

    def build_baseline(self) -> SubjectBaseline:
        """Fit a robust SubjectBaseline tolerant of natural facial asymmetry or ptosis."""
        if not self._au_samples:
            return SubjectBaseline.uncalibrated()

        au_mat = np.stack(self._au_samples, axis=0)
        au_med = np.median(au_mat, axis=0)
        mad = np.median(np.abs(au_mat - au_med), axis=0)
        au_std = np.maximum(1.4826 * mad, np.maximum(np.std(au_mat, axis=0), 0.03))

        asym_mean = float(np.median(self._asym_samples)) if self._asym_samples else 0.0
        asym_std = max(0.03, float(np.std(self._asym_samples))) if self._asym_samples else 0.03
        gaze_mean = float(np.median(self._gaze_samples)) if self._gaze_samples else 0.0
        blink_l_mean = float(np.median(self._blink_l_samples)) if self._blink_l_samples else 0.0
        blink_r_mean = float(np.median(self._blink_r_samples)) if self._blink_r_samples else 0.0
        blink_mean = float(np.median(self._blink_rates)) if self._blink_rates else 15.0

        if self._hr_samples:
            sorted_hr = sorted(self._hr_samples, key=lambda x: x[1], reverse=True)
            top_k = sorted_hr[: max(1, len(sorted_hr) // 2)]
            hr_arr = np.asarray([x[0] for x in top_k], dtype=np.float64)
            hr_mean = float(np.median(hr_arr))
            hr_std = max(2.5, float(np.std(hr_arr)))
        else:
            hr_mean = 72.0
            hr_std = 4.0

        rmssd_mean = float(np.median(self._rmssd_samples)) if self._rmssd_samples else None
        sdnn_mean = float(np.median(self._sdnn_samples)) if self._sdnn_samples else None

        base = SubjectBaseline(
            au_mean=au_med,
            au_std=au_std,
            blink_rate_mean=blink_mean,
            hr_bpm_mean=hr_mean,
            hr_bpm_std=hr_std,
            rmssd_ms_mean=rmssd_mean,
            sdnn_ms_mean=sdnn_mean,
            calibrated=bool(self._hr_samples) or len(self._au_samples) >= 30,
            sample_count=len(self._au_samples),
            asymmetry_mean=asym_mean,
            asymmetry_std=asym_std,
            gaze_mean=gaze_mean,
            blink_left_mean=blink_l_mean,
            blink_right_mean=blink_r_mean,
        )
        if len(self._pitch_samples) >= 12:
            p_arr = np.asarray(self._pitch_samples, dtype=np.float64)
            base.pitch_hz_mean = float(np.median(p_arr))
            base.pitch_hz_std = max(5.0, float(np.std(p_arr)))
            base.jitter_pct_mean = (
                float(np.median(self._jitter_samples)) if self._jitter_samples else None
            )
            base.shimmer_pct_mean = (
                float(np.median(self._shimmer_samples)) if self._shimmer_samples else None
            )
            base.hnr_db_mean = (
                float(np.median(self._hnr_samples)) if self._hnr_samples else None
            )
            base.vocal_calibrated = True
        return base
