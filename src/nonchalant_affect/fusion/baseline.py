"""Per-subject resting baseline calibration tolerant of natural asymmetry and eye differences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Tuple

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
    spectral_centroid_mean: float | None = None
    spectral_tilt_db_mean: float | None = None
    mfcc_mean: np.ndarray | None = None
    mfcc_std: np.ndarray | None = None
    vocal_calibrated: bool = False

    # Optional persistent profile & DeepFace demographic metadata (no images stored)
    profile_id: str | None = None
    age_estimate: float | None = None
    gender_label: str | None = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize subject baseline to JSON-safe primitives (zero images)."""
        return {
            "au_mean": [round(float(x), 6) for x in self.au_mean],
            "au_std": [round(float(x), 6) for x in self.au_std],
            "blink_rate_mean": round(float(self.blink_rate_mean), 4),
            "hr_bpm_mean": round(float(self.hr_bpm_mean), 4),
            "hr_bpm_std": round(float(self.hr_bpm_std), 4),
            "rmssd_ms_mean": round(float(self.rmssd_ms_mean), 4) if self.rmssd_ms_mean is not None else None,
            "sdnn_ms_mean": round(float(self.sdnn_ms_mean), 4) if self.sdnn_ms_mean is not None else None,
            "calibrated": bool(self.calibrated),
            "sample_count": int(self.sample_count),
            "asymmetry_mean": round(float(self.asymmetry_mean), 5),
            "asymmetry_std": round(float(self.asymmetry_std), 5),
            "gaze_mean": round(float(self.gaze_mean), 5),
            "blink_left_mean": round(float(self.blink_left_mean), 5),
            "blink_right_mean": round(float(self.blink_right_mean), 5),
            "pitch_hz_mean": round(float(self.pitch_hz_mean), 4) if self.pitch_hz_mean is not None else None,
            "pitch_hz_std": round(float(self.pitch_hz_std), 4),
            "jitter_pct_mean": round(float(self.jitter_pct_mean), 4) if self.jitter_pct_mean is not None else None,
            "shimmer_pct_mean": round(float(self.shimmer_pct_mean), 4) if self.shimmer_pct_mean is not None else None,
            "hnr_db_mean": round(float(self.hnr_db_mean), 4) if self.hnr_db_mean is not None else None,
            "spectral_centroid_mean": round(float(self.spectral_centroid_mean), 3) if self.spectral_centroid_mean is not None else None,
            "spectral_tilt_db_mean": round(float(self.spectral_tilt_db_mean), 4) if self.spectral_tilt_db_mean is not None else None,
            "mfcc_mean": [round(float(x), 5) for x in self.mfcc_mean] if self.mfcc_mean is not None else None,
            "mfcc_std": [round(float(x), 5) for x in self.mfcc_std] if self.mfcc_std is not None else None,
            "vocal_calibrated": bool(self.vocal_calibrated),
            "profile_id": self.profile_id,
            "age_estimate": round(float(self.age_estimate), 2) if self.age_estimate is not None else None,
            "gender_label": self.gender_label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SubjectBaseline":
        """Restore ``SubjectBaseline`` from persisted JSON profile dictionary."""
        au_mean = np.asarray(data.get("au_mean", np.zeros(len(AU_NAMES))), dtype=np.float64)
        au_std = np.asarray(data.get("au_std", np.full(len(AU_NAMES), 0.04)), dtype=np.float64)
        if len(au_mean) != len(AU_NAMES) or len(au_std) != len(AU_NAMES):
            au_mean = np.zeros(len(AU_NAMES), dtype=np.float64)
            au_std = np.full(len(AU_NAMES), 0.04, dtype=np.float64)
        mfcc_m = data.get("mfcc_mean")
        mfcc_s = data.get("mfcc_std")
        return cls(
            au_mean=au_mean,
            au_std=au_std,
            blink_rate_mean=float(data.get("blink_rate_mean", 15.0)),
            hr_bpm_mean=float(data.get("hr_bpm_mean", 72.0)),
            hr_bpm_std=float(data.get("hr_bpm_std", 4.0)),
            rmssd_ms_mean=(float(data["rmssd_ms_mean"]) if data.get("rmssd_ms_mean") is not None else None),
            sdnn_ms_mean=(float(data["sdnn_ms_mean"]) if data.get("sdnn_ms_mean") is not None else None),
            calibrated=bool(data.get("calibrated", True)),
            sample_count=int(data.get("sample_count", 0)),
            asymmetry_mean=float(data.get("asymmetry_mean", 0.0)),
            asymmetry_std=float(data.get("asymmetry_std", 0.03)),
            gaze_mean=float(data.get("gaze_mean", 0.0)),
            blink_left_mean=float(data.get("blink_left_mean", 0.0)),
            blink_right_mean=float(data.get("blink_right_mean", 0.0)),
            pitch_hz_mean=(float(data["pitch_hz_mean"]) if data.get("pitch_hz_mean") is not None else None),
            pitch_hz_std=float(data.get("pitch_hz_std", 12.0)),
            jitter_pct_mean=(float(data["jitter_pct_mean"]) if data.get("jitter_pct_mean") is not None else None),
            shimmer_pct_mean=(float(data["shimmer_pct_mean"]) if data.get("shimmer_pct_mean") is not None else None),
            hnr_db_mean=(float(data["hnr_db_mean"]) if data.get("hnr_db_mean") is not None else None),
            spectral_centroid_mean=(float(data["spectral_centroid_mean"]) if data.get("spectral_centroid_mean") is not None else None),
            spectral_tilt_db_mean=(float(data["spectral_tilt_db_mean"]) if data.get("spectral_tilt_db_mean") is not None else None),
            mfcc_mean=(np.asarray(mfcc_m, dtype=np.float64) if mfcc_m is not None else None),
            mfcc_std=(np.asarray(mfcc_s, dtype=np.float64) if mfcc_s is not None else None),
            vocal_calibrated=bool(data.get("vocal_calibrated", False)),
            profile_id=data.get("profile_id"),
            age_estimate=(float(data["age_estimate"]) if data.get("age_estimate") is not None else None),
            gender_label=data.get("gender_label"),
        )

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
        self._centroid_samples: List[float] = []
        self._tilt_samples: List[float] = []
        self._mfcc_samples: List[np.ndarray] = []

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
        self._centroid_samples.clear()
        self._tilt_samples.clear()
        self._mfcc_samples.clear()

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
        """Lazily learn the speaker's resting voice & MFCC baseline from verified self-speech."""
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
        if vocal.spectral_centroid_hz > 10.0:
            self._centroid_samples.append(float(vocal.spectral_centroid_hz))
        if vocal.spectral_tilt_db is not None:
            self._tilt_samples.append(float(vocal.spectral_tilt_db))
        if vocal.mfcc:
            self._mfcc_samples.append(np.asarray(vocal.mfcc, dtype=np.float64))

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
            baseline.spectral_centroid_mean = (
                float(np.median(self._centroid_samples)) if self._centroid_samples else None
            )
            baseline.spectral_tilt_db_mean = (
                float(np.median(self._tilt_samples)) if self._tilt_samples else None
            )
            if self._mfcc_samples:
                mat = np.stack(self._mfcc_samples, axis=0)
                baseline.mfcc_mean = np.median(mat, axis=0)
                baseline.mfcc_std = np.maximum(np.std(mat, axis=0), 1.5)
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
            base.spectral_centroid_mean = (
                float(np.median(self._centroid_samples)) if self._centroid_samples else None
            )
            base.spectral_tilt_db_mean = (
                float(np.median(self._tilt_samples)) if self._tilt_samples else None
            )
            if self._mfcc_samples:
                mat = np.stack(self._mfcc_samples, axis=0)
                base.mfcc_mean = np.median(mat, axis=0)
                base.mfcc_std = np.maximum(np.std(mat, axis=0), 1.5)
            base.vocal_calibrated = True
        return base
