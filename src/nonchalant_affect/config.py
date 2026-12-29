"""Configuration dataclasses and domain constants for nonchalant affect analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(slots=True)
class RPPGConfig:
    """Configuration for camera-based remote photoplethysmography (rPPG)."""

    # Cardiac bandpass bounds (0.72–3.00 Hz ≈ 43–180 BPM; avoids sub-0.7Hz breathing drift)
    band_low_hz: float = 0.72
    band_high_hz: float = 3.00
    snr_band_high_hz: float = 2.60
    window_seconds: float = 11.0
    hrv_window_seconds: float = 20.0
    min_seconds_for_hr: float = 5.0
    min_seconds_for_hrv: float = 10.0
    target_resample_hz: float = 30.0
    method: Literal["hybrid", "pos", "ycgco_cg", "chrom"] = "hybrid"

    # Base spatial ROI weights (renormalized dynamically by ROI quality)
    left_cheek_weight: float = 0.5
    right_cheek_weight: float = 0.5
    forehead_weight: float = 0.45

    # Quality & artifact gating (permissive enough for real 8-bit webcams)
    min_skin_fraction: float = 0.25
    motion_gate_threshold: float = 0.025
    expression_gate_threshold: float = 0.35
    max_roi_jump_rgb: float = 12.0
    min_snr_db: float = -1.0
    min_hrv_snr_db: float = 0.5
    min_green_ac_std: float = 0.010
    max_green_ac_std: float = 8.0
    min_roi_coherence: float = -0.25
    max_hr_slew_bpm_per_sec: float = 4.0
    chrom_adaptive_sign: bool = True
    enable_nlms_flicker: bool = True
    nlms_mu0: float = 0.12
    kalman_process_std_bpm: float = 3.2
    kalman_meas_std_bpm: float = 4.0
    kalman_chi2_alpha: float = 0.01


@dataclass(slots=True)
class FaceAUConfig:
    """Configuration for subtle facial landmark, blendshape, and AU extraction."""

    # One-Euro filter tuning for jitter-free micro-expression sensitivity
    one_euro_min_cutoff: float = 1.6
    one_euro_beta: float = 0.16
    one_euro_d_cutoff: float = 1.0

    # Micro-movement, lip-speaking, & blink sensitivity
    micro_z_threshold: float = 1.75
    micro_velocity_threshold: float = 0.25
    blink_threshold: float = 0.32
    lip_motion_threshold: float = 0.015
    exaggerated_expr_threshold: float = 0.48
    micro_window_seconds: float = 0.5
    rolling_window_seconds: float = 4.0

    # Motion magnification defaults for subtle muscle-strain visualization
    magnification_alpha: float = 8.0
    magnification_low_hz: float = 0.8
    magnification_high_hz: float = 6.0


@dataclass(slots=True)
class AudioConfig:
    """Configuration for subtle vocal acoustic and micro-tremor extraction."""

    sample_rate: int = 16000
    chunk_ms: int = 50
    window_seconds: float = 2.5
    vad_rms_threshold: float = 0.006
    adaptive_noise_multiplier: float = 2.2
    f0_min_hz: float = 75.0
    f0_max_hz: float = 400.0
    voice_calibration_seconds: float = 4.0
    n_mfcc: int = 13
    n_mels: int = 26


@dataclass(slots=True)
class CalibrationConfig:
    """Per-subject resting baseline calibration settings."""

    duration_seconds: float = 20.0
    min_valid_samples: int = 90
    online_drift_alpha: float = 0.002


@dataclass(slots=True)
class FusionConfig:
    """Thresholds for multi-horizon visual + physiological + vocal affect inference."""

    hr_delta_mild_bpm: float = 4.0
    hr_delta_high_bpm: float = 9.0
    hrv_drop_ratio_threshold: float = 0.78
    au_suppression_floor: float = 0.18
    au_micro_leak_threshold: float = 1.6
    vocal_pitch_shift_semitones: float = 1.5
    vocal_tension_threshold: float = 0.55
    hmm_stay_prob: float = 0.85
    dwell_updates: int = 1
    softmax_temperature: float = 2.2


@dataclass(slots=True)
class DeepFaceConfig:
    """Configuration for DeepFace demographics (Age/Gender), MiniFASNet liveness, & identity profiles."""

    enabled: bool = True
    enable_age_gender: bool = True
    enable_antispoof: bool = True
    enable_recognition: bool = True
    recognition_model: str = "GhostFaceNet"
    detector_fallback: str = "yunet"
    expand_percentage: int = 12
    demography_interval_s: float = 4.0
    antispoof_interval_s: float = 0.8
    recognition_interval_s: float = 3.0
    profiles_path: str = "data/subject_profiles.dpapi"
    auto_load_baseline: bool = True
    recognition_threshold: float = 0.55
    device: str = "auto"
    embedding_cache_delta_e: float = 1.5


@dataclass(slots=True)
class SystemOneConfig:
    """Configuration for Jared Palmer's Kev / TypeSafe System One decision API."""

    enabled: bool = False
    base_url: str = "http://127.0.0.1:8009"
    model: str = "kev-latest"
    api_key: str = "local"
    timeout_s: float = 2.5
    eval_interval_s: float = 3.0
    state_window_seconds: float = 5.0


@dataclass(slots=True)
class PipelineConfig:
    """Top-level configuration aggregating all pipeline stages."""

    rppg: RPPGConfig = field(default_factory=RPPGConfig)
    face: FaceAUConfig = field(default_factory=FaceAUConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    deepface: DeepFaceConfig = field(default_factory=DeepFaceConfig)
    system_one: SystemOneConfig = field(default_factory=SystemOneConfig)
