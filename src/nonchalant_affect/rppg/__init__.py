"""Camera-based remote photoplethysmography (rPPG) and HRV extraction."""

from nonchalant_affect.rppg.hrv import HRVMetrics, extract_hrv_metrics
from nonchalant_affect.rppg.kalman import (
    KalmanHRState,
    ScalarKalmanHRTracker,
    steady_state_kalman_gain,
    steady_state_kalman_variance,
)
from nonchalant_affect.rppg.roi import (
    FOREHEAD_INDICES,
    LEFT_CHEEK_INDICES,
    RIGHT_CHEEK_INDICES,
    ROISample,
    combine_weighted_roi_rgb,
    extract_facial_rois,
    welford_mean_std,
)
from nonchalant_affect.rppg.signal import (
    PulseWaveResult,
    compute_pulse_sqi,
    compute_pulse_wave,
    extract_chrom_signal,
    extract_pos_signal,
    extract_ycgco_cg,
    fft_zero_pad_bandpass,
    nlms_flicker_cancel,
    resample_uniform,
)

__all__ = [
    "FOREHEAD_INDICES",
    "HRVMetrics",
    "KalmanHRState",
    "LEFT_CHEEK_INDICES",
    "PulseWaveResult",
    "RIGHT_CHEEK_INDICES",
    "ROISample",
    "ScalarKalmanHRTracker",
    "combine_weighted_roi_rgb",
    "compute_pulse_sqi",
    "compute_pulse_wave",
    "extract_chrom_signal",
    "extract_facial_rois",
    "extract_hrv_metrics",
    "extract_pos_signal",
    "extract_ycgco_cg",
    "fft_zero_pad_bandpass",
    "nlms_flicker_cancel",
    "resample_uniform",
    "steady_state_kalman_gain",
    "steady_state_kalman_variance",
    "welford_mean_std",
]
