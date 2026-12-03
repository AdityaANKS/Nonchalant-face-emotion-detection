"""Camera-based remote photoplethysmography (rPPG) and HRV extraction."""

from nonchalant_affect.rppg.hrv import HRVMetrics, extract_hrv_metrics
from nonchalant_affect.rppg.roi import (
    FOREHEAD_INDICES,
    LEFT_CHEEK_INDICES,
    RIGHT_CHEEK_INDICES,
    ROISample,
    combine_weighted_roi_rgb,
    extract_facial_rois,
)
from nonchalant_affect.rppg.signal import (
    PulseWaveResult,
    compute_pulse_wave,
    extract_chrom_signal,
    extract_pos_signal,
    extract_ycgco_cg,
    fft_zero_pad_bandpass,
    resample_uniform,
)

__all__ = [
    "FOREHEAD_INDICES",
    "HRVMetrics",
    "LEFT_CHEEK_INDICES",
    "PulseWaveResult",
    "RIGHT_CHEEK_INDICES",
    "ROISample",
    "combine_weighted_roi_rgb",
    "compute_pulse_wave",
    "extract_chrom_signal",
    "extract_facial_rois",
    "extract_hrv_metrics",
    "extract_pos_signal",
    "extract_ycgco_cg",
    "fft_zero_pad_bandpass",
    "resample_uniform",
]
