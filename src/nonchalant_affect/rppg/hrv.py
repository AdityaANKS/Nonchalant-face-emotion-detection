"""Heart rate variability (HRV) and inter-beat interval (IBI) extraction from rPPG."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import interpolate, signal as sp_signal


@dataclass(slots=True)
class HRVMetrics:
    """Cardiovascular & autonomic nervous system indicators extracted from pulse wave."""

    bpm_fft: float | None
    bpm_ibi: float | None
    rmssd_ms: float | None
    sdnn_ms: float | None
    pnn50: float | None
    lf_hf_ratio: float | None
    ibi_ms: np.ndarray
    peak_indices: np.ndarray
    snr_db: float
    is_valid: bool


def extract_hrv_metrics(
    waveform: np.ndarray,
    fs: float,
    bpm_fft: float | None,
    snr_db: float,
    min_snr_db: float = -0.5,
    min_hrv_snr_db: float = 0.5,
    min_duration_for_hrv_s: float = 10.0,
) -> HRVMetrics:
    """Detect systolic peaks and compute IBI, RMSSD, SDNN, pNN50, and LF/HF ratio."""
    wave = np.asarray(waveform, dtype=np.float64)
    n = len(wave)
    duration_s = n / fs if fs > 0 else 0.0

    if n < 16 or fs <= 1.0:
        return HRVMetrics(
            bpm_fft=bpm_fft,
            bpm_ibi=None,
            rmssd_ms=None,
            sdnn_ms=None,
            pnn50=None,
            lf_hf_ratio=None,
            ibi_ms=np.empty(0, dtype=np.float64),
            peak_indices=np.empty(0, dtype=np.int64),
            snr_db=snr_db,
            is_valid=False,
        )

    # Z-score waveform so peak prominence threshold scales cleanly across amplitudes
    std = float(np.std(wave))
    if std <= 1e-12:
        return HRVMetrics(
            bpm_fft=bpm_fft,
            bpm_ibi=None,
            rmssd_ms=None,
            sdnn_ms=None,
            pnn50=None,
            lf_hf_ratio=None,
            ibi_ms=np.empty(0, dtype=np.float64),
            peak_indices=np.empty(0, dtype=np.int64),
            snr_db=snr_db,
            is_valid=False,
        )

    norm_wave = (wave - np.mean(wave)) / std
    min_dist = max(1, int(round(0.30 * fs)))  # <= 200 BPM refractory period
    peaks, _ = sp_signal.find_peaks(norm_wave, distance=min_dist, prominence=0.35)

    if len(peaks) < 3:
        return HRVMetrics(
            bpm_fft=bpm_fft,
            bpm_ibi=None,
            rmssd_ms=None,
            sdnn_ms=None,
            pnn50=None,
            lf_hf_ratio=None,
            ibi_ms=np.empty(0, dtype=np.float64),
            peak_indices=peaks,
            snr_db=snr_db,
            is_valid=(bpm_fft is not None and snr_db >= min_snr_db),
        )

    # Sub-sample parabolic peak interpolation eliminates 30 Hz (33.3 ms) IBI quantization noise
    refined_peaks = np.empty(len(peaks), dtype=np.float64)
    for idx_p, p in enumerate(peaks):
        if 0 < p < n - 1:
            y0, y1, y2 = norm_wave[p - 1], norm_wave[p], norm_wave[p + 1]
            denom = 2.0 * (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-12:
                refined_peaks[idx_p] = float(p) + float(np.clip((y0 - y2) / denom, -0.5, 0.5))
            else:
                refined_peaks[idx_p] = float(p)
        else:
            refined_peaks[idx_p] = float(p)

    raw_ibi_ms = (np.diff(refined_peaks) / fs) * 1000.0
    # Keep physiologically plausible IBIs (300–1500 ms => 40–200 BPM)
    plausible = raw_ibi_ms[(raw_ibi_ms >= 300.0) & (raw_ibi_ms <= 1500.0)]

    if len(plausible) >= 3:
        med = float(np.median(plausible))
        clean_ibi = plausible[np.abs(plausible - med) <= 0.25 * med]
    else:
        clean_ibi = plausible

    if len(clean_ibi) < 2:
        return HRVMetrics(
            bpm_fft=bpm_fft,
            bpm_ibi=None,
            rmssd_ms=None,
            sdnn_ms=None,
            pnn50=None,
            lf_hf_ratio=None,
            ibi_ms=clean_ibi,
            peak_indices=peaks,
            snr_db=snr_db,
            is_valid=(bpm_fft is not None and snr_db >= min_snr_db),
        )

    bpm_ibi = float(60000.0 / np.mean(clean_ibi))

    if duration_s < min_duration_for_hrv_s or len(clean_ibi) < 5 or snr_db < min_hrv_snr_db:
        return HRVMetrics(
            bpm_fft=bpm_fft,
            bpm_ibi=bpm_ibi,
            rmssd_ms=None,
            sdnn_ms=None,
            pnn50=None,
            lf_hf_ratio=None,
            ibi_ms=clean_ibi,
            peak_indices=peaks,
            snr_db=snr_db,
            is_valid=(snr_db >= min_snr_db),
        )

    diffs = np.diff(clean_ibi)
    rmssd_ms = float(np.sqrt(np.mean(diffs**2)))
    sdnn_ms = float(np.std(clean_ibi, ddof=1))
    # Reject implausibly wild RMSSD spikes caused by noisy peak jitter when SNR is marginal
    if rmssd_ms > 135.0 and snr_db < 2.5:
        rmssd_ms = None
        sdnn_ms = None
        pnn50 = None
        lf_hf_ratio = None
    else:
        pnn50 = float(np.mean(np.abs(diffs) > 50.0))
        lf_hf_ratio = None
        if duration_s >= 20.0 and len(clean_ibi) >= 12:
            lf_hf_ratio = _compute_lf_hf_ratio(clean_ibi)

    return HRVMetrics(
        bpm_fft=bpm_fft,
        bpm_ibi=bpm_ibi,
        rmssd_ms=rmssd_ms,
        sdnn_ms=sdnn_ms,
        pnn50=pnn50,
        lf_hf_ratio=lf_hf_ratio,
        ibi_ms=clean_ibi,
        peak_indices=peaks,
        snr_db=snr_db,
        is_valid=(snr_db >= min_snr_db),
    )


def _compute_lf_hf_ratio(ibi_ms: np.ndarray, resample_hz: float = 4.0) -> float | None:
    """Compute LF (0.04–0.15 Hz) / HF (0.15–0.40 Hz) power ratio from IBI series."""
    t_beats = np.cumsum(ibi_ms) / 1000.0
    t_beats = t_beats - t_beats[0]
    if t_beats[-1] < 15.0:
        return None

    t_grid = np.arange(0.0, t_beats[-1], 1.0 / resample_hz)
    if len(t_grid) < 32:
        return None

    interp_fn = interpolate.interp1d(t_beats, ibi_ms, kind="linear", fill_value="extrapolate")
    ibi_uniform = sp_signal.detrend(interp_fn(t_grid), type="linear")
    freqs, psd = sp_signal.welch(
        ibi_uniform,
        fs=resample_hz,
        nperseg=min(len(ibi_uniform), 256),
    )

    lf_mask = (freqs >= 0.04) & (freqs < 0.15)
    hf_mask = (freqs >= 0.15) & (freqs <= 0.40)
    lf_power = float(np.trapezoid(psd[lf_mask], freqs[lf_mask])) if np.any(lf_mask) else 0.0
    hf_power = float(np.trapezoid(psd[hf_mask], freqs[hf_mask])) if np.any(hf_mask) else 0.0
    if hf_power <= 1e-12:
        return None
    return float(lf_power / hf_power)
