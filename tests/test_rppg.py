"""Tests for rPPG ROI extraction, YCgCo/POS/CHROM pulse recovery, and HRV metrics."""

import numpy as np

from nonchalant_affect.config import RPPGConfig
from nonchalant_affect.rppg.hrv import extract_hrv_metrics
from nonchalant_affect.rppg.roi import combine_weighted_roi_rgb, extract_facial_rois
from nonchalant_affect.rppg.signal import compute_pulse_wave


def _make_synthetic_skin_rgb(
    duration_s: float = 16.0,
    fps: float = 30.0,
    bpm: float = 72.0,
    jitter_s: float = 0.004,
    light_drift: bool = True,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(duration_s * fps)
    t_nom = np.arange(n) / fps
    t = t_nom + rng.uniform(-jitter_s, jitter_s, size=n)
    t[0] = 0.0
    t = np.maximum.accumulate(t + 1e-4)

    freq = bpm / 60.0
    # Physiologically realistic BVP modulation: strongest in green, weaker in red/blue
    pulse = np.sin(2.0 * np.pi * freq * t) + 0.25 * np.sin(4.0 * np.pi * freq * t)
    drift = 8.0 * np.sin(2.0 * np.pi * 0.12 * t) if light_drift else 0.0

    r = 165.0 + drift + 0.35 * pulse + rng.normal(0.0, 0.12, size=n)
    g = 132.0 + drift + 1.25 * pulse + rng.normal(0.0, 0.10, size=n)
    b = 112.0 + drift + 0.25 * pulse + rng.normal(0.0, 0.12, size=n)
    return t, np.column_stack([r, g, b])


def test_rppg_recovers_exact_bpm_across_methods() -> None:
    target_bpm = 78.0
    t, rgb = _make_synthetic_skin_rgb(duration_s=16.0, bpm=target_bpm, light_drift=True)

    for method in ("ycgco_cg", "pos", "chrom", "hybrid"):
        cfg = RPPGConfig(method=method)  # type: ignore[arg-type]
        res = compute_pulse_wave(t, rgb, config=cfg)
        assert res.bpm_fft is not None
        assert abs(res.bpm_fft - target_bpm) <= 2.5, f"{method} got {res.bpm_fft}"
        assert res.snr_db > 3.0


def test_hrv_extracts_ibi_and_rmssd() -> None:
    fs = 30.0
    duration_s = 24.0
    t = np.arange(int(duration_s * fs)) / fs
    # Vary instantaneous frequency subtly (RSA-like modulation around 70 BPM)
    inst_freq = (70.0 / 60.0) + 0.08 * np.sin(2.0 * np.pi * 0.22 * t)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / fs
    wave = np.sin(phase)

    hrv = extract_hrv_metrics(wave, fs=fs, bpm_fft=70.0, snr_db=8.0)
    assert hrv.is_valid
    assert hrv.bpm_ibi is not None and 65.0 <= hrv.bpm_ibi <= 75.0
    assert hrv.rmssd_ms is not None and hrv.rmssd_ms > 5.0
    assert hrv.sdnn_ms is not None and hrv.sdnn_ms > 5.0
    assert hrv.lf_hf_ratio is not None


def test_roi_extraction_and_expression_gating() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    # Paint clean skin color inside face region
    frame[40:200, 80:240] = np.array([170, 130, 110], dtype=np.uint8)
    roi = extract_facial_rois(frame, bbox_xywh=(80, 40, 160, 160))
    assert roi.forehead_quality > 0.3
    assert roi.left_cheek_quality > 0.3
    assert np.allclose(roi.forehead_rgb, [170, 130, 110], atol=1.0)

    # Verify expression gating suppresses noisy cheeks relative to forehead
    n = 40
    forehead_seq = np.tile([170.0, 132.0, 110.0], (n, 1))
    noisy_cheek = np.tile([220.0, 132.0, 110.0], (n, 1))
    q = np.ones(n)
    expr = np.full(n, 0.8)  # active smiling/talking
    combined = combine_weighted_roi_rgb(
        noisy_cheek, noisy_cheek, forehead_seq, q, q, q, expression_activity=expr
    )
    # Forehead R=170 should dominate over noisy cheek R=220 when cheeks are attenuated
    assert np.mean(combined[:, 0]) < 192.0


def test_rppg_rejects_low_freq_sway_near_54_bpm_when_true_pulse_present() -> None:
    fps = 30.0
    duration_s = 12.0
    t = np.arange(int(duration_s * fps)) / fps
    # Strong 51 BPM (0.85 Hz) motion/breathing sway + clean 76 BPM (1.267 Hz) pulse
    sway = 1.1 * np.sin(2.0 * np.pi * 0.85 * t)
    pulse = np.sin(2.0 * np.pi * (76.0 / 60.0) * t)
    r = 165.0 + 0.35 * pulse + sway
    g = 132.0 + 1.25 * pulse + sway
    b = 112.0 + 0.25 * pulse + sway
    res = compute_pulse_wave(t, np.column_stack([r, g, b]), config=RPPGConfig(method="hybrid"))
    assert res.bpm_fft is not None
    assert abs(res.bpm_fft - 76.0) <= 3.0


def test_roi_detects_glare_and_occlusion() -> None:
    # Overexposed white lens glare across whole face -> occluded + glare_detected
    bright = np.full((200, 200, 3), 252, dtype=np.uint8)
    roi_glare = extract_facial_rois(bright, bbox_xywh=(20, 20, 160, 160))
    assert roi_glare.glare_detected
    assert roi_glare.occluded


def test_rppg_liveness_rejects_flat_photo_and_common_mode_screen_flicker() -> None:
    fps = 30.0
    n = int(12.0 * fps)
    t = np.arange(n) / fps

    # 1. Completely flat zero-perfusion frame -> insufficient skin perfusion
    flat_rgb = np.full((n, 3), 150.0, dtype=np.float64)
    res_flat = compute_pulse_wave(t, flat_rgb, config=RPPGConfig(method="hybrid"))
    assert not res_flat.liveness_ok
    assert res_flat.liveness_reason == "insufficient_skin_perfusion"

    # 2. Dim 8-bit webcam skin pulse (subtle 0.05 green modulation) passes cleanly
    dim_pulse = 0.08 * np.sin(2.0 * np.pi * (72.0 / 60.0) * t)
    dim_rgb = np.column_stack([120 + 0.02 * dim_pulse, 98 + dim_pulse, 85 + 0.01 * dim_pulse])
    res_dim = compute_pulse_wave(t, dim_rgb, config=RPPGConfig(method="hybrid"))
    assert res_dim.liveness_ok

    # 3. Severe screen/room PWM flicker affecting both face and background identically at 75 BPM
    flicker = 1.4 * np.sin(2.0 * np.pi * (75.0 / 60.0) * t)
    face_rgb = np.column_stack([165 + 0.35 * flicker, 132 + 1.2 * flicker, 112 + 0.25 * flicker])
    bg_rgb = np.column_stack([120 + 1.3 * flicker, 120 + 1.3 * flicker, 120 + 1.3 * flicker])
    res_flicker = compute_pulse_wave(
        t, face_rgb, config=RPPGConfig(method="hybrid"), bg_rgb_seq=bg_rgb
    )
    assert not res_flicker.liveness_ok
    assert res_flicker.liveness_reason == "common_mode_screen_or_light_flicker"

    # 4. Strongly anti-correlated forehead vs cheek signals -> incoherent_roi_signals
    f_seq = np.column_stack([165 + 0.3 * np.sin(2 * np.pi * 1.25 * t), 132 + 1.2 * np.sin(2 * np.pi * 1.25 * t), 112 + 0.2 * np.sin(2 * np.pi * 1.25 * t)])
    c_seq = np.column_stack([165 - 0.3 * np.sin(2 * np.pi * 1.25 * t), 132 - 1.2 * np.sin(2 * np.pi * 1.25 * t), 112 - 0.2 * np.sin(2 * np.pi * 1.25 * t)])
    res_inc = compute_pulse_wave(
        t, face_rgb, config=RPPGConfig(method="hybrid"), forehead_rgb_seq=f_seq, cheek_rgb_seq=c_seq
    )
    assert not res_inc.liveness_ok
    assert res_inc.liveness_reason == "incoherent_roi_signals"


def test_hrv_parabolic_peak_refinement_reduces_30hz_quantization_rmssd() -> None:
    fs = 30.0
    t = np.arange(int(18.0 * fs)) / fs
    # Constant 70 BPM (period 25.714 samples at 30 Hz): without parabolic refinement,
    # integer sample diffs alternate [25, 26, 26] creating ~16ms artificial RMSSD!
    wave = np.sin(2.0 * np.pi * (70.0 / 60.0) * t)
    hrv = extract_hrv_metrics(wave, fs=fs, bpm_fft=70.0, snr_db=10.0)
    assert hrv.is_valid
    assert hrv.bpm_ibi is not None and abs(hrv.bpm_ibi - 70.0) < 0.3
    assert hrv.rmssd_ms is not None and hrv.rmssd_ms < 4.0
