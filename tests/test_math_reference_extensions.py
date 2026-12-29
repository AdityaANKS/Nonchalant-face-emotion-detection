"""Tests verifying all mathematical modules, theorems, and optimizations from the LaTeX reference."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nonchalant_affect.audio.features import SubtleVocalAnalyzer
from nonchalant_affect.config import AudioConfig, DeepFaceConfig, FusionConfig, RPPGConfig
from nonchalant_affect.face.action_units import SubtleFacialTracker
from nonchalant_affect.face.deepface_engine import DeepFaceAnalyzer
from nonchalant_affect.fusion.baseline import SubjectBaseline
from nonchalant_affect.fusion.calibration_and_hmm import (
    STATE_PROB_NAMES,
    AffectHMM,
    ConformalAffectPredictor,
    DwellTimeFilter,
    fit_temperature_newton,
    normalized_predictive_entropy,
    solve_simplex_fusion_qp,
)
from nonchalant_affect.fusion.inference import MultimodalAffectFuser
from nonchalant_affect.rppg.kalman import (
    ScalarKalmanHRTracker,
    steady_state_kalman_gain,
    steady_state_kalman_variance,
)
from nonchalant_affect.rppg.roi import welford_mean_std
from nonchalant_affect.rppg.signal import (
    compute_pulse_sqi,
    compute_pulse_wave,
    extract_chrom_signal,
    nlms_flicker_cancel,
)
from nonchalant_affect.training.multimodal_model import NonchalantMultimodalNet


def test_chrom_adaptive_sign_selection_handles_cancelled_minus_branch() -> None:
    fs = 30.0
    n = int(14.0 * fs)
    t = np.arange(n) / fs
    bpm = 78.0
    pulse = np.sin(2.0 * np.pi * (bpm / 60.0) * t)

    # Construct RGB where X_s - alpha * Y_s cancels pulse while X_s + alpha * Y_s preserves it
    # X_s = 3*r_n - 2*g_n, Y_s = 1.5*r_n + g_n - 1.5*b_n
    # Choose (r_n, g_n, b_n) such that X_s == Y_s => r_n - 2*g_n == -b_n => 1.5*r_n - 3*g_n + 1.5*b_n = 0
    r_n = 0.008 * pulse
    g_n = 0.003 * pulse
    b_n = 2.0 * g_n - r_n  # -0.002 * pulse => X_s = 0.018p, Y_s = 0.018p -> X_s - Y_s = 0!
    rgb = np.column_stack([160.0 * (1.0 + r_n), 130.0 * (1.0 + g_n), 110.0 * (1.0 + b_n)])

    res = compute_pulse_wave(t, rgb, config=RPPGConfig(method="chrom", chrom_adaptive_sign=True))
    assert res.bpm_fft is not None
    assert abs(res.bpm_fft - bpm) <= 2.5
    assert res.snr_db > 5.0

    sig_adapt = extract_chrom_signal(rgb, fs=fs, adaptive_sign=True)
    sig_fixed = extract_chrom_signal(rgb, fs=fs, adaptive_sign=False)
    assert float(np.std(sig_adapt)) > 5.0 * float(np.std(sig_fixed))


def test_composite_geometric_sqi_and_am_gm_inequality() -> None:
    fs = 30.0
    n = int(12.0 * fs)
    t = np.arange(n) / fs
    clean_wave = np.sin(2.0 * np.pi * 1.2 * t)
    freqs = np.linspace(0.72, 3.0, 200)
    power = np.exp(-0.5 * ((freqs - 1.2) / 0.04) ** 2)

    sqi_clean, comps_clean = compute_pulse_sqi(clean_wave, freqs, power, bpm_fft=72.0, roi_coherence=0.9)
    assert sqi_clean > 0.60
    assert all(0.0 <= v <= 1.0 for v in comps_clean.values())

    # AM-GM guarantee: geometric SQI <= arithmetic mean of components
    arith_mean = float(np.mean(list(comps_clean.values())))
    assert sqi_clean <= arith_mean + 1e-9

    # Spiky broadband artifact yields low SQI
    rng = np.random.default_rng(7)
    noisy_wave = rng.normal(0.0, 0.2, size=n)
    noisy_wave[25] = 40.0
    flat_power = np.ones_like(freqs)
    sqi_bad, _ = compute_pulse_sqi(noisy_wave, freqs, flat_power, bpm_fft=72.0, roi_coherence=-0.5)
    assert sqi_bad < sqi_clean * 0.5


def test_nlms_flicker_canceller_removes_uncorrelated_screen_flicker() -> None:
    fs = 30.0
    n = int(14.0 * fs)
    t = np.arange(n) / fs

    # Real 72 BPM (1.2 Hz) facial pulse + strong 108 BPM (1.8 Hz) monitor flicker shared with BG
    pulse = np.sin(2.0 * np.pi * 1.2 * t)
    flicker = 1.8 * np.sin(2.0 * np.pi * 1.8 * t)
    face_rgb = np.column_stack([
        165.0 + 0.3 * pulse + 1.5 * flicker,
        132.0 + 1.2 * pulse + 1.5 * flicker,
        112.0 + 0.2 * pulse + 1.5 * flicker,
    ])
    bg_rgb = np.column_stack([
        110.0 + 1.4 * flicker,
        110.0 + 1.4 * flicker,
        110.0 + 1.4 * flicker,
    ])

    cleaned = nlms_flicker_cancel(face_rgb, bg_rgb, fs=fs, mu0=0.15, flicker_freq_hz=1.8)
    # After NLMS convergence (second half of buffer), 1.8 Hz variance should be sharply suppressed
    res_clean = compute_pulse_wave(t[120:], cleaned[120:], config=RPPGConfig(method="hybrid"))
    assert res_clean.bpm_fft is not None
    assert abs(res_clean.bpm_fft - 72.0) <= 3.0

    # End-to-end inside compute_pulse_wave with bg_rgb_seq
    res_e2e = compute_pulse_wave(t, face_rgb, config=RPPGConfig(method="hybrid"), bg_rgb_seq=bg_rgb)
    assert res_e2e.liveness_ok is True
    assert res_e2e.bpm_fft is not None
    assert abs(res_e2e.bpm_fft - 72.0) <= 3.0


def test_scalar_kalman_hr_tracker_riccati_and_chi2_gating() -> None:
    q, r = 3.0, 4.0
    p_star = steady_state_kalman_variance(q, r)
    k_star = steady_state_kalman_gain(q, r)
    assert 0.0 < k_star < 1.0
    assert p_star <= q * r + 1e-9

    tracker = ScalarKalmanHRTracker(process_std_bpm=q, meas_std_bpm=r, chi2_alpha=0.01, reanchor_streak=4)
    # Run constant dt=1s updates -> variance converges to Riccati steady state P*
    for _ in range(40):
        st = tracker.update(72.0, dt_s=1.0, snr_db=None)
    assert st.variance == pytest.approx(p_star, rel=1e-4)
    assert st.gain == pytest.approx(k_star, rel=1e-4)

    # Single-frame outlier spike (145 BPM) is rejected by chi-squared gate
    spike_st = tracker.update(145.0, dt_s=1.0, snr_db=None)
    assert spike_st.accepted is False
    assert spike_st.nis > tracker.chi2_threshold
    assert spike_st.bpm == pytest.approx(72.0, abs=0.5)

    # Genuine sustained regime shift to 96 BPM re-anchors after consecutive agreement
    for _ in range(5):
        shift_st = tracker.update(96.0, dt_s=1.0, snr_db=None)
    assert shift_st.accepted is True
    assert shift_st.bpm > 90.0


def test_welford_numerical_stability_and_hoeffding_subsampling() -> None:
    rng = np.random.default_rng(42)
    # Large DC offset where naive sum(x^2) - n*mean^2 suffers catastrophic cancellation
    offset = 1e8
    data = offset + rng.normal(0.0, 2.5, size=(12000, 3))
    mean_w, std_w = welford_mean_std(data, max_subsample=4000, chunk_size=1)
    assert np.allclose(mean_w, np.mean(data, axis=0), atol=0.3)
    assert np.allclose(std_w, np.std(data, axis=0), atol=0.3)

    # Exact match without subsampling
    small = rng.normal(120.0, 14.0, size=(500, 3))
    m_s, s_s = welford_mean_std(small, max_subsample=4000, chunk_size=1)
    assert np.allclose(m_s, np.mean(small, axis=0), atol=1e-10)
    assert np.allclose(s_s, np.std(small, axis=0), atol=1e-10)


def test_perclos_o1_counter_tracks_20s_window_accurately() -> None:
    tracker = SubtleFacialTracker()
    # First 15 seconds closed (vs open baseline 0.05), then 22 seconds open -> 20s window purges old closures
    for i in range(int(37 * 10)):
        t = i * 0.1
        closed = 0.8 if t < 15.0 else 0.05
        sample = tracker.update(
            t,
            blendshapes={"eyeBlinkLeft": closed, "eyeBlinkRight": closed},
            blink_left_base=0.05,
            blink_right_base=0.05,
        )
        if abs(t - 14.9) < 0.05:
            assert sample.perclos > 0.90
            assert tracker._eye_closure_sum == len(tracker._eye_closure_hist)
    assert sample.perclos == pytest.approx(0.0, abs=1e-6)
    assert tracker._eye_closure_sum == 0


def test_audio_mlr_octave_halving_rejection_and_h1_h2() -> None:
    sr = 16000
    n = int(1.0 * sr)
    t = np.arange(n) / sr
    # True fundamental 210 Hz + mild 420 Hz harmonic
    sig = (0.20 * np.sin(2.0 * np.pi * 210.0 * t) + 0.08 * np.sin(2.0 * np.pi * 420.0 * t)).astype(np.float32)

    analyzer = SubtleVocalAnalyzer(AudioConfig(sample_rate=sr, window_seconds=1.0))
    analyzer.push_chunk(sig, timestamp_s=1.0)
    metrics = analyzer.analyze(timestamp_s=1.0)
    assert metrics.pitch_hz is not None
    assert abs(metrics.pitch_hz - 210.0) <= 5.0
    assert metrics.h1_h2_db is not None and metrics.h1_h2_db > 4.0

    # Verify MLR octave check rescues a 2T subharmonic lag (110 Hz) when true F0 is 220 Hz
    sig_sub = (
        0.25 * np.sin(2.0 * np.pi * 220.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 110.0 * t)
    ).astype(np.float32)
    f0_est, _, h1_h2 = analyzer._estimate_frame_f0_hnr(sig_sub[:640], sr)
    assert f0_est is not None and abs(f0_est - 220.0) <= 6.0
    assert h1_h2 is not None


def test_hmm_viterbi_conformal_sets_dwell_filter_and_fusion_outputs() -> None:
    hmm = AffectHMM(stay_prob=0.90)
    # Sequence: 8 frames calm_neutral (0), 1 noisy outlier suppressed_stress (3), 8 frames calm_neutral (0)
    emissions = np.full((17, 6), 0.02, dtype=np.float64)
    emissions[:, 0] = 0.90
    emissions[8] = np.array([0.05, 0.02, 0.02, 0.87, 0.02, 0.02])

    gamma, log_a, log_b = hmm.forward_backward(emissions)
    assert gamma.shape == (17, 6)
    assert np.allclose(np.sum(gamma, axis=1), 1.0, atol=1e-6)
    assert log_a.shape == (17, 6) and log_b.shape == (17, 6)

    path, _ = hmm.viterbi(emissions)
    # HMM smooths away single-frame outlier spike
    assert np.all(path == 0)

    # Split conformal coverage guarantee >= 1 - alpha (Theorem 6.4)
    rng = np.random.default_rng(12)
    n_cal, n_test = 300, 500
    logits_all = rng.normal(0.0, 1.5, size=(n_cal + n_test, 6))
    exps = np.exp(logits_all - np.max(logits_all, axis=1, keepdims=True))
    probs_all = exps / np.sum(exps, axis=1, keepdims=True)
    y_all = np.array([rng.choice(6, p=p) for p in probs_all])

    conf = ConformalAffectPredictor(alpha=0.10)
    conf.fit(probs_all[:n_cal], y_all[:n_cal])
    covered = [
        STATE_PROB_NAMES[y_all[n_cal + i]] in conf.predict_set(probs_all[n_cal + i])
        for i in range(n_test)
    ]
    assert float(np.mean(covered)) >= 0.86

    # Dwell-time transition bound <= floor(M / d)
    dwell = DwellTimeFilter(min_dwell_updates=4)
    labels = ["A" if i % 2 == 0 else "B" for i in range(40)]
    out_labels = [dwell.update(lbl) for lbl in labels]
    transitions = sum(1 for a, b in zip(out_labels, out_labels[1:]) if a != b)
    assert transitions <= len(labels) // 4
    assert transitions == 0

    # MultimodalAffectFuser exposes hmm_state_probabilities, predictive_entropy, and conformal_set
    fuser = MultimodalAffectFuser(config=FusionConfig(), conformal_predictor=conf)
    tracker = SubtleFacialTracker()
    base = SubjectBaseline.uncalibrated()
    base.calibrated = True
    face = tracker.update(1.0, blendshapes={})
    est = fuser.update(face, None, base)
    assert sum(est.hmm_state_probabilities.values()) == pytest.approx(1.0, abs=1e-2)
    assert 0.0 <= est.predictive_entropy <= 1.0
    assert est.predictive_entropy == pytest.approx(
        normalized_predictive_entropy(est.state_probabilities), abs=1e-3
    )
    assert len(est.conformal_set) >= 1


def test_convex_temperature_calibration_and_simplex_fusion_qp() -> None:
    rng = np.random.default_rng(101)
    true_gamma = 2.6
    logits = rng.normal(0.0, 1.0, size=(400, 6))
    scaled = true_gamma * logits
    probs = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    probs /= np.sum(probs, axis=1, keepdims=True)
    labels = np.array([rng.choice(6, p=p) for p in probs])

    gamma_hat = fit_temperature_newton(logits, labels, init_gamma=1.0)
    assert abs(gamma_hat - true_gamma) < 0.45

    def _nll(g: float) -> float:
        s = g * logits
        lse = np.log(np.sum(np.exp(s - np.max(s, axis=1, keepdims=True)), axis=1)) + np.max(s, axis=1)
        return float(np.mean(lse - g * logits[np.arange(len(labels)), labels]))

    assert _nll(gamma_hat) < _nll(1.0)

    # Theorem 7.2: Diagonal Sigma=diag(sigma_k^2), c=1 recovers exact BLUE inverse-variance weights
    variances = np.array([0.2, 0.5, 1.0], dtype=np.float64)
    sigma = np.diag(variances)
    c = np.ones(3, dtype=np.float64)
    w_qp = solve_simplex_fusion_qp(sigma, c)
    w_blue = (1.0 / variances) / np.sum(1.0 / variances)
    assert np.sum(w_qp) == pytest.approx(1.0, abs=1e-9)
    assert np.all(w_qp >= 0.0)
    assert np.allclose(w_qp, w_blue, atol=1e-6)


def test_multimodal_kv_cache_and_deepface_lipschitz_cache() -> None:
    torch.manual_seed(0)
    net = NonchalantMultimodalNet(embed_dim=32)
    net.eval()
    vis = torch.randn(2, 64, 20)
    phys = torch.randn(2, 32, 6)
    audio = torch.randn(2, 32, 10)

    with torch.no_grad():
        out_full = net(vis, phys, audio)
        cached_kv = net.encode_context_kv(phys, audio)
        out_cached = net.forward_with_cached_kv(vis, cached_kv)

    for key in ("arousal", "valence", "suppression", "state_logits"):
        assert torch.allclose(out_full[key], out_cached[key], atol=1e-5)

    # Lipschitz crop-delta embedding cache in DeepFaceAnalyzer
    calls = {"embed": 0}

    def fake_pred(**kwargs):
        out = {"antispoof_is_real": True, "antispoof_score": 0.95}
        if kwargs.get("need_embedding"):
            calls["embed"] += 1
            out["embedding"] = [1.0, 0.0, 0.0, 0.0]
        return out

    cfg = DeepFaceConfig(
        enabled=True,
        enable_age_gender=False,
        enable_antispoof=True,
        enable_recognition=True,
        embedding_cache_delta_e=2.0,
    )
    analyzer = DeepFaceAnalyzer(config=cfg, predictor_override=fake_pred)
    frame1 = np.full((160, 160, 3), 120, dtype=np.uint8)
    frame2 = np.full((160, 160, 3), 121, dtype=np.uint8)  # RMS delta = 1.0 <= 2.0 -> cached!
    frame3 = np.full((160, 160, 3), 180, dtype=np.uint8)  # RMS delta = 60.0 > 2.0 -> recompute!

    r1 = analyzer.evaluate(frame1, bbox_xywh=(20, 20, 100, 100), timestamp_s=0.0)
    r2 = analyzer.evaluate(frame2, bbox_xywh=(20, 20, 100, 100), timestamp_s=3.0)
    r3 = analyzer.evaluate(frame3, bbox_xywh=(20, 20, 100, 100), timestamp_s=6.0)

    assert calls["embed"] == 2
    assert analyzer.embedding_cache_hits == 1
    assert r1.embedding == r2.embedding == r3.embedding
