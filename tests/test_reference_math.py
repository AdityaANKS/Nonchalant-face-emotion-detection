"""Numerical examples and boundary cases in the signal-processing reference."""

import math

import numpy as np
import pytest
from scipy import signal

from nonchalant_affect.face.smoothing import OneEuroFilterArray
from nonchalant_affect.fusion.calibration_and_hmm import ConformalAffectPredictor
from nonchalant_affect.rppg.roi import welford_mean_std
from nonchalant_affect.rppg.signal import (
    _overlap_add_starts,
    estimate_spectral_bpm_and_snr,
    extract_ycgco_cg,
    resample_uniform,
)


def test_raw_cg_and_common_illumination():
    rgb = np.array([[140., 120., 80.], [154., 132., 88.]])
    np.testing.assert_allclose(extract_ycgco_cg(rgb), [5., 5.5])
    np.testing.assert_allclose(extract_ycgco_cg(rgb / rgb.mean(axis=0)), 0, atol=1e-14)


def test_cubic_resampling_with_regular_dropouts():
    time = np.arange(301) / 30
    valid = np.arange(len(time)) % 10 != 5
    x = np.cos(2 * np.pi * 3 * time)
    grid, y, fs = resample_uniform(time[valid], x[valid])
    np.testing.assert_allclose(grid, time)
    assert fs == pytest.approx(30)
    assert 20 * np.log10((x @ y) / (x @ x)) == pytest.approx(-0.0187583, abs=1e-6)


def test_biquad_poles_sensitivity_and_delay():
    sos = signal.butter(3, [0.72, 3.0], btype="bandpass", fs=30, output="sos")
    measured = []
    for section in sos:
        coeffs = section[3:]
        z = np.roots(coeffs)[0]
        theta = np.angle(z)
        sensitivity = 1 / (2 * abs(np.sin(theta)))
        step = np.array([0, 1e-6, 0])
        diff = np.roots(coeffs + step)[0] - np.roots(coeffs - step)[0]
        assert abs(diff) / (2e-6) == pytest.approx(sensitivity, rel=1e-7)
        measured.append([abs(z), theta, sensitivity])
    np.testing.assert_allclose(sorted(measured), [
        [0.780056, 0.192086, 2.6191],
        [0.832816, 0.572109, 0.9235],
        [0.950254, 0.150804, 3.3282],
    ], atol=5e-5)
    _, delay = signal.group_delay(signal.sos2tf(sos), w=[0.72], fs=30)
    assert delay[0] / 30 == pytest.approx(0.890793, abs=1e-5)


def test_spectral_score_limits_and_half_power_fallback():
    frequencies = np.array([0.8, 1.2, 2.4, 2.9])
    bpm, db = estimate_spectral_bpm_and_snr(frequencies, np.array([2., 1., 0., 100.]))
    assert bpm == pytest.approx(72)
    assert db == pytest.approx(-10 * math.log10(2))
    assert estimate_spectral_bpm_and_snr(frequencies, np.zeros(4)) == (None, -20.)


def test_rmssd_endpoint_identity_and_bound():
    rng = np.random.default_rng(45)
    for n in (2, 3, 9, 60):
        intervals = rng.uniform(700, 1000, (128, n))
        y = intervals - intervals.mean(axis=1, keepdims=True)
        mse = np.mean(np.diff(intervals, axis=1) ** 2, axis=1)
        variance = intervals.var(axis=1, ddof=1)
        correction = y[:, 0] ** 2 + y[:, -1] ** 2 + 2 * (y[:, 1:] * y[:, :-1]).sum(axis=1)
        np.testing.assert_allclose(mse, 2 * variance - correction / (n - 1))
        assert np.all(mse <= 4 * variance + 1e-9)


def test_one_euro_age_on_irregular_samples():
    # For x(t)=t the lag of each filtered point equals the realized mean age.
    filt = OneEuroFilterArray(min_cutoff=1.6, beta=0.16)
    for t in [0., 0.01, 0.09, 0.12, 0.15, 0.31, 0.7, 0.73]:
        value = filt(t, np.array([t]))[0]
        assert 0 <= t - value <= 1 / (2 * np.pi * 1.6)


def test_conformal_unattainable_rank_and_ties():
    predictor = ConformalAffectPredictor(state_names=("a", "b"), alpha=0.1)
    probs = np.tile([0.75, 0.25], (9, 1))
    labels = np.zeros(9, dtype=int)
    assert predictor.fit(probs[:5], labels[:5]) == 1.0
    assert predictor.predict_set([1., 0.]) == ("a", "b")
    assert predictor.fit(probs, labels) == 0.25
    assert predictor.predict_set([0.75, 0.25]) == ("a",)


def test_anchored_overlap_counts():
    assert _overlap_add_starts(97, 48) == [0, 24, 48, 49]
    for n in range(48, 180):
        starts = _overlap_add_starts(n, 48)
        assert len(starts) == 1 + math.ceil((n - 48) / 24)
        assert starts[0] == 0 and starts[-1] == n - 48


def test_deterministic_roi_subsampling_is_not_random_sampling():
    n = math.ceil(math.log(2000) * 255**2 / (2 * 7.5**2))
    assert n == 4394
    # Deliberately align a spatial pattern with the sampling grid.
    x = np.full(8000, 40.)
    x[np.linspace(0, len(x) - 1, 4000, dtype=int)] = 200.
    sample_mean, _ = welford_mean_std(x, max_subsample=4000)
    assert sample_mean[0] == 200
    assert x.mean() == 120
