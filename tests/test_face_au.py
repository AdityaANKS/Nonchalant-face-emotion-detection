"""Tests for One-Euro smoothing, FACS AU translation, blinks, and motion magnification."""

import numpy as np

from nonchalant_affect.face.action_units import (
    AU_NAMES,
    INNER_LIP_INDICES,
    SubtleFacialTracker,
    blendshapes_to_aus,
    detect_tongue_activity,
)
from nonchalant_affect.face.magnification import magnify_video_sequence
from nonchalant_affect.face.smoothing import OneEuroFilterArray


def test_one_euro_reduces_jitter_while_tracking_step() -> None:
    rng = np.random.default_rng(123)
    flt = OneEuroFilterArray(min_cutoff=1.0, beta=0.1)
    outputs = []
    for i in range(60):
        t = i / 30.0
        clean = np.array([0.0 if i < 30 else 0.6], dtype=np.float64)
        noisy = clean + rng.normal(0.0, 0.03, size=1)
        outputs.append(float(flt(t, noisy)[0]))

    early_std = float(np.std(outputs[5:28]))
    assert early_std < 0.02
    assert outputs[-1] > 0.50


def test_blendshapes_to_aus_and_asymmetry() -> None:
    bs = {
        "browDownLeft": 0.30,
        "browDownRight": 0.02,  # strong unilateral brow micro-leak
        "browInnerUp": 0.18,
        "mouthPressLeft": 0.25,
        "mouthPressRight": 0.23,
    }
    aus, asym = blendshapes_to_aus(bs)
    assert np.isclose(aus["AU4"], 0.16)
    assert np.isclose(aus["AU1"], 0.18)
    assert np.isclose(aus["AU24"], 0.24)
    assert asym > 0.03


def test_tracker_counts_blinks_and_micro_velocity() -> None:
    tracker = SubtleFacialTracker()
    for i in range(90):
        t = i / 30.0
        bs = {}
        # Trigger two clean blinks around frames 15 and 45
        if i in (15, 16, 45, 46):
            bs["eyeBlinkLeft"] = 0.85
            bs["eyeBlinkRight"] = 0.85
        # Brief subtle brow pinch around frame 70
        if i in (70, 71):
            bs["browDownLeft"] = 0.25
            bs["browDownRight"] = 0.25

        sample = tracker.update(t, blendshapes=bs)
        if i == 71:
            assert "AU4" in sample.micro_active_aus

    assert sample.blink_rate_per_min >= 2.0


def test_tongue_protrusion_distinguishes_pink_tongue_from_dark_mouth() -> None:
    lm = np.zeros((478, 3), dtype=np.float64)
    lm[33, :2] = [0.30, 0.35]
    lm[263, :2] = [0.70, 0.35]  # iod = 0.40
    lm[13, :2] = [0.50, 0.60]
    lm[14, :2] = [0.50, 0.72]   # open_ratio = 0.12 / 0.40 = 0.30

    # Place inner-lip ring around [0.40..0.60] x [0.60..0.72]
    angles = np.linspace(0, 2 * np.pi, len(INNER_LIP_INDICES), endpoint=False)
    for idx, ang in zip(INNER_LIP_INDICES, angles):
        if idx not in (13, 14):
            lm[idx, 0] = 0.50 + 0.08 * np.cos(ang)
            lm[idx, 1] = 0.66 + 0.05 * np.sin(ang)

    # 1. Dark empty oral cavity -> low tongue score
    dark_frame = np.full((200, 200, 3), 20, dtype=np.uint8)
    assert detect_tongue_activity(dark_frame, lm) < 0.2

    # 2. Pink/red tongue filling mouth cavity -> high tongue score
    tongue_frame = np.full((200, 200, 3), 20, dtype=np.uint8)
    tongue_frame[118:148, 82:118] = np.array([210, 120, 130], dtype=np.uint8)
    assert detect_tongue_activity(tongue_frame, lm) >= 0.65
    assert sample.au_vector.shape == (len(AU_NAMES),)


def test_temporal_motion_magnification_amplifies_subtle_oscillation() -> None:
    fs = 30.0
    n = 60
    t = np.arange(n) / fs
    base = np.full((n, 24, 24, 3), 120.0, dtype=np.float32)
    # 2 Hz subtle intensity modulation (+/- 1.5 pixel units)
    osc = (1.5 * np.sin(2.0 * np.pi * 2.0 * t))[:, None, None, None]
    clip = np.clip(base + osc, 0, 255).astype(np.uint8)

    mag = magnify_video_sequence(clip, fs=fs, low_hz=0.8, high_hz=6.0, alpha=6.0)
    raw_std = float(np.std(clip[:, 12, 12, 0]))
    mag_std = float(np.std(mag[:, 12, 12, 0]))
    assert mag_std > raw_std * 3.0


def test_blink_detection_works_when_one_eye_stays_closed() -> None:
    tracker = SubtleFacialTracker()
    for i in range(60):
        t = i / 30.0
        # Left eye stays closed/squinted (0.85) constantly; right eye blinks at frames 20 and 40
        bs = {
            "eyeBlinkLeft": 0.85,
            "eyeBlinkRight": 0.85 if i in (20, 21, 40, 41) else 0.05,
        }
        sample = tracker.update(t, blendshapes=bs, blink_left_base=0.85, blink_right_base=0.05)

    assert sample.blink_rate_per_min >= 2.0


def test_tongue_protrusion_distinguishes_pink_tongue_from_dark_mouth() -> None:
    lm = np.zeros((478, 3), dtype=np.float64)
    lm[33, :2] = [0.30, 0.35]
    lm[263, :2] = [0.70, 0.35]  # iod = 0.40
    lm[13, :2] = [0.50, 0.60]
    lm[14, :2] = [0.50, 0.72]   # open_ratio = 0.12 / 0.40 = 0.30

    # Place inner-lip ring around [0.40..0.60] x [0.60..0.72]
    angles = np.linspace(0, 2 * np.pi, len(INNER_LIP_INDICES), endpoint=False)
    for idx, ang in zip(INNER_LIP_INDICES, angles):
        if idx not in (13, 14):
            lm[idx, 0] = 0.50 + 0.08 * np.cos(ang)
            lm[idx, 1] = 0.66 + 0.05 * np.sin(ang)

    # 1. Dark empty oral cavity -> low tongue score
    dark_frame = np.full((200, 200, 3), 20, dtype=np.uint8)
    assert detect_tongue_activity(dark_frame, lm) < 0.2

    # 2. Pink/red tongue filling mouth cavity -> high tongue score
    tongue_frame = np.full((200, 200, 3), 20, dtype=np.uint8)
    tongue_frame[118:148, 82:118] = np.array([210, 120, 130], dtype=np.uint8)
    assert detect_tongue_activity(tongue_frame, lm) >= 0.65
