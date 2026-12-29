"""Tests for deterministic (non-AI) lightweight session archiving (no photos saved)."""

from pathlib import Path

import numpy as np
import pandas as pd

from nonchalant_affect.apps.cli import main as cli_main
from nonchalant_affect.apps.live_monitor import AffectPipelineSession
from nonchalant_affect.apps.session_archive import (
    SessionArchiver,
    build_deterministic_summary,
    compare_sessions,
    summarize_saved_session,
)
from nonchalant_affect.config import PipelineConfig
from nonchalant_affect.face.landmarker import FaceObservation
from nonchalant_affect.fusion.baseline import SubjectBaseline
from nonchalant_affect.fusion.profiles import SubjectProfileStore


def test_session_archiver_saves_compact_logs_and_summary_without_photos(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.calibration.duration_seconds = 1.0
    cfg.calibration.min_valid_samples = 10

    session = AffectPipelineSession(config=cfg, detector=None)
    archiver = SessionArchiver(
        tmp_path / "sess_01",
        event_cooldown_s=0.5,
        au_change_threshold=0.25,
        telemetry_interval_s=0.10,
    )

    for i in range(90):
        t = i / 30.0
        frame_rgb = np.full((120, 160, 3), 140, dtype=np.uint8)
        bs = {
            "mouthSmileLeft": 0.01,
            "mouthSmileRight": 0.01,
            "cheekSquintLeft": 0.01,
            "cheekSquintRight": 0.01,
        }
        if t >= 1.3:
            bs["mouthSmileLeft"] = 0.36
            bs["mouthSmileRight"] = 0.36
            bs["cheekSquintLeft"] = 0.14
            bs["cheekSquintRight"] = 0.14

        obs = FaceObservation(detected=True, landmarks_xy=None, blendshapes=bs, bbox_xywh=(20, 20, 100, 90))
        step = session.step_frame(frame_rgb, t, face_obs=obs)
        archiver.record_frame(
            step=step,
            baseline=session.baseline,
            frame_idx=i,
            manual_marker=(i == 75),
        )

    summary = archiver.finalize(session.baseline)
    sdir = tmp_path / "sess_01"
    assert (sdir / "telemetry.csv").exists()
    assert (sdir / "events.csv").exists()
    assert (sdir / "summary.json").exists()
    assert (sdir / "summary.txt").exists()

    # Strictly verify NO photo folders or image files are written
    assert not (sdir / "photos_raw").exists()
    assert not (sdir / "photos_hud").exists()
    assert list(sdir.rglob("*.jpg")) == []
    assert list(sdir.rglob("*.png")) == []

    ev_df = pd.read_csv(sdir / "events.csv")
    event_types = set(ev_df["event_type"].tolist())
    assert {"session_start", "baseline_calibrated", "expression_change", "manual_marker", "session_end"}.issubset(
        event_types
    )
    assert "AU12_raw" in ev_df.columns
    assert "AU12_z" in ev_df.columns
    assert summary["total_logged_samples"] < 90  # compacted via 0.10s interval
    assert len(summary["events"]) == len(ev_df)

    re_sum = summarize_saved_session(sdir)
    assert re_sum["total_logged_samples"] == summary["total_logged_samples"]
    assert re_sum["summary_scope"] == "post_calibration"


def test_post_calibration_summary_excludes_warmup_and_compares_sessions(tmp_path: Path) -> None:
    # Session 1 has an artificial high arousal spike ONLY during uncalibrated warmup
    s1 = tmp_path / "sess_1"
    s2 = tmp_path / "sess_2"
    s1.mkdir()
    s2.mkdir()

    df1 = pd.DataFrame({
        "timestamp_s": [0.0, 0.5, 1.0, 2.0, 2.5, 3.0],
        "calibrated": [False, False, False, True, True, True],
        "face_detected": [True] * 6,
        "occluded": [False] * 6,
        "spoof_suspected": [False] * 6,
        "state_label": ["Elevated Arousal / Tension"] * 3 + ["Calm / Baseline Neutral"] * 3,
        "arousal_score": [0.90, 0.90, 0.90, 0.15, 0.15, 0.15],
        "suppression_mismatch_index": [0.80, 0.80, 0.80, 0.10, 0.10, 0.10],
        "cognitive_load_score": [0.20] * 6,
        "sleepiness_score": [0.05] * 6,
        "vocal_tension_score": [0.0] * 6,
        "audio_source_label": ["silent"] * 6,
        "hr_bpm": [85.0, 85.0, 85.0, 68.0, 69.0, 68.0],
        "rmssd_ms": [25.0, 25.0, 25.0, 48.0, 49.0, 50.0],
        "rppg_snr_db": [3.0] * 6,
    })
    df2 = df1.copy()
    df2["hr_bpm"] = [74.0] * 6
    df2["arousal_score"] = [0.35] * 6
    df2["suppression_mismatch_index"] = [0.40] * 6
    df1.to_csv(s1 / "telemetry.csv", index=False)
    df2.to_csv(s2 / "telemetry.csv", index=False)

    sum1 = summarize_saved_session(s1)
    assert sum1["summary_scope"] == "post_calibration"
    assert sum1["mean_arousal"] == 0.15
    assert sum1["state_breakdown"][0]["state_label"] == "Calm / Baseline Neutral"

    cmp_res = compare_sessions([s1, s2])
    assert cmp_res["first_to_last_deltas"]["arousal_delta"] == 0.2
    assert cmp_res["first_to_last_deltas"]["suppression_delta"] == 0.3
    assert cli_main(["compare-sessions", "--sessions", str(s1), str(s2)]) == 0

    db_path = tmp_path / "profiles.json"
    store = SubjectProfileStore(db_path)
    base = SubjectBaseline.uncalibrated()
    base.calibrated = True
    base.hr_bpm_mean = 67.5
    store.upsert(embedding=[1.0, 0.0, 0.0], baseline=base, profile_id="user_demo")
    assert cli_main(["profiles", "--profile-db", str(db_path)]) == 0
