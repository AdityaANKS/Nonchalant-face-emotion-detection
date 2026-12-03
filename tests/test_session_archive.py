"""Tests for deterministic (non-AI) lightweight session archiving (no photos saved)."""

from pathlib import Path

import numpy as np
import pandas as pd

from nonchalant_affect.apps.live_monitor import AffectPipelineSession
from nonchalant_affect.apps.session_archive import SessionArchiver, summarize_saved_session
from nonchalant_affect.config import PipelineConfig
from nonchalant_affect.face.landmarker import FaceObservation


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
