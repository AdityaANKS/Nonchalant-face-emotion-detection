"""Tests for Path 3 session export and external contact HR CSV alignment."""

import json
from pathlib import Path
import wave

import cv2
import numpy as np
import pandas as pd

from nonchalant_affect.apps.collect_session import (
    align_external_hr_csv,
    export_session_to_training_windows,
)
from nonchalant_affect.training.datasets import load_manifest


def test_session_export_and_external_hr_alignment(tmp_path: Path) -> None:
    sess_dir = tmp_path / "subj01_session"
    sess_dir.mkdir(parents=True)

    # Create a 4-second synthetic 30fps video (120 frames)
    video_path = sess_dir / "video.mp4"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (160, 120),
    )
    for i in range(120):
        frame = np.full((120, 160, 3), 128, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    markers = {
        "subject_id": "subj01",
        "phases": [
            {
                "name": "resting_baseline",
                "start_s": 0.0,
                "end_s": 2.0,
                "arousal_target": 0.15,
                "valence_target": 0.0,
                "suppression_target": 0.1,
                "state_label": 0,
            },
            {
                "name": "concealed_emotion",
                "start_s": 2.0,
                "end_s": 4.0,
                "arousal_target": 0.85,
                "valence_target": -0.3,
                "suppression_target": 0.9,
                "state_label": 3,
            },
        ],
    }
    (sess_dir / "markers.json").write_text(json.dumps(markers), encoding="utf-8")

    hr_csv = sess_dir / "oximeter.csv"
    pd.DataFrame(
        {
            "timestamp_s": [0.0, 1.5, 2.5, 4.0],
            "hr_bpm": [65.0, 66.0, 88.0, 92.0],
        }
    ).to_csv(hr_csv, index=False)

    # Create a matching 4-second audio.wav
    sr = 16000
    t_a = np.arange(4 * sr) / sr
    tone = (0.2 * np.sin(2.0 * np.pi * 150.0 * t_a) * 32767.0).astype(np.int16)
    with wave.open(str(sess_dir / "audio.wav"), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(tone.tobytes())

    aligned = align_external_hr_csv(np.array([0.0, 2.0, 4.0]), hr_csv)
    assert np.isclose(aligned[0], 65.0)
    assert aligned[1] > 70.0
    assert np.isclose(aligned[2], 92.0)

    manifest_path = export_session_to_training_windows(
        session_dir=sess_dir,
        output_dir=tmp_path / "processed",
        external_hr_csv=hr_csv,
        window_frames=48,
        stride_frames=24,
        backend="bbox",
    )
    records = load_manifest(manifest_path)
    assert len(records) >= 3
    labels = {r.state_label for r in records}
    assert 0 in labels and 3 in labels
    with np.load(records[-1].npz_path) as arr:
        assert arr["visual"].shape == (48, 20)
        assert arr["phys"].shape == (32, 6)
        assert arr["audio"].shape == (32, 10)
        assert arr["phys"][-1, 0] > 0.5  # reflected +25 BPM HR jump from oximeter
