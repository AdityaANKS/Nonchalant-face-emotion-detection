"""Controlled nonchalant-affect data collection and external HR/oximeter synchronization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd

from nonchalant_affect.apps.live_monitor import extract_video_to_feature_arrays
from nonchalant_affect.audio.capture import MicrophoneStreamer


@dataclass(frozen=True, slots=True)
class ProtocolPhase:
    """One timed experimental phase during controlled data collection."""

    name: str
    duration_s: float
    instruction: str
    arousal_target: float
    valence_target: float
    suppression_target: float
    state_label: int


DEFAULT_PROTOCOL_PHASES: Tuple[ProtocolPhase, ...] = (
    ProtocolPhase(
        name="resting_baseline",
        duration_s=20.0,
        instruction="Look calmly at camera, neutral relaxed face, breathe steadily.",
        arousal_target=0.15,
        valence_target=0.0,
        suppression_target=0.10,
        state_label=0,
    ),
    ProtocolPhase(
        name="cognitive_load",
        duration_s=25.0,
        instruction="Silently subtract 7 from 300 repeatedly while keeping a calm face.",
        arousal_target=0.55,
        valence_target=-0.10,
        suppression_target=0.35,
        state_label=2,
    ),
    ProtocolPhase(
        name="concealed_emotion",
        duration_s=25.0,
        instruction="View/recall an emotional stimulus while keeping a completely nonchalant face.",
        arousal_target=0.78,
        valence_target=-0.30,
        suppression_target=0.88,
        state_label=3,
    ),
    ProtocolPhase(
        name="mock_interview_truth",
        duration_s=20.0,
        instruction="Answer truthfully with calm, composed facial demeanor.",
        arousal_target=0.35,
        valence_target=0.05,
        suppression_target=0.20,
        state_label=0,
    ),
    ProtocolPhase(
        name="mock_interview_concealed",
        duration_s=20.0,
        instruction="Deliver rehearsed deceptive statement while maintaining a poker face.",
        arousal_target=0.80,
        valence_target=-0.35,
        suppression_target=0.90,
        state_label=3,
    ),
    ProtocolPhase(
        name="recovery",
        duration_s=15.0,
        instruction="Relax shoulders and return to steady resting breathing.",
        arousal_target=0.20,
        valence_target=0.05,
        suppression_target=0.10,
        state_label=0,
    ),
)


def align_external_hr_csv(
    frame_timestamps_s: np.ndarray,
    external_csv_path: str | Path,
) -> np.ndarray:
    """Interpolate external wearable/oximeter HR (BPM) onto video frame timestamps.

    Expected CSV columns: ``timestamp_s`` and ``hr_bpm``.
    """
    df = pd.read_csv(external_csv_path)
    if "timestamp_s" not in df.columns or "hr_bpm" not in df.columns:
        raise ValueError("External HR CSV must contain 'timestamp_s' and 'hr_bpm' columns.")
    df = df.sort_values("timestamp_s")
    ext_t = df["timestamp_s"].to_numpy(dtype=np.float64)
    ext_hr = df["hr_bpm"].to_numpy(dtype=np.float64)
    return np.interp(frame_timestamps_s, ext_t, ext_hr)


def run_guided_collection(
    subject_id: str,
    output_dir: str | Path = "data/sessions",
    camera_index: int = 0,
    target_fps: float = 30.0,
    phases: Sequence[ProtocolPhase] = DEFAULT_PROTOCOL_PHASES,
    record_audio: bool = False,
    audio_device: int | str | None = None,
) -> Path:
    """Record a synchronized protocol video (+ optional audio.wav) with prompt markers."""
    out = Path(output_dir) / f"{subject_id}_{int(time.time())}"
    out.mkdir(parents=True, exist_ok=True)
    video_path = out / "video.mp4"
    audio_path = out / "audio.wav"
    timestamps_path = out / "frame_timestamps.csv"
    markers_path = out / "markers.json"

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_index}")

    cap.set(cv2.CAP_PROP_FPS, target_fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, target_fps, (w, h))

    frame_logs: List[Dict[str, float | int | str]] = []
    marker_logs: List[Dict[str, object]] = []

    t_start = time.monotonic()
    mic: Optional[MicrophoneStreamer] = None
    if record_audio:
        mic = MicrophoneStreamer(device=audio_device, record_wav_path=audio_path)
        if not mic.start(t0=t_start):
            mic = None

    phase_idx = 0
    phase_start = t_start
    frame_idx = 0

    try:
        while phase_idx < len(phases):
            ok, frame = cap.read()
            if not ok:
                break

            now = time.monotonic()
            rel_t = now - t_start
            cur_phase = phases[phase_idx]
            phase_elapsed = now - phase_start

            if phase_elapsed == 0 or not marker_logs or marker_logs[-1]["name"] != cur_phase.name:
                marker_logs.append(
                    {
                        "name": cur_phase.name,
                        "start_s": round(rel_t, 4),
                        "end_s": None,
                        "arousal_target": cur_phase.arousal_target,
                        "valence_target": cur_phase.valence_target,
                        "suppression_target": cur_phase.suppression_target,
                        "state_label": cur_phase.state_label,
                    }
                )

            writer.write(frame)
            frame_logs.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp_s": round(rel_t, 6),
                    "phase": cur_phase.name,
                }
            )
            frame_idx += 1

            # Draw prompt HUD on preview (without writing overlay into raw video!)
            preview = frame.copy()
            remaining = max(0.0, cur_phase.duration_s - phase_elapsed)
            cv2.rectangle(preview, (0, 0), (w, 72), (20, 20, 25), -1)
            cv2.putText(preview, f"Phase: {cur_phase.name} ({remaining:.1f}s left)", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
            cv2.putText(preview, cur_phase.instruction[:78], (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1)
            cv2.imshow("Guided Collection (q=stop early)", preview)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                marker_logs[-1]["end_s"] = round(rel_t, 4)
                break

            if phase_elapsed >= cur_phase.duration_s:
                marker_logs[-1]["end_s"] = round(rel_t, 4)
                phase_idx += 1
                phase_start = now
    finally:
        if mic is not None:
            mic.stop()
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    pd.DataFrame(frame_logs).to_csv(timestamps_path, index=False)
    with markers_path.open("w", encoding="utf-8") as fh:
        json.dump({"subject_id": subject_id, "phases": marker_logs}, fh, indent=2)
    return out


def export_session_to_training_windows(
    session_dir: str | Path,
    output_dir: str | Path,
    external_hr_csv: str | Path | None = None,
    window_frames: int = 64,
    stride_frames: int = 32,
    backend: str = "auto",
) -> Path:
    """Slice a collected session (video + markers.json) into Path 2 `.npz` windows + manifest."""
    sess = Path(session_dir)
    video_path = sess / "video.mp4"
    audio_wav_path = sess / "audio.wav"
    markers_path = sess / "markers.json"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video.mp4 in {sess}")

    timestamps, vis_seq, phys_seq, audio_seq = extract_video_to_feature_arrays(
        video_path,
        backend=backend,
        audio_wav_path=audio_wav_path if audio_wav_path.exists() else None,
    )
    if len(timestamps) < window_frames:
        raise ValueError(f"Session video too short ({len(timestamps)} frames < {window_frames}).")

    phases: List[Dict[str, object]] = []
    subject_id = sess.name
    if markers_path.exists():
        with markers_path.open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        subject_id = str(meta.get("subject_id", sess.name))
        phases = meta.get("phases", [])

    if external_hr_csv is not None:
        ext_hr = align_external_hr_csv(timestamps, external_hr_csv)
        # Compute resting HR baseline from the 'resting_baseline' phase if available
        baseline_mask = np.zeros(len(timestamps), dtype=bool)
        for ph in phases:
            if str(ph.get("name", "")) == "resting_baseline":
                s_t = float(ph["start_s"])
                e_t = float(ph["end_s"]) if ph["end_s"] is not None else float(timestamps[-1])
                baseline_mask |= (timestamps >= s_t) & (timestamps <= e_t)
        if np.any(baseline_mask):
            baseline_hr = float(np.median(ext_hr[baseline_mask]))
        else:
            baseline_hr = float(np.median(ext_hr[: min(len(ext_hr), 300)]))
        phys_seq[:, 0] = ((ext_hr - baseline_hr) / 15.0).astype(np.float32)

    out = Path(output_dir)
    arr_dir = out / "arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)
    from nonchalant_affect.training.datasets import SequenceRecord, save_manifest

    records: List[SequenceRecord] = []

    for start in range(0, len(timestamps) - window_frames + 1, stride_frames):
        end = start + window_frames
        t_mid = float(timestamps[(start + end) // 2])
        matched_phase = None
        for ph in phases:
            s_t = float(ph["start_s"])
            e_t = float(ph["end_s"]) if ph["end_s"] is not None else float(timestamps[-1])
            if s_t <= t_mid <= e_t:
                matched_phase = ph
                break

        vis_win = vis_seq[start:end]
        # Subsample physiological & audio tracks to 32 points across window
        ctx_idx = np.linspace(start, end - 1, 32).astype(int)
        phys_win = phys_seq[ctx_idx]
        audio_win = audio_seq[ctx_idx]

        sample_id = f"{subject_id}_{start:06d}"
        npz_path = arr_dir / f"{sample_id}.npz"
        np.savez_compressed(npz_path, visual=vis_win, phys=phys_win, audio=audio_win)

        records.append(
            SequenceRecord(
                sample_id=sample_id,
                source="collected_session",
                subject_id=subject_id,
                npz_path=str(npz_path),
                arousal=float(matched_phase["arousal_target"]) if matched_phase else None,
                valence=float(matched_phase["valence_target"]) if matched_phase else None,
                suppression=float(matched_phase["suppression_target"]) if matched_phase else None,
                state_label=int(matched_phase["state_label"]) if matched_phase else None,
            )
        )

    manifest_path = save_manifest(records, out / f"{subject_id}_manifest.jsonl")
    return manifest_path
