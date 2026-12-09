"""Dataset adapters, unified manifest schema, and synthetic benchmark generators."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from nonchalant_affect.face.action_units import AU_NAMES


# Feature dimensions shared across SSL pretraining and multimodal fine-tuning:
# 17 AU baseline-relative deltas + asymmetry + gaze_aversion + blink_rate_norm
VISUAL_FEATURE_DIM: int = len(AU_NAMES) + 3
# 6 physiological features: hr_delta_norm, rmssd_ratio, sdnn_ratio, snr_norm, bvp_std, lf_hf_norm
PHYS_FEATURE_DIM: int = 6
# 10 subtle vocal features:
# [speech_active, pitch_shift_st, jitter_norm, shimmer_norm, hnr_norm,
#  pause_ratio, mfcc_dev_norm, mfcc_delta_norm, spectral_tilt_norm, spectral_centroid_dev]
AUDIO_FEATURE_DIM: int = 10

STATE_LABELS: Tuple[str, ...] = (
    "calm_neutral",
    "subtle_positive",
    "cognitive_load",
    "suppressed_arousal",
    "unmasked_tension",
)


@dataclass(slots=True)
class SequenceRecord:
    """Metadata + array paths for one multimodal window."""

    sample_id: str
    source: str
    subject_id: str
    npz_path: str
    arousal: Optional[float] = None
    valence: Optional[float] = None
    suppression: Optional[float] = None
    state_label: Optional[int] = None


class MultimodalAffectDataset(Dataset):
    """PyTorch Dataset loading aligned visual micro-AU and rPPG feature windows."""

    def __init__(
        self,
        records: Sequence[SequenceRecord],
        require_labels: bool = False,
        seq_len_visual: int = 64,
        seq_len_phys: int = 32,
    ) -> None:
        self.records = [
            r
            for r in records
            if not require_labels
            or (r.arousal is not None and r.valence is not None and r.suppression is not None)
        ]
        self.require_labels = require_labels
        self.seq_len_visual = seq_len_visual
        self.seq_len_phys = seq_len_phys

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _pad_or_trim(
        arr: np.ndarray,
        target_len: int,
        target_dim: Optional[int] = None,
    ) -> np.ndarray:
        t, d = arr.shape
        out = arr.astype(np.float32)
        if target_dim is not None and d != target_dim:
            if d < target_dim:
                out = np.hstack([out, np.zeros((t, target_dim - d), dtype=np.float32)])
            else:
                out = out[:, :target_dim]
            d = target_dim
        if t == target_len:
            return out
        if t > target_len:
            # Take centered or trailing window
            return out[-target_len:]
        pad = np.zeros((target_len - t, d), dtype=np.float32)
        return np.vstack([pad, out])

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        with np.load(rec.npz_path) as data:
            vis = self._pad_or_trim(data["visual"], self.seq_len_visual, VISUAL_FEATURE_DIM)
            phys = (
                self._pad_or_trim(data["phys"], self.seq_len_phys, PHYS_FEATURE_DIM)
                if "phys" in data
                else np.zeros((self.seq_len_phys, PHYS_FEATURE_DIM), dtype=np.float32)
            )
            audio = (
                self._pad_or_trim(data["audio"], self.seq_len_phys, AUDIO_FEATURE_DIM)
                if "audio" in data
                else np.zeros((self.seq_len_phys, AUDIO_FEATURE_DIM), dtype=np.float32)
            )

        out: Dict[str, torch.Tensor] = {
            "visual": torch.from_numpy(vis),
            "phys": torch.from_numpy(phys),
            "audio": torch.from_numpy(audio),
        }
        if rec.arousal is not None:
            out["arousal"] = torch.tensor(float(rec.arousal), dtype=torch.float32)
        if rec.valence is not None:
            out["valence"] = torch.tensor(float(rec.valence), dtype=torch.float32)
        if rec.suppression is not None:
            out["suppression"] = torch.tensor(float(rec.suppression), dtype=torch.float32)
        if rec.state_label is not None:
            out["state_label"] = torch.tensor(int(rec.state_label), dtype=torch.long)
        return out


def save_manifest(records: Sequence[SequenceRecord], manifest_path: str | Path) -> Path:
    """Write a JSONL manifest of multimodal sequence records."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(asdict(rec)) + "\n")
    return path


def load_manifest(manifest_path: str | Path) -> List[SequenceRecord]:
    """Read a JSONL manifest of SequenceRecord entries."""
    path = Path(manifest_path)
    records: List[SequenceRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(SequenceRecord(**json.loads(line)))
    return records


def build_casme3_manifest(
    casme3_root: str | Path,
    annotation_csv: str | Path | None = None,
) -> Dict[str, Any]:
    """Inspect a local CAS(ME)^3 directory and summarize available RGB-D/physio/unlabeled tracks.

    Note: Does not fabricate missing external dataset files; returns discovered paths and counts.
    """
    root = Path(casme3_root)
    if not root.exists():
        raise FileNotFoundError(
            f"CAS(ME)^3 directory not found at {root}. "
            "Request access from the CAS(ME)^3 maintainers and extract it to this path."
        )

    videos = sorted(list(root.rglob("*.avi")) + list(root.rglob("*.mp4")))
    phys_files = sorted(list(root.rglob("*eda*.csv")) + list(root.rglob("*hr*.csv")) + list(root.rglob("*.mat")))
    ann_rows = 0
    if annotation_csv is not None and Path(annotation_csv).exists():
        df = pd.read_csv(annotation_csv)
        ann_rows = len(df)

    return {
        "dataset": "CAS(ME)^3",
        "root": str(root),
        "video_count": len(videos),
        "phys_file_count": len(phys_files),
        "annotation_rows": ann_rows,
        "sample_videos": [str(p) for p in videos[:5]],
    }


def build_generic_tabular_manifest(
    csv_path: str | Path,
    npz_dir: str | Path,
    source_name: str = "custom",
) -> List[SequenceRecord]:
    """Convert an external CSV index (DISFA / MAHNOB-HCI / DDPM / custom) into SequenceRecords.

    Expected CSV columns: ``sample_id``, ``subject_id``, ``npz_file``, and optional
    ``arousal``, ``valence``, ``suppression``, ``state_label``.
    """
    df = pd.read_csv(csv_path)
    base = Path(npz_dir)
    records: List[SequenceRecord] = []
    for _, row in df.iterrows():
        npz_file = Path(str(row["npz_file"]))
        full_path = npz_file if npz_file.is_absolute() else base / npz_file
        records.append(
            SequenceRecord(
                sample_id=str(row["sample_id"]),
                source=source_name,
                subject_id=str(row.get("subject_id", "unknown")),
                npz_path=str(full_path),
                arousal=float(row["arousal"]) if pd.notna(row.get("arousal")) else None,
                valence=float(row["valence"]) if pd.notna(row.get("valence")) else None,
                suppression=float(row["suppression"]) if pd.notna(row.get("suppression")) else None,
                state_label=int(row["state_label"]) if pd.notna(row.get("state_label")) else None,
            )
        )
    return records


def generate_synthetic_multimodal_dataset(
    output_dir: str | Path,
    n_unlabeled: int = 80,
    n_labeled: int = 120,
    seq_len_visual: int = 64,
    seq_len_phys: int = 32,
    seed: int = 42,
) -> Tuple[Path, Path]:
    """Generate realistic synthetic subtle-AU + rPPG sequences for SSL/fusion prototyping.

    Simulates the 5 affective states (calm neutral, subtle positive, cognitive load,
    suppressed arousal/masked face, and unmasked tension) with realistic timescale differences.
    Returns ``(unlabeled_manifest_path, labeled_manifest_path)``.
    """
    rng = np.random.default_rng(seed)
    out = Path(output_dir)
    arr_dir = out / "arrays"
    arr_dir.mkdir(parents=True, exist_ok=True)

    au_idx = {name: i for i, name in enumerate(AU_NAMES)}

    def make_sample(state_id: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        vis = rng.normal(0.0, 0.04, size=(seq_len_visual, VISUAL_FEATURE_DIM)).astype(np.float32)
        phys = rng.normal(0.0, 0.03, size=(seq_len_phys, PHYS_FEATURE_DIM)).astype(np.float32)
        audio = rng.normal(0.0, 0.03, size=(seq_len_phys, AUDIO_FEATURE_DIM)).astype(np.float32)

        # Default resting physiological & vocal baseline ratios
        phys[:, 1] = 1.0 + rng.normal(0.0, 0.05, size=seq_len_phys)  # rmssd_ratio
        phys[:, 2] = 1.0 + rng.normal(0.0, 0.05, size=seq_len_phys)  # sdnn_ratio
        phys[:, 3] = 0.7 + rng.normal(0.0, 0.08, size=seq_len_phys)  # snr_norm
        audio[:, 4] = 0.7 + rng.normal(0.0, 0.05, size=seq_len_phys) # hnr_norm

        if state_id == 0:  # calm_neutral
            arousal, valence, suppression = 0.12, 0.05, 0.08
        elif state_id == 1:  # subtle_positive
            burst_t = int(rng.integers(15, seq_len_visual - 15))
            vis[burst_t : burst_t + 12, au_idx["AU12"]] += 0.25
            vis[burst_t : burst_t + 12, au_idx["AU6"]] += 0.18
            phys[:, 0] += 0.15  # gentle HR bump
            audio[:, 0] = 0.4
            audio[:, 1] += 0.15
            audio[:, 6] += 0.15
            audio[:, 7] += 0.12
            arousal, valence, suppression = 0.35, 0.60, 0.10
        elif state_id == 2:  # cognitive_load
            vis[:, au_idx["AU4"]] += 0.28
            vis[:, au_idx["AU7"]] += 0.20
            vis[:, -1] -= 0.30  # lower blink rate
            phys[:, 0] += 0.35
            phys[:, 1] -= 0.18
            audio[:, 0] = 0.6
            audio[:, 5] += 0.45  # elevated speech pause ratio
            audio[:, 6] += 0.25
            audio[:, 8] += 0.18
            arousal, valence, suppression = 0.55, -0.10, 0.35
        elif state_id == 3:  # suppressed_arousal ("nonchalant" masked stress + vocal leak)
            t0 = int(rng.integers(10, seq_len_visual - 12))
            vis[t0 : t0 + 6, au_idx["AU4"]] += 0.22
            vis[t0 : t0 + 6, au_idx["AU24"]] += 0.30
            vis[t0 : t0 + 8, len(AU_NAMES)] += 0.25  # asymmetry
            vis[t0 : t0 + 8, len(AU_NAMES) + 1] += 0.30  # gaze shift
            phys[:, 0] += 0.78  # strong positive HR delta
            phys[:, 1] -= 0.32  # RMSSD drop
            audio[:, 0] = 0.8
            audio[:, 1] += 0.55  # pitch shift upward
            audio[:, 2] += 0.45  # jitter elevation
            audio[:, 5] += 0.35  # micro-hesitations
            audio[:, 6] += 0.60  # MFCC shift under vocal tension
            audio[:, 7] += 0.48  # MFCC delta modulation
            audio[:, 8] += 0.52  # pressed-phonation spectral tilt shift
            audio[:, 9] += 0.35  # spectral centroid rise
            arousal, valence, suppression = 0.82, -0.35, 0.88
        else:  # unmasked_tension
            vis[:, au_idx["AU4"]] += 0.48
            vis[:, au_idx["AU15"]] += 0.35
            vis[:, au_idx["AU23"]] += 0.32
            phys[:, 0] += 0.65
            phys[:, 1] -= 0.25
            audio[:, 0] = 0.8
            audio[:, 1] += 0.45
            audio[:, 2] += 0.40
            audio[:, 6] += 0.55
            audio[:, 7] += 0.50
            audio[:, 8] += 0.45
            audio[:, 9] += 0.30
            arousal, valence, suppression = 0.78, -0.68, 0.22

        return vis, phys, audio, arousal, valence, suppression

    unlabeled_records: List[SequenceRecord] = []
    for i in range(n_unlabeled):
        st = int(rng.integers(0, len(STATE_LABELS)))
        vis, phys, audio, *_ = make_sample(st)
        npz_path = arr_dir / f"unlabeled_{i:04d}.npz"
        np.savez_compressed(npz_path, visual=vis, phys=phys, audio=audio)
        unlabeled_records.append(
            SequenceRecord(
                sample_id=f"unl_{i:04d}",
                source="synthetic_unlabeled",
                subject_id=f"subj_{i % 12:02d}",
                npz_path=str(npz_path),
            )
        )

    labeled_records: List[SequenceRecord] = []
    for i in range(n_labeled):
        st = i % len(STATE_LABELS)
        vis, phys, audio, ar, val, sup = make_sample(st)
        npz_path = arr_dir / f"labeled_{i:04d}.npz"
        np.savez_compressed(npz_path, visual=vis, phys=phys, audio=audio)
        labeled_records.append(
            SequenceRecord(
                sample_id=f"lbl_{i:04d}",
                source="synthetic_labeled",
                subject_id=f"subj_{i % 16:02d}",
                npz_path=str(npz_path),
                arousal=float(np.clip(ar + rng.normal(0.0, 0.04), 0.0, 1.0)),
                valence=float(np.clip(val + rng.normal(0.0, 0.05), -1.0, 1.0)),
                suppression=float(np.clip(sup + rng.normal(0.0, 0.04), 0.0, 1.0)),
                state_label=st,
            )
        )

    unl_manifest = save_manifest(unlabeled_records, out / "unlabeled_manifest.jsonl")
    lbl_manifest = save_manifest(labeled_records, out / "labeled_manifest.jsonl")
    return unl_manifest, lbl_manifest


def inspect_ravdess_savee_directory(speech_root: str | Path) -> Dict[str, Any]:
    """Summarize RAVDESS / SAVEE `.wav` speech clips for Conv1D acoustic pretraining."""
    root = Path(speech_root)
    if not root.exists():
        raise FileNotFoundError(
            f"Speech dataset directory not found at {root}. "
            "Download RAVDESS or SAVEE audio archives locally before indexing."
        )
    wavs = sorted(root.rglob("*.wav"))
    ravdess_emotions = {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "angry",
        "06": "fearful",
        "07": "disgust",
        "08": "surprised",
    }
    by_emotion: Dict[str, int] = {}
    for wp in wavs:
        parts = wp.stem.split("-")
        if len(parts) == 7 and parts[2] in ravdess_emotions:
            label = ravdess_emotions[parts[2]]
        else:
            label = "other"
        by_emotion[label] = by_emotion.get(label, 0) + 1
    return {
        "root": str(root),
        "wav_count": len(wavs),
        "emotion_counts": by_emotion,
        "sample_wavs": [str(p) for p in wavs[:5]],
    }
