"""Tests for DeepFace (Age/Gender/MiniFASNet/Profiles), eye alignment, and audio MFCC/Conv1D upgrades."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from nonchalant_affect.apps.live_monitor import AffectPipelineSession, draw_hud_overlay, step_to_feature_vectors
from nonchalant_affect.apps.session_archive import SessionArchiver
from nonchalant_affect.audio.features import SubtleVocalAnalyzer
from nonchalant_affect.config import AudioConfig, DeepFaceConfig, PipelineConfig
from nonchalant_affect.face.action_units import (
    SubtleFacialTracker,
    geometric_aus_from_landmarks,
)
from nonchalant_affect.face.alignment import (
    align_landmarks_by_eyes,
    compute_eye_roll_degrees,
    extract_aligned_face_crop,
)
from nonchalant_affect.face.deepface_engine import (
    AsyncDeepFaceMonitor,
    DeepFaceAnalysisResult,
    DeepFaceAnalyzer,
)
from nonchalant_affect.face.landmarker import FaceObservation, FacialDetector
from nonchalant_affect.fusion.baseline import BaselineCalibrator, SubjectBaseline
from nonchalant_affect.fusion.inference import MultimodalAffectFuser
from nonchalant_affect.fusion.profiles import SubjectProfileStore, cosine_distance
from nonchalant_affect.rppg.hrv import HRVMetrics
from nonchalant_affect.training.datasets import AUDIO_FEATURE_DIM, MultimodalAffectDataset, SequenceRecord
from nonchalant_affect.training.multimodal_model import AudioConv1DEncoder, NonchalantMultimodalNet


def test_vocal_mfcc_spectral_tilt_and_speaker_baseline_normalization() -> None:
    sr = 16000
    n = int(2.2 * sr)
    t = np.arange(n) / sr

    # Warm calm speech (dominant low harmonics)
    calm = (0.16 * np.sin(2 * np.pi * 135 * t) + 0.08 * np.sin(2 * np.pi * 270 * t)).astype(np.float32)
    # Tense/pressed speech with stronger high band + spectral modulation
    bright_env = 0.5 + 0.5 * np.sin(2 * np.pi * 6.0 * t)
    tense = (
        0.10 * np.sin(2 * np.pi * 155 * t)
        + 0.14 * bright_env * np.sin(2 * np.pi * 1650 * t)
        + 0.10 * np.sin(2 * np.pi * 2400 * t)
    ).astype(np.float32)

    analyzer = SubtleVocalAnalyzer(AudioConfig(sample_rate=sr, window_seconds=2.2))
    calibrator = BaselineCalibrator()
    baseline = SubjectBaseline.uncalibrated()

    for i in range(13):
        analyzer.push_chunk(calm, timestamp_s=float(i + 1))
        m = analyzer.analyze(timestamp_s=float(i + 1), lip_motion=0.05, face_visible=True)
        assert len(m.mfcc) == 13
        assert m.spectral_tilt_db is not None
        calibrator.add_vocal_sample(m, baseline)

    assert baseline.vocal_calibrated is True
    assert baseline.mfcc_mean is not None and len(baseline.mfcc_mean) == 13
    assert baseline.spectral_tilt_db_mean is not None
    assert baseline.spectral_centroid_mean is not None and baseline.spectral_centroid_mean > 50.0

    # Roundtrip serialization check
    restored = SubjectBaseline.from_dict(baseline.to_dict())
    assert restored.vocal_calibrated is True
    assert restored.mfcc_mean is not None and np.allclose(restored.mfcc_mean, baseline.mfcc_mean, atol=1e-4)

    analyzer.reset()
    analyzer.push_chunk(tense, timestamp_s=20.0)
    m_tense = analyzer.analyze(timestamp_s=20.0, lip_motion=0.06, face_visible=True)
    assert m_tense.spectral_tilt_db is not None
    assert m_tense.spectral_tilt_db > baseline.spectral_tilt_db_mean + 8.0
    assert m_tense.mfcc_delta_norm > 0.0


def test_audio_conv1d_and_legacy_dataset_padding(tmp_path: Path) -> None:
    # Verify legacy 6-dim audio .npz pads seamlessly to AUDIO_FEATURE_DIM=10
    npz_file = tmp_path / "legacy.npz"
    np.savez_compressed(
        npz_file,
        visual=np.zeros((64, 20), dtype=np.float32),
        phys=np.zeros((32, 6), dtype=np.float32),
        audio=np.ones((32, 6), dtype=np.float32) * 0.3,
    )
    rec = SequenceRecord(
        sample_id="legacy_1",
        source="legacy",
        subject_id="s1",
        npz_path=str(npz_file),
        arousal=0.4,
        valence=0.1,
        suppression=0.2,
        state_label=1,
    )
    ds = MultimodalAffectDataset([rec], require_labels=True)
    sample = ds[0]
    assert sample["audio"].shape == (32, AUDIO_FEATURE_DIM)
    assert float(sample["audio"][0, 0]) == pytest.approx(0.3)
    assert float(sample["audio"][0, 9]) == pytest.approx(0.0)

    enc = AudioConv1DEncoder(input_dim=AUDIO_FEATURE_DIM, embed_dim=32)
    out = enc(sample["audio"].unsqueeze(0))
    assert out.shape == (1, 32, 32)

    net = NonchalantMultimodalNet(embed_dim=32)
    pred = net(sample["visual"].unsqueeze(0), sample["phys"].unsqueeze(0), sample["audio"].unsqueeze(0))
    assert pred["state_logits"].shape == (1, 5)


def test_eye_alignment_corrects_tilted_face_landmarks_and_crop() -> None:
    lm = np.zeros((478, 3), dtype=np.float64)
    lm[:, :2] = [0.5, 0.5]
    # Upright eyes & brows + mild smile
    lm[33, :2] = [0.35, 0.40]
    lm[263, :2] = [0.65, 0.40]
    lm[133, :2] = [0.43, 0.40]
    lm[362, :2] = [0.57, 0.40]
    lm[159, :2] = [0.39, 0.385]
    lm[145, :2] = [0.39, 0.415]
    lm[386, :2] = [0.61, 0.385]
    lm[374, :2] = [0.61, 0.415]
    lm[107, :2] = [0.43, 0.32]
    lm[336, :2] = [0.57, 0.32]
    lm[70, :2] = [0.33, 0.33]
    lm[300, :2] = [0.67, 0.33]
    lm[13, :2] = [0.50, 0.62]
    lm[14, :2] = [0.50, 0.63]
    lm[61, :2] = [0.42, 0.605]
    lm[291, :2] = [0.58, 0.605]

    aus_upright, _, _ = geometric_aus_from_landmarks(lm)

    # Rotate landmarks +26 degrees around face center
    ang = np.radians(26.0)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float64)
    lm_tilted = lm.copy()
    lm_tilted[:, :2] = (lm[:, :2] - 0.5) @ rot.T + 0.5

    roll = compute_eye_roll_degrees(lm_tilted)
    assert abs(abs(roll) - 26.0) < 0.5
    aligned, _ = align_landmarks_by_eyes(lm_tilted)
    assert abs(aligned[33, 1] - aligned[263, 1]) < 1e-6

    aus_tilted, _, _ = geometric_aus_from_landmarks(lm_tilted)
    assert aus_tilted["AU12"] == pytest.approx(aus_upright["AU12"], abs=1e-4)
    assert aus_tilted["AU1"] == pytest.approx(aus_upright["AU1"], abs=1e-4)

    img_bgr = np.full((240, 240, 3), 140, dtype=np.uint8)
    crop, out_roll, box = extract_aligned_face_crop(
        img_bgr, landmarks_xy=lm_tilted, bbox_xywh=(60, 50, 120, 130), expand_percentage=12, target_size=(224, 224)
    )
    assert crop.shape == (224, 224, 3)
    assert abs(out_roll - roll) < 1e-4
    assert box[2] > 120


def test_primary_face_tracker_continuity() -> None:
    det = FacialDetector(backend="bbox")
    det._prev_bbox_xywh = (100, 100, 110, 120)
    # Candidate 0 is previously tracked person; Candidate 1 is a slightly larger passerby far away
    candidates = [(104, 102, 108, 118), (420, 90, 130, 140)]
    assert det._select_primary_index(candidates) == 0


def test_profile_store_auto_loads_baseline_without_photos(tmp_path: Path) -> None:
    db_path = tmp_path / "profiles.json"
    store = SubjectProfileStore(db_path)

    emb = np.zeros(128, dtype=np.float64)
    emb[0] = 1.0
    base = SubjectBaseline.uncalibrated()
    base.calibrated = True
    base.hr_bpm_mean = 61.5
    base.rmssd_ms_mean = 52.0

    prof = store.upsert(
        embedding=emb.tolist(),
        baseline=base,
        profile_id="aditya",
        age_estimate=24.0,
        gender_label="Man",
    )
    assert prof.profile_id == "aditya"
    assert db_path.exists()

    # Reload from disk and verify cosine matching + baseline restoration
    reloaded = SubjectProfileStore(db_path)
    noisy_same = emb.copy()
    noisy_same[1] = 0.08
    matched, dist = reloaded.match(noisy_same.tolist(), threshold=0.55)
    assert matched is not None and matched.profile_id == "aditya"
    assert dist is not None and dist < 0.05

    impostor = np.zeros(128, dtype=np.float64)
    impostor[77] = 1.0
    no_match, _ = reloaded.match(impostor.tolist(), threshold=0.55)
    assert no_match is None

    session = AffectPipelineSession(config=PipelineConfig(), detector=None)
    assert session.baseline.calibrated is False
    session.load_saved_baseline(matched.baseline, profile_id=matched.profile_id)
    assert session.baseline.calibrated is True
    assert session.baseline.hr_bpm_mean == pytest.approx(61.5)
    assert session.baseline.profile_id == "aditya"
    assert list(tmp_path.rglob("*.jpg")) == []
    assert list(tmp_path.rglob("*.png")) == []


def test_deepface_analyzer_async_spoof_probabilities_and_archive(tmp_path: Path) -> None:
    db_path = tmp_path / "df_profiles.json"
    store = SubjectProfileStore(db_path)

    fixed_emb = np.zeros(64, dtype=np.float32)
    fixed_emb[3] = 1.0
    saved_base = SubjectBaseline.uncalibrated()
    saved_base.calibrated = True
    saved_base.hr_bpm_mean = 67.0
    store.upsert(embedding=fixed_emb.tolist(), baseline=saved_base, profile_id="user_01", model_name="GhostFaceNet")

    def fake_predictor(**kwargs):
        return {
            "age": 26.0,
            "gender_scores": {"Man": 93.5, "Woman": 6.5},
            "antispoof_is_real": True,
            "antispoof_score": 0.96,
            "embedding": fixed_emb.tolist(),
            "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        }

    cfg = DeepFaceConfig(
        enabled=True,
        demography_interval_s=0.1,
        antispoof_interval_s=0.1,
        recognition_interval_s=0.1,
    )
    analyzer = DeepFaceAnalyzer(config=cfg, profile_store=store, predictor_override=fake_predictor)
    worker = AsyncDeepFaceMonitor(analyzer=analyzer, config=cfg)
    worker.start()
    try:
        frame_rgb = np.full((200, 200, 3), 135, dtype=np.uint8)
        worker.submit_frame(1.0, frame_rgb, bbox_xywh=(30, 30, 130, 140))
        deadline = time.monotonic() + 2.0
        res: DeepFaceAnalysisResult | None = None
        while time.monotonic() < deadline:
            res = worker.latest()
            if res is not None:
                break
            time.sleep(0.02)

        assert res is not None and res.ready is True
        assert res.age == pytest.approx(26.0)
        assert res.gender == "Man"
        assert res.gender_confidence > 0.9
        assert res.antispoof_is_real is True
        assert res.matched_profile_id == "user_01"
    finally:
        worker.stop()

    # Test high-confidence MiniFASNet spoof detection downgrading rPPG trust + probability distribution sum=1
    tracker = SubtleFacialTracker()
    face_dyn = tracker.update(1.0, blendshapes={})
    fuser = MultimodalAffectFuser()
    hrv = HRVMetrics(
        bpm_fft=88.0,
        bpm_ibi=88.0,
        rmssd_ms=30.0,
        sdnn_ms=40.0,
        pnn50=10.0,
        lf_hf_ratio=2.0,
        ibi_ms=np.array([680.0, 682.0], dtype=np.float64),
        peak_indices=np.array([10, 30], dtype=np.int64),
        snr_db=6.0,
        is_valid=True,
    )

    est_spoof = fuser.update(
        face_dyn,
        hrv,
        saved_base,
        held_hr_bpm=88.0,
        deepface_age=26.0,
        deepface_gender="Man",
        deepface_gender_conf=0.935,
        antispoof_is_real=False,
        antispoof_score=0.91,
        profile_id="user_01",
    )
    assert est_spoof.spoof_suspected is True
    assert est_spoof.spoof_reason == "fasnet_presentation_attack"
    assert est_spoof.hr_bpm is None
    assert sum(est_spoof.state_probabilities.values()) == pytest.approx(1.0, abs=1e-2)

    # Verify HUD + SessionArchiver + vector shapes work seamlessly together (no photos written)
    pipe_cfg = PipelineConfig()
    session = AffectPipelineSession(config=pipe_cfg, detector=None)
    session.load_saved_baseline(saved_base, profile_id="user_01")
    step = session.step_frame(
        np.full((180, 220, 3), 130, dtype=np.uint8),
        2.0,
        face_obs=FaceObservation(detected=True, bbox_xywh=(40, 30, 120, 120)),
        deepface=res,
    )
    hud = draw_hud_overlay(np.zeros((480, 640, 3), dtype=np.uint8), step)
    assert hud.shape == (480, 640, 3)

    vf, pf, af = step_to_feature_vectors(step, session.baseline)
    assert vf.shape == (20,)
    assert pf.shape == (6,)
    assert af.shape == (AUDIO_FEATURE_DIM,)

    sdir = tmp_path / "archive_df"
    archiver = SessionArchiver(sdir, telemetry_interval_s=0.05)
    archiver.record_frame(step=step, baseline=session.baseline, frame_idx=0)
    summary = archiver.finalize(session.baseline)
    assert summary["demographics"]["gender_mode"] == "Man"
    assert summary["demographics"]["age_median"] == pytest.approx(26.0)
    tel_df = pd.read_csv(sdir / "telemetry.csv")
    assert "age_estimate" in tel_df.columns
    assert "gender_label" in tel_df.columns
    assert "antispoof_is_real" in tel_df.columns
    assert "spectral_tilt_db" in tel_df.columns
    assert list(sdir.rglob("*.jpg")) == []
    assert list(sdir.rglob("*.png")) == []


def test_cli_monitor_all_flag_parses() -> None:
    from nonchalant_affect.apps.cli import build_parser

    args = build_parser().parse_args(["monitor", "--source", "0", "--all"])
    assert args.all is True
    assert args.no_deepface is False
