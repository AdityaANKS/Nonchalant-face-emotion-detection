"""End-to-end integration tests for baseline calibration and multimodal fusion."""

import numpy as np

from nonchalant_affect.apps.live_monitor import AffectPipelineSession
from nonchalant_affect.audio.features import VocalMetrics
from nonchalant_affect.config import PipelineConfig
from nonchalant_affect.face.action_units import SubtleFacialTracker
from nonchalant_affect.face.landmarker import FaceObservation
from nonchalant_affect.fusion.baseline import BaselineCalibrator, SubjectBaseline
from nonchalant_affect.fusion.inference import MultimodalAffectFuser
from nonchalant_affect.rppg.hrv import HRVMetrics


def test_suppressed_arousal_detected_on_nonchalant_face_with_elevated_pulse() -> None:
    cfg = PipelineConfig()
    cfg.calibration.duration_seconds = 12.0
    cfg.calibration.min_valid_samples = 30
    cfg.rppg.min_seconds_for_hr = 5.0
    cfg.rppg.min_seconds_for_hrv = 9.0
    cfg.rppg.window_seconds = 10.0

    session = AffectPipelineSession(config=cfg, detector=None, rppg_eval_interval_s=0.5)

    fps = 30.0
    phase = 0.0
    calm_estimate = None
    stressed_estimate = None

    # Simulate 30 seconds:
    # 0..14s: Calm resting baseline at 66 BPM, flat neutral face
    # 14..30s: Nonchalant face (flat macro AUs, small brief AU4/AU24 micro-tension) + 92 BPM pulse!
    for idx in range(int(30 * fps)):
        t = idx / fps
        bpm = 66.0 if t < 14.0 else 92.0
        phase += 2.0 * np.pi * (bpm / 60.0) / fps
        pulse = np.sin(phase)

        # Render synthetic face patch with skin-color pulse wave
        frame = np.zeros((160, 160, 3), dtype=np.uint8)
        r_val = int(np.clip(168.0 + 0.4 * pulse, 0, 255))
        g_val = int(np.clip(132.0 + 1.6 * pulse, 0, 255))
        b_val = int(np.clip(110.0 + 0.3 * pulse, 0, 255))
        frame[20:140, 20:140] = np.array([r_val, g_val, b_val], dtype=np.uint8)

        bs = {
            "browDownLeft": 0.02,
            "browDownRight": 0.02,
            "mouthPressLeft": 0.02,
            "mouthPressRight": 0.02,
            "mouthSmileLeft": 0.01,
            "mouthSmileRight": 0.01,
            "cheekSquintLeft": 0.01,
            "cheekSquintRight": 0.01,
        }
        # Inject subtle brow/lip-press micro-leak while keeping outward smile/jaw flat
        if 25.0 <= t <= 27.5:
            bs["browDownLeft"] = 0.22
            bs["browDownRight"] = 0.14
            bs["mouthPressLeft"] = 0.25
            bs["mouthPressRight"] = 0.24

        obs = FaceObservation(
            detected=True,
            landmarks_xy=None,
            blendshapes=bs,
            bbox_xywh=(20, 20, 120, 120),
        )
        out = session.step_frame(frame, t, face_obs=obs)

        if abs(t - 13.5) < 0.05:
            calm_estimate = out.estimate
        if abs(t - 27.5) < 0.05:
            stressed_estimate = out.estimate

    assert session.baseline.calibrated
    assert 62.0 <= session.baseline.hr_bpm_mean <= 71.0
    assert calm_estimate is not None
    assert calm_estimate.state_label == "Calm / Baseline Neutral"

    assert stressed_estimate is not None
    assert stressed_estimate.hr_bpm is not None and stressed_estimate.hr_bpm > 84.0
    assert stressed_estimate.hr_delta_bpm is not None and stressed_estimate.hr_delta_bpm > 15.0
    assert stressed_estimate.arousal_score > 0.55
    assert stressed_estimate.suppression_mismatch_index >= 0.55
    assert stressed_estimate.state_label == "Suppressed Arousal / Concealed Tension"


def test_subtle_smile_not_classified_as_neutral_even_without_strong_au6() -> None:
    baseline = SubjectBaseline.uncalibrated()
    baseline.calibrated = True
    baseline.hr_bpm_mean = 70.0
    tracker = SubtleFacialTracker()
    fuser = MultimodalAffectFuser()

    hrv = HRVMetrics(
        bpm_fft=71.0,
        bpm_ibi=71.0,
        rmssd_ms=42.0,
        sdnn_ms=50.0,
        pnn50=0.2,
        lf_hf_ratio=1.1,
        ibi_ms=np.array([845.0, 840.0]),
        peak_indices=np.array([10, 35]),
        snr_db=4.0,
        is_valid=True,
    )
    # Feed subtle smile frames (AU12 active, AU6 mild)
    est = None
    for i in range(10):
        face = tracker.update(
            i * 0.05,
            blendshapes={
                "mouthSmileLeft": 0.45,
                "mouthSmileRight": 0.45,
                "cheekSquintLeft": 0.05,
                "cheekSquintRight": 0.05,
            },
        )
        est = fuser.update(face, hrv, baseline)

    assert est is not None
    assert est.state_label == "Engaged / Positive (Subtle)"


def test_trimodal_concealed_tension_uses_voice_and_pulse() -> None:
    cal = BaselineCalibrator()
    base = SubjectBaseline.uncalibrated()
    base.calibrated = True
    base.hr_bpm_mean = 68.0
    base.rmssd_ms_mean = 50.0

    # Calibrate neutral speaking voice around 135 Hz, 0.7% jitter, 15 dB HNR
    for i in range(15):
        cal.add_vocal_sample(
            VocalMetrics(
                timestamp=float(i) * 0.2,
                is_speech=True,
                is_self_speech=True,
                audio_source_label="self_speech",
                mic_level_norm=0.5,
                noise_floor_rms=0.002,
                speech_ratio=0.8,
                pause_ratio=0.15,
                rms_db=-20.0,
                pitch_hz=135.0,
                pitch_std_hz=8.0,
                jitter_pct=0.7,
                shimmer_pct=2.0,
                hnr_db=15.0,
                spectral_centroid_hz=1200.0,
                spectral_flux=0.1,
                vocal_tension_score=0.1,
            ),
            base,
        )
    assert base.vocal_calibrated

    tracker = SubtleFacialTracker()
    fuser = MultimodalAffectFuser()
    face = tracker.update(
        20.0,
        blendshapes={
            "browDownLeft": 0.14,
            "browDownRight": 0.08,
            "mouthPressLeft": 0.16,
            "mouthPressRight": 0.16,
        },
    )
    hrv = HRVMetrics(
        bpm_fft=86.0,
        bpm_ibi=86.0,
        rmssd_ms=28.0,
        sdnn_ms=34.0,
        pnn50=0.05,
        lf_hf_ratio=2.4,
        ibi_ms=np.array([698.0, 695.0]),
        peak_indices=np.array([10, 31]),
        snr_db=3.5,
        is_valid=True,
    )
    tense_voice = VocalMetrics(
        timestamp=20.0,
        is_speech=True,
        is_self_speech=True,
        audio_source_label="self_speech",
        mic_level_norm=0.6,
        noise_floor_rms=0.002,
        speech_ratio=0.52,
        pause_ratio=0.48,
        rms_db=-18.0,
        pitch_hz=162.0,  # +3.15 semitones vs 135 Hz baseline
        pitch_std_hz=4.0,
        jitter_pct=2.1,  # 3x baseline jitter
        shimmer_pct=4.5,
        hnr_db=9.5,
        spectral_centroid_hz=1550.0,
        spectral_flux=0.3,
        vocal_tension_score=0.65,
    )
    est = fuser.update(face, hrv, base, vocal=tense_voice)
    assert est.state_label == "Concealed Tension (Face+Pulse+Voice)"
    assert est.pitch_shift_semitones is not None and est.pitch_shift_semitones > 2.5
    assert est.vocal_tension_score > 0.5
    assert any("Voice pitch" in cue for cue in est.evidence_cues)


def test_asymmetry_tolerance_occlusion_and_exaggerated_weird_faces() -> None:
    base = SubjectBaseline.uncalibrated()
    base.calibrated = True
    base.hr_bpm_mean = 70.0
    base.asymmetry_mean = 0.14
    base.asymmetry_std = 0.03
    base.gaze_mean = 0.35

    tracker = SubtleFacialTracker()
    fuser = MultimodalAffectFuser()

    # 1. Natural asymmetric resting face stays calm
    face_asym = tracker.update(
        1.0,
        blendshapes={
            "browDownLeft": 0.20,
            "browDownRight": 0.02,
            "eyeLookInLeft": 0.35,
            "eyeBlinkLeft": 0.50,
        },
    )
    # Sync baseline AU mean to subject's resting asymmetric face
    base.au_mean = face_asym.au_vector.copy()
    est_calm = fuser.update(face_asym, None, base)
    assert est_calm.state_label == "Calm / Baseline Neutral"

    # 2. Face hidden by hand -> Face Hidden / Occluded
    est_occ = fuser.update(face_asym, None, base, occluded=True)
    assert est_occ.state_label == "Face Hidden / Occluded"
    assert est_occ.occluded

    # 3. Exaggerated weird pose (cheek puff)
    face_weird = tracker.update(2.0, blendshapes={"cheekPuff": 0.85, "jawOpen": 0.35})
    est_weird = fuser.update(face_weird, None, base)
    assert est_weird.state_label == "Exaggerated / Weird Facial Pose"

    # 4. Surround background voice ignored when lips stay still
    surround = VocalMetrics(
        timestamp=3.0,
        is_speech=True,
        is_self_speech=False,
        audio_source_label="surround_voice",
        mic_level_norm=0.7,
        noise_floor_rms=0.002,
        speech_ratio=0.7,
        pause_ratio=0.2,
        rms_db=-14.0,
        pitch_hz=210.0,
        pitch_std_hz=15.0,
        jitter_pct=3.5,
        shimmer_pct=8.0,
        hnr_db=6.0,
        spectral_centroid_hz=1800.0,
        spectral_flux=0.4,
        vocal_tension_score=0.0,
    )
    est_surr = fuser.update(face_asym, None, base, vocal=surround)
    assert est_surr.vocal_tension_score == 0.0
    assert est_surr.audio_source_label == "surround_voice"

    # 5. Low-SNR noisy HR jump (+25 BPM @ SNR=0.1 dB) without micro-leaks does NOT false-flag Suppressed Arousal
    noisy_hrv = HRVMetrics(
        bpm_fft=96.0,
        bpm_ibi=96.0,
        rmssd_ms=None,
        sdnn_ms=None,
        pnn50=None,
        lf_hf_ratio=None,
        ibi_ms=np.array([625.0, 625.0]),
        peak_indices=np.array([10, 28]),
        snr_db=0.1,
        is_valid=True,
    )
    est_noisy = fuser.update(face_asym, noisy_hrv, base)
    assert est_noisy.state_label != "Suppressed Arousal / Concealed Tension"
    assert est_noisy.suppression_mismatch_index < 0.50

    # 6. Flicker/spoof muting blocks fake HR without hijacking facial emotion state
    est_spoof = fuser.update(
        face_asym,
        noisy_hrv,
        base,
        spoof_suspected=True,
        spoof_reason="screen_or_lamp_flicker",
    )
    assert est_spoof.state_label == "Calm / Baseline Neutral"
    assert est_spoof.hr_bpm is None


def test_sleepiness_detection_perclos_microsleep_and_yawn() -> None:
    base = SubjectBaseline.uncalibrated()
    base.calibrated = True
    base.hr_bpm_mean = 70.0
    tracker = SubtleFacialTracker()
    fuser = MultimodalAffectFuser()

    # 1. Drowsy heavy eyelids + prolonged eye closure (~1.0s) -> Drowsy / Very Sleepy
    est = None
    for i in range(60):
        t = i / 30.0
        # Eyes half-closed/droopy for second half (>= 1.0s)
        eye_val = 0.75 if i >= 25 else 0.05
        face = tracker.update(t, blendshapes={"eyeBlinkLeft": eye_val, "eyeBlinkRight": eye_val})
        est = fuser.update(face, None, base)

    assert est is not None
    assert est.sleepiness_score >= 0.60
    assert est.state_label == "Drowsy / Very Sleepy"

    # 2. Yawning (sustained wide jaw opening >= 1.2s without speech) -> sleepiness state, NOT weird pose
    tracker.reset()
    fuser.reset()
    est_yawn = None
    for i in range(55):
        t = i / 30.0
        jaw = 0.65 if i >= 12 else 0.02
        face = tracker.update(t, blendshapes={"jawOpen": jaw, "eyeBlinkLeft": 0.1, "eyeBlinkRight": 0.1})
        est_yawn = fuser.update(face, None, base)

    assert est_yawn is not None
    assert est_yawn.sleepiness_score >= 0.34
    assert est_yawn.state_label in ("Tired / Mild Sleepiness", "Drowsy / Very Sleepy")
