"""Multi-horizon fusion tolerant of occlusion, natural asymmetry, weird faces, and surround noise."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from nonchalant_affect.audio.features import VocalMetrics
from nonchalant_affect.config import FusionConfig
from nonchalant_affect.face.action_units import AU_NAMES, FacialDynamicsSample
from nonchalant_affect.fusion.baseline import SubjectBaseline
from nonchalant_affect.fusion.calibration_and_hmm import (
    AffectHMM,
    ConformalAffectPredictor,
    DwellTimeFilter,
    STATE_PROB_NAMES,
    normalized_predictive_entropy,
)
from nonchalant_affect.rppg.hrv import HRVMetrics


_AU_INDEX: Dict[str, int] = {name: i for i, name in enumerate(AU_NAMES)}


@dataclass(slots=True)
class AffectEstimate:
    """Interpretable trimodal affect, vocal, and physiological state output."""

    timestamp: float
    state_label: str
    arousal_score: float              # [0, 1]: physiological + vocal + ocular activation
    valence_tendency: float           # [-1, +1]: negative tension vs positive engagement
    suppression_mismatch_index: float # [0, 1]: internal arousal/vocal stress despite flat face
    cognitive_load_score: float       # [0, 1]: focus + blink suppression + HR/vocal pauses
    confidence: float                 # [0, 1]: quality of rPPG + tracking + calibration
    hr_bpm: float | None
    hr_delta_bpm: float | None
    rmssd_ms: float | None
    hrv_ratio: float | None
    top_au_zscores: Dict[str, float]
    sleepiness_score: float = 0.0
    vocal_tension_score: float = 0.0
    pitch_hz: float | None = None
    pitch_shift_semitones: float | None = None
    is_speech: bool = False
    audio_source_label: str = "silent"
    rppg_stale: bool = False
    occluded: bool = False
    spoof_suspected: bool = False
    spoof_reason: str = ""
    tongue_activity: float = 0.0
    evidence_cues: Tuple[str, ...] = field(default_factory=tuple)
    state_probabilities: Dict[str, float] = field(default_factory=dict)
    age_estimate: float | None = None
    gender_label: str | None = None
    gender_confidence: float | None = None
    antispoof_is_real: bool | None = None
    antispoof_score: float | None = None
    profile_id: str | None = None
    hmm_state_probabilities: Dict[str, float] = field(default_factory=dict)
    predictive_entropy: float = 0.0
    conformal_set: Tuple[str, ...] = field(default_factory=tuple)


class MultimodalAffectFuser:
    """Fuses facial AUs, rolling rPPG HR/HRV, and lip-gated vocal micro-acoustics."""

    def __init__(
        self,
        config: FusionConfig | None = None,
        au_history_seconds: float = 3.0,
        vocal_hold_seconds: float = 3.0,
        exaggerated_expr_threshold: float = 0.48,
        state_hold_seconds: float = 0.0,
        dwell_updates: int | None = None,
        conformal_predictor: ConformalAffectPredictor | None = None,
    ) -> None:
        self.cfg = config or FusionConfig()
        self.au_history_seconds = float(au_history_seconds)
        self.vocal_hold_seconds = float(vocal_hold_seconds)
        self.exaggerated_expr_threshold = float(exaggerated_expr_threshold)
        self.state_hold_seconds = float(state_hold_seconds)
        self._z_history: Deque[Tuple[float, np.ndarray, float]] = deque()
        self._last_speech_vocal: Optional[VocalMetrics] = None
        self._stable_state: Optional[str] = None
        self._candidate_state: Optional[str] = None
        self._candidate_since: float = 0.0
        self._hmm = AffectHMM(stay_prob=self.cfg.hmm_stay_prob)
        self._dwell = DwellTimeFilter(
            min_dwell_updates=(self.cfg.dwell_updates if dwell_updates is None else dwell_updates)
        )
        self.conformal_predictor = conformal_predictor

    def reset(self) -> None:
        """Clear sliding facial and vocal history."""
        self._z_history.clear()
        self._last_speech_vocal = None
        self._stable_state = None
        self._candidate_state = None
        self._candidate_since = 0.0
        self._hmm.reset()
        self._dwell.reset()

    def update(
        self,
        face: FacialDynamicsSample,
        hrv: HRVMetrics | None,
        baseline: SubjectBaseline,
        vocal: VocalMetrics | None = None,
        held_hr_bpm: float | None = None,
        rppg_stale: bool = False,
        face_visible: bool = True,
        occluded: bool = False,
        glare_detected: bool = False,
        spoof_suspected: bool = False,
        spoof_reason: str = "",
        deepface_age: float | None = None,
        deepface_gender: str | None = None,
        deepface_gender_conf: float | None = None,
        antispoof_is_real: bool | None = None,
        antispoof_score: float | None = None,
        profile_id: str | None = None,
    ) -> AffectEstimate:
        """Produce an interpretable trimodal affect state at ``face.timestamp``."""
        # Escalate to spoof warning only on high-confidence MiniFASNet presentation attack
        fasnet_attack = bool(
            antispoof_is_real is False
            and antispoof_score is not None
            and antispoof_score >= 0.75
        )
        if fasnet_attack:
            spoof_suspected = True
            spoof_reason = spoof_reason or "fasnet_presentation_attack"
        # Normalize asymmetry & gaze relative to subject's own natural resting offsets
        asym_delta = max(
            0.0,
            (face.asymmetry_index - baseline.asymmetry_mean)
            / max(baseline.asymmetry_std * 2.5, 0.05),
        )
        gaze_delta = float(np.clip(face.gaze_aversion_score - baseline.gaze_mean, 0.0, 1.0))

        z_raw = baseline.au_z_scores(face.au_vector)
        z_now = 6.0 * np.tanh(z_raw / 6.0)
        self._z_history.append((face.timestamp, z_now, asym_delta))
        while self._z_history and (face.timestamp - self._z_history[0][0]) > self.au_history_seconds:
            self._z_history.popleft()

        z_stack = np.stack([item[1] for item in self._z_history], axis=0)
        z_peak = np.max(z_stack, axis=0)
        z_mean = np.mean(z_stack, axis=0)
        recent_asym_delta = float(np.max([item[2] for item in self._z_history]))

        def z_of(name: str, use_peak: bool = True) -> float:
            idx = _AU_INDEX[name]
            return float(z_peak[idx] if use_peak else z_mean[idx])

        # --- 1. Facial Micro-Cues & Outward Expressiveness ---
        brow_tension = max(0.0, 0.55 * z_of("AU4") + 0.25 * z_of("AU1") + 0.20 * z_of("AU7"))
        restraint_tension = max(0.0, 0.45 * z_of("AU24") + 0.30 * z_of("AU23") + 0.25 * z_of("AU17"))
        negative_leak = max(0.0, 0.35 * z_of("AU15") + 0.35 * z_of("AU9") + 0.30 * z_of("AU10"))
        startle_vigilance = max(0.0, 0.55 * z_of("AU5") + 0.45 * z_of("AU2"))
        positive_subtle = max(0.0, 0.65 * z_of("AU12") + 0.35 * z_of("AU6"))
        smile_without_eyes = max(0.0, z_of("AU12") - max(0.0, z_of("AU6")))

        macro_aus = [face.aus[k] for k in ("AU6", "AU9", "AU12", "AU15", "AU26")]
        facial_expressiveness = float(max(np.mean(macro_aus), face.cheek_puff))
        is_outwardly_nonchalant = facial_expressiveness < self.cfg.au_suppression_floor
        is_exaggerated = (
            face_visible
            and not occluded
            and (
                face.expression_activity >= self.exaggerated_expr_threshold
                or face.cheek_puff >= 0.28
            )
        )

        # --- 2. Physiological rPPG Arousal Signals (SNR-Gated) ---
        hr_bpm: float | None = None if spoof_suspected else held_hr_bpm
        hr_delta: float | None = None
        rmssd_ms: float | None = None
        hrv_ratio: float | None = None
        rppg_valid = bool(hrv is not None and hrv.is_valid and not spoof_suspected)

        phys_arousal = 0.0
        phys_weight = 0.0
        snr_trust = 0.0
        if hrv is not None and rppg_valid:
            live_hr = hrv.bpm_ibi if hrv.bpm_ibi is not None else hrv.bpm_fft
            if live_hr is not None:
                hr_bpm = live_hr if held_hr_bpm is None else held_hr_bpm
            # Ramp rPPG influence smoothly from 0 at SNR<=0.5 dB up to 1.0 at SNR>=4.0 dB
            snr_trust = float(np.clip((hrv.snr_db - 0.5) / 3.5, 0.0, 1.0))
        elif hr_bpm is not None and rppg_stale:
            snr_trust = 0.25

        if hr_bpm is not None:
            hr_delta = float(hr_bpm - baseline.hr_bpm_mean)
            hr_component = float(np.clip(hr_delta / self.cfg.hr_delta_high_bpm, 0.0, 1.0))
            w_hr = (0.45 if rppg_stale else 0.65) * snr_trust
            phys_arousal += w_hr * hr_component
            phys_weight += w_hr

        if hrv is not None and rppg_valid and hrv.rmssd_ms is not None:
            rmssd_ms = float(hrv.rmssd_ms)
            if baseline.rmssd_ms_mean is not None and baseline.rmssd_ms_mean > 1.0:
                hrv_ratio = float(rmssd_ms / baseline.rmssd_ms_mean)
                hrv_drop = float(np.clip((1.0 - hrv_ratio) / 0.35, 0.0, 1.0))
                w_hrv = 0.35 * snr_trust
                phys_arousal += w_hrv * hrv_drop
                phys_weight += w_hrv

        if phys_weight > 0.0:
            phys_arousal = float(np.clip(phys_arousal / phys_weight, 0.0, 1.0))
            # Attenuate pure physiological arousal when SNR is marginal
            phys_arousal *= max(0.25, snr_trust)

        # --- 3. Lip-Gated Subtle Vocal Acoustic Cues ---
        if vocal is not None and vocal.is_self_speech:
            self._last_speech_vocal = vocal
        active_vocal = vocal if (vocal is not None and vocal.is_self_speech) else None
        if (
            active_vocal is None
            and self._last_speech_vocal is not None
            and (face.timestamp - self._last_speech_vocal.timestamp) <= self.vocal_hold_seconds
        ):
            active_vocal = self._last_speech_vocal

        vocal_tension = 0.0
        pitch_hz: float | None = None
        pitch_shift_st: float | None = None
        is_speech_now = bool(vocal is not None and vocal.is_self_speech)
        audio_src_label = vocal.audio_source_label if vocal is not None else "silent"
        has_recent_speech = active_vocal is not None
        pause_load = 0.0

        if active_vocal is not None:
            pitch_hz = active_vocal.pitch_hz
            tension_terms: List[float] = [active_vocal.vocal_tension_score]

            if pitch_hz is not None and baseline.pitch_hz_mean is not None and baseline.pitch_hz_mean > 20.0:
                pitch_shift_st = float(12.0 * math.log2(max(pitch_hz, 20.0) / baseline.pitch_hz_mean))
                tension_terms.append(
                    float(np.clip(abs(pitch_shift_st) / (self.cfg.vocal_pitch_shift_semitones * 1.5), 0.0, 1.0))
                )

            if active_vocal.jitter_pct is not None and baseline.jitter_pct_mean is not None and baseline.jitter_pct_mean > 0.05:
                jit_ratio = active_vocal.jitter_pct / baseline.jitter_pct_mean
                tension_terms.append(float(np.clip((jit_ratio - 1.0) / 1.2, 0.0, 1.0)))

            if active_vocal.hnr_db is not None and baseline.hnr_db_mean is not None:
                hnr_drop = baseline.hnr_db_mean - active_vocal.hnr_db
                tension_terms.append(float(np.clip(hnr_drop / 5.0, 0.0, 1.0)))

            if (
                active_vocal.mfcc
                and baseline.mfcc_mean is not None
                and baseline.mfcc_std is not None
            ):
                cur_m = np.asarray(active_vocal.mfcc[: len(baseline.mfcc_mean)], dtype=np.float64)
                base_m = baseline.mfcc_mean[: len(cur_m)]
                std_m = np.maximum(baseline.mfcc_std[: len(cur_m)], 1.5)
                if len(cur_m) > 0:
                    mfcc_z = float(np.mean(np.abs(cur_m - base_m) / std_m))
                    tension_terms.append(float(np.clip((mfcc_z - 0.8) / 2.2, 0.0, 1.0)))

            if (
                active_vocal.spectral_tilt_db is not None
                and baseline.spectral_tilt_db_mean is not None
            ):
                tilt_shift = active_vocal.spectral_tilt_db - baseline.spectral_tilt_db_mean
                tension_terms.append(float(np.clip(tilt_shift / 7.0, 0.0, 1.0)))

            pause_load = float(np.clip((active_vocal.pause_ratio - 0.35) / 0.45, 0.0, 1.0))
            tension_terms.append(pause_load)
            vocal_tension = float(np.clip(np.mean(tension_terms), 0.0, 1.0))

        # --- 4. Trimodal Combination ---
        visual_arousal = float(
            np.clip(
                0.35 * (brow_tension / 3.0)
                + 0.25 * (restraint_tension / 3.0)
                + 0.20 * (startle_vigilance / 3.0)
                + 0.20 * min(1.0, len(face.micro_active_aus) / 3.0),
                0.0,
                1.0,
            )
        )

        if has_recent_speech and phys_weight > 0.0:
            arousal_score = float(np.clip(0.50 * phys_arousal + 0.28 * vocal_tension + 0.22 * visual_arousal, 0.0, 1.0))
        elif phys_weight > 0.0:
            arousal_score = float(np.clip(0.68 * phys_arousal + 0.32 * visual_arousal, 0.0, 1.0))
        elif has_recent_speech:
            arousal_score = float(np.clip(0.60 * vocal_tension + 0.40 * visual_arousal, 0.0, 1.0))
        else:
            arousal_score = visual_arousal

        neg_drive = 0.45 * brow_tension + 0.35 * negative_leak + 0.20 * restraint_tension
        valence_raw = (positive_subtle - neg_drive) / 3.0
        if smile_without_eyes > 1.8 and (phys_arousal > 0.55 or vocal_tension > 0.55):
            valence_raw -= 0.25
        valence_tendency = float(np.clip(valence_raw, -1.0, 1.0))

        masking_factor = (
            1.0
            if is_outwardly_nonchalant
            else float(np.clip(1.0 - (facial_expressiveness - self.cfg.au_suppression_floor) * 2.5, 0.25, 1.0))
        )
        leak_factor = float(
            np.clip(
                0.40 * (restraint_tension / 2.5)
                + 0.25 * (brow_tension / 2.5)
                + 0.15 * min(1.0, recent_asym_delta)
                + 0.10 * gaze_delta
                + 0.10 * vocal_tension,
                0.0,
                1.0,
            )
        )
        internal_stress = (
            0.55 * phys_arousal + 0.45 * vocal_tension
            if (phys_weight > 0.0 and has_recent_speech)
            else (phys_arousal if phys_weight > 0.0 else vocal_tension)
        )
        if phys_weight > 0.0 or has_recent_speech:
            suppression_mismatch = float(
                np.clip(masking_factor * (0.62 * internal_stress + 0.38 * leak_factor), 0.0, 1.0)
            )
            # Prevent noisy low-SNR rPPG alone from flagging Suppressed Arousal without micro-leaks
            if snr_trust < 0.45 and leak_factor < 0.25 and not has_recent_speech:
                suppression_mismatch = min(suppression_mismatch, 0.45)
        else:
            suppression_mismatch = float(np.clip(0.65 * masking_factor * leak_factor, 0.0, 1.0))

        blink_suppression = 0.0
        if baseline.blink_rate_mean > 3.0 and face.blink_rate_per_min < baseline.blink_rate_mean:
            blink_suppression = float(
                np.clip((baseline.blink_rate_mean - face.blink_rate_per_min) / baseline.blink_rate_mean, 0.0, 1.0)
            )
        cognitive_load = float(
            np.clip(
                0.35 * min(1.0, z_of("AU4", use_peak=False) / 2.5)
                + 0.20 * min(1.0, z_of("AU7", use_peak=False) / 2.5)
                + 0.15 * blink_suppression
                + 0.15 * phys_arousal
                + 0.15 * pause_load,
                0.0,
                1.0,
            )
        )

        # Sleepiness / Drowsiness (PERCLOS + slow blinks + microsleep + yawning)
        perclos_term = float(np.clip((face.perclos - 0.08) / 0.28, 0.0, 1.0))
        blink_dur_term = float(np.clip((face.avg_blink_duration_ms - 220.0) / 260.0, 0.0, 1.0))
        microsleep_term = float(np.clip((face.eyes_closed_duration_s - 0.35) / 0.65, 0.0, 1.0))
        yawn_term = 1.0 if face.yawn_active else 0.0
        hr_slow_term = (
            float(np.clip((-hr_delta - 3.0) / 8.0, 0.0, 1.0))
            if (hr_delta is not None and snr_trust >= 0.45)
            else 0.0
        )
        sleepiness_score = float(
            np.clip(
                0.42 * perclos_term
                + 0.25 * blink_dur_term
                + 0.20 * yawn_term
                + 0.13 * max(microsleep_term, hr_slow_term),
                0.0,
                1.0,
            )
        )
        if face.eyes_closed_duration_s >= 0.80:
            sleepiness_score = max(sleepiness_score, 0.78)
        elif face.yawn_active:
            sleepiness_score = max(sleepiness_score, 0.45)

        # --- 5. Confidence & Evidence Cues ---
        if not face_visible or occluded:
            confidence = 0.10
        else:
            if hrv is not None and rppg_valid:
                snr_conf = float(np.clip((hrv.snr_db + 2.0) / 10.0, 0.15, 1.0))
            elif hr_bpm is not None:
                snr_conf = 0.35
            else:
                snr_conf = 0.15
            motion_penalty = float(np.clip(1.0 - face.head_motion * 12.0, 0.2, 1.0))
            calib_factor = 1.0 if baseline.calibrated else 0.6
            glare_penalty = 0.8 if glare_detected else 1.0
            spoof_penalty = 0.25 if fasnet_attack else 1.0
            confidence = float(
                np.clip(snr_conf * motion_penalty * calib_factor * glare_penalty * spoof_penalty, 0.05, 1.0)
            )

        cues: List[str] = []
        if not face_visible or occluded:
            cues.append("Face hidden / occluded (rPPG paused)")
        if fasnet_attack:
            cues.append(f"MiniFASNet liveness alert ({antispoof_score:.2f})")
        if glare_detected:
            cues.append("Lens/highlight glare on ROI")
        if audio_src_label == "surround_voice":
            cues.append("Surround sound detected (lips still -> ignored)")
        if hr_delta is not None:
            sign = "+" if hr_delta >= 0 else ""
            cues.append(f"HR {sign}{hr_delta:.1f} BPM vs baseline")
        if hrv_ratio is not None:
            pct = (hrv_ratio - 1.0) * 100.0
            cues.append(f"HRV (RMSSD) {pct:+.0f}% vs baseline")
        if pitch_shift_st is not None and abs(pitch_shift_st) >= 0.8:
            cues.append(f"Voice pitch {pitch_shift_st:+.1f} st vs baseline")
        if vocal_tension >= self.cfg.vocal_tension_threshold:
            cues.append(f"Vocal micro-tension high ({vocal_tension:.2f})")

        for au_name, label in (
            ("AU4", "brow tension"),
            ("AU1", "inner brow lift"),
            ("AU24", "lip press"),
            ("AU14", "dimpler/smirk"),
            ("AU15", "mouth corner drop"),
            ("AU12", "subtle smile"),
            ("AU6", "eye-cheek squint"),
            ("AU5", "eye widening"),
        ):
            val_z = float(z_raw[_AU_INDEX[au_name]])
            if val_z >= self.cfg.au_micro_leak_threshold:
                cues.append(f"{au_name} {label} (+{min(val_z, 99.9):.1f}sd)")

        if recent_asym_delta >= 0.65:
            cues.append("Asymmetric shift vs resting face")
        if face.tongue_activity >= 0.45:
            cues.append(f"Tongue/oral motion ({face.tongue_activity:.2f})")
        if face.yawn_active:
            cues.append("Yawning detected")
        if face.perclos >= 0.14:
            cues.append(f"Heavy eyelids PERCLOS {face.perclos * 100:.0f}%")
        if face.avg_blink_duration_ms >= 280.0:
            cues.append(f"Slow blinks ({face.avg_blink_duration_ms:.0f} ms)")
        if is_outwardly_nonchalant and arousal_score >= 0.45:
            cues.append("Outward face flat/nonchalant")

        # --- 6. Human-Readable State Classification ---
        if not face_visible or occluded:
            raw_state = "Face Hidden / Occluded"
        elif sleepiness_score >= 0.60 or face.eyes_closed_duration_s >= 0.85:
            raw_state = "Drowsy / Very Sleepy"
        elif sleepiness_score >= 0.34 or face.yawn_active:
            raw_state = "Tired / Mild Sleepiness"
        elif face.tongue_activity >= 0.50:
            raw_state = "Oral / Tongue Protrusion Pose"
        elif is_exaggerated:
            if face.aus["AU12"] >= 0.48:
                raw_state = "Exaggerated / Open Joy"
            elif (face.aus["AU1"] + face.aus["AU2"] + face.aus["AU5"]) >= 0.55 and face.aus["AU26"] >= 0.25:
                raw_state = "Exaggerated Surprise / Shock"
            elif (face.aus["AU9"] + face.aus["AU10"]) >= 0.40:
                raw_state = "Exaggerated Disgust / Grimace"
            elif face.aus["AU4"] >= 0.30 and (face.aus["AU7"] >= 0.20 or face.aus["AU23"] >= 0.20 or face.aus["AU24"] >= 0.20):
                raw_state = "Exaggerated Anger / Scowl"
            elif face.aus["AU15"] >= 0.25:
                raw_state = "Exaggerated Sadness / Frown"
            else:
                raw_state = "Exaggerated / Weird Facial Pose"
        elif face.head_motion > 0.05 and not rppg_valid and not has_recent_speech:
            raw_state = "High Motion / Tracking Noisy"
        elif suppression_mismatch >= 0.55:
            raw_state = (
                "Concealed Tension (Face+Pulse+Voice)"
                if has_recent_speech
                else "Suppressed Arousal / Concealed Tension"
            )
        elif z_of("AU12") >= 1.5 and valence_tendency >= 0.18:
            if (phys_arousal >= 0.55 or vocal_tension >= 0.58) and z_of("AU6") < 1.2:
                raw_state = "Masked Smile / Elevated Tension"
            else:
                raw_state = "Engaged / Positive (Subtle)"
        elif cognitive_load >= 0.52 and valence_tendency > -0.35:
            raw_state = "Focused / High Cognitive Load"
        elif arousal_score >= 0.55 and valence_tendency <= -0.18:
            raw_state = "Elevated Arousal / Tension"
        elif arousal_score >= 0.45:
            raw_state = "Mild Physiological / Vocal Arousal"
        else:
            raw_state = "Calm / Baseline Neutral"

        # Apply temporal state hysteresis + discrete dwell gate to avoid frame-by-frame flickering
        if self.state_hold_seconds <= 0.0 or self._stable_state is None or raw_state == "Face Hidden / Occluded":
            time_gated_state = raw_state
            self._stable_state = raw_state
            self._candidate_state = None
        elif raw_state == self._stable_state:
            time_gated_state = self._stable_state
            self._candidate_state = None
        else:
            if self._candidate_state != raw_state:
                self._candidate_state = raw_state
                self._candidate_since = face.timestamp
            if (face.timestamp - self._candidate_since) >= self.state_hold_seconds:
                self._stable_state = raw_state
                self._candidate_state = None
            time_gated_state = self._stable_state

        state_label = self._dwell.update(
            time_gated_state,
            immediate=(raw_state == "Face Hidden / Occluded"),
        )

        top_z = {
            AU_NAMES[i]: round(float(np.clip(z_raw[i], -99.9, 99.9)), 2)
            for i in np.argsort(-np.abs(z_raw))[:5]
        }

        # Calibrated softmax probability distribution over affect states
        raw_logits = np.array(
            [
                max(0.0, 1.6 - 1.5 * arousal_score - 1.4 * suppression_mismatch - 1.2 * sleepiness_score),  # calm_neutral
                max(0.0, 0.8 * max(0.0, valence_tendency) + 0.55 * min(1.0, positive_subtle / 2.2)),       # subtle_positive
                max(0.0, 1.5 * cognitive_load - 0.5 * sleepiness_score),                                 # focused_cognitive_load
                max(0.0, 1.8 * suppression_mismatch + 0.4 * arousal_score - 0.3),                      # suppressed_stress
                max(0.0, 1.4 * arousal_score + 0.9 * max(0.0, -valence_tendency) - 0.8 * suppression_mismatch),  # unmasked_tension
                max(0.0, 2.0 * sleepiness_score),                                                        # drowsy_fatigued
            ],
            dtype=np.float64,
        )
        gamma = max(1e-3, float(self.cfg.softmax_temperature))
        exps = np.exp((raw_logits - np.max(raw_logits)) * gamma)
        probs = exps / max(float(np.sum(exps)), 1e-8)
        state_probs = {
            name: round(float(p), 4)
            for name, p in zip(STATE_PROB_NAMES, probs)
        }
        hmm_probs = self._hmm.step(state_probs)
        pred_entropy = round(normalized_predictive_entropy(state_probs), 4)
        conf_set = (
            self.conformal_predictor.predict_set(state_probs)
            if (self.conformal_predictor is not None and self.conformal_predictor.fitted)
            else ()
        )

        return AffectEstimate(
            timestamp=face.timestamp,
            state_label=state_label,
            arousal_score=arousal_score,
            valence_tendency=valence_tendency,
            suppression_mismatch_index=suppression_mismatch,
            cognitive_load_score=cognitive_load,
            confidence=confidence,
            hr_bpm=hr_bpm,
            hr_delta_bpm=hr_delta,
            rmssd_ms=rmssd_ms,
            hrv_ratio=hrv_ratio,
            top_au_zscores=top_z,
            sleepiness_score=sleepiness_score,
            vocal_tension_score=vocal_tension,
            pitch_hz=pitch_hz,
            pitch_shift_semitones=pitch_shift_st,
            is_speech=is_speech_now,
            audio_source_label=audio_src_label,
            rppg_stale=rppg_stale,
            occluded=(not face_visible or occluded),
            spoof_suspected=spoof_suspected,
            spoof_reason=spoof_reason,
            tongue_activity=face.tongue_activity,
            evidence_cues=tuple(cues),
            state_probabilities=state_probs,
            age_estimate=deepface_age,
            gender_label=deepface_gender,
            gender_confidence=deepface_gender_conf,
            antispoof_is_real=antispoof_is_real,
            antispoof_score=antispoof_score,
            profile_id=profile_id,
            hmm_state_probabilities=hmm_probs,
            predictive_entropy=pred_entropy,
            conformal_set=conf_set,
        )
