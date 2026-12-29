"""Real-time webcam & video monitor combining subtle facial AUs, rPPG HR/HRV, and voice."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from nonchalant_affect.apps.performance import Governor
from nonchalant_affect.apps.activity import actions, headline
from nonchalant_affect.apps.session_review import SessionReview
from nonchalant_affect.apps.insights import guidance
import json
import math
from pathlib import Path
import time
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from nonchalant_affect.audio.capture import MicrophoneStreamer, load_wav_mono
from nonchalant_affect.audio.features import SubtleVocalAnalyzer, VocalMetrics
from nonchalant_affect.config import DeepFaceConfig, PipelineConfig, SystemOneConfig
from nonchalant_affect.decision.kev_client import (
    AsyncKevMonitor,
    KevDecisionResult,
    format_window_state,
)
from nonchalant_affect.face.action_units import (
    AU_NAMES,
    FacialDynamicsSample,
    SubtleFacialTracker,
)
from nonchalant_affect.face.deepface_engine import (
    AsyncDeepFaceMonitor,
    DeepFaceAnalysisResult,
    DeepFaceAnalyzer,
)
from nonchalant_affect.face.landmarker import FaceObservation, FacialDetector
from nonchalant_affect.face.magnification import TemporalMotionMagnifier
from nonchalant_affect.fusion.baseline import BaselineCalibrator, SubjectBaseline
from nonchalant_affect.fusion.inference import AffectEstimate, MultimodalAffectFuser
from nonchalant_affect.fusion.profiles import SubjectProfileStore
from nonchalant_affect.rppg.hrv import HRVMetrics, extract_hrv_metrics
from nonchalant_affect.rppg.kalman import KalmanHRState, ScalarKalmanHRTracker
from nonchalant_affect.rppg.roi import ROISample, combine_weighted_roi_rgb, extract_facial_rois
from nonchalant_affect.rppg.signal import PulseWaveResult, compute_pulse_wave


@dataclass(slots=True)
class FrameStepOutput:
    """Complete output of processing a single video frame."""

    timestamp: float
    face_obs: FaceObservation
    roi: ROISample
    face_dynamics: FacialDynamicsSample
    pulse: Optional[PulseWaveResult]
    hrv: Optional[HRVMetrics]
    vocal: Optional[VocalMetrics]
    estimate: AffectEstimate
    calibration_progress: float
    is_calibrated: bool
    deepface: Optional[DeepFaceAnalysisResult] = None


class AffectPipelineSession:
    """Stateful real-time or offline trimodal processor (Face + rPPG + Voice)."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        detector: FacialDetector | None = None,
        rppg_eval_interval_s: float = 0.5,
    ) -> None:
        self.cfg = config or PipelineConfig()
        self.detector = detector
        self.tracker = SubtleFacialTracker(self.cfg.face)
        self.calibrator = BaselineCalibrator(self.cfg.calibration)
        self.fuser = MultimodalAffectFuser(
            self.cfg.fusion,
            exaggerated_expr_threshold=self.cfg.face.exaggerated_expr_threshold,
            state_hold_seconds=0.45,
        )
        self.baseline = SubjectBaseline.uncalibrated()
        self.rppg_eval_interval_s = float(rppg_eval_interval_s)

        self._rppg_times: Deque[float] = deque()
        self._left_rgb: Deque[np.ndarray] = deque()
        self._right_rgb: Deque[np.ndarray] = deque()
        self._forehead_rgb: Deque[np.ndarray] = deque()
        self._bg_rgb: Deque[np.ndarray] = deque()
        self._left_q: Deque[float] = deque()
        self._right_q: Deque[float] = deque()
        self._forehead_q: Deque[float] = deque()
        self._expr_act: Deque[float] = deque()
        self._speech_act: Deque[float] = deque()
        self._liveness_hist: Deque[Tuple[float, np.ndarray, float]] = deque()

        self.hrv_interval_s = 5.0
        self._last_hrv_t = -1e9
        self._long_hrv = None
        self._last_rppg_eval_t: float = -1e9
        self._latest_pulse: Optional[PulseWaveResult] = None
        self._latest_hrv: Optional[HRVMetrics] = None
        self._hr_kalman = ScalarKalmanHRTracker(
            process_std_bpm=self.cfg.rppg.kalman_process_std_bpm,
            meas_std_bpm=self.cfg.rppg.kalman_meas_std_bpm,
            chi2_alpha=self.cfg.rppg.kalman_chi2_alpha,
        )
        self._latest_kalman: Optional[KalmanHRState] = None
        self._smoothed_hr_bpm: Optional[float] = None
        self._last_valid_hr_t: Optional[float] = None
        self._incoherent_streak: int = 0

    def recalibrate(self) -> None:
        """Restart neutral baseline calibration from the next incoming frame."""
        self.tracker = SubtleFacialTracker(self.cfg.face)
        self._trim_rppg_buffers(float("inf"))
        self._last_hrv_t = self._last_rppg_eval_t = -1e9
        self._latest_hrv = self._long_hrv = self._latest_pulse = None
        self.calibrator.reset()
        self.baseline = SubjectBaseline.uncalibrated()
        self.fuser.reset()
        self._hr_kalman.reset()
        self._latest_kalman = None
        self._smoothed_hr_bpm = None
        self._last_valid_hr_t = None
        self._incoherent_streak = 0
        self._liveness_hist.clear()

    def load_saved_baseline(
        self,
        saved: SubjectBaseline,
        profile_id: str | None = None,
    ) -> None:
        """Restore a persisted user SubjectBaseline immediately (skipping 20s wait)."""
        restored = SubjectBaseline.from_dict(saved.to_dict())
        restored.calibrated = True
        if profile_id is not None:
            restored.profile_id = profile_id
        self.baseline = restored
        self.fuser.reset()

    def _trim_rppg_buffers(self, now: float) -> None:
        max_len_s = max(self.cfg.rppg.hrv_window_seconds, self.cfg.rppg.window_seconds)
        while self._rppg_times and (now - self._rppg_times[0]) > max_len_s:
            self._rppg_times.popleft()
            self._left_rgb.popleft()
            self._right_rgb.popleft()
            self._forehead_rgb.popleft()
            self._bg_rgb.popleft()
            self._left_q.popleft()
            self._right_q.popleft()
            self._forehead_q.popleft()
            self._expr_act.popleft()
            self._speech_act.popleft()

    def _compute_combined_rgb(
        self, start_idx: int = 0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        times = np.asarray(list(self._rppg_times)[start_idx:], dtype=np.float64)
        l_seq = np.stack(list(self._left_rgb)[start_idx:], axis=0)
        r_seq = np.stack(list(self._right_rgb)[start_idx:], axis=0)
        f_seq = np.stack(list(self._forehead_rgb)[start_idx:], axis=0)
        bg_seq = np.stack(list(self._bg_rgb)[start_idx:], axis=0)
        lq = np.asarray(list(self._left_q)[start_idx:], dtype=np.float64)
        rq = np.asarray(list(self._right_q)[start_idx:], dtype=np.float64)
        fq = np.asarray(list(self._forehead_q)[start_idx:], dtype=np.float64)
        combined_rgb = combine_weighted_roi_rgb(
            l_seq,
            r_seq,
            f_seq,
            lq,
            rq,
            fq,
            base_weights=(
                self.cfg.rppg.left_cheek_weight,
                self.cfg.rppg.right_cheek_weight,
                self.cfg.rppg.forehead_weight,
            ),
            expression_activity=np.asarray(list(self._expr_act)[start_idx:], dtype=np.float64),
            expression_threshold=self.cfg.rppg.expression_gate_threshold,
            speaking_activity=np.asarray(list(self._speech_act)[start_idx:], dtype=np.float64),
            max_jump_rgb=self.cfg.rppg.max_roi_jump_rgb,
        )
        cheek_denom = np.where((lq + rq) > 1e-6, lq + rq, 1.0)
        cheek_seq = (l_seq * lq[:, None] + r_seq * rq[:, None]) / cheek_denom[:, None]
        no_cheek = (lq + rq) <= 1e-6
        if np.any(no_cheek):
            cheek_seq[no_cheek] = 0.5 * (l_seq[no_cheek] + r_seq[no_cheek])
        return times, combined_rgb, f_seq, cheek_seq, bg_seq

    def step_frame(
        self,
        frame_rgb: np.ndarray,
        timestamp_s: float,
        face_obs: FaceObservation | None = None,
        vocal: VocalMetrics | None = None,
        deepface: DeepFaceAnalysisResult | None = None,
    ) -> FrameStepOutput:
        """Process one RGB frame (+ optional VocalMetrics) and update trimodal state."""
        if face_obs is None:
            if self.detector is None:
                raise RuntimeError("No FacialDetector configured and no face_obs supplied.")
            face_obs = self.detector.detect(frame_rgb, timestamp_s)

        if self._rppg_times and timestamp_s - self._rppg_times[-1] > 1.0:
            # Do not interpolate through dropouts or recycle a previous pulse.
            self._trim_rppg_buffers(float("inf"))
            self._latest_hrv = self._long_hrv = self._latest_pulse = None
            self._last_valid_hr_t = self._smoothed_hr_bpm = None
            self._hr_kalman.reset()
            self._last_hrv_t = self._last_rppg_eval_t = -1e9

        face_dyn = self.tracker.update(
            timestamp=timestamp_s,
            blendshapes=face_obs.blendshapes,
            landmarks_xy=face_obs.landmarks_xy,
            blink_left_base=self.baseline.blink_left_mean if self.baseline.calibrated else None,
            blink_right_base=self.baseline.blink_right_mean if self.baseline.calibrated else None,
            frame_rgb=frame_rgb,
        )

        roi = extract_facial_rois(
            frame_rgb,
            landmarks_xy=face_obs.landmarks_xy if face_obs.detected else None,
            bbox_xywh=face_obs.bbox_xywh if face_obs.detected else None,
        )

        is_speaking_now = 1.0 if (vocal is not None and vocal.is_self_speech) else 0.0

        # Gate hidden/occluded faces, high head motion, and exaggerated weird faces before rPPG buffer
        if (
            face_obs.detected
            and not roi.occluded
            and face_dyn.head_motion <= self.cfg.rppg.motion_gate_threshold * 3.0
            and face_dyn.expression_activity < 0.45
        ):
            self._rppg_times.append(timestamp_s)
            self._left_rgb.append(roi.left_cheek_rgb)
            self._right_rgb.append(roi.right_cheek_rgb)
            self._forehead_rgb.append(roi.forehead_rgb)
            self._bg_rgb.append(roi.bg_rgb)
            self._left_q.append(roi.left_cheek_quality)
            self._right_q.append(roi.right_cheek_quality)
            self._forehead_q.append(roi.forehead_quality)
            self._expr_act.append(face_dyn.expression_activity)
            self._speech_act.append(is_speaking_now)
            self._trim_rppg_buffers(timestamp_s)

        # Periodically recompute responsive HR (short window) & HRV (longer window)
        buf_duration = (
            (self._rppg_times[-1] - self._rppg_times[0]) if len(self._rppg_times) >= 2 else 0.0
        )
        if (
            buf_duration >= self.cfg.rppg.min_seconds_for_hr
            and self._rppg_times[-1] == timestamp_s
            and (timestamp_s - self._last_rppg_eval_t) >= self.rppg_eval_interval_s
        ):
            prev_eval_t = self._last_rppg_eval_t
            self._last_rppg_eval_t = timestamp_s

            hr_cutoff_t = timestamp_s - self.cfg.rppg.window_seconds
            hr_start_idx = 0
            for i, t_val in enumerate(self._rppg_times):
                if t_val >= hr_cutoff_t:
                    hr_start_idx = i
                    break
            if len(self._rppg_times) - hr_start_idx < 16:
                hr_start_idx = 0

            hr_times, hr_rgb, f_seq, c_seq, bg_seq = self._compute_combined_rgb(hr_start_idx)
            self._latest_pulse = compute_pulse_wave(
                hr_times,
                hr_rgb,
                config=self.cfg.rppg,
                forehead_rgb_seq=f_seq,
                cheek_rgb_seq=c_seq,
                bg_rgb_seq=bg_seq,
            )

            # Short-window measurements drive Kalman updates, never the cached long pulse.
            pulse = self._latest_pulse
            cfg = self.cfg.rppg
            short = extract_hrv_metrics(
                pulse.waveform, pulse.sample_rate_hz, pulse.bpm_fft, pulse.snr_db,
                min_snr_db=cfg.min_snr_db, min_hrv_snr_db=cfg.min_hrv_snr_db,
                min_duration_for_hrv_s=float("inf"),
            )
            if not pulse.liveness_ok or not short.is_valid:
                self._long_hrv = None
            elif buf_duration >= cfg.min_seconds_for_hrv and timestamp_s - self._last_hrv_t >= self.hrv_interval_s:
                self._last_hrv_t = timestamp_s
                long = pulse
                if hr_start_idx:
                    times, rgb, forehead, cheek, bg = self._compute_combined_rgb()
                    long = compute_pulse_wave(
                        times, rgb, config=cfg, forehead_rgb_seq=forehead,
                        cheek_rgb_seq=cheek, bg_rgb_seq=bg,
                    )
                self._long_hrv = extract_hrv_metrics(
                    long.waveform, long.sample_rate_hz, long.bpm_fft, long.snr_db,
                    min_snr_db=cfg.min_snr_db, min_hrv_snr_db=cfg.min_hrv_snr_db,
                    min_duration_for_hrv_s=cfg.min_seconds_for_hrv,
                ) if long.liveness_ok else None
            cached = self._long_hrv
            if cached and cached.is_valid and timestamp_s - self._last_hrv_t <= self.hrv_interval_s:
                short = replace(short, rmssd_ms=cached.rmssd_ms, sdnn_ms=cached.sdnn_ms,
                                pnn50=cached.pnn50, lf_hf_ratio=cached.lf_hf_ratio)
            self._latest_hrv = short

            if not self._latest_pulse.liveness_ok:
                self._latest_hrv.is_valid = False
                if self._latest_pulse.liveness_reason == "incoherent_roi_signals":
                    self._incoherent_streak += 1
                else:
                    self._incoherent_streak = 0
            else:
                self._incoherent_streak = 0

            # Scalar Kalman HR tracking with chi-squared innovation gating (Section 6.3)
            if self._latest_hrv is not None and self._latest_hrv.is_valid and self._latest_pulse.liveness_ok:
                live_bpm = (
                    self._latest_hrv.bpm_ibi
                    if self._latest_hrv.bpm_ibi is not None
                    else self._latest_hrv.bpm_fft
                )
                if live_bpm is not None and 42.0 <= live_bpm <= 165.0:
                    dt_eval = max(0.25, timestamp_s - prev_eval_t) if prev_eval_t > -1e6 else self.rppg_eval_interval_s
                    kf_state = self._hr_kalman.update(
                        live_bpm,
                        dt_s=dt_eval,
                        snr_db=self._latest_hrv.snr_db,
                    )
                    self._latest_kalman = kf_state
                    self._smoothed_hr_bpm = kf_state.bpm
                    if kf_state.accepted:
                        self._last_valid_hr_t = timestamp_s

        # Only suppress rPPG updates on genuine strong common-mode screen/lamp flicker; never block facial state
        flicker_blocked = bool(
            self._latest_pulse is not None
            and not self._latest_pulse.liveness_ok
            and self._latest_pulse.liveness_reason == "common_mode_screen_or_light_flicker"
        )

        rppg_stale = False
        held_hr = None if flicker_blocked else self._smoothed_hr_bpm
        if not flicker_blocked and self._latest_hrv is not None and not self._latest_hrv.is_valid:
            if self._last_valid_hr_t is not None and (timestamp_s - self._last_valid_hr_t) <= 12.0:
                rppg_stale = True
            else:
                held_hr = None

        # Calibration vs live inference
        if not self.baseline.calibrated and face_obs.detected and not roi.occluded:
            # A strong pose is valid facial activity, but not a resting-baseline sample.
            if face_dyn.expression_activity < 0.45 and not face_dyn.yawn_active:
                self.calibrator.add_sample(face_dyn, self._latest_hrv)
            if self.calibrator.is_ready(timestamp_s):
                self.baseline = self.calibrator.build_baseline()

        self.calibrator.add_vocal_sample(vocal, self.baseline)

        if deepface is not None and deepface.ready:
            if deepface.age is not None:
                self.baseline.age_estimate = deepface.age
            if deepface.gender is not None:
                self.baseline.gender_label = deepface.gender
            if deepface.matched_profile_id is not None:
                self.baseline.profile_id = deepface.matched_profile_id

        estimate = self.fuser.update(
            face_dyn,
            self._latest_hrv,
            self.baseline,
            vocal=vocal,
            held_hr_bpm=held_hr,
            rppg_stale=rppg_stale,
            face_visible=face_obs.detected,
            occluded=roi.occluded,
            glare_detected=roi.glare_detected,
            spoof_suspected=flicker_blocked,
            spoof_reason=("screen_or_lamp_flicker" if flicker_blocked else ""),
            deepface_age=(deepface.age if deepface is not None else None),
            deepface_gender=(deepface.gender if deepface is not None else None),
            deepface_gender_conf=(deepface.gender_confidence if deepface is not None else None),
            antispoof_is_real=(deepface.antispoof_is_real if deepface is not None else None),
            antispoof_score=(deepface.antispoof_score if deepface is not None else None),
            profile_id=(
                (deepface.matched_profile_id if deepface is not None else None)
                or self.baseline.profile_id
            ),
        )

        # Feedback is kept separate from the measured baseline.
        return FrameStepOutput(
            timestamp=timestamp_s,
            face_obs=face_obs,
            roi=roi,
            face_dynamics=face_dyn,
            pulse=self._latest_pulse,
            hrv=self._latest_hrv,
            vocal=vocal,
            estimate=estimate,
            calibration_progress=1.0 if self.baseline.calibrated else self.calibrator.progress(timestamp_s),
            is_calibrated=self.baseline.calibrated,
            deepface=deepface,
        )


def draw_hud_overlay(
    frame_bgr: np.ndarray,
    step: FrameStepOutput,
    mic_label: str | None = None,
    gpu_note: str | None = None,
    kev_result: KevDecisionResult | None = None,
    fps_est: float | None = None,
) -> np.ndarray:
    """Render ROI outlines, rPPG pulse trace, vocal acoustics, AU deltas, and affect HUD."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    roi_colors = {
        "forehead": (255, 200, 50),
        "left_cheek": (80, 220, 120),
        "right_cheek": (80, 220, 120),
    }
    for name, poly in step.roi.polygons.items():
        if len(poly) >= 3:
            cv2.polylines(canvas, [poly], True, roi_colors.get(name, (200, 200, 200)), 1)

    panel_w = min(430, max(320, w // 3 + 55))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (panel_w, min(h - 10, 565)), (20, 22, 28), -1)
    cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0.0, canvas)

    est = step.estimate
    y = 31
    activity = headline(step).replace("·", "/").split("•")[0]
    cv2.putText(canvas, activity[:42], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (160, 255, 190), 1)
    y += 23
    if not step.is_calibrated:
        pct = int(round(step.calibration_progress * 100))
        cv2.putText(canvas, f"LEARNING BASELINE: {pct}%", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 215, 255), 2)
    else:
        if est.occluded:
            color = (0, 165, 255)
        elif est.sleepiness_score >= 0.55:
            color = (255, 175, 90)
        elif est.suppression_mismatch_index >= 0.5:
            color = (60, 130, 255)
        else:
            color = (90, 235, 130)
        cv2.putText(canvas, est.state_label[:35], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)

    y += 26
    if est.hr_bpm is not None:
        stale_tag = " [hold]" if est.rppg_stale else ""
        delta_str = f" ({est.hr_delta_bpm:+.1f})" if est.hr_delta_bpm is not None else ""
        hr_str = f"{est.hr_bpm:.1f} BPM{delta_str}{stale_tag}"
    else:
        hr_str = "warming up..."
    cv2.putText(canvas, f"Pulse: {hr_str}", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1)

    y += 21
    rmssd_str = f"{est.rmssd_ms:.1f} ms" if est.rmssd_ms is not None else "--"
    snr_str = f"{step.hrv.snr_db:.1f} dB" if step.hrv is not None else "--"
    if step.pulse is not None:
        sqi_val = step.pulse.sqi
        sqi_tag = "Good" if sqi_val >= 0.55 else ("Fair" if sqi_val >= 0.35 else "Low")
        sqi_str = f"{sqi_val:.2f}({sqi_tag})"
    else:
        sqi_str = "--"
    fps_part = f" | {fps_est:.0f}fps" if fps_est is not None and fps_est > 0 else ""
    cv2.putText(canvas, f"RMSSD: {rmssd_str} | SNR: {snr_str} | SQI: {sqi_str}{fps_part}", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (200, 210, 220), 1)

    y += 21
    if step.vocal is not None:
        src = step.vocal.audio_source_label
        if src == "self_speech":
            f0_s = f"{step.vocal.pitch_hz:.0f}Hz" if step.vocal.pitch_hz else "--"
            st_s = f" ({est.pitch_shift_semitones:+.1f}st)" if est.pitch_shift_semitones is not None else ""
            v_line = f"Voice: YOU SPEAKING {f0_s}{st_s}"
            v_col = (120, 240, 170)
            mic_col = (90, 240, 140)
        elif src == "surround_voice":
            v_line = "Voice: SURROUND NOISE (ignored)"
            v_col = (0, 200, 255)
            mic_col = (0, 185, 255)
        elif src == "audio_only":
            v_line = "Voice: AUDIO ONLY (face hidden)"
            v_col = (190, 210, 240)
            mic_col = (160, 200, 255)
        else:
            mic_short = (mic_label[:22] if mic_label else "mic listening")
            v_line = f"Voice: silent [{mic_short}]"
            v_col = (160, 175, 190)
            mic_col = (110, 140, 170)
        cv2.putText(canvas, v_line[:45], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, v_col, 1)
        y += 16
        cv2.putText(canvas, "Mic Level", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (195, 205, 215), 1)
        m_x0, m_x1 = 158, panel_w - 20
        cv2.rectangle(canvas, (m_x0, y - 9), (m_x1, y + 1), (55, 60, 70), -1)
        m_fill = int((m_x1 - m_x0) * np.clip(step.vocal.mic_level_norm, 0.0, 1.0))
        cv2.rectangle(canvas, (m_x0, y - 9), (m_x0 + m_fill, y + 1), mic_col, -1)
    else:
        cv2.putText(canvas, "Voice: off / no mic detected", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 135, 145), 1)
        y += 16

    y += 23
    for label, val, col in (
        ("Arousal", est.arousal_score, (70, 185, 255)),
        ("Suppression", est.suppression_mismatch_index, (80, 95, 255)),
        ("Cog Load", est.cognitive_load_score, (255, 195, 70)),
        ("Sleepiness", est.sleepiness_score, (255, 160, 80)),
        ("Vocal Tens", est.vocal_tension_score, (220, 130, 255)),
    ):
        cv2.putText(canvas, f"{label:11s} {val:4.2f}", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 220, 220), 1)
        bar_x0, bar_x1 = 158, panel_w - 20
        cv2.rectangle(canvas, (bar_x0, y - 10), (bar_x1, y + 2), (60, 65, 75), -1)
        fill_w = int((bar_x1 - bar_x0) * np.clip(val, 0.0, 1.0))
        cv2.rectangle(canvas, (bar_x0, y - 10), (bar_x0 + fill_w, y + 2), col, -1)
        y += 21

    y += 5
    cv2.putText(
        canvas,
        f"Blink/m: {step.face_dynamics.blink_rate_per_min:.0f} | Asym: {step.face_dynamics.asymmetry_index:.2f} | Tongue: {step.face_dynamics.tongue_activity:.2f}",
        (22, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (190, 200, 210),
        1,
    )

    if est.state_probabilities:
        y += 17
        top2 = sorted(est.state_probabilities.items(), key=lambda kv: kv[1], reverse=True)[:2]
        p_txt = " | ".join(f"{k.replace('_', ' ')} {v*100:.0f}%" for k, v in top2)
        cv2.putText(canvas, f"Prob: {p_txt}"[:48], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (175, 225, 245), 1)

    if step.deepface is not None or est.age_estimate is not None or est.gender_label is not None:
        y += 17
        if est.gender_label or est.age_estimate is not None:
            g_str = f"{est.gender_label} ({(est.gender_confidence or 0)*100:.0f}%)" if est.gender_label else "Gender --"
            a_str = f"Age ~{est.age_estimate:.0f}" if est.age_estimate is not None else "Age --"
            id_str = est.profile_id or "new"
            demo_line = f"Demo: {g_str} | {a_str} | ID:{id_str}"
            d_col = (225, 215, 255)
        elif step.deepface is not None and step.deepface.error:
            demo_line = f"DeepFace: {step.deepface.error[:36]}"
            d_col = (140, 165, 200)
        else:
            demo_line = "DeepFace: warming GPU models..."
            d_col = (170, 185, 200)
        cv2.putText(canvas, demo_line[:48], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, d_col, 1)

        if est.antispoof_is_real is not None:
            y += 16
            dev_tag = step.deepface.device if step.deepface is not None else "gpu"
            if est.antispoof_is_real:
                lv_line = f"Liveness: REAL ({est.antispoof_score or 0.0:.2f}) [{dev_tag}]"
                lv_col = (120, 235, 165)
            else:
                lv_line = f"Liveness: SPOOF ALERT ({est.antispoof_score or 0.0:.2f}) [{dev_tag}]"
                lv_col = (60, 110, 255)
            cv2.putText(canvas, lv_line[:48], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.37, lv_col, 1)

    if gpu_note:
        y += 17
        cv2.putText(canvas, gpu_note[:44], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (130, 240, 220), 1)

    if kev_result is not None:
        y += 17
        if kev_result.ok:
            st = kev_result.choices.get("affect_state", "--")
            st_p = kev_result.choice_probs.get("affect_state", {}).get(st, 0.0)
            p_ten = kev_result.nouls.get("concealed_tension", 0.0)
            p_brk = kev_result.nouls.get("needs_break_fatigue", 0.0)
            k_line = f"Kev: {st}({st_p:.2f}) T:{p_ten:.2f} Brk:{p_brk:.2f}"
            k_col = (140, 245, 255)
        else:
            k_line = "Kev: offline (waiting for /v1/systemone)"
            k_col = (140, 145, 160)
        cv2.putText(canvas, k_line[:45], (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, k_col, 1)

    y += 20
    cv2.putText(canvas, "Top Subtle AUs (z vs baseline):", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (170, 220, 255), 1)
    y += 16
    for au_name, z_val in list(est.top_au_zscores.items())[:4]:
        cv2.putText(canvas, f"  {au_name}: {z_val:+.2f} sd", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (225, 225, 225), 1)
        y += 15

    if est.evidence_cues:
        y += 5
        for cue in est.evidence_cues[:3]:
            cv2.putText(canvas, f"* {cue[:42]}", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140, 235, 200), 1)
            y += 14

    if step.pulse is not None and len(step.pulse.waveform) >= 8:
        bw, bh = min(280, w // 3), 80
        bx0, by0 = w - bw - 12, h - bh - 12
        cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), (20, 22, 28), -1)
        cv2.rectangle(canvas, (bx0, by0), (bx0 + bw, by0 + bh), (80, 90, 105), 1)
        wave = step.pulse.waveform[-min(len(step.pulse.waveform), 180) :]
        w_min, w_max = float(np.min(wave)), float(np.max(wave))
        span = max(w_max - w_min, 1e-6)
        xs = np.linspace(bx0 + 6, bx0 + bw - 6, len(wave)).astype(np.int32)
        ys = (by0 + bh - 8 - ((wave - w_min) / span) * (bh - 18)).astype(np.int32)
        pts = np.column_stack([xs, ys]).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, (90, 240, 140), 1)
        cv2.putText(canvas, f"rPPG ({step.pulse.method_used})", (bx0 + 6, by0 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 190), 1)

    return canvas


def _vocal_to_feature_vec(vocal: Optional[VocalMetrics], baseline: SubjectBaseline) -> np.ndarray:
    if vocal is None:
        return np.zeros(10, dtype=np.float32)
    speech_active = 1.0 if vocal.is_self_speech else 0.0
    if vocal.pitch_hz is not None and baseline.pitch_hz_mean is not None and baseline.pitch_hz_mean > 20.0:
        pitch_st = float(np.clip(12.0 * math.log2(max(vocal.pitch_hz, 20.0) / baseline.pitch_hz_mean) / 4.0, -1.0, 1.0))
    else:
        pitch_st = 0.0
    jitter_norm = float(np.clip((vocal.jitter_pct or 0.0) / 5.0, 0.0, 1.0))
    shimmer_norm = float(np.clip((vocal.shimmer_pct or 0.0) / 10.0, 0.0, 1.0))
    hnr_norm = float(np.clip((vocal.hnr_db or 12.0) / 25.0, 0.0, 1.0))

    mfcc_dev_norm = 0.0
    if vocal.mfcc and baseline.mfcc_mean is not None and baseline.mfcc_std is not None:
        cur_m = np.asarray(vocal.mfcc[: len(baseline.mfcc_mean)], dtype=np.float64)
        base_m = baseline.mfcc_mean[: len(cur_m)]
        std_m = np.maximum(baseline.mfcc_std[: len(cur_m)], 1.5)
        if len(cur_m) > 0:
            mfcc_dev_norm = float(np.clip(np.mean(np.abs(cur_m - base_m) / std_m) / 3.0, 0.0, 1.0))

    mfcc_delta_norm = float(np.clip(getattr(vocal, "mfcc_delta_norm", 0.0), 0.0, 1.0))
    tilt_db = getattr(vocal, "spectral_tilt_db", None)
    if tilt_db is not None and baseline.spectral_tilt_db_mean is not None:
        spectral_tilt_norm = float(np.clip((tilt_db - baseline.spectral_tilt_db_mean) / 10.0, -1.0, 1.0))
    elif tilt_db is not None:
        spectral_tilt_norm = float(np.clip((tilt_db + 12.0) / 16.0, -1.0, 1.0))
    else:
        spectral_tilt_norm = 0.0

    if vocal.spectral_centroid_hz > 10.0 and baseline.spectral_centroid_mean is not None:
        centroid_dev = float(
            np.clip(
                (vocal.spectral_centroid_hz - baseline.spectral_centroid_mean)
                / max(baseline.spectral_centroid_mean * 0.45, 200.0),
                -1.0,
                1.0,
            )
        )
    else:
        centroid_dev = float(np.clip(vocal.spectral_centroid_hz / 4000.0, 0.0, 1.0))

    return np.array(
        [
            speech_active,
            pitch_st,
            jitter_norm,
            shimmer_norm,
            hnr_norm,
            float(vocal.pause_ratio),
            mfcc_dev_norm,
            mfcc_delta_norm,
            spectral_tilt_norm,
            centroid_dev,
        ],
        dtype=np.float32,
    )


def step_to_feature_vectors(
    step: FrameStepOutput,
    baseline: SubjectBaseline,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert a ``FrameStepOutput`` into aligned ``(visual[20], phys[6], audio[10])`` vectors."""
    z_au = baseline.au_z_scores(step.face_dynamics.au_vector)
    vis_feat = np.concatenate(
        [
            z_au,
            [
                step.face_dynamics.asymmetry_index,
                step.face_dynamics.gaze_aversion_score,
                (step.face_dynamics.blink_rate_per_min - baseline.blink_rate_mean) / 15.0,
            ],
        ]
    ).astype(np.float32)

    hr_delta_norm = (
        (step.estimate.hr_delta_bpm / 15.0)
        if step.estimate.hr_delta_bpm is not None
        else 0.0
    )
    rmssd_ratio = (
        step.estimate.hrv_ratio if step.estimate.hrv_ratio is not None else 1.0
    )
    sdnn_ratio = (
        (step.hrv.sdnn_ms / baseline.sdnn_ms_mean)
        if (step.hrv is not None and step.hrv.sdnn_ms is not None and baseline.sdnn_ms_mean)
        else 1.0
    )
    snr_norm = (
        float(np.clip((step.hrv.snr_db + 5.0) / 15.0, 0.0, 1.0))
        if step.hrv is not None
        else 0.0
    )
    bvp_std = (
        float(np.std(step.pulse.waveform[-30:]))
        if (step.pulse is not None and len(step.pulse.waveform) > 2)
        else 0.0
    )
    lf_hf_norm = (
        float(np.clip(step.hrv.lf_hf_ratio / 4.0, 0.0, 1.0))
        if (step.hrv is not None and step.hrv.lf_hf_ratio is not None)
        else 0.25
    )
    phys_feat = np.array(
        [hr_delta_norm, rmssd_ratio, sdnn_ratio, snr_norm, bvp_std, lf_hf_norm],
        dtype=np.float32,
    )
    audio_feat = _vocal_to_feature_vec(step.vocal, baseline)
    return vis_feat, phys_feat, audio_feat


def extract_video_to_feature_arrays(
    video_path: str | Path,
    model_path: str | Path = "models/face_landmarker.task",
    backend: str = "auto",
    config: PipelineConfig | None = None,
    audio_wav_path: str | Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the pipeline over a video (+ optional WAV) and return ``(timestamps, vis, phys, audio)``."""
    cfg = config or PipelineConfig()
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and fps > 1.0 else 30.0

    audio_samples: Optional[np.ndarray] = None
    audio_sr = cfg.audio.sample_rate
    vocal_analyzer: Optional[SubtleVocalAnalyzer] = None
    if audio_wav_path is not None and Path(audio_wav_path).exists():
        audio_samples, audio_sr = load_wav_mono(audio_wav_path, target_sr=cfg.audio.sample_rate)
        vocal_analyzer = SubtleVocalAnalyzer(cfg.audio)

    timestamps: List[float] = []
    vis_rows: List[np.ndarray] = []
    phys_rows: List[np.ndarray] = []
    audio_rows: List[np.ndarray] = []

    with FacialDetector(model_path=model_path, backend=backend, running_mode="VIDEO") as det:
        session = AffectPipelineSession(config=cfg, detector=det)
        frame_idx = 0
        prev_sample_idx = 0
        latest_lip_motion: Optional[float] = None
        latest_face_visible: bool = False
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            ts = frame_idx / fps
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            vocal_now: Optional[VocalMetrics] = None
            if vocal_analyzer is not None and audio_samples is not None:
                cur_sample_idx = min(len(audio_samples), int(round((ts + 1.0 / fps) * audio_sr)))
                if cur_sample_idx > prev_sample_idx:
                    vocal_analyzer.push_chunk(audio_samples[prev_sample_idx:cur_sample_idx], timestamp_s=ts)
                prev_sample_idx = cur_sample_idx
                vocal_now = vocal_analyzer.analyze(
                    timestamp_s=ts,
                    lip_motion=latest_lip_motion,
                    face_visible=latest_face_visible,
                    lip_motion_threshold=cfg.face.lip_motion_threshold,
                )

            step = session.step_frame(frame_rgb, ts, vocal=vocal_now)
            latest_face_visible = step.face_obs.detected and not step.roi.occluded
            latest_lip_motion = step.face_dynamics.lip_motion if latest_face_visible else None

            vis_feat, phys_feat, audio_feat = step_to_feature_vectors(step, session.baseline)

            timestamps.append(ts)
            vis_rows.append(vis_feat)
            phys_rows.append(phys_feat)
            audio_rows.append(audio_feat)
            frame_idx += 1

    cap.release()
    if not vis_rows:
        return (
            np.empty(0, dtype=np.float64),
            np.empty((0, len(AU_NAMES) + 3), dtype=np.float32),
            np.empty((0, 6), dtype=np.float32),
            np.empty((0, 10), dtype=np.float32),
        )
    return (
        np.asarray(timestamps, dtype=np.float64),
        np.stack(vis_rows, axis=0),
        np.stack(phys_rows, axis=0),
        np.stack(audio_rows, axis=0),
    )


def run_live_monitor(
    source: str | int = 0,
    calibration_seconds: float = 20.0,
    method: str = "hybrid",
    backend: str = "auto",
    model_path: str | Path = "models/face_landmarker.task",
    export_jsonl: str | Path | None = None,
    headless: bool = False,
    magnify: bool = False,
    enable_audio: bool = False,
    audio_device: int | str | None = None,
    save_session: bool = False,
    session_dir: str | Path | None = None,
    fusion_ckpt: str | Path | None = None,
    lock_exposure: bool = False,
    kev_enabled: bool = False,
    kev_url: str = "http://127.0.0.1:8009",
    kev_model: str = "kev-latest",
    kev_api_key: str = "local",
    kev_interval_s: float = 3.0,
    deepface_enabled: bool = False,
    deepface_age_gender: bool = False,
    deepface_antispoof: bool = True,
    deepface_recognition: bool = False,
    deepface_device: str = "auto",
    profile_db_path: str | Path = "data/subject_profiles.dpapi",
    profile_name: str | None = None,
    auto_load_profile: bool = False,
    preset: str = "auto",
    desktop=None,
) -> None:
    """Launch live webcam/video monitor with zero-photo archiving, DeepFace, & optional GPU fusion."""
    governor = Governor(preset)
    review = SessionReview()
    if desktop is not None:
        desktop.review = review

    cfg = PipelineConfig()
    cfg.calibration.duration_seconds = float(calibration_seconds)
    cfg.rppg.method = method  # type: ignore[assignment]

    cap_src: int | str = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(cap_src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")

    is_file = not isinstance(cap_src, int)
    if not is_file:
        governor.configure(cap)
    if lock_exposure and not is_file:
        # Attempt disabling camera auto-exposure flicker (driver-dependent on Windows)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

    log_fh = None
    if export_jsonl is not None:
        log_path = Path(export_jsonl)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = log_path.open("w", encoding="utf-8")

    archiver = None
    recorded = False
    if save_session:
        from nonchalant_affect.apps.session_archive import SessionArchiver
        sdir = Path(session_dir) if session_dir else (Path("data/live_sessions") / f"session_{time.strftime('%Y%m%d_%H%M%S')}")
        archiver = SessionArchiver(sdir)

    # Optional trained PyTorch CUDA fusion model
    gpu_model = None
    gpu_device = None
    gpu_state_labels = None
    vis_ring: Deque[np.ndarray] = deque(maxlen=64)
    phys_ring: Deque[np.ndarray] = deque(maxlen=64)
    audio_ring: Deque[np.ndarray] = deque(maxlen=64)
    gpu_cached_kv = None
    gpu_last_ctx_sig = None
    gpu_note: Optional[str] = None
    if fusion_ckpt is not None and Path(fusion_ckpt).exists():
        import torch
        from nonchalant_affect.training.multimodal_model import NonchalantMultimodalNet

        gpu_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(fusion_ckpt, map_location=gpu_device, weights_only=True)
        gpu_model = NonchalantMultimodalNet(embed_dim=int(ckpt.get("embed_dim", 64))).to(gpu_device)
        gpu_model.load_state_dict(ckpt["model_state_dict"])
        gpu_model.eval()
        gpu_state_labels = ckpt.get("state_labels")
        gpu_note = f"NN ({gpu_device}): warming buffer"

    magnifier = TemporalMotionMagnifier() if magnify else None
    t0 = time.monotonic()
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_idx = 0
    fps_ema: Optional[float] = None
    prev_loop_t = time.perf_counter()

    mic: Optional[MicrophoneStreamer] = None
    if enable_audio and not is_file:
        mic = MicrophoneStreamer(config=cfg.audio, device=audio_device)
        if not mic.start(t0=t0):
            if desktop is not None:
                cap.release()
                raise RuntimeError("Microphone unavailable. Check permissions or disable it.")
            mic = None

    last_vocal_eval_t = -1e9
    latest_vocal: Optional[VocalMetrics] = None
    latest_lip_motion: float = 0.0
    latest_face_visible: bool = False
    latest_session: Optional[AffectPipelineSession] = None

    kev_cfg = SystemOneConfig(
        enabled=kev_enabled,
        base_url=kev_url,
        model=kev_model,
        api_key=kev_api_key,
        eval_interval_s=float(kev_interval_s),
        timeout_s=12.0 if kev_url.rstrip("/") == "http://127.0.0.1:8009" else 2.5,
    )
    kev_worker: Optional[AsyncKevMonitor] = AsyncKevMonitor(kev_cfg) if kev_enabled else None
    if kev_worker is not None:
        kev_worker.start()
    kev_est_ring: Deque[AffectEstimate] = deque()
    latest_kev: Optional[KevDecisionResult] = None

    df_cfg = DeepFaceConfig(
        enabled=bool(deepface_enabled),
        enable_age_gender=bool(deepface_age_gender),
        enable_antispoof=bool(deepface_antispoof),
        enable_recognition=bool(deepface_recognition),
        profiles_path=str(profile_db_path),
        auto_load_baseline=bool(auto_load_profile),
        device=deepface_device,
    )
    profile_store: Optional[SubjectProfileStore] = (
        SubjectProfileStore(df_cfg.profiles_path)
        if (df_cfg.enabled and df_cfg.enable_recognition)
        else None
    )
    deepface_worker: Optional[AsyncDeepFaceMonitor] = (
        AsyncDeepFaceMonitor(
            DeepFaceAnalyzer(df_cfg, profile_store=profile_store),
            config=df_cfg,
        )
        if df_cfg.enabled
        else None
    )
    if deepface_worker is not None:
        deepface_worker.start()
    latest_df: Optional[DeepFaceAnalysisResult] = None
    profile_loaded = False
    profile_saved = False

    try:
        with FacialDetector(model_path=model_path, backend=backend, running_mode="VIDEO",
                            auto_download=desktop is None) as det:
            session = AffectPipelineSession(config=cfg, detector=det)
            latest_session = session
            blocked = False
            ignore_before = -1.0
            while desktop is None or not desktop.isInterruptionRequested():
                ok, frame_bgr = cap.read()
                if not ok:
                    if desktop is not None and not is_file:
                        raise RuntimeError("Camera disconnected. Reconnect it and start again.")
                    break

                ts = (frame_idx / float(file_fps)) if is_file else (time.monotonic() - t0)
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                start_step = time.perf_counter()
                governor.apply(session)
                obs = None
                if desktop is not None:
                    obs = det.detect(frame_rgb, ts)
                    multiple = obs.tracked_faces_count > 1
                    if desktop.reset or (multiple and not blocked):
                        session.recalibrate()
                        latest_df = latest_vocal = latest_kev = None
                        latest_face_visible, latest_lip_motion = False, 0.0
                        profile_loaded = bool(desktop.reset)
                        ignore_before = ts
                        for ring in (vis_ring, phys_ring, audio_ring, kev_est_ring):
                            ring.clear()
                        gpu_cached_kv = gpu_last_ctx_sig = gpu_note = None
                        if magnifier:
                            magnifier.reset()
                        desktop.reset = False
                    blocked = multiple
                    if blocked:
                        review.observe(ts, (), False)
                        desktop.present(frame_rgb, None, governor, ts, 0, None, None, None)
                        frame_idx += 1
                        continue
                if mic is not None and (ts - last_vocal_eval_t) >= governor.budget.voice_s:
                    last_vocal_eval_t = ts
                    latest_vocal = mic.analyze_latest(
                        timestamp_s=ts,
                        lip_motion=latest_lip_motion,
                        face_visible=latest_face_visible,
                        lip_motion_threshold=cfg.face.lip_motion_threshold,
                    )

                if deepface_worker is not None:
                    latest_df = deepface_worker.latest()
                    if latest_df and latest_df.timestamp < ignore_before:
                        latest_df = None
                    if (
                        not profile_loaded
                        and auto_load_profile
                        and not session.baseline.calibrated
                        and latest_df is not None
                        and latest_df.matched_profile_id is not None
                        and profile_store is not None
                    ):
                        prof = next(
                            (p for p in profile_store.list_profiles() if p.profile_id == latest_df.matched_profile_id),
                            None,
                        )
                        if prof is not None and prof.baseline.calibrated:
                            session.load_saved_baseline(prof.baseline, profile_id=prof.profile_id)
                            profile_loaded = True

                step = session.step_frame(frame_rgb, ts, face_obs=obs, vocal=latest_vocal, deepface=latest_df)
                governor.observe(time.perf_counter() - start_step, ts)
                latest_lip_motion = step.face_dynamics.lip_motion
                latest_face_visible = step.face_obs.detected and not step.roi.occluded

                if deepface_worker is not None and step.face_obs.detected and step.face_obs.bbox_xywh is not None:
                    deepface_worker.submit_frame(
                        ts,
                        frame_rgb,
                        landmarks_xy=step.face_obs.landmarks_xy,
                        bbox_xywh=step.face_obs.bbox_xywh,
                    )
                    if (
                        session.baseline.calibrated
                        and profile_name
                        and not profile_saved
                        and latest_df is not None
                        and latest_df.embedding is not None
                        and profile_store is not None
                    ):
                        prof = profile_store.upsert(
                            embedding=latest_df.embedding,
                            baseline=session.baseline,
                            profile_id=profile_name or latest_df.matched_profile_id,
                            model_name=df_cfg.recognition_model,
                            age_estimate=latest_df.age,
                            gender_label=latest_df.gender,
                            threshold=df_cfg.recognition_threshold,
                        )
                        session.baseline.profile_id = prof.profile_id
                        profile_saved = True

                if kev_worker is not None:
                    kev_est_ring.append(step.estimate)
                    while kev_est_ring and (ts - kev_est_ring[0].timestamp) > kev_cfg.state_window_seconds:
                        kev_est_ring.popleft()
                    if step.is_calibrated and latest_face_visible and step.face_obs.tracked_faces_count == 1:
                        state_txt = format_window_state(
                            list(kev_est_ring),
                            session.baseline,
                            perclos=step.face_dynamics.perclos,
                            avg_blink_duration_ms=step.face_dynamics.avg_blink_duration_ms,
                            yawn_active=step.face_dynamics.yawn_active,
                            blink_rate_per_min=step.face_dynamics.blink_rate_per_min,
                            snr_db=(step.hrv.snr_db if step.hrv is not None else None),
                            jitter_pct=(step.vocal.jitter_pct if step.vocal is not None else None),
                            pause_ratio=(step.vocal.pause_ratio if step.vocal is not None else 0.0),
                            spectral_tilt_db=(step.vocal.spectral_tilt_db if step.vocal is not None else None),
                            mfcc_delta_norm=(step.vocal.mfcc_delta_norm if step.vocal is not None else 0.0),
                            observed_actions=actions(step),
                        )
                        kev_worker.submit_if_due(ts, state_txt)
                    latest_kev = kev_worker.latest()
                    if latest_kev and latest_kev.timestamp < ignore_before:
                        latest_kev = None

                if gpu_model is not None and gpu_device is not None:
                    vf, pf, af = step_to_feature_vectors(step, session.baseline)
                    vis_ring.append(vf)
                    phys_ring.append(pf)
                    audio_ring.append(af)
                    if len(vis_ring) == 64 and (frame_idx % 4 == 0):
                        import torch

                        with torch.no_grad():
                            vt = torch.from_numpy(np.stack(vis_ring, axis=0)).unsqueeze(0).to(gpu_device)
                            ctx_sig = (
                                float(step.pulse.timestamps[-1]) if (step.pulse is not None and len(step.pulse.timestamps) > 0) else None,
                                float(step.vocal.timestamp) if step.vocal is not None else None,
                            )
                            if gpu_cached_kv is None or ctx_sig != gpu_last_ctx_sig:
                                pt = torch.from_numpy(np.stack(list(phys_ring)[-32:], axis=0)).unsqueeze(0).to(gpu_device)
                                at = torch.from_numpy(np.stack(list(audio_ring)[-32:], axis=0)).unsqueeze(0).to(gpu_device)
                                gpu_cached_kv = gpu_model.encode_context_kv(pt, at)
                                gpu_last_ctx_sig = ctx_sig
                            out_nn = gpu_model.forward_with_cached_kv(vt, gpu_cached_kv)
                            st_idx = int(out_nn["state_logits"].argmax(dim=-1).item())
                            st_txt = gpu_state_labels[st_idx] if gpu_state_labels else str(st_idx)
                            gpu_note = (
                                f"NN[{gpu_device}]: {st_txt} "
                                f"Ar={float(out_nn['arousal'].item()):.2f} "
                                f"Sup={float(out_nn['suppression'].item()):.2f}"
                            )

                if log_fh is not None:
                    est = step.estimate
                    log_fh.write(
                        json.dumps(
                            {
                                "timestamp": round(step.timestamp, 4),
                                "calibrated": step.is_calibrated,
                                "state_label": est.state_label,
                                "arousal": round(est.arousal_score, 4),
                                "valence": round(est.valence_tendency, 4),
                                "suppression": round(est.suppression_mismatch_index, 4),
                                "cognitive_load": round(est.cognitive_load_score, 4),
                                "vocal_tension": round(est.vocal_tension_score, 4),
                                "tongue_activity": round(est.tongue_activity, 4),
                                "is_speech": est.is_speech,
                                "audio_source": est.audio_source_label,
                                "occluded": est.occluded,
                                "pitch_hz": est.pitch_hz,
                                "pitch_shift_st": est.pitch_shift_semitones,
                                "confidence": round(est.confidence, 4),
                                "hr_bpm": est.hr_bpm,
                                "hr_delta_bpm": est.hr_delta_bpm,
                                "rmssd_ms": est.rmssd_ms,
                                "top_au_zscores": est.top_au_zscores,
                                "state_probabilities": est.state_probabilities,
                                "hmm_state_probabilities": est.hmm_state_probabilities,
                                "predictive_entropy": est.predictive_entropy,
                                "rppg_sqi": round(float(step.pulse.sqi), 4) if step.pulse is not None else None,
                                "age_estimate": est.age_estimate,
                                "gender": est.gender_label,
                                "antispoof_is_real": est.antispoof_is_real,
                                "antispoof_score": est.antispoof_score,
                                "profile_id": est.profile_id,
                                "cues": list(est.evidence_cues),
                                "kev": (
                                    {
                                        "ok": latest_kev.ok,
                                        "nouls": latest_kev.nouls,
                                        "choices": latest_kev.choices,
                                        "scores": latest_kev.scores,
                                    }
                                    if latest_kev is not None
                                    else None
                                ),
                            }
                        )
                        + "\n"
                    )

                now_loop_t = time.perf_counter()
                dt_loop = max(1e-4, now_loop_t - prev_loop_t)
                prev_loop_t = now_loop_t
                inst_fps = 1.0 / dt_loop
                fps_ema = inst_fps if fps_ema is None else (0.9 * fps_ema + 0.1 * inst_fps)

                manual_marker = False
                quit_requested = False
                if desktop is not None:
                    desktop.present(frame_rgb, step, governor, ts, fps_ema, magnifier, latest_kev, gpu_note)
                    manual_marker = desktop.marker
                    desktop.marker = False
                elif not headless:
                    hud = draw_hud_overlay(
                        frame_bgr,
                        step,
                        mic_label=(mic.device_name if mic is not None else None),
                        gpu_note=gpu_note,
                        kev_result=latest_kev,
                        fps_est=fps_ema,
                    )
                    if magnifier is not None:
                        mag_rgb = magnifier.process_frame(frame_rgb)
                        mag_bgr = cv2.cvtColor(mag_rgb, cv2.COLOR_RGB2BGR)
                        cv2.putText(mag_bgr, "Motion Magnified (0.8-6 Hz)", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 225, 255), 2)
                        hud = np.hstack([hud, mag_bgr])
                    cv2.imshow("Nonchalant Affect + rPPG + Voice (q=quit, r=recal, m=mark)", hud)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        quit_requested = True
                    if key == ord("r"):
                        session.recalibrate()
                    if key == ord("m"):
                        manual_marker = True

                visible = step.face_obs.detected and step.face_obs.tracked_faces_count == 1
                pulse_ok = (visible and step.pulse is not None and guidance(
                    step, frame_rgb.shape[1], frame_rgb[::12, ::12].mean()
                )[0] == "Good")
                review.observe(ts, actions(step), visible, step.estimate.hr_bpm if pulse_ok else None, manual_marker)
                if archiver is not None:
                    recorded = True
                    archiver.record_frame(
                        step=step,
                        baseline=session.baseline,
                        frame_idx=frame_idx,
                        manual_marker=manual_marker,
                        kev_result=latest_kev,
                    )

                frame_idx += 1
                if quit_requested:
                    break
    finally:
        if deepface_worker is not None:
            if desktop is None:
                latest_df = deepface_worker.latest() or latest_df
            deepface_worker.stop()
        if kev_worker is not None:
            kev_worker.stop()
        if mic is not None:
            mic.stop()
        cap.release()
        if log_fh is not None:
            log_fh.close()
        if not headless:
            cv2.destroyAllWindows()
        if (
            profile_name and not profile_saved
            and profile_store is not None
            and latest_session is not None
            and latest_session.baseline.calibrated
            and latest_df is not None
            and latest_df.embedding is not None
        ):
            profile_store.upsert(
                embedding=latest_df.embedding,
                baseline=latest_session.baseline,
                profile_id=profile_name or latest_session.baseline.profile_id or latest_df.matched_profile_id,
                model_name=df_cfg.recognition_model,
                age_estimate=latest_df.age,
                gender_label=latest_df.gender,
                threshold=df_cfg.recognition_threshold,
            )
        if review.start is not None and desktop is None:
            print(review.text())
        if archiver is not None and latest_session is not None:
            (archiver.session_dir / "activity.txt").write_text(review.text(), encoding="utf-8")
            if recorded:
                archiver.finalize(latest_session.baseline)
