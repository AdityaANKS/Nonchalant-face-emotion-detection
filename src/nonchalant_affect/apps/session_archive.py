"""Deterministic (non-AI) lightweight session logging and statistical summary (no photos saved)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import numpy as np
import pandas as pd

from nonchalant_affect.apps.live_monitor import FrameStepOutput
from nonchalant_affect.apps.activity import actions
from nonchalant_affect.face.action_units import AU_NAMES
from nonchalant_affect.fusion.baseline import SubjectBaseline

if TYPE_CHECKING:
    from nonchalant_affect.decision.kev_client import KevDecisionResult


def _step_to_flat_record(
    step: FrameStepOutput,
    baseline: SubjectBaseline,
    frame_idx: int,
    kev_result: Optional[KevDecisionResult] = None,
) -> Dict[str, Any]:
    """Flatten live biometric, vocal, and facial readings into one ML-ready dict."""
    est = step.estimate
    z_raw = baseline.au_z_scores(step.face_dynamics.au_vector)
    row: Dict[str, Any] = {
        "frame_idx": frame_idx,
        "timestamp_s": round(float(step.timestamp), 4),
        "calibrated": bool(step.is_calibrated),
        "face_detected": bool(step.face_obs.detected),
        "occluded": bool(est.occluded),
        "spoof_suspected": bool(est.spoof_suspected),
        "glare_detected": bool(step.roi.glare_detected),
        "state_label": est.state_label,
        "facial_actions": " | ".join(actions(step)),
        "confidence": round(float(est.confidence), 4),
        "arousal_score": round(float(est.arousal_score), 4),
        "valence_tendency": round(float(est.valence_tendency), 4),
        "suppression_mismatch_index": round(float(est.suppression_mismatch_index), 4),
        "cognitive_load_score": round(float(est.cognitive_load_score), 4),
        "sleepiness_score": round(float(est.sleepiness_score), 4),
        "perclos": round(float(step.face_dynamics.perclos), 4),
        "avg_blink_duration_ms": round(float(step.face_dynamics.avg_blink_duration_ms), 1),
        "yawn_active": bool(step.face_dynamics.yawn_active),
        "vocal_tension_score": round(float(est.vocal_tension_score), 4),
        "hr_bpm": round(float(est.hr_bpm), 3) if est.hr_bpm is not None else None,
        "hr_delta_bpm": round(float(est.hr_delta_bpm), 3) if est.hr_delta_bpm is not None else None,
        "rmssd_ms": round(float(est.rmssd_ms), 3) if est.rmssd_ms is not None else None,
        "hrv_ratio": round(float(est.hrv_ratio), 4) if est.hrv_ratio is not None else None,
        "rppg_snr_db": round(float(step.hrv.snr_db), 3) if step.hrv is not None else None,
        "rppg_sqi": round(float(step.pulse.sqi), 4) if step.pulse is not None else None,
        "rppg_method": step.pulse.method_used if step.pulse is not None else None,
        "rppg_stale": bool(est.rppg_stale),
        "predictive_entropy": round(float(est.predictive_entropy), 4),
        "blink_rate_per_min": round(float(step.face_dynamics.blink_rate_per_min), 2),
        "asymmetry_index": round(float(step.face_dynamics.asymmetry_index), 4),
        "gaze_aversion_score": round(float(step.face_dynamics.gaze_aversion_score), 4),
        "lip_motion": round(float(step.face_dynamics.lip_motion), 4),
        "tongue_activity": round(float(step.face_dynamics.tongue_activity), 4),
        "head_motion": round(float(step.face_dynamics.head_motion), 4),
        "expression_activity": round(float(step.face_dynamics.expression_activity), 4),
        "audio_source_label": est.audio_source_label,
        "is_self_speech": bool(est.is_speech),
        "mic_level_norm": round(float(step.vocal.mic_level_norm), 4) if step.vocal is not None else 0.0,
        "pitch_hz": round(float(est.pitch_hz), 2) if est.pitch_hz is not None else None,
        "pitch_shift_semitones": round(float(est.pitch_shift_semitones), 3) if est.pitch_shift_semitones is not None else None,
        "jitter_pct": round(float(step.vocal.jitter_pct), 4) if (step.vocal and step.vocal.jitter_pct is not None) else None,
        "shimmer_pct": round(float(step.vocal.shimmer_pct), 4) if (step.vocal and step.vocal.shimmer_pct is not None) else None,
        "hnr_db": round(float(step.vocal.hnr_db), 3) if (step.vocal and step.vocal.hnr_db is not None) else None,
        "pause_ratio": round(float(step.vocal.pause_ratio), 4) if step.vocal is not None else 0.0,
        "spectral_tilt_db": (
            round(float(step.vocal.spectral_tilt_db), 3)
            if (step.vocal and step.vocal.spectral_tilt_db is not None)
            else None
        ),
        "h1_h2_db": (
            round(float(step.vocal.h1_h2_db), 3)
            if (step.vocal and step.vocal.h1_h2_db is not None)
            else None
        ),
        "mfcc_delta_norm": (
            round(float(step.vocal.mfcc_delta_norm), 4)
            if step.vocal is not None
            else 0.0
        ),
        "age_estimate": round(float(est.age_estimate), 1) if est.age_estimate is not None else None,
        "gender_label": est.gender_label,
        "antispoof_is_real": est.antispoof_is_real,
        "antispoof_score": round(float(est.antispoof_score), 4) if est.antispoof_score is not None else None,
        "profile_id": est.profile_id,
        "kev_state": (
            kev_result.choices.get("affect_state")
            if (kev_result is not None and kev_result.ok)
            else None
        ),
        "kev_concealed_tension": (
            round(float(kev_result.nouls["concealed_tension"]), 4)
            if (kev_result is not None and kev_result.ok and "concealed_tension" in kev_result.nouls)
            else None
        ),
        "kev_needs_break": (
            round(float(kev_result.nouls["needs_break_fatigue"]), 4)
            if (kev_result is not None and kev_result.ok and "needs_break_fatigue" in kev_result.nouls)
            else None
        ),
    }
    for i, au_name in enumerate(AU_NAMES):
        row[f"{au_name}_raw"] = round(float(step.face_dynamics.au_vector[i]), 5)
        row[f"{au_name}_z"] = round(float(np.clip(z_raw[i], -99.9, 99.9)), 3)
    return row


class SessionArchiver:
    """Archives lightweight session telemetry, state-change events, and non-AI summary.

    Does NOT save image/photo files to avoid excessive disk usage.
    """

    def __init__(
        self,
        session_dir: str | Path,
        event_cooldown_s: float = 2.0,
        au_change_threshold: float = 0.35,
        telemetry_interval_s: float = 0.20,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.event_cooldown_s = float(event_cooldown_s)
        self.au_change_threshold = float(au_change_threshold)
        self.telemetry_interval_s = float(telemetry_interval_s)

        self._telemetry_rows: List[Dict[str, Any]] = []
        self._event_rows: List[Dict[str, Any]] = []
        self._start_captured: bool = False
        self._calibrated_captured: bool = False
        self._last_tel_t: float = -1e9
        self._last_event_t: float = -1e9
        self._last_event_state: Optional[str] = None
        self._last_event_au: Optional[np.ndarray] = None
        self._last_step: Optional[FrameStepOutput] = None
        self._last_baseline: Optional[SubjectBaseline] = None
        self._last_frame_idx: int = 0

    def _record_event(
        self,
        step: FrameStepOutput,
        baseline: SubjectBaseline,
        frame_idx: int,
        event_type: str,
        prev_state: Optional[str] = None,
        kev_result: Optional[KevDecisionResult] = None,
    ) -> Dict[str, Any]:
        rec = _step_to_flat_record(step, baseline, frame_idx, kev_result=kev_result)
        rec["event_type"] = event_type
        rec["prev_state_label"] = prev_state or ""
        self._event_rows.append(rec)

        self._last_event_t = float(step.timestamp)
        self._last_event_state = step.estimate.state_label
        self._last_event_au = step.face_dynamics.au_vector.copy()
        return rec

    def record_frame(
        self,
        step: FrameStepOutput,
        baseline: SubjectBaseline,
        frame_idx: int,
        manual_marker: bool = False,
        kev_result: Optional[KevDecisionResult] = None,
    ) -> Optional[Dict[str, Any]]:
        """Log compact telemetry row and state-change event without saving image files."""
        if (step.timestamp - self._last_tel_t) >= self.telemetry_interval_s or manual_marker:
            self._telemetry_rows.append(
                _step_to_flat_record(step, baseline, frame_idx, kev_result=kev_result)
            )
            self._last_tel_t = float(step.timestamp)

        self._last_step = step
        self._last_baseline = baseline
        self._last_frame_idx = frame_idx

        if manual_marker:
            return self._record_event(
                step, baseline, frame_idx,
                event_type="manual_marker",
                prev_state=self._last_event_state,
                kev_result=kev_result,
            )

        if not self._start_captured and step.face_obs.detected:
            self._start_captured = True
            return self._record_event(
                step, baseline, frame_idx,
                event_type="session_start",
                prev_state=None,
                kev_result=kev_result,
            )

        if not self._calibrated_captured and step.is_calibrated:
            self._calibrated_captured = True
            return self._record_event(
                step, baseline, frame_idx,
                event_type="baseline_calibrated",
                prev_state=self._last_event_state,
                kev_result=kev_result,
            )

        if (step.timestamp - self._last_event_t) >= self.event_cooldown_s:
            state_changed = (
                self._last_event_state is not None
                and step.estimate.state_label != self._last_event_state
            )
            au_shifted = False
            if self._last_event_au is not None:
                au_dist = float(np.linalg.norm(step.face_dynamics.au_vector - self._last_event_au))
                au_shifted = au_dist >= self.au_change_threshold

            if state_changed or au_shifted:
                return self._record_event(
                    step, baseline, frame_idx,
                    event_type="expression_change",
                    prev_state=self._last_event_state,
                    kev_result=kev_result,
                )
        return None

    def finalize(self, baseline: SubjectBaseline | None = None) -> Dict[str, Any]:
        """Save telemetry.csv, events.csv, and deterministic summary JSON/TXT."""
        if self._last_step is not None and self._last_baseline is not None:
            self._record_event(
                self._last_step,
                baseline or self._last_baseline,
                self._last_frame_idx,
                event_type="session_end",
                prev_state=self._last_event_state,
            )

        telemetry_path = self.session_dir / "telemetry.csv"
        events_path = self.session_dir / "events.csv"

        tel_df = pd.DataFrame(self._telemetry_rows)
        ev_df = pd.DataFrame(self._event_rows)
        tel_df.to_csv(telemetry_path, index=False)
        ev_df.to_csv(events_path, index=False)

        summary = build_deterministic_summary(
            tel_df=tel_df,
            ev_df=ev_df,
            baseline=baseline or self._last_baseline,
            session_dir=self.session_dir,
        )

        (self.session_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        (self.session_dir / "summary.txt").write_text(
            format_summary_text(summary), encoding="utf-8"
        )
        return summary


def build_deterministic_summary(
    tel_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    baseline: SubjectBaseline | None = None,
    session_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Compute a purely statistical, rule-based (non-AI) summary from session CSV tables."""
    if tel_df.empty:
        return {
            "session_dir": str(session_dir or ""),
            "total_logged_samples": 0,
            "duration_s": 0.0,
            "baseline": {},
            "physiology": {},
            "vocal": {},
            "state_breakdown": [],
            "peak_aus": [],
            "events": [],
        }

    t_vals = tel_df["timestamp_s"].astype(float).to_numpy()
    duration_s = float(max(0.0, t_vals[-1] - t_vals[0])) if len(t_vals) >= 2 else 0.0
    dt_med = float(np.median(np.diff(t_vals))) if len(t_vals) >= 2 else 0.20

    # Evaluate affective & physiological states over post-calibration frames once baseline is learned
    if "calibrated" in tel_df.columns:
        cal_mask = tel_df["calibrated"].astype(bool)
        cal_df = tel_df[cal_mask]
    else:
        cal_df = pd.DataFrame()
    if len(cal_df) >= 3:
        eval_df = cal_df
        summary_scope = "post_calibration"
        cal_t = cal_df["timestamp_s"].astype(float).to_numpy()
        cal_duration_s = float(max(0.0, cal_t[-1] - cal_t[0])) if len(cal_t) >= 2 else 0.0
    else:
        eval_df = tel_df
        summary_scope = "all_frames"
        cal_duration_s = 0.0

    hr_valid = eval_df["hr_bpm"].dropna().astype(float)
    rmssd_valid = eval_df["rmssd_ms"].dropna().astype(float)
    snr_valid = eval_df["rppg_snr_db"].dropna().astype(float)
    sqi_valid = eval_df["rppg_sqi"].dropna().astype(float) if "rppg_sqi" in eval_df.columns else pd.Series(dtype=float)

    phys_stats: Dict[str, Any] = {
        "valid_hr_fraction": round(float(len(hr_valid) / max(1, len(eval_df))), 4),
        "hr_min_bpm": round(float(hr_valid.min()), 2) if len(hr_valid) else None,
        "hr_median_bpm": round(float(hr_valid.median()), 2) if len(hr_valid) else None,
        "hr_mean_bpm": round(float(hr_valid.mean()), 2) if len(hr_valid) else None,
        "hr_max_bpm": round(float(hr_valid.max()), 2) if len(hr_valid) else None,
        "rmssd_median_ms": round(float(rmssd_valid.median()), 2) if len(rmssd_valid) else None,
        "rppg_snr_median_db": round(float(snr_valid.median()), 2) if len(snr_valid) else None,
        "rppg_sqi_median": round(float(sqi_valid.median()), 3) if len(sqi_valid) else None,
    }

    src_counts = eval_df["audio_source_label"].value_counts(normalize=True).to_dict()
    self_speech_df = eval_df[eval_df["audio_source_label"] == "self_speech"]
    pitch_valid = self_speech_df["pitch_hz"].dropna().astype(float) if not self_speech_df.empty else pd.Series(dtype=float)
    jitter_valid = self_speech_df["jitter_pct"].dropna().astype(float) if not self_speech_df.empty else pd.Series(dtype=float)

    vocal_stats: Dict[str, Any] = {
        "self_speech_fraction": round(float(src_counts.get("self_speech", 0.0)), 4),
        "surround_noise_fraction": round(float(src_counts.get("surround_voice", 0.0)), 4),
        "silent_fraction": round(float(src_counts.get("silent", 0.0)), 4),
        "pitch_median_hz": round(float(pitch_valid.median()), 2) if len(pitch_valid) else None,
        "jitter_median_pct": round(float(jitter_valid.median()), 3) if len(jitter_valid) else None,
        "max_vocal_tension": round(float(eval_df["vocal_tension_score"].max()), 3),
    }

    state_counts = eval_df["state_label"].value_counts()
    state_breakdown = [
        {
            "state_label": str(label),
            "samples": int(cnt),
            "percent": round(100.0 * float(cnt) / len(eval_df), 2),
            "approx_seconds": round(float(cnt) * dt_med, 2),
        }
        for label, cnt in state_counts.items()
    ]

    peak_aus = []
    for au_name in AU_NAMES:
        if au_name == "AU45":
            continue
        col_z = f"{au_name}_z"
        if col_z in eval_df.columns:
            idx_max = int(eval_df[col_z].astype(float).idxmax())
            max_z = float(eval_df.loc[idx_max, col_z])
            if max_z >= 1.2:
                peak_aus.append(
                    {
                        "au": au_name,
                        "peak_z_sd": round(max_z, 2),
                        "timestamp_s": round(float(eval_df.loc[idx_max, "timestamp_s"]), 2),
                    }
                )
    peak_aus.sort(key=lambda d: d["peak_z_sd"], reverse=True)

    events: List[Dict[str, Any]] = []
    if not ev_df.empty:
        for _, r in ev_df.iterrows():
            events.append(
                {
                    "timestamp_s": float(r["timestamp_s"]),
                    "event_type": str(r.get("event_type", "")),
                    "prev_state": str(r.get("prev_state_label", "")),
                    "state_label": str(r["state_label"]),
                    "hr_bpm": None if pd.isna(r.get("hr_bpm")) else float(r["hr_bpm"]),
                    "hr_delta_bpm": None if pd.isna(r.get("hr_delta_bpm")) else float(r["hr_delta_bpm"]),
                    "arousal": float(r["arousal_score"]),
                    "suppression": float(r["suppression_mismatch_index"]),
                    "vocal_tension": float(r["vocal_tension_score"]),
                    "tongue_activity": float(r.get("tongue_activity", 0.0)),
                }
            )

    base_info: Dict[str, Any] = {}
    if baseline is not None:
        base_info = {
            "calibrated": bool(baseline.calibrated),
            "hr_bpm_mean": round(float(baseline.hr_bpm_mean), 2),
            "rmssd_ms_mean": round(float(baseline.rmssd_ms_mean), 2) if baseline.rmssd_ms_mean else None,
            "blink_rate_mean": round(float(baseline.blink_rate_mean), 2),
            "vocal_calibrated": bool(baseline.vocal_calibrated),
            "pitch_hz_mean": round(float(baseline.pitch_hz_mean), 2) if baseline.pitch_hz_mean else None,
        }

    spoof_pct = round(100.0 * float(tel_df["spoof_suspected"].mean()), 2) if "spoof_suspected" in tel_df.columns else 0.0

    age_valid = tel_df["age_estimate"].dropna().astype(float) if "age_estimate" in tel_df.columns else pd.Series(dtype=float)
    gender_vals = tel_df["gender_label"].dropna().astype(str) if "gender_label" in tel_df.columns else pd.Series(dtype=str)
    real_vals = tel_df["antispoof_is_real"].dropna() if "antispoof_is_real" in tel_df.columns else pd.Series(dtype=bool)
    prof_vals = tel_df["profile_id"].dropna().astype(str) if "profile_id" in tel_df.columns else pd.Series(dtype=str)
    demog_stats: Dict[str, Any] = {
        "age_median": round(float(age_valid.median()), 1) if len(age_valid) else None,
        "gender_mode": str(gender_vals.mode().iloc[0]) if len(gender_vals) else None,
        "antispoof_real_fraction": round(float(real_vals.astype(float).mean()), 4) if len(real_vals) else None,
        "profile_id": str(prof_vals.mode().iloc[0]) if len(prof_vals) else None,
    }

    return {
        "session_dir": str(session_dir or ""),
        "summary_scope": summary_scope,
        "total_logged_samples": int(len(tel_df)),
        "calibrated_samples": int(len(cal_df)),
        "duration_s": round(duration_s, 2),
        "calibrated_duration_s": round(cal_duration_s, 2),
        "face_detected_percent": round(100.0 * float(eval_df["face_detected"].mean()), 2),
        "occluded_percent": round(100.0 * float(eval_df["occluded"].mean()), 2),
        "spoof_suspected_percent": spoof_pct,
        "mean_arousal": round(float(eval_df["arousal_score"].mean()), 3),
        "max_arousal": round(float(eval_df["arousal_score"].max()), 3),
        "mean_suppression": round(float(eval_df["suppression_mismatch_index"].mean()), 3),
        "max_suppression": round(float(eval_df["suppression_mismatch_index"].max()), 3),
        "mean_cognitive_load": (
            round(float(eval_df["cognitive_load_score"].mean()), 3)
            if "cognitive_load_score" in eval_df.columns
            else 0.0
        ),
        "mean_sleepiness": (
            round(float(eval_df["sleepiness_score"].mean()), 3)
            if "sleepiness_score" in eval_df.columns
            else 0.0
        ),
        "baseline": base_info,
        "demographics": demog_stats,
        "physiology": phys_stats,
        "vocal": vocal_stats,
        "state_breakdown": state_breakdown,
        "peak_aus": peak_aus[:8],
        "events": events,
    }


def format_summary_text(summary: Dict[str, Any]) -> str:
    """Format the deterministic summary dict as clean plain text (no AI)."""
    lines: List[str] = []
    lines.append("=== NONCHALANT AFFECT SESSION SUMMARY (DETERMINISTIC, NO PHOTOS) ===")
    lines.append(f"Session Dir     : {summary.get('session_dir', '')}")
    lines.append(
        f"Duration        : {summary.get('duration_s', 0.0):.2f} s ({summary.get('total_logged_samples', 0)} logged samples, "
        f"scope={summary.get('summary_scope', 'all_frames')})"
    )
    lines.append(
        f"Face Visible    : {summary.get('face_detected_percent', 0.0):.1f}% | Occluded: {summary.get('occluded_percent', 0.0):.1f}% | "
        f"Spoof/Static: {summary.get('spoof_suspected_percent', 0.0):.1f}%"
    )
    d = summary.get("demographics", {})
    if d and (d.get("age_median") is not None or d.get("gender_mode") is not None or d.get("profile_id") is not None):
        lines.append(
            f"DeepFace        : Profile={d.get('profile_id') or '--'} | Gender={d.get('gender_mode') or '--'} | "
            f"Age~{d.get('age_median') or '--'} | LivenessReal={d.get('antispoof_real_fraction')}"
        )

    b = summary.get("baseline", {})
    if b:
        lines.append(
            f"Resting Baseline: Calibrated={b.get('calibrated')} | HR={b.get('hr_bpm_mean')} BPM | "
            f"RMSSD={b.get('rmssd_ms_mean')} ms | Blink/m={b.get('blink_rate_mean')} | VoiceF0={b.get('pitch_hz_mean')} Hz"
        )

    p = summary.get("physiology", {})
    lines.append(
        f"Pulse (rPPG)    : min={p.get('hr_min_bpm')} | median={p.get('hr_median_bpm')} | max={p.get('hr_max_bpm')} BPM | "
        f"RMSSD med={p.get('rmssd_median_ms')} ms | SNR med={p.get('rppg_snr_median_db')} dB | SQI med={p.get('rppg_sqi_median')}"
    )

    v = summary.get("vocal", {})
    lines.append(
        f"Voice (Mic)     : self_speech={100*v.get('self_speech_fraction', 0):.1f}% | "
        f"surround_ignored={100*v.get('surround_noise_fraction', 0):.1f}% | "
        f"pitch_med={v.get('pitch_median_hz')} Hz | max_tension={v.get('max_vocal_tension')}"
    )

    lines.append("\n--- State Time Breakdown ---")
    for st in summary.get("state_breakdown", []):
        lines.append(
            f"  - {st['state_label']:38s}: {st['percent']:5.1f}% (~{st['approx_seconds']:.1f}s)"
        )

    if summary.get("peak_aus"):
        lines.append("\n--- Peak Subtle Action Units ---")
        for item in summary["peak_aus"]:
            lines.append(f"  - {item['au']}: +{item['peak_z_sd']:.2f} sd @ t={item['timestamp_s']:.2f}s")

    if summary.get("events"):
        lines.append("\n--- Expression & State Change Timeline ---")
        for ev in summary["events"]:
            hr_s = f"{ev['hr_bpm']:.1f} BPM" if ev["hr_bpm"] is not None else "--"
            lines.append(
                f"  [{ev['timestamp_s']:6.2f}s] {ev['event_type']:19s} -> {ev['state_label']:35s} | "
                f"HR={hr_s} | Ar={ev['arousal']:.2f} | Sup={ev['suppression']:.2f}"
            )
    return "\n".join(lines) + "\n"


def summarize_saved_session(session_dir: str | Path) -> Dict[str, Any]:
    """Recompute deterministic summary from an existing ``telemetry.csv`` + ``events.csv``."""
    sdir = Path(session_dir)
    tel_path = sdir / "telemetry.csv"
    if not tel_path.exists():
        raise FileNotFoundError(f"Missing telemetry.csv in {sdir}")
    tel_df = pd.read_csv(tel_path)
    ev_path = sdir / "events.csv"
    ev_df = pd.read_csv(ev_path) if ev_path.exists() else pd.DataFrame()
    summary = build_deterministic_summary(tel_df, ev_df, session_dir=sdir)
    (sdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (sdir / "summary.txt").write_text(format_summary_text(summary), encoding="utf-8")
    return summary


def compare_sessions(session_dirs: List[str | Path]) -> Dict[str, Any]:
    """Compare biometric and affective trends across two or more saved sessions."""
    if len(session_dirs) < 2:
        raise ValueError("compare_sessions requires at least 2 session directories.")

    rows: List[Dict[str, Any]] = []
    for sd in session_dirs:
        sdir = Path(sd)
        sum_path = sdir / "summary.json"
        if sum_path.exists():
            s = json.loads(sum_path.read_text(encoding="utf-8"))
        else:
            s = summarize_saved_session(sdir)
        p = s.get("physiology", {})
        top_st = (s.get("state_breakdown") or [{}])[0]
        rows.append(
            {
                "session": sdir.name,
                "duration_s": s.get("duration_s", 0.0),
                "hr_median_bpm": p.get("hr_median_bpm"),
                "rmssd_median_ms": p.get("rmssd_median_ms"),
                "rppg_snr_median_db": p.get("rppg_snr_median_db"),
                "mean_arousal": s.get("mean_arousal", 0.0),
                "mean_suppression": s.get("mean_suppression", 0.0),
                "mean_cognitive_load": s.get("mean_cognitive_load", 0.0),
                "mean_sleepiness": s.get("mean_sleepiness", 0.0),
                "dominant_state": top_st.get("state_label", "--"),
                "dominant_percent": top_st.get("percent", 0.0),
            }
        )

    first, last = rows[0], rows[-1]
    deltas: Dict[str, Optional[float]] = {
        "arousal_delta": round(float(last["mean_arousal"]) - float(first["mean_arousal"]), 3),
        "suppression_delta": round(float(last["mean_suppression"]) - float(first["mean_suppression"]), 3),
        "hr_median_delta_bpm": (
            round(float(last["hr_median_bpm"]) - float(first["hr_median_bpm"]), 2)
            if (first["hr_median_bpm"] is not None and last["hr_median_bpm"] is not None)
            else None
        ),
        "rmssd_delta_ms": (
            round(float(last["rmssd_median_ms"]) - float(first["rmssd_median_ms"]), 2)
            if (first["rmssd_median_ms"] is not None and last["rmssd_median_ms"] is not None)
            else None
        ),
    }
    return {"sessions": rows, "first_to_last_deltas": deltas}


def format_comparison_text(comparison: Dict[str, Any]) -> str:
    """Render multi-session comparison dictionary as a compact readable report."""
    lines = ["=== MULTI-SESSION AFFECT & rPPG COMPARISON ==="]
    for r in comparison.get("sessions", []):
        lines.append(
            f"- {r['session']} ({r['duration_s']}s): HR={r['hr_median_bpm']} BPM | RMSSD={r['rmssd_median_ms']} ms | "
            f"Ar={r['mean_arousal']} | Sup={r['mean_suppression']} | Top={r['dominant_state']} ({r['dominant_percent']}%)"
        )
    d = comparison.get("first_to_last_deltas", {})
    lines.append(
        f"Trend (first -> last): HR delta={d.get('hr_median_delta_bpm')} BPM | RMSSD delta={d.get('rmssd_delta_ms')} ms | "
        f"Arousal delta={d.get('arousal_delta'):+.3f} | Suppression delta={d.get('suppression_delta'):+.3f}"
    )
    return "\n".join(lines) + "\n"
