"""Kev / TypeSafe System One decision-model client and structured state builders.

Compatible with ``jaredpalmer/kev`` (``POST /v1/systemone``) returning calibrated
probabilities for ``noul`` (yes/no), ``choice``, and ``score`` questions in a single
prefill-only forward pass without autoregressive text generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import urllib.error
import urllib.request

import numpy as np

from nonchalant_affect.config import SystemOneConfig
from nonchalant_affect.fusion.baseline import SubjectBaseline
from nonchalant_affect.fusion.inference import AffectEstimate


DEFAULT_AFFECT_QUESTIONS: Dict[str, Dict[str, Any]] = {
    "concealed_tension": {
        "type": "noul",
        "instructions": (
            "Is the person experiencing elevated internal physiological or vocal stress "
            "while keeping an outwardly calm or nonchalant facial expression?"
        ),
    },
    "needs_break_fatigue": {
        "type": "noul",
        "instructions": (
            "Is the person showing meaningful drowsiness, heavy eyelids (high PERCLOS), "
            "yawning, or cognitive fatigue suggesting they need a break?"
        ),
    },
    "vocal_stress_mismatch": {
        "type": "noul",
        "instructions": (
            "If the person is speaking, do vocal pitch shift, jitter, or pauses indicate "
            "emotional strain or hesitation not visible on their face?"
        ),
    },
    "signal_trustworthy": {
        "type": "noul",
        "instructions": (
            "Are the camera and physiological readings (face visibility, baseline calibration, "
            "and rPPG SNR) reliable enough to support a physiological assessment?"
        ),
    },
    "affect_state": {
        "type": "choice",
        "instructions": "Which affective or alertness state best matches the recorded evidence?",
        "criteria": {
            "calm_neutral": "Low arousal, steady HR/HRV near baseline, relaxed face, normal blinks",
            "focused_cognitive_load": "Sustained brow/lid focus, reduced blink rate, mild HR/pause elevation",
            "suppressed_stress": "Flat nonchalant face paired with high-SNR HR rise, HRV drop, micro-leak, or vocal strain",
            "drowsy_fatigued": "Elevated PERCLOS eyelid droop, prolonged blinks, microsleep, or yawning",
            "subtle_positive": "Subtle genuine smile AU12/AU6 without elevated physiological tension",
        },
    },
    "check_in": {
        "type": "choice",
        "instructions": (
            "Offer one optional feeling for the user to consider. Describe a possible match, "
            "never assume an internal state. Choose uncertain when there is insufficient evidence."
        ),
        "criteria": {
            "happy": "A smile with lifted cheeks or other positive cues",
            "excited": "Smiling and lively movement or animated speech",
            "surprised": "Sudden raised eyebrows, wide eyes and an open mouth",
            "focused": "Sustained concentration cues and steady attention",
            "calm": "Relaxed facial activity and stable baseline signals",
            "tense": "Sustained brow tension or lip pressing with other strain cues",
            "tired": "Repeated yawning, eye closure or slowing blinks",
            "uncertain": "Limited, conflicting, missing or ambiguous observations",
        },
    },
    "strain_level": {
        "type": "score",
        "instructions": "How high is the person's overall autonomic and cognitive strain?",
        "criteria": ["minimal", "mild", "moderate", "high"],
    },
}


@dataclass(slots=True)
class KevDecisionResult:
    """Structured probabilities returned by a System One / Kev decision pass."""

    timestamp: float
    model: str
    state_text: str
    nouls: Dict[str, float] = field(default_factory=dict)
    choices: Dict[str, str] = field(default_factory=dict)
    choice_probs: Dict[str, Dict[str, float]] = field(default_factory=dict)
    scores: Dict[str, Any] = field(default_factory=dict)
    latency_ms: float = 0.0
    ok: bool = True
    error: str = ""


def format_window_state(
    estimates: Sequence[AffectEstimate],
    baseline: SubjectBaseline,
    perclos: float = 0.0,
    avg_blink_duration_ms: float = 0.0,
    yawn_active: bool = False,
    blink_rate_per_min: float = 0.0,
    snr_db: float | None = None,
    jitter_pct: float | None = None,
    pause_ratio: float = 0.0,
    spectral_tilt_db: float | None = None,
    mfcc_delta_norm: float = 0.0,
    observed_actions: Sequence[str] | None = None,
) -> str:
    """Format a compact, token-efficient state summary over a recent 3-5s window."""
    if not estimates:
        return "No live observations available yet."

    latest = estimates[-1]
    t0, t1 = estimates[0].timestamp, latest.timestamp
    hrs = [e.hr_bpm for e in estimates if e.hr_bpm is not None]
    deltas = [e.hr_delta_bpm for e in estimates if e.hr_delta_bpm is not None]
    rmssds = [e.rmssd_ms for e in estimates if e.rmssd_ms is not None]
    arousals = [e.arousal_score for e in estimates]
    suppressions = [e.suppression_mismatch_index for e in estimates]
    sleeps = [e.sleepiness_score for e in estimates]
    vocals = [e.vocal_tension_score for e in estimates]
    occ_frac = float(np.mean([1.0 if e.occluded else 0.0 for e in estimates]))
    speech_frac = float(np.mean([1.0 if e.is_speech else 0.0 for e in estimates]))

    # Aggregate peak AU z-scores across the window
    au_peaks: Dict[str, float] = {}
    for est in estimates:
        for au, z in est.top_au_zscores.items():
            if au not in au_peaks or abs(z) > abs(au_peaks[au]):
                au_peaks[au] = float(z)
    top_aus = sorted(au_peaks.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
    au_str = ", ".join(f"{k}:{v:+.2f}sd" for k, v in top_aus) if top_aus else "none"

    hr_line = (
        f"HR={np.median(hrs):.1f}bpm (delta={np.median(deltas):+.1f}bpm vs base={baseline.hr_bpm_mean:.1f})"
        if hrs and deltas
        else f"HR=unavailable (base={baseline.hr_bpm_mean:.1f}bpm)"
    )
    rmssd_line = (
        f"RMSSD={np.median(rmssds):.1f}ms (base={baseline.rmssd_ms_mean:.1f}ms)"
        if rmssds and baseline.rmssd_ms_mean
        else (f"RMSSD={np.median(rmssds):.1f}ms" if rmssds else "RMSSD=unavailable")
    )
    snr_line = f"{snr_db:.1f}dB" if snr_db is not None else "n/a"

    voice_parts = [f"source={latest.audio_source_label}", f"self_speech={100*speech_frac:.0f}%"]
    if latest.pitch_hz is not None:
        voice_parts.append(f"F0={latest.pitch_hz:.0f}Hz")
    if latest.pitch_shift_semitones is not None:
        voice_parts.append(f"shift={latest.pitch_shift_semitones:+.1f}st")
    if jitter_pct is not None:
        voice_parts.append(f"jitter={jitter_pct:.2f}%")
    if spectral_tilt_db is not None:
        voice_parts.append(f"tilt={spectral_tilt_db:+.1f}dB")
    if mfcc_delta_norm > 0.0:
        voice_parts.append(f"mfcc_vel={mfcc_delta_norm:.2f}")
    if pause_ratio > 0.0:
        voice_parts.append(f"pause={100*pause_ratio:.0f}%")

    cues_str = "; ".join(latest.evidence_cues[:5]) if latest.evidence_cues else "none"
    spoof_part = ""
    if latest.antispoof_is_real is not None:
        spoof_part = f", liveness_real={latest.antispoof_is_real} (score={latest.antispoof_score or 0.0:.2f})"
    demo_part = ""
    if latest.age_estimate is not None or latest.gender_label is not None:
        demo_part = f", age={latest.age_estimate}, gender={latest.gender_label}"

    # Live check-ins use direct observations. The smoothed state can still describe
    # the preceding expression, and demographic estimates are irrelevant here.
    if observed_actions is not None:
        context = f"Visible expression: {', '.join(observed_actions) or 'none'}{spoof_part}"
    else:
        context = f"RuleState={latest.state_label} (conf={latest.confidence:.2f}{spoof_part}{demo_part})"

    return (
        f"Window: {t0:.1f}s..{t1:.1f}s | Calibrated={baseline.calibrated} | "
        f"Occluded={100*occ_frac:.0f}% | {context}.\n"
        f"Pulse & HRV: {hr_line}, {rmssd_line}, rPPG_SNR={snr_line}, stale={latest.rppg_stale}.\n"
        f"Facial & Sleepiness: arousal={np.mean(arousals):.2f}, suppression={np.mean(suppressions):.2f}, "
        f"sleepiness={np.max(sleeps):.2f}, PERCLOS={100*perclos:.0f}%, blink_rate={blink_rate_per_min:.0f}/m, "
        f"blink_dur={avg_blink_duration_ms:.0f}ms, yawn={yawn_active}, tongue={latest.tongue_activity:.2f}, "
        f"peak_AUs=[{au_str}].\n"
        f"Voice: {', '.join(voice_parts)}, vocal_tension={np.max(vocals):.2f}.\n"
        f"Cues: {cues_str}."
    )


def format_summary_state(summary: Mapping[str, Any]) -> str:
    """Convert a deterministic ``summary.json`` dict into a compact Kev state document."""
    b = summary.get("baseline", {})
    p = summary.get("physiology", {})
    v = summary.get("vocal", {})
    states = ", ".join(
        f"{s['state_label']}:{s['percent']}%" for s in summary.get("state_breakdown", [])[:5]
    ) or "none"
    aus = ", ".join(
        f"{a['au']}:+{a['peak_z_sd']}sd@{a['timestamp_s']}s" for a in summary.get("peak_aus", [])[:5]
    ) or "none"

    return (
        f"Session duration={summary.get('duration_s', 0.0)}s, "
        f"face_visible={summary.get('face_detected_percent', 0.0)}%, "
        f"occluded={summary.get('occluded_percent', 0.0)}%.\n"
        f"Baseline: calibrated={b.get('calibrated')}, rest_HR={b.get('hr_bpm_mean')}bpm, "
        f"rest_RMSSD={b.get('rmssd_ms_mean')}ms, rest_blink={b.get('blink_rate_mean')}/m, "
        f"rest_F0={b.get('pitch_hz_mean')}Hz.\n"
        f"Physiology: valid_HR_frac={p.get('valid_hr_fraction')}, "
        f"HR_min/med/max={p.get('hr_min_bpm')}/{p.get('hr_median_bpm')}/{p.get('hr_max_bpm')}bpm, "
        f"RMSSD_med={p.get('rmssd_median_ms')}ms, SNR_med={p.get('rppg_snr_median_db')}dB.\n"
        f"Affect & Voice: mean/max_arousal={summary.get('mean_arousal')}/{summary.get('max_arousal')}, "
        f"mean/max_suppression={summary.get('mean_suppression')}/{summary.get('max_suppression')}, "
        f"self_speech={100*float(v.get('self_speech_fraction', 0.0)):.1f}%, "
        f"surround_ignored={100*float(v.get('surround_noise_fraction', 0.0)):.1f}%, "
        f"max_vocal_tension={v.get('max_vocal_tension')}.\n"
        f"State breakdown: [{states}].\n"
        f"Peak AUs: [{aus}]."
    )


def parse_system_one_response(
    raw: Mapping[str, Any],
    state_text: str,
    timestamp: float,
    latency_ms: float,
) -> KevDecisionResult:
    """Parse standard ``POST /v1/systemone`` JSON payload into ``KevDecisionResult``."""
    answers = raw.get("answers", {})
    nouls: Dict[str, float] = {}
    choices: Dict[str, str] = {}
    choice_probs: Dict[str, Dict[str, float]] = {}
    scores: Dict[str, Any] = {}

    if isinstance(answers, Mapping):
        for q_name, ans in answers.items():
            if not isinstance(ans, Mapping):
                continue
            q_type = str(ans.get("type", ""))
            if q_type == "noul" or "noul" in ans:
                nouls[q_name] = float(ans.get("noul", 0.5))
            elif q_type == "choice" or "choice" in ans:
                choices[q_name] = str(ans.get("choice", ""))
                probs = ans.get("probabilities", {})
                if isinstance(probs, Mapping):
                    choice_probs[q_name] = {str(k): float(v) for k, v in probs.items()}
            elif q_type == "score" or "score" in ans:
                scores[q_name] = ans.get("score")

    return KevDecisionResult(
        timestamp=float(timestamp),
        model=str(raw.get("model", "kev")),
        state_text=state_text,
        nouls=nouls,
        choices=choices,
        choice_probs=choice_probs,
        scores=scores,
        latency_ms=float(latency_ms),
        ok=True,
        error="",
    )


class KevDecisionClient:
    """Lightweight HTTP client for ``jaredpalmer/kev`` / TypeSafe ``/v1/systemone``."""

    def __init__(self, config: SystemOneConfig | None = None) -> None:
        self.cfg = config or SystemOneConfig()

    def build_payload(
        self,
        state: str,
        questions: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        return {
            "model": self.cfg.model,
            "state": state,
            "questions": dict(questions or DEFAULT_AFFECT_QUESTIONS),
        }

    def decide(
        self,
        state: str,
        questions: Mapping[str, Mapping[str, Any]] | None = None,
        timestamp: float = 0.0,
    ) -> KevDecisionResult:
        """Send one prefill-only decision request to ``POST /v1/systemone``."""
        endpoint = self.cfg.base_url.rstrip("/") + "/v1/systemone"
        payload = self.build_payload(state, questions)
        body = json.dumps(payload).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"

        req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                raw_bytes = resp.read()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            parsed = json.loads(raw_bytes.decode("utf-8"))
            return parse_system_one_response(parsed, state, timestamp, latency_ms)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return KevDecisionResult(
                timestamp=float(timestamp),
                model=self.cfg.model,
                state_text=state,
                latency_ms=latency_ms,
                ok=False,
                error=str(exc),
            )


class AsyncKevMonitor:
    """Non-blocking background worker evaluating live states every ``eval_interval_s``.

    Drops intermediate snapshots ("latest wins") so slow HTTP calls never lag video FPS.
    """

    def __init__(
        self,
        config: SystemOneConfig | None = None,
        questions: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.cfg = config or SystemOneConfig()
        self.client = KevDecisionClient(self.cfg)
        self.questions = dict(questions or DEFAULT_AFFECT_QUESTIONS)

        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_flag = False
        self._pending_state: Optional[Tuple[float, str]] = None
        self._latest_result: Optional[KevDecisionResult] = None
        self._last_submit_t: float = -1e9
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Launch daemon worker thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_flag = False
        self._thread = threading.Thread(target=self._worker_loop, name="kev-decision-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal worker thread to exit cleanly."""
        self._stop_flag = True
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def submit_if_due(self, timestamp: float, state_text: str) -> None:
        """Schedule a state evaluation if ``eval_interval_s`` has elapsed."""
        if (timestamp - self._last_submit_t) < self.cfg.eval_interval_s:
            return
        self._last_submit_t = float(timestamp)
        with self._lock:
            self._pending_state = (float(timestamp), state_text)
        self._wakeup.set()

    def latest(self) -> Optional[KevDecisionResult]:
        """Return the most recent completed ``KevDecisionResult`` (or None)."""
        with self._lock:
            return self._latest_result

    def _worker_loop(self) -> None:
        while not self._stop_flag:
            self._wakeup.wait(timeout=0.25)
            self._wakeup.clear()
            if self._stop_flag:
                break

            with self._lock:
                job = self._pending_state
                self._pending_state = None
            if job is None:
                continue

            ts, state_text = job
            res = self.client.decide(state=state_text, questions=self.questions, timestamp=ts)
            with self._lock:
                self._latest_result = res

    def __enter__(self) -> "AsyncKevMonitor":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()
