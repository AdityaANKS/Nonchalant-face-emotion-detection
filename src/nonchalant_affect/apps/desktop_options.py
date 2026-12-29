"""Optional analysis modules and details for the live desktop monitor."""
from datetime import datetime
import os
from importlib.util import find_spec
from pathlib import Path

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QLabel, QLineEdit,
                               QVBoxLayout)

from nonchalant_affect.apps.activity import actions


class Options(QDialog):
    def __init__(self, parent, folder):
        super().__init__(parent)
        self.setWindowTitle("Monitor options")
        self.folder = folder
        self.resize(520, 470)
        layout = QVBoxLayout(self)
        self.flags = {}
        torch = find_spec("torch") is not None
        deepface = torch and find_spec("deepface") is not None
        self.checkpoint = Path("models/multimodal_fusion.pt")
        for key, title, available in [
            ("outlines", "Outline pulse sampling regions on the face", True),
            ("magnify", "Magnify subtle movements in the preview", True),
            ("lock_exposure", "Request fixed camera exposure", True),
            ("save_session", "Save plaintext telemetry, events and summaries locally", True),
            ("kev_enabled", "Send observations to local Kev at 127.0.0.1:8009", True),
            ("deepface_antispoof", "DeepFace liveness", deepface),
            ("deepface_age_gender", "Estimate age and gender", deepface),
            ("deepface_recognition", "Match encrypted face profiles", deepface),
            ("fusion_ckpt", "Trained fusion model (requires models/multimodal_fusion.pt)",
             torch and self.checkpoint.exists()),
        ]:
            box = QCheckBox(title)
            box.setEnabled(available)
            self.flags[key] = box
            layout.addWidget(box)
        self.flags["kev_enabled"].setChecked(os.environ.get("NONCHALANT_LOCAL_KEV") == "1")
        self.name = QLineEdit()
        self.name.setPlaceholderText("Optional name to enroll or update an encrypted profile")
        self.name.setEnabled(False)
        self.flags["deepface_recognition"].toggled.connect(self.name.setEnabled)
        layout.addWidget(self.name)
        text = ("DeepFace can download missing weights." if deepface else
                "For DeepFace and PyTorch, open Start Full Desktop.cmd in the project with its full Python environment.")
        info = QLabel(text + f"\nSessions and desktop profiles use {folder}.")
        info.setWordWrap(True)
        layout.addWidget(info)
        close = QDialogButtonBox(QDialogButtonBox.Close)
        close.rejected.connect(self.accept)
        layout.addWidget(close)

    def settings(self):
        cfg = {k: v.isEnabled() and v.isChecked() for k, v in self.flags.items()}
        cfg["deepface_enabled"] = any(cfg[k] for k in cfg if k.startswith("deepface_"))
        cfg["profile_db_path"] = self.folder / "profiles.dpapi"
        cfg["auto_load_profile"] = cfg["deepface_recognition"]
        if cfg["deepface_recognition"] and self.name.text().strip():
            cfg["profile_name"] = self.name.text().strip()
        cfg["fusion_ckpt"] = self.checkpoint if cfg["fusion_ckpt"] else None
        if cfg["save_session"]:
            cfg["session_dir"] = self.folder / "sessions" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return cfg


def details(step, worker, pulse_ok):
    if not step or not step.face_obs.detected:
        return "Waiting for a single face"
    e, f, voice = step.estimate, step.face_dynamics, step.vocal
    units = sorted(f.aus.items(), key=lambda pair: pair[1], reverse=True)
    lines = [
        "FACIAL ACTIVITY",
        "  ·  ".join(actions(step)) or "No pronounced movement",
        "  ".join(f"{key} {value:.2f}" for key, value in units[:4]),
        f"Asymmetry {f.asymmetry_index:.2f}    Gaze shift {f.gaze_aversion_score:.2f}",
        f"Tongue {f.tongue_activity:.2f}    Lip motion {f.lip_motion:.3f}",
        f"Eye closure {f.perclos:.0%}    Blink duration {f.avg_blink_duration_ms:.0f} ms",
        f"Eyes closed {f.eyes_closed_duration_s:.1f} s    Yawn {'yes' if f.yawn_active else 'no'}",
        "", "PULSE QUALITY",
    ]
    if step.pulse:
        lines.append(f"SQI {step.pulse.sqi:.2f}    SNR {step.pulse.snr_db:.1f} dB    {step.pulse.method_used}")
    if pulse_ok and step.hrv:
        h = step.hrv
        for k, value, unit in [("HR change", e.hr_delta_bpm, "bpm"), ("SDNN", h.sdnn_ms, "ms"),
                               ("pNN50", h.pnn50 * 100 if h.pnn50 is not None else None, "%"), ("LF/HF", h.lf_hf_ratio, "")]:
            if value is not None:
                lines.append(f"{k}  {value:.2f} {unit}")
    else:
        lines.append("Pulse unavailable")
    lines.extend(["", "VOICE"])
    if voice:
        lines.append(f"{voice.audio_source_label}    Mic level {voice.mic_level_norm:.0%}")
        if voice.pitch_hz:
            lines.append(f"Pitch {voice.pitch_hz:.0f} Hz    Tension {e.vocal_tension_score:.2f}")
        if voice.jitter_pct is not None:
            lines.append(f"Jitter {voice.jitter_pct:.2f}%")
    else:
        lines.append("Microphone off or warming up")
    lines.extend(["", "EXPERIMENTAL ESTIMATES"])
    if step.is_calibrated and not step.roi.occluded:
        lines.extend([e.state_label, f"Confidence {e.confidence:.0%}    Valence {e.valence_tendency:+.2f}",
                      f"Arousal {e.arousal_score:.2f}    Suppression {e.suppression_mismatch_index:.2f}",
                      f"Load {e.cognitive_load_score:.2f}    Sleepiness {e.sleepiness_score:.2f}"])
        if not pulse_ok:
            lines.append("Pulse unreliable • interpret scores cautiously")
        lines.extend(e.evidence_cues)
        if e.top_au_zscores:
            lines.append("Baseline deviations")
            lines.extend(f"{key}  {value:+.1f} SD" for key, value in e.top_au_zscores.items())
        if e.state_probabilities:
            lines.append("Model scores")
            for key, value in sorted(e.state_probabilities.items(), key=lambda pair: -pair[1])[:3]:
                lines.append(f"{key.replace('_', ' ')}  {value:.0%}")
    else:
        lines.append("Learning baseline or face partially hidden")
    if worker.options.get("deepface_enabled"):
        lines.extend(["", "DEEPFACE"])
        d = step.deepface
        if not d or not d.ready:
            lines.append(d.error if d and d.error else "Loading models…")
        else:
            lines.append(f"Device {d.device}")
            if d.age is not None:
                lines.append(f"Age estimate {d.age:.0f}    Gender estimate {d.gender or '—'}")
            if d.antispoof_is_real is not None:
                lines.append("Liveness " + ("passed" if d.antispoof_is_real else "alert"))
            if e.profile_id:
                lines.append(f"Profile {e.profile_id}")
            if d.error:
                lines.append(d.error)
    if worker.options.get("kev_enabled"):
        kev = worker.kev
        lines.extend(["", "KEV"])
        if kev and kev.ok:
            lines.extend(f"{key}  {value}" for key, value in kev.choices.items())
            lines.extend(f"{key}  {value:.0%}" for key, value in kev.nouls.items())
        else:
            lines.append("Offline" if kev else "Waiting for baseline")
    if worker.gpu:
        lines.extend(["", worker.gpu])
    return "\n".join(lines)
