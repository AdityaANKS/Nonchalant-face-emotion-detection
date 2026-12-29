"""Nonchalant desktop. Starts offline, with all sensors and persistence off."""
from collections import deque
import os
from pathlib import Path
import sys
from time import monotonic

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QMessageBox, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from PySide6.QtWidgets import QTabWidget, QPlainTextEdit
from nonchalant_affect.apps.activity import actions, headline
from nonchalant_affect.apps.desktop_options import Options, details
from nonchalant_affect.apps.desktop_worker import Monitor, model_path
from nonchalant_affect.apps.insights import Feedback, features

STYLE = """
QWidget {background:#f3f6f7;color:#173743;font:10pt "Segoe UI";}
QFrame#card {background:white;border:1px solid #dfe8e9;border-radius:14px}
QLabel, QCheckBox {background:transparent}
QCheckBox::indicator {background:white;border:1px solid #719099;border-radius:4px;width:14px;height:14px}
QCheckBox::indicator:checked {background:#008777;border:3px double white}
QLabel#title {font:700 21pt "Segoe UI";color:#123444}
QLabel#small {color:#53707b;font:600 9pt "Segoe UI"}
QLabel#number {font:600 19pt "Segoe UI"}
QLabel#camera {background:#102f3e;color:#c1dadc;border-radius:10px;font:12pt "Segoe UI"}
QLabel#teal {color:#007664;font:600 11pt "Segoe UI"}
QPushButton,QComboBox,QSpinBox {background:#fff;border:1px solid #c7d7dc;border-radius:7px;padding:7px 11px}
QPushButton:hover {background:#e6f4f1}
QPushButton#primary {background:#007965;color:white;font-weight:bold;padding:9px 20px}
QPushButton#primary:hover {background:#005c50}
QPushButton:disabled, QComboBox:disabled, QSpinBox:disabled {color:#879da6;background:#edf2f3}
QProgressBar {background:#e3eeef;border:none;border-radius:3px;max-height:6px}
QProgressBar::chunk {background:#00a38a;border-radius:3px}
"""


class Trend(QWidget):
    def __init__(self):
        super().__init__()
        self.values = deque(maxlen=60)
        self.setMinimumHeight(64)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        for i in range(3):
            painter.setPen(QColor("#dae7ea"))
            y = 5 + i * (self.height() - 10) // 2
            painter.drawLine(0, y, self.width(), y)
        painter.setPen(QPen(QColor("#008c77"), 2.5))
        prev = None
        for i, bpm in enumerate(self.values):
            if bpm is None:
                prev = None
                continue
            point = (int((60 - len(self.values) + i) * self.width() / 59),
                     int(5 + (165 - bpm) * (self.height() - 10) / 125))
            if prev:
                painter.drawLine(*prev, *point)
            else:
                painter.drawPoint(*point)
            prev = point


def label(text, style=""):
    item = QLabel(text)
    item.setTextFormat(Qt.PlainText)
    item.setObjectName(style)
    return item


def card():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(18, 15, 18, 15)
    layout.setSpacing(8)
    return frame, layout


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Nonchalant  •  Private monitor")
        self.resize(1040, 735)
        self.setStyleSheet(STYLE)
        self.worker = self.vector = None
        self.feedback = Feedback()
        self.path = Path(os.getenv("LOCALAPPDATA", str(Path.home()))) / "Nonchalant/feedback.dpapi"
        self.closing = False
        self.last_sample = self.last_feedback = -100
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(label("Nonchalant", "title"))
        header.addStretch()
        self.status = label("Offline   /   Camera off", "teal")
        header.addWidget(self.status)
        root.addLayout(header)

        setup = QHBoxLayout()
        self.camera = QComboBox()
        self.camera.addItems([str(i) for i in range(16)])
        self.preset = QComboBox()
        self.preset.addItems(["Auto", "Eco", "Balanced", "Research"])
        self.audio = QCheckBox("Microphone")
        self.remember = QCheckBox("Remember feedback for 30 days")
        self.remember.setEnabled(sys.platform == "win32")
        self.remember.setToolTip("Only scores and your labels are saved, encrypted for your Windows account.")
        self.options = Options(self, self.path.parent)
        self.configure = QPushButton("Options")
        self.configure.clicked.connect(self.options.exec)
        self.start = QPushButton("Start session")
        self.start.setObjectName("primary")
        self.start.clicked.connect(self.toggle)
        for widget in (label("Camera"), self.camera, label("Mode"), self.preset, self.audio, self.remember):
            setup.addWidget(widget)
        setup.addStretch()
        setup.addWidget(self.configure)
        setup.addWidget(self.start)
        root.addLayout(setup)

        grid = QGridLayout()
        grid.setSpacing(12)
        grid.setColumnStretch(0, 6)
        grid.setColumnStretch(1, 4)
        root.addLayout(grid, 1)
        preview, left = card()
        grid.addWidget(preview, 0, 0)
        self.info = label("SETUP    /    CAMERA PREVIEW", "small")
        left.addWidget(self.info)
        self.view = label("", "camera")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.view.setMinimumSize(370, 210)
        left.addWidget(self.view, 1)
        self.activity = label("", "teal")
        self.activity.setWordWrap(True)
        left.addWidget(self.activity)
        self.recent = label("", "small")
        self.recent.setWordWrap(True)
        left.addWidget(self.recent)
        self.calibration = label("Baseline", "small")
        left.addWidget(self.calibration)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        left.addWidget(self.progress)
        signals, right = card()
        self.tabs = QTabWidget()
        self.tabs.addTab(signals, "Overview")
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setStyleSheet("background:white;padding:8px;border:0")
        self.tabs.addTab(self.details, "Live details")
        grid.addWidget(self.tabs, 0, 1)
        right.addWidget(label("SIGNAL CHECK", "small"))
        self.quality = label("", "teal")
        self.tip = label("")
        self.tip.setWordWrap(True)
        right.addWidget(self.quality)
        right.addWidget(self.tip)
        metrics = QGridLayout()
        self.numbers = []
        for i, title in enumerate(["Pulse · bpm", "RMSSD · ms", "Blinks / min"]):
            metrics.addWidget(label(title, "small"), 0, i)
            self.numbers.append(label("—", "number"))
            metrics.addWidget(self.numbers[-1], 1, i)
        right.addLayout(metrics)
        right.addWidget(label("PULSE ESTIMATE    /    LAST 60 SECONDS", "small"))
        self.trend = Trend()
        right.addWidget(self.trend, 1)
        right.addWidget(label("OBSERVATIONS    /    EXPERIMENTAL", "small"))
        self.state = label("", "teal")
        self.state.setWordWrap(True)
        self.cues = label("")
        self.cues.setWordWrap(True)
        right.addWidget(self.state)
        right.addWidget(self.cues)

        feedback, bottom = card()
        root.addWidget(feedback)
        row = QHBoxLayout()
        self.tags = []
        row.addWidget(label("How do you feel?", "teal"))
        for name in ("Calm", "Focused", "Tense", "Tired"):
            tag = QPushButton(name)
            tag.clicked.connect(lambda checked=False, text=name: self.record(text))
            self.tags.append(tag)
            row.addWidget(tag)
        undo = QPushButton("Undo")
        undo.clicked.connect(self.undo)
        row.addWidget(undo)
        row.addStretch()
        self.mark = QPushButton("Mark")
        self.mark.setToolTip("Mark an event when session saving is enabled")
        self.mark.clicked.connect(self.mark_event)
        row.addWidget(self.mark)
        self.reset = QPushButton("Recalibrate")
        self.reset.clicked.connect(self.recalibrate)
        row.addWidget(self.reset)
        clear = QPushButton("Delete feedback")
        clear.clicked.connect(self.clear)
        row.addWidget(clear)
        bottom.addLayout(row)
        self.note = label("", "small")
        bottom.addWidget(self.note)
        self.privacy = label("", "small")
        root.addWidget(self.privacy)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)
        self.idle()
        self.prune()
        self.expiry = QTimer(self)
        self.expiry.timeout.connect(self.prune)
        self.expiry.start(3600000)

    def prune(self):
        try:
            if self.feedback.path:
                self.feedback.prune()
            elif self.path.exists():
                Feedback(self.path)
        except Exception:
            self.note.setText("Stored feedback could not be read. Delete it or use session-only feedback.")

    def idle(self):
        self.view.setText("Find even light and sit comfortably.\n\nChoose your camera, then start a session.\nFacial actions appear as soon as tracking starts.")
        self.info.setText("SETUP    /    CAMERA PREVIEW")
        self.calibration.setText("Baseline learning runs in the background.")
        self.privacy.setText("Private by default    /    See Options for recording and models    /    Estimates cannot determine feelings.")
        self.activity.setText("Facial activity")
        self.recent.setText("Recent actions will appear here.")
        self.details.setPlainText("Start a session to inspect facial movement, pulse, voice and model output.")
        self.history = deque(maxlen=3)
        self.previous_actions = ()
        self.last_details = -1
        self.mark.setEnabled(False)
        self.progress.setValue(0)
        self.trend.values.clear()
        self.trend.update()
        self.last_sample = self.last_feedback = -100
        self.state.setText("Waiting for your baseline")
        self.cues.setText("Facial movement, pulse and optional voice cues will appear here.")
        self.quality.setText("Ready when you are")
        self.tip.setText("Use Auto to adapt processing to your laptop.")
        self.note.setText("Feedback is temporary unless you opt in. Saved labels and scores are encrypted for this Windows account.")
        self.status.setText("Offline   /   Camera off")
        for n in self.numbers:
            n.setText("—")
        for widget in self.tags + [self.reset]:
            widget.setEnabled(False)
        self.vector = None

    def toggle(self):
        if self.worker:
            self.worker.requestInterruption()
            self.start.setEnabled(False)
            self.start.setText("Stopping…")
            return
        try:
            self.feedback = Feedback(self.path if self.remember.isChecked() else None)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot load feedback", str(exc))
            return
        cfg = self.options.settings()
        self.worker = Monitor(self.camera.currentIndex(), self.preset.currentText().lower(), self.audio.isChecked(), **cfg)
        self.configure.setEnabled(False)
        self.mark.setEnabled(cfg["save_session"])
        self.privacy.setText("    /    ".join([
            "Saving telemetry" if cfg["save_session"] else "Session recording off",
            "Local Kev on" if cfg["kev_enabled"] else "Kev off",
            "DeepFace on" if cfg["deepface_enabled"] else "DeepFace off",
            "Motion magnified" if cfg["magnify"] else "Standard preview",
        ]))
        self.worker.failed.connect(self.error)
        self.worker.finished.connect(self.stopped)
        for widget in (self.camera, self.preset, self.audio, self.remember):
            widget.setEnabled(False)
        self.status.setText("Starting camera…")
        self.view.setText("Loading the local face model…")
        self.start.setText("Stop session")
        self.reset.setEnabled(True)
        self.worker.start()

    def error(self, msg):
        QMessageBox.warning(self, "Monitor stopped", msg)

    def stopped(self):
        folder = self.worker.options.get("session_dir")
        self.configure.setEnabled(True)
        self.worker.deleteLater()
        self.worker = None
        self.feedback = Feedback()
        self.idle()
        if folder and (folder / "summary.json").exists():
            self.privacy.setText(f"Session saved in {folder}")
        self.start.setText("Start session")
        for widget in (self.camera, self.preset, self.audio, self.start):
            widget.setEnabled(True)
        self.remember.setEnabled(sys.platform == "win32")
        self.remember.setChecked(False)
        if self.closing:
            self.close()

    def closeEvent(self, event):
        if self.worker:
            self.closing = True
            self.worker.requestInterruption()
            event.ignore()
        else:
            event.accept()

    def mark_event(self):
        if self.worker and self.mark.isEnabled():
            self.worker.marker = True

    def recalibrate(self):
        if self.worker:
            self.worker.frames.clear()
            self.worker.reset = True
            self.vector = None
            self.trend.values.clear()
            self.trend.update()

    def record(self, name):
        if self.vector is None or monotonic() - self.last_feedback < 3:
            return
        try:
            self.feedback.add(name, self.vector)
            self.last_feedback = monotonic()
        except Exception as exc:
            self.error(str(exc))

    def undo(self):
        try:
            self.feedback.undo()
            self.last_feedback = -100
        except Exception as exc:
            self.error(str(exc))

    def clear(self):
        if QMessageBox.question(self, "Delete feedback", "Remove all desktop labels and scores, including stored feedback?") == QMessageBox.Yes:
            try:
                self.path.unlink(missing_ok=True)
                self.feedback.rows.clear()
                self.note.setText("Feedback deleted.")
            except OSError as exc:
                self.error(str(exc))

    def refresh(self):
        if not self.worker or not self.worker.frames:
            return
        image, step, (quality, tip), mode, fps, now = self.worker.frames.pop()
        self.view.setPixmap(QPixmap.fromImage(image.scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)))
        self.status.setText("●  Camera on   /   Mic " + ("on" if self.audio.isChecked() else "off"))
        self.info.setText(f"LIVE    /    {mode.upper()}    /    {fps:.0f} FPS    /    {int(now//60):02}:{int(now%60):02}")
        self.quality.setText(quality)
        self.tip.setText(tip)
        ready = bool(step and step.is_calibrated)
        pct = int(100 * step.calibration_progress) if step else 0
        self.progress.setValue(pct)
        self.calibration.setText("Baseline ready" if ready else f"Learning baseline in background    /    {pct}%")
        self.activity.setText(headline(step))
        current = actions(step)
        if not step or not step.face_obs.detected:
            self.history.clear()
        for action in current:
            if action not in self.previous_actions:
                self.history.appendleft((now, action))
        self.previous_actions = current
        recent = [name for t, name in self.history if now - t < 8]
        self.recent.setText(("Recent    /    " + "   ·   ".join(dict.fromkeys(recent))) if recent
                            else ("Tracking visible movements" if step and step.face_obs.detected else "Tracking paused"))
        valid = quality == "Good"
        bpm = step.estimate.hr_bpm if valid else None
        rmssd = step.estimate.rmssd_ms if valid else None
        blinks = step.face_dynamics.blink_rate_per_min if step and step.face_obs.detected else None
        for n, value in zip(self.numbers, (bpm, rmssd, blinks)):
            n.setText("—" if value is None else f"{value:.0f}")
        if now - self.last_sample >= 1:
            self.last_sample = now
            self.trend.values.append(bpm)
            self.trend.update()
        if self.tabs.currentIndex() == 1 and (now - self.last_details >= .2 or not step):
            scroll = self.details.verticalScrollBar()
            position = scroll.value()
            self.details.setPlainText(details(step, self.worker, valid))
            scroll.setValue(position)
            self.last_details = now
        usable = bool(step and step.face_obs.detected and not step.roi.occluded)
        self.vector = features(step) if ready and valid and usable else None
        for tag in self.tags:
            tag.setEnabled(self.vector is not None and monotonic() - self.last_feedback >= 3)
        if ready and usable:
            e = step.estimate
            self.state.setText(e.state_label if not current or e.state_label != "Calm / Baseline Neutral" else "Visible expression")
            self.cues.setText(f"Arousal {e.arousal_score:.2f}    Load {e.cognitive_load_score:.2f}    Sleepiness {e.sleepiness_score:.2f}\n"
                              + ("  ·  ".join(e.evidence_cues[:2]) if valid else "Limited pulse information"))
        else:
            self.state.setText("Facial tracking" if usable else "Waiting for a clear face")
            self.cues.setText("Actions are shown under the preview. See Live details for individual measurements.")
        match = self.feedback.recall(self.vector) if self.vector else None
        hint = f"Similar to your past ‘{match}’ reports" if match else "Label a moment when the signal is good."
        storage = "Encrypted" if self.feedback.path else "Session only"
        self.note.setText(f"{storage}   /   {len(self.feedback.rows)} labels   /   {hint}")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = Window()
    if "--self-test" in sys.argv:
        from nonchalant_affect.apps.live_monitor import FacialDetector, AffectPipelineSession
        import numpy as np
        with FacialDetector(model_path(), backend="mediapipe", auto_download=False) as detector:
            session = AffectPipelineSession(detector=detector)
            session.step_frame(np.zeros((480, 640, 3), dtype=np.uint8), 0.1)
        return 0
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
