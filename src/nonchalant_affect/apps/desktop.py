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

from nonchalant_affect.apps.desktop_style import STYLE, Mark, Preview, ReviewDialog, FeelingDialog, FEELINGS


class Trend(QWidget):
    def __init__(self):
        super().__init__()
        self.values = deque(maxlen=60)
        self.setMinimumHeight(64)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        for i in range(3):
            painter.setPen(QColor("#303741"))
            y = 5 + i * (self.height() - 10) // 2
            painter.drawLine(0, y, self.width(), y)
        painter.setPen(QPen(QColor("#96e4d0"), 2.5))
        if not any(self.values):
            painter.setPen(QColor("#aeb9c5"))
            painter.drawText(self.rect(), Qt.AlignCenter, "Waiting for pulse readings")
            return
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
        self.resize(1110, 760)
        self.report = self.dialog = None
        self.saved = False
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
        header.addWidget(Mark())
        header.addSpacing(4)
        header.addWidget(label("Nonchalant", "title"))
        header.addSpacing(12)
        header.addWidget(label("  /   LIVE MONITOR", "mono"))
        header.addStretch()
        self.status = label("Offline   /   Camera off", "teal")
        header.addWidget(self.status)
        self.review_button = QPushButton("Last summary")
        self.review_button.clicked.connect(self.show_review)
        self.review_button.hide()
        header.addSpacing(10)
        header.addWidget(self.review_button)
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
        self.options.finished.connect(self.update_privacy)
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
        self.info = label("CAMERA PREVIEW", "mono")
        left.addWidget(self.info)
        self.view = Preview()
        self.view.setObjectName("camera")
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.view.setMinimumSize(370, 210)
        left.addWidget(self.view, 1)
        self.activity = label("", "action")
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
        self.details.setPlaceholderText("Waiting for data")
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
        for name in ("Calm", "Happy", "Focused", "Tired"):
            tag = QPushButton(name)
            tag.clicked.connect(lambda checked=False, text=name: self.record(text))
            self.tags.append(tag)
            row.addWidget(tag)
        self.more = QPushButton("More…")
        self.more.clicked.connect(self.more_feelings)
        self.tags.append(self.more)
        row.addWidget(self.more)
        undo = QPushButton("Undo")
        undo.clicked.connect(self.undo)
        row.addWidget(undo)
        row.addStretch()
        self.mark = QPushButton("Mark")
        self.mark.setToolTip("Add a timestamp to the session summary")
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
        self.suggestion = QPushButton()
        self.suggestion.setObjectName("suggest")
        self.suggestion.setToolTip("Record this suggestion only if it matches how you feel.")
        self.suggestion.clicked.connect(self.accept_suggestion)
        self.suggestion.hide()
        footer = QHBoxLayout()
        self.note.setWordWrap(True)
        footer.addWidget(self.note, 1)
        footer.addWidget(self.suggestion)
        bottom.addLayout(footer)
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

    def update_privacy(self):
        kev = "Local Kev selected    /    " if self.options.flags["kev_enabled"].isChecked() else ""
        saving = self.options.flags["save_session"].isChecked()
        self.privacy.setText(kev + ("Session recording selected" if saving else "Session summary stays in memory"))

    def idle(self):
        self.view.setText("Camera off")
        self.info.setText("CAMERA PREVIEW")
        self.calibration.setText("Baseline learning starts automatically.")
        self.update_privacy()
        self.activity.setText("Facial activity")
        self.recent.setText("Smiles, blinks and other actions appear here as you move.")
        self.details.setPlainText("Start a session to inspect facial movement, pulse, voice and model output.")
        self.history = deque(maxlen=3)
        self.previous_actions = ()
        self.last_details = -1
        self.mark.setEnabled(False)
        self.suggestion.hide()
        self.pending_feeling = None
        self.tabs.setCurrentIndex(0)
        self.progress.setValue(0)
        self.trend.values.clear()
        self.trend.update()
        self.last_sample = self.last_feedback = -100
        self.state.setText("No observations yet")
        self.cues.setText("Open Live details for individual signals and measurements.")
        self.quality.setText("Ready to start")
        self.tip.setText("Choose a camera and use even lighting.")
        self.note.setText("Labels are temporary by default. Saved feedback is encrypted for this Windows account.")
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
        self.report = None
        self.review_button.hide()
        cfg = self.options.settings()
        self.worker = Monitor(self.camera.currentIndex(), self.preset.currentText().lower(), self.audio.isChecked(), **cfg)
        self.configure.setEnabled(False)
        self.mark.setEnabled(True)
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
        self.report = self.worker.review
        folder = self.worker.options.get("session_dir")
        self.configure.setEnabled(True)
        self.worker.deleteLater()
        self.worker = None
        self.feedback = Feedback()
        self.idle()
        self.saved = bool(folder and (folder / "activity.txt").exists())
        if self.saved:
            self.privacy.setText(f"Session saved in {folder}")
        self.start.setText("Start session")
        for widget in (self.camera, self.preset, self.audio, self.start):
            widget.setEnabled(True)
        self.remember.setEnabled(sys.platform == "win32")
        self.remember.setChecked(False)
        if self.report is not None and self.report.start is not None:
            self.review_button.show()
            self.show_review()
        elif self.closing:
            self.close()

    def show_review(self):
        if self.report is None or self.dialog is not None:
            return
        self.dialog = ReviewDialog(self, self.report, self.saved)
        self.dialog.finished.connect(self.review_closed)
        self.dialog.open()

    def review_closed(self, result):
        self.dialog.deleteLater()
        self.dialog = None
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

    def more_feelings(self):
        sample = self.vector
        session = self.worker
        dialog = FeelingDialog(self)
        if dialog.exec() and self.worker is session and session is not None:
            self.record(dialog.choice, sample)
        dialog.deleteLater()

    def accept_suggestion(self):
        if self.pending_feeling:
            self.record(self.pending_feeling)

    def record(self, name, sample=None):
        vector = self.vector if sample is None else sample
        if vector is None or monotonic() - self.last_feedback < 3:
            return
        try:
            self.feedback.add(name, vector)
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
        kev = ""
        if self.worker.options.get("kev_enabled"):
            result = self.worker.kev
            kev = "   /   Kev " + ("waiting" if result is None else "local" if result.ok else "offline")
        self.status.setText("●  Camera on   /   Mic " + ("on" if self.audio.isChecked() else "off") + kev)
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
        self.vector = features(step) if ready and usable else None
        self.pending_feeling = None
        kev = self.worker.kev
        if self.vector is not None and kev and kev.ok and 0 <= now - kev.timestamp <= 8:
            candidate = kev.choices.get("check_in", "").title()
            if candidate in FEELINGS:
                self.pending_feeling = candidate
        self.suggestion.setVisible(bool(self.pending_feeling))
        if self.pending_feeling:
            self.suggestion.setText(f"Kev suggests {self.pending_feeling}   ·   Use")
            self.suggestion.setEnabled(monotonic() - self.last_feedback >= 3)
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
        hint = f"Similar to your past ‘{match}’ reports" if match else "Choose More for additional feelings."
        if not ready:
            hint = "Feedback unlocks after baseline learning."
        elif self.feedback.rows:
            hint = f"Last label: {self.feedback.rows[-1][1]}   /   {hint}"
        storage = "Encrypted" if self.feedback.path else "Session only"
        self.note.setText(f"{storage}   /   {len(self.feedback.rows)} labels   /   {hint}")


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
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
