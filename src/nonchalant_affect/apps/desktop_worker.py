"""Qt adapter for the same processing loop as the CLI. Queue only the latest preview."""
from collections import deque
from pathlib import Path
import sys

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from nonchalant_affect.apps.insights import guidance


def model_path():
    return Path(getattr(sys, "_MEIPASS", Path.cwd())) / "models/face_landmarker.task"


class Monitor(QThread):
    failed = Signal(str)

    def __init__(self, camera, preset, audio, **options):
        super().__init__()
        self.camera, self.preset, self.audio = camera, preset, audio
        self.outlines = options.pop("outlines", False)
        self.options = options
        self.frames = deque(maxlen=1)
        self.reset = self.marker = False
        self.last_display = -1
        self.kev = self.gpu = None
        self.review = None
        self.hidden = False

    def run(self):
        try:
            from nonchalant_affect.apps.live_monitor import run_live_monitor
            if not model_path().is_file():
                raise RuntimeError("Face model missing. Place face_landmarker.task in models.")
            run_live_monitor(source=self.camera, preset=self.preset, enable_audio=self.audio,
                             backend="mediapipe", model_path=model_path(), headless=True,
                             desktop=self, **self.options)
        except Exception as exc:
            self.failed.emit(str(exc))

    def present(self, rgb, step, governor, now, fps, magnifier, kev, gpu):
        import cv2
        if now - self.last_display < 1 / governor.budget.preview_fps and (step is None) == self.hidden:
            return
        self.hidden = step is None
        self.last_display = now
        self.kev, self.gpu = kev, gpu
        h, w = rgb.shape[:2]
        quality = ("Multiple faces", "Analysis paused until one face is in view.")
        if step:
            quality = guidance(step, w, rgb[::12, ::12].mean())
        preview = cv2.resize(rgb, (560, round(h * 560 / w)))
        if magnifier and step:
            small = cv2.resize(preview, (224, round(h * 224 / w)))
            magnifier.fs = max(1, min(fps, governor.budget.preview_fps))
            preview = cv2.resize(magnifier.process_frame(small), (560, preview.shape[0]))
        if self.outlines and step and step.face_obs.detected:
            for poly in step.roi.polygons.values():
                if len(poly) >= 3:
                    cv2.polylines(preview, [(poly * (560 / w)).astype("int32")],
                                  True, (58, 243, 199), 1, cv2.LINE_AA)
        preview = cv2.flip(preview, 1)
        image = QImage(preview.data, 560, preview.shape[0], preview.strides[0],
                       QImage.Format.Format_RGB888).copy()
        self.frames.append((image, step, quality, governor.name, fps, now))
