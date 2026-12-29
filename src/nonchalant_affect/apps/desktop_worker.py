"""One processing thread, one pending UI frame. No camera access during setup."""
from collections import deque
from contextlib import ExitStack
from pathlib import Path
import sys
from time import perf_counter

from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from nonchalant_affect.apps.insights import guidance


def model_path():
    return Path(getattr(sys, "_MEIPASS", Path.cwd())) / "models/face_landmarker.task"


class Monitor(QThread):
    failed = Signal(str)

    def __init__(self, camera, preset, audio):
        super().__init__()
        self.camera, self.preset, self.audio = camera, preset, audio
        self.frames = deque(maxlen=1)
        self.reset = False

    def run(self):
        try:
            with ExitStack() as stack:
                self.process(stack)
        except Exception as exc:
            self.failed.emit(str(exc))

    def process(self, stack):
        import cv2
        from nonchalant_affect.apps.live_monitor import AffectPipelineSession, FacialDetector, MicrophoneStreamer
        from nonchalant_affect.apps.performance import Governor

        governor = Governor(self.preset)
        if not model_path().is_file():
            raise RuntimeError("Face model missing. Install the full desktop package or place face_landmarker.task in models.")
        detector = stack.enter_context(FacialDetector(model_path(), backend="mediapipe", auto_download=False))
        session = AffectPipelineSession(detector=detector)
        cap = cv2.VideoCapture(self.camera)
        stack.callback(cap.release)
        if not cap.isOpened():
            raise RuntimeError("Cannot open camera. Check camera permissions or try another camera number.")
        governor.configure(cap)
        start = perf_counter()
        mic = None
        if self.audio:
            mic = MicrophoneStreamer(config=session.cfg.audio)
            stack.callback(mic.stop)
            if not mic.start(t0=start):
                raise RuntimeError("Microphone unavailable. Check permissions or switch off the microphone.")
        last_display = last_audio = -1.0
        recent = deque(maxlen=45)
        vocal = previous = None
        blocked = False
        while not self.isInterruptionRequested():
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError("Camera disconnected. Reconnect it and start again.")
            tick = perf_counter()
            now = tick - start
            recent.append(now)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            obs = detector.detect(rgb, now)
            multiple = obs.tracked_faces_count > 1
            if self.reset or (multiple and not blocked):
                session.recalibrate()
                previous = vocal = None
                self.reset = False
            blocked = multiple
            governor.apply(session)
            if multiple:
                step = None
                quality = ("Multiple faces", "Analysis paused. Keep only yourself in view.")
            else:
                if mic and now - last_audio >= governor.budget.voice_s:
                    vocal = mic.analyze_latest(now, previous.face_dynamics.lip_motion if previous else 0,
                                               obs.detected, session.cfg.face.lip_motion_threshold)
                    last_audio = now
                step = session.step_frame(rgb, now, face_obs=obs, vocal=vocal)
                previous = step
            governor.observe(perf_counter() - tick, now)
            if now - last_display < 1 / governor.budget.preview_fps:
                continue
            last_display = now
            h, w = rgb.shape[:2]
            if step:
                quality = guidance(step, w, rgb[::12, ::12].mean())
            preview = cv2.flip(cv2.resize(rgb, (560, round(h * 560 / w))), 1)
            image = QImage(preview.data, 560, preview.shape[0], preview.strides[0],
                           QImage.Format.Format_RGB888).copy()
            fps = (len(recent) - 1) / max(0.001, now - recent[0])
            self.frames.append((image, step, quality, governor.name, fps, now))
