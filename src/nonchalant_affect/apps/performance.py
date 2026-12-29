"""Camera requests and time-based processing budgets shared by both front ends."""
from dataclasses import dataclass
import os

import psutil


@dataclass(frozen=True)
class Budget:
    width: int
    height: int
    pulse_s: float
    variability_s: float
    voice_s: float
    preview_fps: int


PRESETS = {
    "eco": Budget(640, 480, 1, 6, 0.5, 12),
    "balanced": Budget(1280, 720, 0.5, 5, 0.25, 20),
    "research": Budget(1920, 1080, 0.5, 2, 0.12, 30),
}


class Governor:
    """Auto backs off on sustained overload. Never decimate pulse samples."""
    def __init__(self, preset="auto"):
        self.auto = preset == "auto"
        self.limited = (os.cpu_count() or 1) <= 4 or psutil.virtual_memory().available < 3 * 1024**3
        self.name = ("eco" if self.limited else "balanced") if self.auto else preset
        self.budget = PRESETS[self.name]
        self.elapsed = self.busy = 0.0
        self.count = 0

    def configure(self, camera):
        import cv2
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.budget.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.budget.height)
        camera.set(cv2.CAP_PROP_FPS, 30)

    def observe(self, seconds, now):
        if not self.auto or self.limited:
            return
        self.busy += seconds
        self.count += 1
        if now - self.elapsed < 5:
            return
        cost = self.busy / self.count
        if cost > 0.030:
            self.name = "eco"
        elif cost < 0.016:
            self.name = "balanced"
        self.budget = PRESETS[self.name]
        self.elapsed, self.busy, self.count = now, 0.0, 0

    def apply(self, session):
        session.rppg_eval_interval_s = self.budget.pulse_s
        session.hrv_interval_s = self.budget.variability_s
