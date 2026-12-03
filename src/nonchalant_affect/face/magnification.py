"""Lightweight temporal bandpass motion magnification for subtle facial micro-movements."""

from __future__ import annotations

from collections import deque
from typing import Deque

import cv2
import numpy as np
from scipy import signal as sp_signal


class TemporalMotionMagnifier:
    """Sliding-window Eulerian-style bandpass magnifier on stabilized patches or frames.

    Exaggerates subtle muscle tremors (e.g., 0.8–6.0 Hz micro-movements) for visual
    inspection or micro-expression preprocessing.
    """

    def __init__(
        self,
        fs: float = 30.0,
        low_hz: float = 0.8,
        high_hz: float = 6.0,
        alpha: float = 8.0,
        buffer_len: int = 32,
        blur_sigma: float = 1.0,
    ) -> None:
        self.fs = float(fs)
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.alpha = float(alpha)
        self.buffer_len = max(8, int(buffer_len))
        self.blur_sigma = float(blur_sigma)
        self._frames: Deque[np.ndarray] = deque(maxlen=self.buffer_len)

    def reset(self) -> None:
        """Clear buffered frames."""
        self._frames.clear()

    def process_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Push a frame and return a motion-magnified version of the latest frame."""
        small = cv2.GaussianBlur(frame_rgb.astype(np.float32), (0, 0), self.blur_sigma)
        self._frames.append(small)

        if len(self._frames) < 8:
            return frame_rgb.copy()

        stack = np.stack(self._frames, axis=0)  # (T, H, W, C)
        t_len = stack.shape[0]
        freqs = np.fft.rfftfreq(t_len, d=1.0 / max(1.0, self.fs))
        mean_frame = np.mean(stack, axis=0, keepdims=True)
        centered = stack - mean_frame

        spec = np.fft.rfft(centered, axis=0)
        band = (freqs >= self.low_hz) & (freqs <= self.high_hz)
        spec[~band] = 0.0
        motion_band = np.fft.irfft(spec, n=t_len, axis=0)

        # Magnify only the latest frame in the buffer
        latest_delta = motion_band[-1] * self.alpha
        magnified = np.clip(frame_rgb.astype(np.float32) + latest_delta, 0.0, 255.0)
        return magnified.astype(np.uint8)


def magnify_video_sequence(
    frames_rgb: np.ndarray,
    fs: float = 30.0,
    low_hz: float = 0.8,
    high_hz: float = 6.0,
    alpha: float = 8.0,
) -> np.ndarray:
    """Offline temporal motion magnification over a clip ``(T, H, W, C)``."""
    arr = np.asarray(frames_rgb, dtype=np.float32)
    if len(arr) < 8:
        return arr.astype(np.uint8)

    nyq = 0.5 * fs
    low = max(1e-3, min(0.95, low_hz / nyq))
    high = max(low + 1e-3, min(0.98, high_hz / nyq))
    sos = sp_signal.butter(2, [low, high], btype="bandpass", output="sos")

    centered = arr - np.mean(arr, axis=0, keepdims=True)
    filtered = sp_signal.sosfiltfilt(sos, centered, axis=0)
    magnified = np.clip(arr + alpha * filtered, 0.0, 255.0)
    return magnified.astype(np.uint8)
