"""Temporal One-Euro filtering to remove landmark/blendshape jitter without blurring micro-expressions."""

from __future__ import annotations

import math
import numpy as np


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilterArray:
    """Vectorized One-Euro Filter (Casiez et al., CHI 2012) for NumPy arrays."""

    def __init__(
        self,
        min_cutoff: float = 1.4,
        beta: float = 0.12,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    def reset(self) -> None:
        """Clear filter state."""
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, timestamp: float, value: np.ndarray) -> np.ndarray:
        """Filter ``value`` sampled at ``timestamp`` (seconds)."""
        x = np.asarray(value, dtype=np.float64)
        if self._t_prev is None or self._x_prev is None or self._dx_prev is None:
            self._t_prev = float(timestamp)
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            return x.copy()

        dt = max(1e-4, float(timestamp) - self._t_prev)
        dx = (x - self._x_prev) / dt

        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-4))
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._t_prev = float(timestamp)
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()
