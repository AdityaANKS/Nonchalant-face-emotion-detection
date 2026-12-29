"""Scalar Kalman heart-rate tracker with chi-squared innovation gating."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import numpy as np
from scipy.stats import chi2


@dataclass(slots=True)
class KalmanHRState:
    """Snapshot of Kalman heart-rate estimation at step k."""

    bpm: float
    variance: float
    gain: float
    innovation: float
    nis: float
    accepted: bool


def steady_state_kalman_gain(q: float, r: float) -> float:
    """Closed-form Riccati steady-state gain K* in (0, 1) (Theorem 6.2)."""
    q2 = float(q) ** 2
    r2 = max(1e-12, float(r) ** 2)
    return float((math.sqrt(q2 * q2 + 4.0 * q2 * r2) - q2) / (2.0 * r2))


def steady_state_kalman_variance(q: float, r: float) -> float:
    """Closed-form Riccati steady-state posterior error variance P* <= q*r."""
    q2 = float(q) ** 2
    r2 = max(1e-12, float(r) ** 2)
    return float(0.5 * q2 * (math.sqrt(1.0 + 4.0 * r2 / max(q2, 1e-12)) - 1.0))


class ScalarKalmanHRTracker:
    """Minimum-variance scalar random-walk HR estimator with chi-squared outlier gating."""

    def __init__(
        self,
        process_std_bpm: float = 3.2,
        meas_std_bpm: float = 4.0,
        chi2_alpha: float = 0.01,
        init_variance: float = 16.0,
        min_bpm: float = 42.0,
        max_bpm: float = 165.0,
        reanchor_streak: int = 4,
    ) -> None:
        self.q = max(1e-3, float(process_std_bpm))
        self.r = max(1e-3, float(meas_std_bpm))
        self.chi2_alpha = float(np.clip(chi2_alpha, 1e-6, 0.5))
        self.chi2_threshold = float(chi2.ppf(1.0 - self.chi2_alpha, df=1))
        self.init_variance = max(1e-3, float(init_variance))
        self.min_bpm = float(min_bpm)
        self.max_bpm = float(max_bpm)
        self.reanchor_streak = max(2, int(reanchor_streak))

        self.h: Optional[float] = None
        self.p: float = self.init_variance
        self._rejected_cluster: list[float] = []

    def reset(self) -> None:
        """Reset filter posterior state."""
        self.h = None
        self.p = self.init_variance
        self._rejected_cluster.clear()

    def _effective_meas_std(self, snr_db: float | None) -> float:
        if snr_db is None:
            return self.r
        scale = float(np.clip(1.0 + 0.30 * max(0.0, 2.5 - float(snr_db)), 0.70, 2.5))
        if snr_db >= 4.0:
            scale = 0.75
        return self.r * scale

    def update(
        self,
        z_bpm: float,
        dt_s: float = 1.0,
        snr_db: float | None = None,
    ) -> KalmanHRState:
        """Run Predict -> Chi-Squared Innovation Gate -> Update on measurement z_bpm."""
        z = float(np.clip(z_bpm, self.min_bpm, self.max_bpm))
        if self.h is None:
            self.h = z
            self.p = self.init_variance
            self._rejected_cluster.clear()
            return KalmanHRState(
                bpm=self.h,
                variance=self.p,
                gain=1.0,
                innovation=0.0,
                nis=0.0,
                accepted=True,
            )

        dt = max(0.05, float(dt_s))
        q_step2 = (self.q ** 2) * dt
        r_eff = self._effective_meas_std(snr_db)
        r2 = r_eff ** 2

        # Predict
        h_pred = self.h
        p_pred = self.p + q_step2

        # Innovation & normalized innovation squared (chi^2_1)
        nu = z - h_pred
        s_var = p_pred + r2
        nis = (nu * nu) / max(s_var, 1e-12)

        if nis > self.chi2_threshold:
            # Track consecutive consistent out-of-gate readings to allow real sustained step shifts
            if not self._rejected_cluster or abs(z - self._rejected_cluster[-1]) <= 8.0:
                self._rejected_cluster.append(z)
            else:
                self._rejected_cluster = [z]

            if len(self._rejected_cluster) < self.reanchor_streak:
                # Reject outlier: propagate state & grow uncertainty modestly
                self.p = min(p_pred, max(self.init_variance * 2.0, 64.0))
                return KalmanHRState(
                    bpm=self.h,
                    variance=self.p,
                    gain=0.0,
                    innovation=nu,
                    nis=nis,
                    accepted=False,
                )

            # Sustained regime shift confirmed across multiple evaluations -> re-inflate P_pred
            p_pred = max(p_pred, (nu * nu) / max(self.chi2_threshold * 0.5, 1.0))
            s_var = p_pred + r2
            self._rejected_cluster.clear()
        else:
            self._rejected_cluster.clear()

        # Kalman update
        k_gain = p_pred / max(s_var, 1e-12)
        self.h = float(np.clip(h_pred + k_gain * nu, self.min_bpm, self.max_bpm))
        self.p = max(1e-9, (1.0 - k_gain) * p_pred)
        return KalmanHRState(
            bpm=self.h,
            variance=self.p,
            gain=float(k_gain),
            innovation=float(nu),
            nis=float(nis),
            accepted=True,
        )
