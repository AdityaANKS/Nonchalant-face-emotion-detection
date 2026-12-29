"""HMM smoothing, conformal prediction sets, dwell-time bounds, and convex calibration/QP."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import optimize
from scipy.special import logsumexp


STATE_PROB_NAMES: Tuple[str, ...] = (
    "calm_neutral",
    "subtle_positive",
    "focused_cognitive_load",
    "suppressed_stress",
    "unmasked_tension",
    "drowsy_fatigued",
)


def normalized_predictive_entropy(probs: Mapping[str, float] | Sequence[float]) -> float:
    """Compute scale-free predictive uncertainty H(p) / ln(K) in [0, 1] (Theorem 5.4)."""
    if isinstance(probs, Mapping):
        arr = np.asarray([float(v) for v in probs.values()], dtype=np.float64)
    else:
        arr = np.asarray(probs, dtype=np.float64)
    k = len(arr)
    if k <= 1:
        return 0.0
    arr = np.maximum(arr, 0.0)
    total = float(np.sum(arr))
    if total <= 1e-12:
        return 1.0
    p = arr / total
    nz = p > 1e-15
    h = -float(np.sum(p[nz] * np.log(p[nz])))
    return float(np.clip(h / float(np.log(k)), 0.0, 1.0))


class AffectHMM:
    """Log-domain Hidden Markov Model for smoothing 6-state affect posteriors (Section 6.4)."""

    def __init__(
        self,
        state_names: Sequence[str] = STATE_PROB_NAMES,
        stay_prob: float = 0.85,
        transition_matrix: np.ndarray | None = None,
    ) -> None:
        self.state_names = tuple(state_names)
        k = len(self.state_names)
        if k < 2:
            raise ValueError("AffectHMM requires at least 2 states.")

        if transition_matrix is not None:
            t_mat = np.asarray(transition_matrix, dtype=np.float64)
            if t_mat.shape != (k, k):
                raise ValueError(f"Expected transition_matrix shape ({k}, {k}), got {t_mat.shape}.")
            row_sums = np.maximum(np.sum(t_mat, axis=1, keepdims=True), 1e-12)
            self.T = t_mat / row_sums
        else:
            stay = float(np.clip(stay_prob, 0.05, 0.999))
            off = (1.0 - stay) / float(k - 1)
            self.T = np.full((k, k), off, dtype=np.float64)
            np.fill_diagonal(self.T, stay)

        self.log_T = np.log(np.maximum(self.T, 1e-15))
        self.log_init = np.full(k, -np.log(float(k)), dtype=np.float64)
        self._log_alpha: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset online forward filter state."""
        self._log_alpha = None

    def _to_vec(self, emission: Mapping[str, float] | Sequence[float]) -> np.ndarray:
        if isinstance(emission, Mapping):
            vec = np.asarray([float(emission.get(name, 1e-6)) for name in self.state_names], dtype=np.float64)
        else:
            vec = np.asarray(emission, dtype=np.float64)
        vec = np.maximum(vec, 1e-9)
        return vec / max(float(np.sum(vec)), 1e-12)

    def step(self, emission: Mapping[str, float] | Sequence[float]) -> Dict[str, float]:
        """Causal log-domain forward update returning smoothed posterior probabilities."""
        log_e = np.log(self._to_vec(emission))
        if self._log_alpha is None:
            log_a = self.log_init + log_e
        else:
            # alpha_t(i) = ln e_i(t) + logsumexp_j (alpha_{t-1}(j) + ln T_{ji})
            log_pred = logsumexp(self._log_alpha[:, None] + self.log_T, axis=0)
            log_a = log_e + log_pred
        log_a = log_a - logsumexp(log_a)
        self._log_alpha = log_a
        probs = np.exp(log_a)
        probs = probs / max(float(np.sum(probs)), 1e-12)
        return {name: round(float(p), 4) for name, p in zip(self.state_names, probs)}

    def forward_backward(
        self, emissions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact log-domain forward-backward smoothing (Eqs. 6.4 forward/backward)."""
        em = np.maximum(np.asarray(emissions, dtype=np.float64), 1e-9)
        em = em / np.maximum(np.sum(em, axis=1, keepdims=True), 1e-12)
        t_len, k = em.shape
        log_e = np.log(em)

        log_alpha = np.empty((t_len, k), dtype=np.float64)
        log_alpha[0] = self.log_init + log_e[0]
        for t in range(1, t_len):
            log_alpha[t] = log_e[t] + logsumexp(log_alpha[t - 1, :, None] + self.log_T, axis=0)

        log_beta = np.zeros((t_len, k), dtype=np.float64)
        for t in range(t_len - 2, -1, -1):
            log_beta[t] = logsumexp(self.log_T + log_e[t + 1, None, :] + log_beta[t + 1, None, :], axis=1)

        log_gamma = log_alpha + log_beta
        log_gamma = log_gamma - logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)
        return gamma, log_alpha, log_beta

    def viterbi(self, emissions: np.ndarray) -> Tuple[np.ndarray, float]:
        """Log-domain Viterbi MAP state sequence decoding."""
        em = np.maximum(np.asarray(emissions, dtype=np.float64), 1e-9)
        em = em / np.maximum(np.sum(em, axis=1, keepdims=True), 1e-12)
        t_len, k = em.shape
        log_e = np.log(em)

        v = np.empty((t_len, k), dtype=np.float64)
        bp = np.zeros((t_len, k), dtype=np.int64)
        v[0] = self.log_init + log_e[0]
        for t in range(1, t_len):
            scores = v[t - 1, :, None] + self.log_T
            bp[t] = np.argmax(scores, axis=0)
            v[t] = log_e[t] + np.max(scores, axis=0)

        path = np.empty(t_len, dtype=np.int64)
        path[-1] = int(np.argmax(v[-1]))
        best_logp = float(v[-1, path[-1]])
        for t in range(t_len - 2, -1, -1):
            path[t] = bp[t + 1, path[t + 1]]
        return path, best_logp


class ConformalAffectPredictor:
    """Split conformal predictor providing distribution-free >= (1-alpha) set coverage."""

    def __init__(
        self,
        state_names: Sequence[str] = STATE_PROB_NAMES,
        alpha: float = 0.10,
    ) -> None:
        self.state_names = tuple(state_names)
        self.alpha = float(np.clip(alpha, 1e-4, 0.99))
        self.q_hat: float = 1.0
        self.fitted: bool = False

    def fit(self, calibration_probs: np.ndarray, true_labels: np.ndarray) -> float:
        """Compute finite-sample conformal quantile q_hat on exchangeable calibration data."""
        probs = np.asarray(calibration_probs, dtype=np.float64)
        labels = np.asarray(true_labels, dtype=np.int64).reshape(-1)
        n = len(labels)
        if n == 0 or len(probs) != n:
            raise ValueError("calibration_probs and true_labels must have equal non-zero length.")

        scores = 1.0 - np.clip(probs[np.arange(n), labels], 0.0, 1.0)
        sorted_scores = np.sort(scores)
        rank = int(np.ceil((n + 1) * (1.0 - self.alpha)))
        if rank > n:
            self.q_hat = 1.0
        else:
            self.q_hat = float(sorted_scores[max(0, rank - 1)])
        self.fitted = True
        return self.q_hat

    def predict_set(self, probs: Mapping[str, float] | Sequence[float]) -> Tuple[str, ...]:
        """Return conformal prediction set C(L) = {c : p_c >= 1 - q_hat}."""
        if isinstance(probs, Mapping):
            pairs = [(str(name), float(probs.get(name, 0.0))) for name in self.state_names]
        else:
            arr = np.asarray(probs, dtype=np.float64)
            pairs = [(str(name), float(arr[i])) for i, name in enumerate(self.state_names)]

        thresh = 1.0 - self.q_hat
        selected = [(name, p) for name, p in pairs if p >= thresh - 1e-12]
        if not selected and pairs:
            # Fallback to highest-probability class only if q_hat < 1 - max_p
            best = max(pairs, key=lambda kv: kv[1])
            return (best[0],) if self.q_hat >= 1.0 - 1e-12 else ()
        selected.sort(key=lambda kv: kv[1], reverse=True)
        return tuple(name for name, _ in selected)


class DwellTimeFilter:
    """Discrete dwell-time gate guaranteeing <= floor(M / d) transitions in M updates."""

    def __init__(self, min_dwell_updates: int = 1) -> None:
        self.min_dwell = max(1, int(min_dwell_updates))
        self._active: Optional[str] = None
        self._candidate: Optional[str] = None
        self._streak: int = 0

    def reset(self) -> None:
        """Reset dwell state."""
        self._active = None
        self._candidate = None
        self._streak = 0

    def update(self, raw_label: str, immediate: bool = False) -> str:
        """Filter raw_label through a min_dwell consecutive-update gate."""
        if immediate or self._active is None or self.min_dwell <= 1:
            self._active = raw_label
            self._candidate = None
            self._streak = 0
            return raw_label

        if raw_label == self._active:
            self._candidate = None
            self._streak = 0
            return self._active

        if self._candidate != raw_label:
            self._candidate = raw_label
            self._streak = 1
        else:
            self._streak += 1

        if self._streak >= self.min_dwell:
            self._active = raw_label
            self._candidate = None
            self._streak = 0
        return self._active


def fit_temperature_newton(
    logits: np.ndarray,
    labels: np.ndarray,
    init_gamma: float = 1.0,
    max_iter: int = 50,
    tol: float = 1e-9,
) -> float:
    """Find global optimal inverse temperature gamma > 0 minimizing convex NLL (Theorem 7.1)."""
    l_mat = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n, _ = l_mat.shape
    if n == 0 or len(y) != n:
        raise ValueError("logits and labels must have equal non-zero length.")

    l_true = l_mat[np.arange(n), y]

    def _nll_grad_hess(gamma_val: float) -> Tuple[float, float, float]:
        scaled = gamma_val * l_mat
        lse = logsumexp(scaled, axis=1)
        probs = np.exp(scaled - lse[:, None])
        nll = float(np.mean(lse - gamma_val * l_true))
        exp_l = np.sum(probs * l_mat, axis=1)
        exp_l2 = np.sum(probs * (l_mat ** 2), axis=1)
        grad = float(np.mean(exp_l - l_true))
        hess = float(np.mean(np.maximum(0.0, exp_l2 - exp_l ** 2)))
        return nll, grad, hess

    gamma = max(1e-3, float(init_gamma))
    for _ in range(max_iter):
        nll, grad, hess = _nll_grad_hess(gamma)
        if abs(grad) <= tol or hess <= 1e-14:
            break
        step = grad / hess
        step_scale = 1.0
        while step_scale >= 1e-6:
            cand = gamma - step_scale * step
            if cand > 1e-4:
                cand_nll, _, _ = _nll_grad_hess(cand)
                if cand_nll <= nll + 1e-12:
                    gamma = cand
                    break
            step_scale *= 0.5
        if abs(step_scale * step) <= tol:
            break
    return float(gamma)


def solve_simplex_fusion_qp(
    sigma: np.ndarray,
    c: np.ndarray,
) -> np.ndarray:
    """Solve min_{w >= 0, 1^T w = 1} 0.5 w^T Sigma w - c^T w on the simplex (Theorem 7.2)."""
    sig = np.asarray(sigma, dtype=np.float64)
    c_vec = np.asarray(c, dtype=np.float64).reshape(-1)
    k = len(c_vec)
    if sig.shape != (k, k):
        raise ValueError(f"Expected sigma shape ({k}, {k}), got {sig.shape}.")
    sig = 0.5 * (sig + sig.T)

    # Initial SLSQP solution followed by exact active-set KKT system solve on support A
    w0 = np.full(k, 1.0 / float(k), dtype=np.float64)
    res = optimize.minimize(
        fun=lambda w: float(0.5 * (w @ sig @ w) - (c_vec @ w)),
        x0=w0,
        jac=lambda w: sig @ w - c_vec,
        bounds=[(0.0, None)] * k,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(k)},
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 300},
    )
    w_opt = np.maximum(res.x, 0.0)
    w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)

    # Exact closed-form KKT refinement on active set A = {j : w_j > 1e-8}
    active = np.where(w_opt > 1e-8)[0]
    if len(active) >= 1:
        sig_a = sig[np.ix_(active, active)]
        c_a = c_vec[active]
        ones_a = np.ones(len(active), dtype=np.float64)
        try:
            inv_ones = np.linalg.solve(sig_a, ones_a)
            inv_c = np.linalg.solve(sig_a, c_a)
            denom = float(ones_a @ inv_ones)
            if abs(denom) > 1e-12:
                nu = (float(ones_a @ inv_c) - 1.0) / denom
                w_a = np.linalg.solve(sig_a, c_a - nu * ones_a)
                if np.all(w_a >= -1e-10):
                    w_refined = np.zeros(k, dtype=np.float64)
                    w_refined[active] = np.maximum(w_a, 0.0)
                    w_refined /= max(float(np.sum(w_refined)), 1e-12)
                    return w_refined
        except np.linalg.LinAlgError:
            pass
    return w_opt
