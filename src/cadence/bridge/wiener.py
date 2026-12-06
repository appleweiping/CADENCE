"""Theorem 1: Exact O(Td) Irregular-Time Pinned Wiener / Brownian Bridge MLE & Log-Density."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _regularized_timestamps(timestamps_ms: NDArray[np.float64]) -> NDArray[np.float64]:
    """Ensure strictly increasing normalized bridge times u in [0, 1] without distorting macro cadence."""

    n = int(timestamps_ms.shape[0])
    if n < 2:
        return np.linspace(0.0, 1.0, max(1, n), dtype=np.float64)
    shifted = timestamps_ms.astype(np.float64) - float(timestamps_ms[0])
    diffs = np.diff(shifted)
    # Replace exact 0ms ties with tiny 0.25ms quantum so Wiener increments stay well-conditioned
    safe_diffs = np.maximum(diffs, 0.25)
    cum = np.concatenate(([0.0], np.cumsum(safe_diffs)))
    total = float(cum[-1])
    if total <= 0.0:
        return np.linspace(0.0, 1.0, n, dtype=np.float64)
    return cum / total


def bridge_residuals_and_increments(
    states: NDArray[np.float64],
    timestamps_ms: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute pinned bridge residuals z_k = s_k - (1-u_k)s_0 - u_k s_T and normalized dt increments.

    Args:
        states: Trajectory matrix of shape (T+1, d) with T >= 2.
        timestamps_ms: Monotonic timestamps of shape (T+1,).

    Returns:
        dz: Increment matrix (z_k - z_{k-1}) of shape (T, d) for k = 1..T (note z_0 = z_T = 0).
        du: Strictly positive normalized time increments (u_k - u_{k-1}) of shape (T,), summing to 1.
    """

    u = _regularized_timestamps(timestamps_ms)
    s0 = states[0:1, :]
    s_end = states[-1:, :]
    chord = (1.0 - u[:, None]) * s0 + u[:, None] * s_end
    z = states - chord
    z[0, :] = 0.0
    z[-1, :] = 0.0
    dz = np.diff(z, axis=0)
    du = np.diff(u)
    return dz, du


def dense_bridge_log_density_reference(
    states: NDArray[np.float64],
    timestamps_ms: NDArray[np.float64],
    sigma: NDArray[np.float64],
) -> float:
    """Reference O(T^3 + T^2 d) dense matrix Brownian Bridge standardized log-density for Theorem 1 verification."""

    n_pts, d = states.shape
    t_steps = n_pts - 1
    if t_steps < 2:
        return 0.0
    u = _regularized_timestamps(timestamps_ms)
    u_inner = u[1:-1]  # shape (T-1,)
    # Dense covariance [Sigma_u]_{i,j} = min(u_i, u_j) - u_i * u_j
    ui = u_inner[:, None]
    uj = u_inner[None, :]
    sigma_u = np.minimum(ui, uj) - ui * uj
    s0 = states[0:1, :]
    s_end = states[-1:, :]
    mu_inner = (1.0 - ui) * s0 + ui * s_end
    z_inner = states[1:-1, :] - mu_inner  # shape (T-1, d)

    sign_u, logdet_u = np.linalg.slogdet(sigma_u)
    sign_s, logdet_s = np.linalg.slogdet(sigma)
    if sign_u <= 0 or sign_s <= 0:
        raise ValueError("Non-PD covariance in dense reference")
    inv_u = np.linalg.inv(sigma_u)
    inv_s = np.linalg.inv(sigma)
    quad = float(np.trace(inv_s @ z_inner.T @ inv_u @ z_inner))
    log_p = (
        -0.5 * d * (t_steps - 1) * math.log(2.0 * math.pi)
        - 0.5 * d * float(logdet_u)
        - 0.5 * (t_steps - 1) * float(logdet_s)
        - 0.5 * quad
    )
    return float(log_p / float(d * (t_steps - 1)))


@dataclass(slots=True)
class IrregularBrownianBridge:
    """Exact O(Td) Anisotropic Irregular-Time Brownian Bridge Estimator (generalizing BBScoreV2)."""

    shrinkage: float = 1e-2
    sigma_: NDArray[np.float64] | None = None
    sigma_inv_: NDArray[np.float64] | None = None
    logdet_sigma_: float = 0.0
    dim_: int = 0

    def fit(
        self,
        trajectories: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    ) -> IrregularBrownianBridge:
        """Closed-form O(sum_i T_i d^2) MLE of structural covariance Sigma with shrinkage regularization."""

        scatter: NDArray[np.float64] | None = None
        dof = 0
        for states, ts in trajectories:
            if states.shape[0] < 3:
                continue
            dz, du = bridge_residuals_and_increments(states, ts)
            weighted = dz / np.sqrt(du[:, None])
            contrib = weighted.T @ weighted
            scatter = contrib if scatter is None else (scatter + contrib)
            dof += states.shape[0] - 2

        if scatter is None or dof <= 0:
            raise ValueError("Need at least one trajectory of length >= 3 to fit IrregularBrownianBridge")

        d = int(scatter.shape[0])
        raw_mle = scatter / float(dof)
        trace_mean = max(1e-4, float(np.trace(raw_mle)) / float(d))
        reg_sigma = (1.0 - self.shrinkage) * raw_mle + self.shrinkage * trace_mean * np.eye(d, dtype=np.float64)

        sign, logdet = np.linalg.slogdet(reg_sigma)
        if sign <= 0:
            reg_sigma = reg_sigma + 1e-3 * np.eye(d, dtype=np.float64)
            _, logdet = np.linalg.slogdet(reg_sigma)

        self.sigma_ = reg_sigma
        self.sigma_inv_ = np.linalg.inv(reg_sigma)
        self.logdet_sigma_ = float(logdet)
        self.dim_ = d
        return self

    def score_trajectory(
        self,
        states: NDArray[np.float64],
        timestamps_ms: NDArray[np.float64],
    ) -> dict[str, float]:
        """Compute exact O(Td) standardized bridge log-density, Mahalanobis energy, and boundary jump."""

        n_pts, d = states.shape
        t_steps = n_pts - 1
        if t_steps < 2:
            return {
                "bridge_log_density": 0.0,
                "bridge_mahalanobis": 0.0,
                "bridge_max_jump": 0.0,
                "bridge_Roughness": 0.0,
            }

        sigma_inv = self.sigma_inv_ if self.sigma_inv_ is not None else np.eye(d, dtype=np.float64)
        logdet_s = self.logdet_sigma_ if self.sigma_inv_ is not None else 0.0

        dz, du = bridge_residuals_and_increments(states, ts := timestamps_ms)
        _ = ts
        # Theorem 1 exact linear-time quadratic form: sum_{k=1}^T ||dz_k||_{Sigma^{-1}}^2 / du_k
        step_mahal = np.einsum("ki,ij,kj->k", dz, sigma_inv, dz) / du
        quad = float(np.sum(step_mahal))
        # Exact log|Sigma_u| = sum_{k=1}^T log(du_k)  (since sum du_k = 1 on unit bridge)
        logdet_u = float(np.sum(np.log(du)))

        denom = float(d * (t_steps - 1))
        log_p = (
            -0.5 * denom * math.log(2.0 * math.pi)
            - 0.5 * float(d) * logdet_u
            - 0.5 * float(t_steps - 1) * logdet_s
            - 0.5 * quad
        )
        std_density = log_p / denom
        mean_mahal = quad / denom
        max_jump = float(np.max(step_mahal)) / float(d)
        roughness = float(np.std(step_mahal / float(d)))
        return {
            "bridge_log_density": std_density,
            "bridge_mahalanobis": mean_mahal,
            "bridge_max_jump": max_jump,
            "bridge_Roughness": roughness,
        }
