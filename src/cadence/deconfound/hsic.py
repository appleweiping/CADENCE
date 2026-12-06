"""Component 3 (Part A): Kernel HSIC & Generalized Fisher Task-Orthogonal Subspace Projection (OCTD)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def rbf_hsic(
    x: NDArray[np.float64],
    env_labels: NDArray[np.int64],
    *,
    max_samples: int = 1024,
    seed: int = 42,
) -> float:
    """Unbiased / V-statistic empirical Hilbert-Schmidt Independence Criterion between features X and discrete environment E."""

    n = int(x.shape[0])
    if n < 4:
        return 0.0
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        x = x[idx]
        env_labels = env_labels[idx]
        n = max_samples

    # Pairwise squared Euclidean distances for RBF kernel with median heuristic bandwidth
    sq_norms = np.sum(x * x, axis=1, keepdims=True)
    dists_sq = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (x @ x.T))
    tri = dists_sq[np.triu_indices(n, k=1)]
    pos = tri[tri > 1e-8]
    median_sq = float(np.median(pos)) if pos.size > 0 else 1.0
    kx = np.exp(-dists_sq / max(1e-4, 2.0 * median_sq))

    # Delta kernel on discrete environment / task indicator
    ke = (env_labels[:, None] == env_labels[None, :]).astype(np.float64)

    # Center both Gram matrices: H Kx H and H Ke H
    kx_mean_row = np.mean(kx, axis=1, keepdims=True)
    kx_c = kx - kx_mean_row - kx_mean_row.T + float(np.mean(kx))
    ke_mean_row = np.mean(ke, axis=1, keepdims=True)
    ke_c = ke - ke_mean_row - ke_mean_row.T + float(np.mean(ke))

    return float(np.sum(kx_c * ke_c)) / float((n - 1) ** 2)


@dataclass(slots=True)
class OrthogonalTaskDeconfounder:
    """Project behavioral representations onto the subspace orthogonal to within-actor task variation.

    Implements Theorem 3's Orthogonal Causal Task-Deconfounding Projection (OCTD):
    identifies spurious directions where features vary across tasks/sites *within* the same actor
    more than they vary across actors *within* the same task, and projects them out cleanly.
    """

    orth_strength: float = 0.85
    actor_preserve_gamma: float = 0.50
    max_null_rank: int = 12
    ridge: float = 1e-3
    mean_: NDArray[np.float64] | None = None
    scale_: NDArray[np.float64] | None = None
    proj_matrix_: NDArray[np.float64] | None = None
    null_basis_: NDArray[np.float64] | None = None

    def fit(
        self,
        x: NDArray[np.float64],
        actor_labels: NDArray[np.int64],
        env_labels: NDArray[np.int64],
    ) -> OrthogonalTaskDeconfounder:
        """Fit standardization and task-orthogonal projection matrix using training split only."""

        n, d = x.shape
        med = np.median(x, axis=0)
        q75 = np.percentile(x, 75, axis=0)
        q25 = np.percentile(x, 25, axis=0)
        iqr = q75 - q25
        std = np.std(x, axis=0)
        scale = np.where(iqr > 1e-4, iqr / 1.349, np.where(std > 1e-5, std, 1.0))

        self.mean_ = med
        self.scale_ = scale
        z = np.clip((x - med) / scale, -8.0, 8.0)

        unique_envs = np.unique(env_labels)
        unique_actors = np.unique(actor_labels)
        if unique_envs.size < 2 or n < 8:
            self.proj_matrix_ = np.eye(d, dtype=np.float64)
            self.null_basis_ = np.zeros((d, 0), dtype=np.float64)
            return self

        # 1. Within-actor task-between scatter S_{E|A}: pure task/domain shift holding actor constant
        s_task_given_actor = np.zeros((d, d), dtype=np.float64)
        total_w_e = 0.0
        valid_cells_e = 0
        for a in unique_actors:
            mask_a = actor_labels == a
            if int(np.sum(mask_a)) < 8:
                continue
            z_a = z[mask_a]
            e_a = env_labels[mask_a]
            mu_a = np.mean(z_a, axis=0)
            for e in np.unique(e_a):
                z_ae = z_a[e_a == e]
                if z_ae.shape[0] < 4:
                    continue
                cnt = float(z_ae.shape[0])
                diff = (np.mean(z_ae, axis=0) - mu_a)[:, None]
                s_task_given_actor += cnt * (diff @ diff.T)
                total_w_e += cnt
                valid_cells_e += 1
        if valid_cells_e < 4 or total_w_e < 24.0:
            self.proj_matrix_ = np.eye(d, dtype=np.float64)
            self.null_basis_ = np.zeros((d, 0), dtype=np.float64)
            return self
        s_task_given_actor /= total_w_e

        # 2. Within-task actor-between scatter S_{A|E}: true actor discriminability holding task constant
        s_actor_given_task = np.zeros((d, d), dtype=np.float64)
        total_w_a = 0.0
        for e in unique_envs:
            mask_e = env_labels == e
            if int(np.sum(mask_e)) < 6:
                continue
            z_e = z[mask_e]
            a_e = actor_labels[mask_e]
            mu_e = np.mean(z_e, axis=0)
            for a in np.unique(a_e):
                z_ea = z_e[a_e == a]
                if z_ea.shape[0] < 3:
                    continue
                cnt = float(z_ea.shape[0])
                diff = (np.mean(z_ea, axis=0) - mu_e)[:, None]
                s_actor_given_task += cnt * (diff @ diff.T)
                total_w_a += cnt
        if total_w_a > 0:
            s_actor_given_task /= total_w_a

        # Generalized contrast operator: positive eigenvalues correspond to directions dominated by task confounding
        contrast = s_task_given_actor - self.actor_preserve_gamma * s_actor_given_task
        contrast = 0.5 * (contrast + contrast.T)
        eigvals, eigvecs = np.linalg.eigh(contrast)

        pos_mask = eigvals > 1e-4
        if not np.any(pos_mask):
            self.proj_matrix_ = np.eye(d, dtype=np.float64)
            self.null_basis_ = np.zeros((d, 0), dtype=np.float64)
            return self

        pos_idx = np.where(pos_mask)[0]
        # Sort descending by confounding eigenvalue
        pos_idx = pos_idx[np.argsort(eigvals[pos_idx])[::-1]][: self.max_null_rank]
        u_conf = eigvecs[:, pos_idx]
        # Soft-to-hard attenuation proportional to confounding dominance
        top_vals = eigvals[pos_idx]
        weights = self.orth_strength * (top_vals / (top_vals + 0.05))
        proj = np.eye(d, dtype=np.float64) - (u_conf * weights[None, :]) @ u_conf.T

        self.null_basis_ = u_conf
        self.proj_matrix_ = proj
        return self

    def transform(
        self,
        x: NDArray[np.float64],
        *,
        adaptive_center: bool = False,
    ) -> NDArray[np.float64]:
        """Standardize and project features onto the task-orthogonal subspace."""

        if self.mean_ is None or self.scale_ is None or self.proj_matrix_ is None:
            raise RuntimeError("OrthogonalTaskDeconfounder must be fitted before calling transform()")

        z = np.clip((x - self.mean_) / self.scale_, -8.0, 8.0)
        if adaptive_center and z.shape[0] >= 12 and self.null_basis_ is not None and self.null_basis_.shape[1] > 0:
            # Remove batch-level domain shift strictly along task-confounded directions only
            batch_med = np.median(z, axis=0, keepdims=True)
            shift_on_conf = (batch_med @ self.null_basis_) @ self.null_basis_.T
            z = z - shift_on_conf
        return z @ self.proj_matrix_
