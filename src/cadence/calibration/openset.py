"""Component 4 (Part B): Conformal Mahalanobis + Energy Open-Set Detection & Calibrated Abstention."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(slots=True)
class ConformalOpenSetAuditor:
    """Detect unknown/unseen agent backbones via deconfounded Mahalanobis + Helmholtz Free Energy."""

    shrinkage: float = 0.08
    alpha: float = 0.05
    centroids_: NDArray[np.float64] = field(default_factory=lambda: np.zeros((1, 1), dtype=np.float64))
    precision_: NDArray[np.float64] = field(default_factory=lambda: np.eye(1, dtype=np.float64))
    mahal_mean_: float = 0.0
    mahal_std_: float = 1.0
    energy_mean_: float = 0.0
    energy_std_: float = 1.0
    conformal_threshold_: float = 1.645

    def fit(
        self,
        latents: NDArray[np.float64],
        logits: NDArray[np.float64],
        y: NDArray[np.int64],
    ) -> ConformalOpenSetAuditor:
        n, d = latents.shape
        classes = np.unique(y)
        k = int(classes.size)

        centroids = np.zeros((k, d), dtype=np.float64)
        centered = np.zeros_like(latents, dtype=np.float64)
        for idx, c in enumerate(classes):
            mask = y == c
            mu = np.mean(latents[mask], axis=0)
            centroids[idx] = mu
            centered[mask] = latents[mask] - mu

        cov = (centered.T @ centered) / float(max(1, n - k))
        tr_avg = max(1e-4, float(np.trace(cov)) / float(d))
        reg_cov = (1.0 - self.shrinkage) * cov + self.shrinkage * tr_avg * np.eye(d, dtype=np.float64)
        self.centroids_ = centroids
        self.precision_ = np.linalg.inv(reg_cov)

        mahal = self._min_mahalanobis(latents)
        energy = self._free_energy(logits)

        self.mahal_mean_ = float(np.median(mahal))
        self.mahal_std_ = max(1e-4, float(np.percentile(mahal, 75) - np.percentile(mahal, 25)) / 1.349)
        self.energy_mean_ = float(np.median(energy))
        self.energy_std_ = max(1e-4, float(np.percentile(energy, 75) - np.percentile(energy, 25)) / 1.349)

        scores = self.score_novelty(latents, logits)
        q_level = min(0.995, max(0.50, (1.0 - self.alpha) * (1.0 + 1.0 / float(max(10, n)))))
        self.conformal_threshold_ = float(np.quantile(scores, q_level))
        return self

    def _min_mahalanobis(self, latents: NDArray[np.float64]) -> NDArray[np.float64]:
        # Compute squared Mahalanobis distance to every known class centroid
        diffs = latents[:, None, :] - self.centroids_[None, :, :]  # (N, K, D)
        dists = np.einsum("nkd,df,nkf->nk", diffs, self.precision_, diffs)
        return np.sqrt(np.maximum(0.0, np.min(dists, axis=1)))

    @staticmethod
    def _free_energy(logits: NDArray[np.float64], temperature: float = 1.0) -> NDArray[np.float64]:
        scaled = logits / temperature
        m = np.max(scaled, axis=1, keepdims=True)
        lse = np.squeeze(m, axis=1) + np.log(np.sum(np.exp(scaled - m), axis=1))
        return -temperature * lse

    def score_novelty(
        self,
        latents: NDArray[np.float64],
        logits: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Higher score indicates higher probability of originating from an unknown/unseen agent family."""

        z_mahal = (self._min_mahalanobis(latents) - self.mahal_mean_) / self.mahal_std_
        z_energy = (self._free_energy(logits) - self.energy_mean_) / self.energy_std_
        return 0.65 * z_mahal + 0.35 * z_energy

    def should_abstain(
        self,
        latents: NDArray[np.float64],
        logits: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        return self.score_novelty(latents, logits) > self.conformal_threshold_

    def predict_is_novel(
        self,
        latents: NDArray[np.float64],
        logits: NDArray[np.float64],
    ) -> NDArray[np.bool_]:
        return self.should_abstain(latents, logits)
