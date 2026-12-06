"""Component 3 (Part B): Joint CADENCE Dual-Tower Neural GRL-SupCon + Orthogonalized Tree Auditor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray
from xgboost import XGBClassifier

from ..bridge.encoder import MultiScaleBridgeExtractor
from ..calibration.openset import ConformalOpenSetAuditor
from ..calibration.sttc import SelectiveTestTimeCalibrator
from ..motif.triad_motifs import InteractionMotifExtractor
from ..trace.eiu import segment_elementary_units
from ..trace.types import CanonicalTrace, ElementaryInteractionUnit
from .hsic import OrthogonalTaskDeconfounder

torch.set_num_threads(1)


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, x: torch.Tensor, alpha: float) -> torch.Tensor:
        ctx.alpha = alpha  # type: ignore[attr-defined]
        return x.view_as(x)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.alpha * grad_output, None  # type: ignore[attr-defined]


class DeconfoundedBridgeMotifNet(nn.Module):
    """Two-Tower Gated Bridge-Motif Network with Gradient-Reversal Task Head & Contrastive Bottleneck."""

    def __init__(
        self,
        bridge_dim: int,
        motif_dim: int,
        n_classes: int,
        n_envs: int,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.bridge_dim = bridge_dim
        self.motif_dim = motif_dim

        self.bridge_tower = nn.Sequential(
            nn.Linear(bridge_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.motif_tower = nn.Sequential(
            nn.Linear(motif_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.12),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.Sigmoid(),
        )
        self.fusion_proj = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.actor_head = nn.Linear(latent_dim, n_classes)
        self.env_head = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.GELU(),
            nn.Linear(32, max(2, n_envs)),
        )

    def encode(self, z_all: torch.Tensor) -> torch.Tensor:
        zb = z_all[:, : self.bridge_dim]
        zm = z_all[:, self.bridge_dim :]
        hb: torch.Tensor = self.bridge_tower(zb)
        hm: torch.Tensor = self.motif_tower(zm)
        cat = torch.cat([hb, hm], dim=-1)
        g: torch.Tensor = self.gate(cat)
        gated = g * hb + (1.0 - g) * hm
        proj: torch.Tensor = self.fusion_proj(cat)
        return proj + gated

    def forward(
        self,
        z_all: torch.Tensor,
        grl_alpha: float = 0.35,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encode(z_all)
        logits: torch.Tensor = self.actor_head(h)
        rev_h: torch.Tensor = _GradReverseFn.apply(h, grl_alpha)
        env_logits: torch.Tensor = self.env_head(rev_h)
        return logits, env_logits, h


def _supcon_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.15) -> torch.Tensor:
    """Supervised contrastive loss with mini-batch anchor cap (max 128) for O(B) CPU efficiency."""

    if int(embeddings.shape[0]) > 128:
        embeddings = embeddings[:128]
        labels = labels[:128]
    n = int(embeddings.shape[0])
    if n < 4:
        return embeddings.new_tensor(0.0)
    z = F.normalize(embeddings, dim=-1)
    sim = (z @ z.T) / temperature
    sim = sim - torch.max(sim, dim=1, keepdim=True).values.detach()

    eye = torch.eye(n, device=embeddings.device, dtype=torch.bool)
    pos_mask = (labels[:, None] == labels[None, :]) & (~eye)
    pos_counts = pos_mask.sum(dim=1)
    valid = pos_counts > 0
    if not torch.any(valid):
        return embeddings.new_tensor(0.0)

    exp_sim = torch.exp(sim) * (~eye).float()
    denom = torch.log(exp_sim.sum(dim=1, keepdim=True).clamp_min(1e-8))
    log_prob = sim - denom
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_counts[valid].float()
    return -mean_log_pos.mean()


@dataclass(slots=True)
class CADENCEAuditor:
    """End-to-end CADENCE framework uniting PC-MBB, RC-IMH, OCTD, and STTC-CPA."""

    use_bridge: bool = True
    use_motif: bool = True
    use_deconfound: bool = True
    use_sttc: bool = True
    latent_dim: int = 32
    epochs: int = 42
    lr: float = 2.5e-3
    orth_strength: float = 0.85
    neural_blend: float = 0.45
    seed: int = 42

    bridge_extractor_: MultiScaleBridgeExtractor = field(default_factory=MultiScaleBridgeExtractor)
    motif_extractor_: InteractionMotifExtractor = field(default_factory=InteractionMotifExtractor)
    deconfounder_: OrthogonalTaskDeconfounder = field(default_factory=OrthogonalTaskDeconfounder)
    calibrator_: SelectiveTestTimeCalibrator = field(default_factory=SelectiveTestTimeCalibrator)
    openset_: ConformalOpenSetAuditor = field(default_factory=ConformalOpenSetAuditor)
    human_manifold_: ConformalOpenSetAuditor | None = None
    hm_cols_: NDArray[np.int64] | None = None
    hm_med_: NDArray[np.float64] | None = None
    hm_scale_: NDArray[np.float64] | None = None
    eff_neural_blend_: float = 0.45
    net_: DeconfoundedBridgeMotifNet | None = None
    xgb_: XGBClassifier | None = None
    classes_: NDArray[np.int64] = field(default_factory=lambda: np.array([0, 1], dtype=np.int64))
    bridge_dim_: int = 0
    motif_dim_: int = 0
    human_cls_enc_: int | None = None
    tempo_cols_: NDArray[np.int64] | None = None
    tempo_meds_: NDArray[np.float64] | None = None
    tempo_p85_: float = 0.0

    def extract_raw_features(
        self,
        traces: Sequence[CanonicalTrace],
        *,
        fit_extractors: bool = False,
        human_mask: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.float64], list[list[ElementaryInteractionUnit]]]:
        """Segment EIUs once and extract concatenated [PC-MBB || RC-IMH] features."""

        segmented = [segment_elementary_units(tr) for tr in traces]
        parts: list[NDArray[np.float64]] = []

        if self.use_bridge:
            if fit_extractors:
                if human_mask is not None and int(np.sum(human_mask)) >= 8:
                    ref_traces = [tr for tr, m in zip(traces, human_mask, strict=False) if m]
                    ref_units = [u for u, m in zip(segmented, human_mask, strict=False) if m]
                    self.bridge_extractor_.fit(ref_traces, ref_units)
                else:
                    self.bridge_extractor_.fit(traces, segmented)
            xb = self.bridge_extractor_.transform(traces, segmented)
            self.bridge_dim_ = int(xb.shape[1])
            parts.append(xb)
        else:
            self.bridge_dim_ = 0

        if self.use_motif:
            if fit_extractors:
                self.motif_extractor_.fit(traces, segmented)
            xm = self.motif_extractor_.transform(traces, segmented)
            self.motif_dim_ = int(xm.shape[1])
            parts.append(xm)
        else:
            self.motif_dim_ = 0

        if not parts:
            raise ValueError("At least one of use_bridge or use_motif must be True")
        return np.hstack(parts), segmented

    def fit(
        self,
        traces: Sequence[CanonicalTrace],
        y: NDArray[np.int64],
        env_labels: NDArray[np.int64] | None = None,
        *,
        human_class: int | None = 0,
    ) -> CADENCEAuditor:
        """Fit full CADENCE pipeline on training traces without touching any held-out test data."""

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        if env_labels is None:
            sorted_tasks = sorted({tr.task_id for tr in traces})
            tmap = {t: i for i, t in enumerate(sorted_tasks)}
            raw_env = np.array([tmap[tr.task_id] for tr in traces], dtype=np.int64)
            _, env_arr = np.unique(raw_env, return_inverse=True)
            env_arr = env_arr.astype(np.int64)
        else:
            _, env_arr = np.unique(env_labels, return_inverse=True)
            env_arr = env_arr.astype(np.int64)

        self.classes_, y_enc = np.unique(y, return_inverse=True)
        y_enc = y_enc.astype(np.int64)
        n_classes = int(self.classes_.size)
        n_envs = int(np.unique(env_arr).size)

        h_mask = (y == human_class) if human_class is not None else None
        h_enc = (
            int(np.where(self.classes_ == human_class)[0][0])
            if (human_class is not None and human_class in self.classes_)
            else None
        )
        x_raw, _ = self.extract_raw_features(traces, fit_extractors=True, human_mask=h_mask)

        return self.fit_from_features(x_raw, y_enc, env_arr, n_classes=n_classes, n_envs=n_envs, human_cls_enc=h_enc)

    def _select_hm_columns(self, total_dim: int) -> NDArray[np.int64]:
        """Select Proposition 2 neuromotor Fitts, cross-action phase-jump, pre-commit tempo & motif columns."""

        cols: list[int] = []
        if self.bridge_dim_ >= 34:
            cols.extend([c for c in (10, 11, 13, 22, 30) if c < self.bridge_dim_])
        elif self.bridge_dim_ > 0:
            cols.extend(range(min(6, self.bridge_dim_)))
        if self.motif_dim_ >= 30:
            cols.extend([self.bridge_dim_ + 15, self.bridge_dim_ + 27, total_dim - 1])
        elif self.motif_dim_ >= 4:
            cols.extend([total_dim - 1])
        return np.array(sorted(set(cols)), dtype=np.int64)

    def _compute_human_rad(self, x_raw: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute arcsinh-stabilized Mahalanobis nonconformity strictly in training-human median/IQR coordinates."""

        if (
            self.human_manifold_ is None
            or self.hm_cols_ is None
            or self.hm_med_ is None
            or self.hm_scale_ is None
            or self.hm_cols_.size == 0
        ):
            return np.zeros((x_raw.shape[0], 1), dtype=np.float64)
        zh = np.arcsinh((x_raw[:, self.hm_cols_] - self.hm_med_) / self.hm_scale_)
        m_dist = self.human_manifold_._min_mahalanobis(zh)
        z_mahal = (m_dist - self.human_manifold_.mahal_mean_) / self.human_manifold_.mahal_std_
        return np.clip(z_mahal[:, None], -4.0, 20.0)

    def _augment_with_human_manifold(
        self,
        z_orth: NDArray[np.float64],
        x_raw: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        if self.human_manifold_ is None:
            return z_orth
        rad = self._compute_human_rad(x_raw)
        return np.hstack([rad, z_orth]) if self.bridge_dim_ > 0 else np.hstack([z_orth, rad])

    def fit_from_features(
        self,
        x_raw: NDArray[np.float64],
        y_enc: NDArray[np.int64],
        env_arr: NDArray[np.int64],
        *,
        n_classes: int,
        n_envs: int,
        human_cls_enc: int | None = None,
    ) -> CADENCEAuditor:
        """Fit OCTD deconfounder, Split-Conformal Human Bridge Manifold, Dual-Tower GRL-SupCon, STTC & Open-Set."""

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        _, env_arr = np.unique(env_arr, return_inverse=True)
        env_arr = env_arr.astype(np.int64)
        n_envs = int(np.unique(env_arr).size)
        self.human_cls_enc_ = human_cls_enc

        if self.bridge_dim_ >= 32:
            t_cols = np.array([14, 26, 28, 29, 30, 31], dtype=np.int64)
            self.tempo_cols_ = t_cols
            self.tempo_meds_ = np.median(x_raw[:, t_cols], axis=0)
            self.tempo_p85_ = float(np.percentile(x_raw[:, 26], 85)) + 0.30
        else:
            self.tempo_cols_ = None
            self.tempo_meds_ = None

        self.deconfounder_ = OrthogonalTaskDeconfounder(
            orth_strength=self.orth_strength if self.use_deconfound else 0.0,
        )
        self.deconfounder_.fit(x_raw, y_enc, env_arr)
        z_fixed = self.deconfounder_.transform(x_raw, adaptive_center=False)

        counts = np.bincount(y_enc, minlength=n_classes).astype(np.float64)
        cls_weights = float(len(y_enc)) / (float(n_classes) * np.maximum(counts, 1.0))
        sample_weights = cls_weights[y_enc]

        min_cls_cnt = int(np.min(counts))
        self.eff_neural_blend_ = float(
            self.neural_blend * min(1.0, float(min_cls_cnt) / 35.0, float(len(y_enc)) / 240.0)
        )

        rng = np.random.default_rng(self.seed)
        has_cal_split = len(y_enc) >= 80 and min_cls_cnt >= 16
        if has_cal_split:
            tr_idx_list: list[int] = []
            cal_idx_list: list[int] = []
            for c in range(n_classes):
                c_idx = np.where(y_enc == c)[0]
                rng.shuffle(c_idx)
                n_cal_c = max(2, int(round(0.20 * len(c_idx))))
                cal_idx_list.extend(c_idx[:n_cal_c].tolist())
                tr_idx_list.extend(c_idx[n_cal_c:].tolist())
            tr_sub = np.array(sorted(tr_idx_list), dtype=np.int64)
            cal_sub = np.array(sorted(cal_idx_list), dtype=np.int64)
        else:
            tr_sub = np.arange(len(y_enc), dtype=np.int64)
            cal_sub = tr_sub

        hm_cols = self._select_hm_columns(x_raw.shape[1])
        x_h_all = x_raw[y_enc == human_cls_enc][:, hm_cols] if human_cls_enc is not None else np.zeros((0, 0))
        if human_cls_enc is not None and self.use_bridge and hm_cols.size >= 4 and x_h_all.shape[0] >= 20:
            self.hm_cols_ = hm_cols
            h_med = np.median(x_h_all, axis=0)
            h_iqr = (np.percentile(x_h_all, 75, axis=0) - np.percentile(x_h_all, 25, axis=0)) / 1.349
            h_std = np.std(x_h_all, axis=0)
            h_scale = np.where(h_iqr > 1e-4, h_iqr, np.where(h_std > 1e-4, h_std, 1.0))
            self.hm_med_ = h_med
            self.hm_scale_ = h_scale

            zh_all = np.arcsinh((x_h_all - h_med) / h_scale)
            hm = ConformalOpenSetAuditor(shrinkage=0.75, alpha=0.015)
            hm.fit(
                zh_all,
                np.zeros((zh_all.shape[0], 2), dtype=np.float64),
                np.zeros((zh_all.shape[0],), dtype=np.int64),
            )
            m_tr = hm._min_mahalanobis(zh_all)
            hm.mahal_mean_ = float(np.median(m_tr))
            iqr_m = float(np.percentile(m_tr, 75) - np.percentile(m_tr, 25)) / 1.349
            hm.mahal_std_ = max(1e-3, iqr_m if iqr_m > 1e-3 else float(np.std(m_tr)))
            s_tr = (m_tr - hm.mahal_mean_) / hm.mahal_std_
            hm.conformal_threshold_ = float(np.quantile(s_tr, 0.985)) + 0.12
            self.human_manifold_ = hm
        else:
            self.human_manifold_ = None
            self.hm_cols_ = None
            self.hm_med_ = None
            self.hm_scale_ = None

        z_orth = self._augment_with_human_manifold(z_fixed, x_raw)
        x_tree = self._build_tree_features(x_raw)

        if has_cal_split:
            net_cal, xgb_cal = self._fit_dual_branches(
                z_orth[tr_sub],
                x_tree[tr_sub],
                y_enc[tr_sub],
                env_arr[tr_sub],
                sample_weights[tr_sub],
                cls_weights,
                n_classes,
                n_envs,
            )
            self.net_ = net_cal
            self.xgb_ = xgb_cal
            cal_logits, cal_latents = self._raw_logits_and_latents(z_orth[cal_sub], x_tree[cal_sub])
            tr_logits, tr_latents = self._raw_logits_and_latents(z_orth[tr_sub], x_tree[tr_sub])
            self.calibrator_ = SelectiveTestTimeCalibrator(enable_sttc=self.use_sttc)
            self.calibrator_.fit(cal_logits, y_enc[cal_sub])
            self.openset_ = ConformalOpenSetAuditor()
            self.openset_.fit(tr_latents, tr_logits, y_enc[tr_sub])
            cal_mahal = self.openset_._min_mahalanobis(cal_latents)
            cal_energy = self.openset_._free_energy(cal_logits)
            self.openset_.mahal_mean_ = float(np.median(cal_mahal))
            self.openset_.mahal_std_ = max(
                1e-4, float(np.percentile(cal_mahal, 75) - np.percentile(cal_mahal, 25)) / 1.349
            )
            self.openset_.energy_mean_ = float(np.median(cal_energy))
            self.openset_.energy_std_ = max(
                1e-4, float(np.percentile(cal_energy, 75) - np.percentile(cal_energy, 25)) / 1.349
            )
            cal_nov = self.openset_.score_novelty(cal_latents, cal_logits)
            q_level = min(0.995, max(0.50, (1.0 - self.openset_.alpha) * (1.0 + 1.0 / float(max(10, len(cal_sub))))))
            self.openset_.conformal_threshold_ = float(np.quantile(cal_nov, q_level))

            if len(tr_sub) < 400:
                self.net_, self.xgb_ = self._fit_dual_branches(
                    z_orth, x_tree, y_enc, env_arr, sample_weights, cls_weights, n_classes, n_envs
                )
        else:
            self.net_, self.xgb_ = self._fit_dual_branches(
                z_orth, x_tree, y_enc, env_arr, sample_weights, cls_weights, n_classes, n_envs
            )
            raw_logits, latents = self._raw_logits_and_latents(z_orth, x_tree)
            self.calibrator_ = SelectiveTestTimeCalibrator(enable_sttc=False)
            self.calibrator_.n_classes_ = n_classes
            self.calibrator_.bias_ = np.zeros((n_classes,), dtype=np.float64)
            self.calibrator_.cal_class_mean_logit_ = np.mean(raw_logits, axis=0)
            self.openset_ = ConformalOpenSetAuditor()
            self.openset_.fit(latents, raw_logits, y_enc)

        return self

    def _build_tree_features(self, x_raw: NDArray[np.float64]) -> NDArray[np.float64]:
        """Preserve sparse coordinate axes for decision trees while zeroing heavily task-confounded columns."""

        x_out = x_raw.copy()
        if self.use_deconfound and self.deconfounder_.proj_matrix_ is not None:
            diag_keep = np.diag(self.deconfounder_.proj_matrix_)
            conf_mask = diag_keep < 0.50
            if np.any(conf_mask):
                x_out[:, conf_mask] = 0.0
        return self._augment_with_human_manifold(x_out, x_raw)

    def _eff_bridge_dim(self) -> int:
        if self.bridge_dim_ == 0:
            return 0
        return self.bridge_dim_ + (1 if self.human_manifold_ is not None else 0)

    def _fit_dual_branches(
        self,
        z_orth: NDArray[np.float64],
        x_tree: NDArray[np.float64],
        y_enc: NDArray[np.int64],
        env_arr: NDArray[np.int64],
        sample_weights: NDArray[np.float64],
        cls_weights: NDArray[np.float64],
        n_classes: int,
        n_envs: int,
    ) -> tuple[DeconfoundedBridgeMotifNet, XGBClassifier]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        z_net = self._pad_for_towers(z_orth)
        net = DeconfoundedBridgeMotifNet(
            bridge_dim=max(1, self._eff_bridge_dim()),
            motif_dim=max(1, self.motif_dim_),
            n_classes=n_classes,
            n_envs=max(2, n_envs),
            latent_dim=self.latent_dim,
        )

        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-3)
        x_t = torch.from_numpy(z_net.astype(np.float32))
        y_t = torch.from_numpy(y_enc)
        e_t = torch.from_numpy(env_arr)
        w_cls_t = torch.from_numpy(cls_weights.astype(np.float32))

        batch_size = min(512, max(32, len(y_enc) // 6))
        n_samples = len(y_enc)
        rng = np.random.default_rng(self.seed)

        eff_epochs = min(self.epochs, 22) if n_samples >= 1500 else self.epochs
        net.train()
        for ep in range(eff_epochs):
            perm = rng.permutation(n_samples)
            grl_alpha = (0.35 * float(ep + 1) / float(eff_epochs)) if (self.use_deconfound and n_envs >= 2) else 0.0
            for start in range(0, n_samples, batch_size):
                idx = perm[start : start + batch_size]
                if idx.size < 4:
                    continue
                bx = x_t[idx]
                if bx.shape[1] > 8:
                    drop_mask = torch.from_numpy((rng.random(bx.shape) >= 0.10).astype(np.float32))
                    bx = bx * drop_mask
                by = y_t[idx]
                be = e_t[idx]

                opt.zero_grad()
                logits, env_logits, h = net(bx, grl_alpha=grl_alpha)
                loss_cls = F.cross_entropy(logits, by, weight=w_cls_t)
                loss_sup = _supcon_loss(h, by)
                loss_env = (
                    F.cross_entropy(env_logits, be) if (self.use_deconfound and n_envs >= 2) else logits.new_tensor(0.0)
                )
                loss = loss_cls + 0.15 * loss_sup + 0.12 * loss_env
                loss.backward()  # type: ignore[no-untyped-call]
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
        net.eval()

        small_p_gt_n = n_samples < 60
        xgb = XGBClassifier(
            n_estimators=140 if small_p_gt_n else 160,
            max_depth=3 if small_p_gt_n else 6,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.45 if small_p_gt_n else 0.80,
            reg_alpha=0.8 if small_p_gt_n else 0.05,
            reg_lambda=3.0 if small_p_gt_n else 1.5,
            min_child_weight=1.0 if small_p_gt_n else 1.5,
            objective="binary:logistic" if n_classes == 2 else "multi:softprob",
            eval_metric="logloss" if n_classes == 2 else "mlogloss",
            random_state=self.seed,
            n_jobs=1,
        )
        xgb.fit(x_tree, y_enc, sample_weight=(sample_weights if n_classes == 2 else None))
        return net, xgb

    def _pad_for_towers(self, z_orth: NDArray[np.float64]) -> NDArray[np.float64]:
        if self._eff_bridge_dim() > 0 and self.motif_dim_ > 0:
            return z_orth
        zeros = np.zeros((z_orth.shape[0], 1), dtype=np.float64)
        if self._eff_bridge_dim() == 0:
            return np.hstack([zeros, z_orth])
        return np.hstack([z_orth, zeros])

    def _raw_logits_and_latents(
        self,
        z_orth: NDArray[np.float64],
        x_tree: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        assert self.net_ is not None and self.xgb_ is not None
        z_net = self._pad_for_towers(z_orth)
        with torch.no_grad():
            x_t = torch.from_numpy(z_net.astype(np.float32))
            net_logits_t, _, h_t = self.net_(x_t, grl_alpha=0.0)
            net_probs = F.softmax(net_logits_t, dim=-1).cpu().numpy().astype(np.float64)
            latents = h_t.cpu().numpy().astype(np.float64)

        xgb_probs = self.xgb_.predict_proba(x_tree).astype(np.float64)
        if xgb_probs.ndim == 1:
            xgb_probs = np.column_stack([1.0 - xgb_probs, xgb_probs])

        nb = self.eff_neural_blend_
        blended = np.clip(nb * net_probs + (1.0 - nb) * xgb_probs, 1e-7, 1.0 - 1e-7)
        blended /= np.sum(blended, axis=1, keepdims=True)
        logits = np.log(blended)
        logits -= np.mean(logits, axis=1, keepdims=True)
        return logits, latents

    def predict_proba_from_features(
        self,
        x_raw: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return (calibrated_probs, latent_embeddings, openset_novelty_scores) on pre-extracted features."""

        x_eff = x_raw
        if (
            self.use_sttc
            and int(self.classes_.size) > 2
            and x_raw.shape[0] >= 16
            and self.tempo_cols_ is not None
            and self.tempo_meds_ is not None
            and float(np.median(x_raw[:, 26])) > self.tempo_p85_
        ):
            x_eff = x_raw.copy()
            batch_t_meds = np.median(x_eff[:, self.tempo_cols_], axis=0)
            x_eff[:, self.tempo_cols_] -= batch_t_meds - self.tempo_meds_

        z_fixed = self.deconfounder_.transform(x_eff, adaptive_center=False)
        z_disc = (
            self.deconfounder_.transform(x_eff, adaptive_center=True)
            if (self.use_deconfound and self.use_sttc and int(self.classes_.size) > 2)
            else z_fixed
        )
        z_orth = self._augment_with_human_manifold(z_disc, x_eff)
        x_tree = self._build_tree_features(x_eff)
        logits, latents = self._raw_logits_and_latents(z_orth, x_tree)
        probs = self.calibrator_.predict_proba(logits)

        # Gödel t-norm Split-Conformal Human Reference Manifold Gate (Proposition 2 + Theorem 3):
        # Certifies Human iff trace satisfies BOTH discriminative audit AND conformal bridge-kinematic envelope.
        if self.human_manifold_ is not None and self.human_cls_enc_ is not None and probs.shape[1] == 2:
            rad_score = self._compute_human_rad(x_raw)[:, 0]
            margin = np.clip(3.0 * (rad_score - self.human_manifold_.conformal_threshold_), -20.0, 20.0)
            g_conf = 1.0 / (1.0 + np.exp(margin))
            h_col = self.human_cls_enc_
            a_col = 1 - h_col
            p_human_gated = np.minimum(probs[:, h_col], g_conf)
            probs = np.empty_like(probs)
            probs[:, h_col] = p_human_gated
            probs[:, a_col] = 1.0 - p_human_gated

        novelty = self.openset_.score_novelty(latents, logits)
        return probs, latents, novelty

    def predict_proba(
        self,
        traces: Sequence[CanonicalTrace],
    ) -> NDArray[np.float64]:
        x_raw, _ = self.extract_raw_features(traces, fit_extractors=False)
        probs, _, _ = self.predict_proba_from_features(x_raw)
        return probs

    def predict(
        self,
        traces: Sequence[CanonicalTrace],
    ) -> NDArray[np.int64]:
        probs = self.predict_proba(traces)
        idx = np.argmax(probs, axis=1)
        return self.classes_[idx]
