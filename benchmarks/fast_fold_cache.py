"""Leakage-free per-trace primitive precomputation for fast, exact multi-fold benchmark execution."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from cadence.baselines.registry import (
    BaselineSuiteRunner,
    _AgentLSTMNet,
    _BeCAPTCHANet,
    _traces_to_padded_sequences,
    extract_fp_agent_50_features,
    extract_known_actions_29_features,
    extract_legacy_cua23_features,
)
from cadence.bridge.encoder import _windowed_bridge_scores
from cadence.bridge.kinematics import eiu_state_matrix, extract_phase_kinematic_descriptors
from cadence.bridge.wiener import IrregularBrownianBridge, bridge_residuals_and_increments
from cadence.deconfound.model import CADENCEAuditor
from cadence.motif.hypergraph import build_recursive_hypergraph
from cadence.motif.triad_motifs import (
    CANONICAL_TRIAD_MOTIFS,
    _extract_graph_motif_counts_and_depths,
    _levi_spectral_readout,
)
from cadence.trace.eiu import segment_elementary_units
from cadence.trace.types import EIU_INDEX, EIU_VOCAB, RAW_EVENT_KINDS, CanonicalTrace


@dataclass(slots=True)
class _ScalePackedSegments:
    """Packed 1D-standardized Wiener increments w_k = dz_k / sqrt(du_k) across all traces for BLAS evaluation."""

    dim: int
    n_traces: int
    trace_seg_ptr: NDArray[np.int64]  # shape (n_traces + 1,)
    trace_scatter: NDArray[np.float64]  # shape (n_traces, d, d)
    trace_dof: NDArray[np.int64]  # shape (n_traces,)
    seg_step_starts: NDArray[np.int64]  # shape (n_segs,)
    seg_t_steps: NDArray[np.float64]  # shape (n_segs,)
    seg_dof: NDArray[np.float64]  # shape (n_segs,)
    seg_logdet_u: NDArray[np.float64]  # shape (n_segs,)
    step_seg_id: NDArray[np.int64]  # shape (n_steps,)
    w_all: NDArray[np.float64]  # shape (n_steps, d)


def _pack_scale_segments(
    states_ts: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    *,
    window: int | None,
    stride: int,
    min_len: int,
) -> _ScalePackedSegments:
    n_traces = len(states_ts)
    d = int(states_ts[0][0].shape[1]) if n_traces > 0 else 8
    trace_seg_ptr = np.zeros((n_traces + 1,), dtype=np.int64)
    trace_scatter = np.zeros((n_traces, d, d), dtype=np.float64)
    trace_dof = np.zeros((n_traces,), dtype=np.int64)

    seg_starts_list: list[int] = []
    seg_t_steps_list: list[float] = []
    seg_dof_list: list[float] = []
    seg_logdet_list: list[float] = []
    w_chunks: list[NDArray[np.float64]] = []
    step_seg_chunks: list[NDArray[np.int64]] = []

    step_cursor = 0
    seg_cursor = 0
    for i, (s, t) in enumerate(states_ts):
        n_pts = int(s.shape[0])
        segs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        if window is None:
            if n_pts >= min_len:
                segs.append((s, t))
        else:
            max_start = max(0, n_pts - (window - 1))
            for st in range(0, max_start, stride):
                s_sub = s[st : st + window]
                if s_sub.shape[0] >= min_len:
                    segs.append((s_sub, t[st : st + window]))

        sc_sum = np.zeros((d, d), dtype=np.float64)
        dof_sum = 0
        for s_seg, t_seg in segs:
            dz, du = bridge_residuals_and_increments(s_seg, t_seg)
            w = dz / np.sqrt(du[:, None])
            sc_sum += w.T @ w
            t_steps = int(w.shape[0])
            dof = t_steps - 1
            dof_sum += dof

            seg_starts_list.append(step_cursor)
            seg_t_steps_list.append(float(t_steps))
            seg_dof_list.append(float(dof))
            seg_logdet_list.append(float(np.sum(np.log(du))))
            w_chunks.append(w)
            step_seg_chunks.append(np.full((t_steps,), seg_cursor, dtype=np.int64))
            step_cursor += t_steps
            seg_cursor += 1

        trace_scatter[i] = sc_sum
        trace_dof[i] = dof_sum
        trace_seg_ptr[i + 1] = seg_cursor

    w_all = np.vstack(w_chunks) if w_chunks else np.zeros((0, d), dtype=np.float64)
    step_seg_id = np.concatenate(step_seg_chunks) if step_seg_chunks else np.zeros((0,), dtype=np.int64)
    return _ScalePackedSegments(
        dim=d,
        n_traces=n_traces,
        trace_seg_ptr=trace_seg_ptr,
        trace_scatter=trace_scatter,
        trace_dof=trace_dof,
        seg_step_starts=np.array(seg_starts_list, dtype=np.int64),
        seg_t_steps=np.array(seg_t_steps_list, dtype=np.float64),
        seg_dof=np.array(seg_dof_list, dtype=np.float64),
        seg_logdet_u=np.array(seg_logdet_list, dtype=np.float64),
        step_seg_id=step_seg_id,
        w_all=w_all,
    )


def _fit_sigma_from_packed(
    packed: _ScalePackedSegments,
    fit_ids: NDArray[np.int64],
    *,
    shrinkage: float = 1e-2,
    isotropic: bool = False,
) -> tuple[NDArray[np.float64], float] | None:
    dof = int(np.sum(packed.trace_dof[fit_ids]))
    if dof <= 0:
        return None
    d = packed.dim
    scatter = np.sum(packed.trace_scatter[fit_ids], axis=0)
    raw_mle = scatter / float(dof)
    trace_mean = max(1e-4, float(np.trace(raw_mle)) / float(d))
    reg_sigma = (1.0 - shrinkage) * raw_mle + shrinkage * trace_mean * np.eye(d, dtype=np.float64)
    sign, logdet = np.linalg.slogdet(reg_sigma)
    if sign <= 0:
        reg_sigma = reg_sigma + 1e-3 * np.eye(d, dtype=np.float64)
        _, logdet = np.linalg.slogdet(reg_sigma)
    if isotropic:
        iso_var = max(1e-4, float(np.trace(reg_sigma)) / float(d))
        return (1.0 / iso_var) * np.eye(d, dtype=np.float64), float(d) * math.log(iso_var)
    return np.linalg.inv(reg_sigma), float(logdet)


def _eval_packed_segments(
    packed: _ScalePackedSegments,
    sigma_inv: NDArray[np.float64],
    logdet_s: float,
    *,
    need_roughness: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    n_segs = len(packed.seg_step_starts)
    if n_segs == 0:
        z = np.zeros((0,), dtype=np.float64)
        return z, z, z, z
    d = float(packed.dim)
    step_mahal = np.sum((packed.w_all @ sigma_inv) * packed.w_all, axis=1)
    quad = np.add.reduceat(step_mahal, packed.seg_step_starts)
    max_jump = np.maximum.reduceat(step_mahal, packed.seg_step_starts) / d
    denom = d * packed.seg_dof
    log_p = (
        -0.5 * denom * math.log(2.0 * math.pi)
        - 0.5 * d * packed.seg_logdet_u
        - 0.5 * packed.seg_dof * logdet_s
        - 0.5 * quad
    )
    std_density = log_p / denom
    mean_mahal = quad / denom
    if need_roughness:
        seg_step_mean = (quad / (d * packed.seg_t_steps))[packed.step_seg_id]
        resid_sq = np.square(step_mahal / d - seg_step_mean)
        roughness = np.sqrt(np.add.reduceat(resid_sq, packed.seg_step_starts) / packed.seg_t_steps)
    else:
        roughness = np.zeros_like(std_density)
    return std_density, mean_mahal, max_jump, roughness


_VEC_BRIDGE_CACHE: dict[int, tuple[_ScalePackedSegments, _ScalePackedSegments, _ScalePackedSegments]] = {}


@dataclass(slots=True)
class PrecomputedTraceBank:
    """Holds strictly per-trace (label-free, cross-sample-free) primitives for exact fold evaluation."""

    n_traces: int
    states_ts: list[tuple[NDArray[np.float64], NDArray[np.float64]]]
    kin_28: NDArray[np.float64]
    motif_counts: NDArray[np.float64]
    motif_depths: NDArray[np.float64]
    motif_tail: NDArray[np.float64]
    event_lengths: NDArray[np.float64]
    task_ids: list[str]
    x_cua23: NDArray[np.float64]
    x_fp50: NDArray[np.float64]
    x_ka29: NDArray[np.float64]
    x_bbv2: NDArray[np.float64]
    toks_64: NDArray[np.int64]
    cont_64: NDArray[np.float32]
    cont_80: NDArray[np.float32]

    @classmethod
    def build(cls, traces: Sequence[CanonicalTrace]) -> PrecomputedTraceBank:
        n = len(traces)
        m_dim = len(CANONICAL_TRIAD_MOTIFS)
        states_ts: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        kin_28 = np.zeros((n, 28), dtype=np.float64)
        motif_counts = np.zeros((n, m_dim), dtype=np.float64)
        motif_depths = np.zeros((n, m_dim), dtype=np.float64)
        motif_tail = np.zeros((n, 20), dtype=np.float64)
        event_lengths = np.zeros((n,), dtype=np.float64)
        task_ids: list[str] = []

        kin_keys = (
            "fitts_r2",
            "fitts_residual_std",
            "stroke_straightness_mean",
            "stroke_straightness_std",
            "peak_to_mean_speed_ratio",
            "jerk_cv",
            "turning_entropy_mean",
            "teleport_commit_ratio",
            "hover_verify_ratio",
            "rollover_fraction",
            "key_hold_cv",
            "programmatic_fill_ratio",
            "cross_action_phase_jump",
            "stall_burst_bimodality",
            "scroll_2d_drift_ratio",
            "dom_depth_transition_std",
            "tempo_iei_log_median",
            "tempo_iei_log_iqr",
            "tempo_iei_log_p10",
            "tempo_iei_log_p90",
            "tempo_pre_commit_log",
            "tempo_pre_nav_log",
            "tempo_context_slowdown",
            "page_norm_event_density",
            "page_norm_scroll_depth",
            "page_norm_scroll_reversal",
            "page_norm_link_commit_ratio",
            "page_norm_spatial_dispersion",
        )

        x_bbv2 = np.zeros((n, 10), dtype=np.float64)
        for idx, tr in enumerate(traces):
            units = segment_elementary_units(tr)
            s, t = eiu_state_matrix(tr, units)
            states_ts.append((s, t))
            event_lengths[idx] = float(len(tr.events))
            task_ids.append(tr.task_id)

            kd = extract_phase_kinematic_descriptors(tr, units)
            kin_28[idx] = np.array([kd[k] for k in kin_keys], dtype=np.float64)

            hg = build_recursive_hypergraph(units)
            cnts, depths, norm_ent = _extract_graph_motif_counts_and_depths(hg)
            motif_counts[idx] = cnts
            motif_depths[idx] = depths

            eiu_c = np.zeros((len(EIU_VOCAB),), dtype=np.float64)
            for u in units:
                eiu_c[EIU_INDEX[u.kind]] += 1.0
            eiu_freq6 = eiu_c[:6] / float(max(1, len(units)))
            levi_vec = _levi_spectral_readout(hg)
            tot_m = float(np.sum(cnts))
            top1 = float(np.max(cnts / tot_m)) if tot_m > 0 else 1.0
            tail4 = np.array(
                [min(10.0, hg.branching_factor), min(10.0, hg.satellite_to_nucleus_ratio), norm_ent, top1],
                dtype=np.float64,
            )
            motif_tail[idx] = np.concatenate([eiu_freq6, levi_vec, tail4])

            n_pts, d = s.shape
            if n_pts >= 3:
                grid = np.linspace(0.0, 1.0, n_pts)[:, None]
                chord = (1.0 - grid) * s[0:1] + grid * s[-1:]
                res = s - chord
                dz = np.diff(res, axis=0) * np.sqrt(float(n_pts - 1))
                sq = np.sum(dz * dz, axis=1) / float(d)
                x_bbv2[idx, 0] = -0.5 * float(np.mean(sq))
                x_bbv2[idx, 1] = float(np.std(sq))
                x_bbv2[idx, 2:] = np.mean(np.abs(res), axis=0)

        x_cua23 = extract_legacy_cua23_features(traces)
        x_fp50 = extract_fp_agent_50_features(traces)
        x_ka29 = extract_known_actions_29_features(traces)
        toks_64, cont_64 = _traces_to_padded_sequences(traces, max_len=64)
        _, cont_80 = _traces_to_padded_sequences(traces, max_len=80)

        return cls(
            n_traces=n,
            states_ts=states_ts,
            kin_28=np.nan_to_num(kin_28, nan=0.0, posinf=20.0, neginf=-20.0),
            motif_counts=motif_counts,
            motif_depths=motif_depths,
            motif_tail=np.nan_to_num(motif_tail, nan=0.0, posinf=10.0, neginf=-10.0),
            event_lengths=event_lengths,
            task_ids=task_ids,
            x_cua23=x_cua23,
            x_fp50=x_fp50,
            x_ka29=x_ka29,
            x_bbv2=np.nan_to_num(x_bbv2, nan=0.0, posinf=20.0, neginf=-20.0),
            toks_64=toks_64,
            cont_64=cont_64,
            cont_80=cont_80,
        )

    def _get_packed_scales(self) -> tuple[_ScalePackedSegments, _ScalePackedSegments, _ScalePackedSegments]:
        key = id(self)
        if key not in _VEC_BRIDGE_CACHE:
            if len(_VEC_BRIDGE_CACHE) >= 2:
                _VEC_BRIDGE_CACHE.clear()
            ep_p = _pack_scale_segments(self.states_ts, window=None, stride=1, min_len=3)
            sub_p = _pack_scale_segments(self.states_ts, window=6, stride=3, min_len=4)
            mic_p = _pack_scale_segments(self.states_ts, window=3, stride=2, min_len=3)
            _VEC_BRIDGE_CACHE[key] = (ep_p, sub_p, mic_p)
        return _VEC_BRIDGE_CACHE[key]

    def clear_cache(self) -> None:
        _VEC_BRIDGE_CACHE.pop(id(self), None)

    def build_fold_cadence_features(
        self,
        train_idx: NDArray[np.int64],
        eval_idx: NDArray[np.int64],
        ref_train_idx: NDArray[np.int64] | None = None,
        *,
        use_bridge: bool = True,
        use_motif: bool = True,
        isotropic_bridge: bool = False,
        uniform_bridge: bool = False,
        single_triad_only: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int]:
        """Compute strictly fold-isolated [PC-MBB || RC-IMH] matrices for (train_idx, eval_idx)."""

        tr_parts: list[NDArray[np.float64]] = []
        ev_parts: list[NDArray[np.float64]] = []
        b_dim = 0
        m_dim = 0

        if use_bridge:
            fit_ids = ref_train_idx if (ref_train_idx is not None and ref_train_idx.size >= 8) else train_idx
            if not uniform_bridge:
                ep_p, sub_p, mic_p = self._get_packed_scales()
                d = ep_p.dim
                ep_fit = _fit_sigma_from_packed(ep_p, fit_ids, isotropic=isotropic_bridge)
                ep_sinv, ep_ldet = ep_fit if ep_fit is not None else (np.eye(d, dtype=np.float64), 0.0)
                sub_fit = _fit_sigma_from_packed(sub_p, fit_ids, isotropic=isotropic_bridge)
                sub_sinv, sub_ldet = sub_fit if sub_fit is not None else (ep_sinv, ep_ldet)
                mic_fit = _fit_sigma_from_packed(mic_p, fit_ids, isotropic=isotropic_bridge)
                mic_sinv, mic_ldet = mic_fit if mic_fit is not None else (ep_sinv, ep_ldet)

                ep_sd, ep_mm, ep_mj, ep_rg = _eval_packed_segments(ep_p, ep_sinv, ep_ldet, need_roughness=True)
                sub_sd, sub_mm, _, _ = _eval_packed_segments(sub_p, sub_sinv, sub_ldet, need_roughness=False)
                mic_sd, _, mic_mj, _ = _eval_packed_segments(mic_p, mic_sinv, mic_ldet, need_roughness=False)

                def _gather_b(indices: NDArray[np.int64]) -> NDArray[np.float64]:
                    b10 = np.zeros((len(indices), 10), dtype=np.float64)
                    for pos, raw_i in enumerate(indices):
                        ti = int(raw_i)
                        e0, e1 = int(ep_p.trace_seg_ptr[ti]), int(ep_p.trace_seg_ptr[ti + 1])
                        if e1 > e0:
                            eld, emh, emj, erg = float(ep_sd[e0]), float(ep_mm[e0]), float(ep_mj[e0]), float(ep_rg[e0])
                        else:
                            eld = emh = emj = erg = 0.0
                        s0, s1 = int(sub_p.trace_seg_ptr[ti]), int(sub_p.trace_seg_ptr[ti + 1])
                        if s1 > s0:
                            sd_slice = sub_sd[s0:s1]
                            sm_slice = sub_mm[s0:s1]
                            s_m = float(np.mean(sd_slice))
                            s_s = float(np.std(sd_slice))
                            s_p = float(np.percentile(sm_slice, 90))
                        else:
                            s_m, s_s, s_p = eld, 0.0, emh
                        m0, m1 = int(mic_p.trace_seg_ptr[ti]), int(mic_p.trace_seg_ptr[ti + 1])
                        if m1 > m0:
                            m_m = float(np.mean(mic_sd[m0:m1]))
                            m_j = float(np.max(mic_mj[m0:m1]))
                        else:
                            m_m, m_j = eld, emj
                        b10[pos] = (eld, emh, emj, erg, s_m, s_s, s_p, m_m, m_j, m_m - eld)
                    return np.hstack([np.nan_to_num(b10, nan=0.0, posinf=20.0, neginf=-20.0), self.kin_28[indices]])

                xb_tr = _gather_b(train_idx)
                xb_ev = _gather_b(eval_idx)
            else:
                # Uniform discrete-step ablation path
                ep_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
                sub_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
                mic_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
                for idx in fit_ids:
                    s, _ = self.states_ts[int(idx)]
                    t = np.arange(s.shape[0], dtype=np.float64) * 100.0
                    if s.shape[0] >= 3:
                        ep_trajs.append((s, t))
                    for start in range(0, max(0, s.shape[0] - 5), 3):
                        if s[start : start + 6].shape[0] >= 4:
                            sub_trajs.append((s[start : start + 6], t[start : start + 6]))
                    for start in range(0, max(0, s.shape[0] - 2), 2):
                        if s[start : start + 3].shape[0] == 3:
                            mic_trajs.append((s[start : start + 3], t[start : start + 3]))

                ep_b = IrregularBrownianBridge(shrinkage=1e-2)
                sub_b = IrregularBrownianBridge(shrinkage=1e-2)
                mic_b = IrregularBrownianBridge(shrinkage=1e-2)
                if ep_trajs:
                    ep_b.fit(ep_trajs)
                if sub_trajs:
                    sub_b.fit(sub_trajs)
                elif ep_trajs:
                    sub_b.fit(ep_trajs)
                if mic_trajs:
                    mic_b.fit(mic_trajs)
                elif ep_trajs:
                    mic_b.fit(ep_trajs)

                def _score_uniform(indices: NDArray[np.int64]) -> NDArray[np.float64]:
                    b10 = np.zeros((len(indices), 10), dtype=np.float64)
                    for pos, raw_i in enumerate(indices):
                        s, _ = self.states_ts[int(raw_i)]
                        t = np.arange(s.shape[0], dtype=np.float64) * 100.0
                        ep_sc = ep_b.score_trajectory(s, t)
                        sub_l = _windowed_bridge_scores(sub_b, s, t, window=6, stride=3)
                        mic_l = _windowed_bridge_scores(mic_b, s, t, window=3, stride=2)
                        if sub_l:
                            sd = np.array([x["bridge_log_density"] for x in sub_l], dtype=np.float64)
                            sm = np.array([x["bridge_mahalanobis"] for x in sub_l], dtype=np.float64)
                            s_m, s_s, s_p = float(np.mean(sd)), float(np.std(sd)), float(np.percentile(sm, 90))
                        else:
                            s_m, s_s, s_p = ep_sc["bridge_log_density"], 0.0, ep_sc["bridge_mahalanobis"]
                        if mic_l:
                            md = np.array([x["bridge_log_density"] for x in mic_l], dtype=np.float64)
                            mj = np.array([x["bridge_max_jump"] for x in mic_l], dtype=np.float64)
                            m_m, m_j = float(np.mean(md)), float(np.max(mj))
                        else:
                            m_m, m_j = ep_sc["bridge_log_density"], ep_sc["bridge_max_jump"]
                        b10[pos] = (
                            ep_sc["bridge_log_density"],
                            ep_sc["bridge_mahalanobis"],
                            ep_sc["bridge_max_jump"],
                            ep_sc["bridge_Roughness"],
                            s_m,
                            s_s,
                            s_p,
                            m_m,
                            m_j,
                            m_m - ep_sc["bridge_log_density"],
                        )
                    return np.hstack([np.nan_to_num(b10, nan=0.0, posinf=20.0, neginf=-20.0), self.kin_28[indices]])

                xb_tr = _score_uniform(train_idx)
                xb_ev = _score_uniform(eval_idx)

            b_dim = int(xb_tr.shape[1])
            tr_parts.append(xb_tr)
            ev_parts.append(xb_ev)

        if use_motif:
            df = np.sum(self.motif_counts[train_idx] > 0.0, axis=0)
            idf = np.log((1.0 + float(len(train_idx))) / (1.0 + df)) + 1.0

            def _motif_subset(indices: NDArray[np.int64]) -> NDArray[np.float64]:
                cnt = self.motif_counts[indices].copy()
                if single_triad_only:
                    cnt[:, 12:] = 0.0
                tot = np.maximum(1.0, np.sum(cnt, axis=1, keepdims=True))
                mf = cnt / tot
                mfitf = mf * idf[None, :]
                whd6 = mf[:, :6] * self.motif_depths[indices, :6]
                tail = self.motif_tail[indices].copy()
                if single_triad_only:
                    tail[:, 11:16] = 0.0
                return np.nan_to_num(np.hstack([mfitf, whd6, tail]), nan=0.0, posinf=10.0, neginf=-10.0)

            xm_tr = _motif_subset(train_idx)
            xm_ev = _motif_subset(eval_idx)
            m_dim = int(xm_tr.shape[1])
            tr_parts.append(xm_tr)
            ev_parts.append(xm_ev)

        return np.hstack(tr_parts), np.hstack(ev_parts), b_dim, m_dim

    def infer_env_array(self, indices: NDArray[np.int64]) -> NDArray[np.int64]:
        sub_tasks = [self.task_ids[int(i)] for i in indices]
        sorted_t = sorted(set(sub_tasks))
        tmap = {t: k for k, t in enumerate(sorted_t)}
        raw_e = np.array([tmap[t] for t in sub_tasks], dtype=np.int64)
        _, enc = np.unique(raw_e, return_inverse=True)
        return enc.astype(np.int64)

    def fit_predict_cadence(
        self,
        train_idx: NDArray[np.int64],
        y_train: NDArray[np.int64],
        eval_idx: NDArray[np.int64],
        *,
        human_class: int | None = 0,
        use_bridge: bool = True,
        use_motif: bool = True,
        use_deconfound: bool = True,
        use_sttc: bool = True,
        orth_strength: float = 0.85,
        neural_blend: float = 0.45,
        latent_dim: int = 32,
        epochs: int = 42,
        isotropic_bridge: bool = False,
        uniform_bridge: bool = False,
        single_triad_only: bool = False,
        seed: int = 42,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], CADENCEAuditor]:
        ref_idx = train_idx[y_train == human_class] if human_class is not None else None
        x_tr, x_ev, b_dim, m_dim = self.build_fold_cadence_features(
            train_idx,
            eval_idx,
            ref_idx,
            use_bridge=use_bridge,
            use_motif=use_motif,
            isotropic_bridge=isotropic_bridge,
            uniform_bridge=uniform_bridge,
            single_triad_only=single_triad_only,
        )
        classes, y_enc = np.unique(y_train, return_inverse=True)
        y_enc = y_enc.astype(np.int64)
        env_tr = self.infer_env_array(train_idx)

        auditor = CADENCEAuditor(
            use_bridge=use_bridge,
            use_motif=use_motif,
            use_deconfound=use_deconfound,
            use_sttc=use_sttc,
            latent_dim=latent_dim,
            epochs=epochs,
            orth_strength=orth_strength,
            neural_blend=neural_blend,
            seed=seed,
        )
        auditor.classes_ = classes
        auditor.bridge_dim_ = b_dim
        auditor.motif_dim_ = m_dim
        h_enc = (
            int(np.where(classes == human_class)[0][0])
            if (human_class is not None and human_class in classes)
            else None
        )
        auditor.fit_from_features(
            x_tr,
            y_enc,
            env_tr,
            n_classes=int(classes.size),
            n_envs=int(np.unique(env_tr).size),
            human_cls_enc=h_enc,
        )
        probs, latents, novelty = auditor.predict_proba_from_features(x_ev)
        return probs, latents, novelty, auditor

    def fit_predict_baseline(
        self,
        method: str,
        train_idx: NDArray[np.int64],
        y_train: NDArray[np.int64],
        eval_idx: NDArray[np.int64],
        *,
        seed: int = 42,
    ) -> NDArray[np.float64]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        classes, y_enc = np.unique(y_train, return_inverse=True)
        y_enc = y_enc.astype(np.int64)
        n_cls = int(classes.size)
        scaler = StandardScaler()

        if method == "Legacy-CUA23":
            xs_tr = scaler.fit_transform(self.x_cua23[train_idx])
            xs_ev = scaler.transform(self.x_cua23[eval_idx])
            clf: object = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1500, random_state=seed)
            clf.fit(xs_tr, y_enc)  # type: ignore[attr-defined]
            probs = clf.predict_proba(xs_ev)  # type: ignore[attr-defined]
        elif method == "FP-Agent":
            clf = XGBClassifier(
                n_estimators=160,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=seed,
                n_jobs=1,
            )
            clf.fit(self.x_fp50[train_idx], y_enc)  # type: ignore[attr-defined]
            probs = clf.predict_proba(self.x_fp50[eval_idx])  # type: ignore[attr-defined]
        elif method == "KnownActions-XGB":
            clf = XGBClassifier(
                n_estimators=160,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=seed,
                n_jobs=1,
            )
            clf.fit(self.x_ka29[train_idx], y_enc)  # type: ignore[attr-defined]
            probs = clf.predict_proba(self.x_ka29[eval_idx])  # type: ignore[attr-defined]
        elif method == "AgentShield-Kin":
            x_tr = np.hstack([self.x_cua23[train_idx], self.x_ka29[train_idx, :10]])
            x_ev = np.hstack([self.x_cua23[eval_idx], self.x_ka29[eval_idx, :10]])
            clf = RandomForestClassifier(
                n_estimators=200,
                max_depth=14,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=1,
            )
            clf.fit(x_tr, y_enc)  # type: ignore[attr-defined]
            probs = clf.predict_proba(x_ev)  # type: ignore[attr-defined]
        elif method == "AgentLSTM":
            tab_tr = scaler.fit_transform(self.x_ka29[train_idx]).astype(np.float32)
            tab_ev = scaler.transform(self.x_ka29[eval_idx]).astype(np.float32)
            net = _AgentLSTMNet(len(RAW_EVENT_KINDS) + 2, tab_tr.shape[1], n_cls)
            runner = BaselineSuiteRunner(method="AgentLSTM", seed=seed)
            runner._train_torch_seq(
                net,
                (
                    torch.from_numpy(self.toks_64[train_idx]),
                    torch.from_numpy(self.cont_64[train_idx]),
                    torch.from_numpy(tab_tr),
                ),
                y_enc,
                n_cls,
            )
            with torch.no_grad():
                logits = net(
                    torch.from_numpy(self.toks_64[eval_idx]),
                    torch.from_numpy(self.cont_64[eval_idx]),
                    torch.from_numpy(tab_ev),
                )
                probs = F.softmax(logits, dim=-1).cpu().numpy()
        elif method == "BeCAPTCHA-Seq":
            net_b = _BeCAPTCHANet(4, n_cls)
            runner = BaselineSuiteRunner(method="BeCAPTCHA-Seq", seed=seed)
            runner._train_torch_seq(net_b, (torch.from_numpy(self.cont_80[train_idx]),), y_enc, n_cls)
            with torch.no_grad():
                logits = net_b(torch.from_numpy(self.cont_80[eval_idx]))
                probs = F.softmax(logits, dim=-1).cpu().numpy()
        elif method == "BBScoreV2-Traj":
            xs_tr = scaler.fit_transform(self.x_bbv2[train_idx])
            xs_ev = scaler.transform(self.x_bbv2[eval_idx])
            clf = XGBClassifier(n_estimators=140, max_depth=5, learning_rate=0.07, random_state=seed, n_jobs=1)
            clf.fit(xs_tr, y_enc)  # type: ignore[attr-defined]
            probs = clf.predict_proba(xs_ev)  # type: ignore[attr-defined]
        elif method == "ToS-HyperGAT":
            xm_tr, xm_ev, _, _ = self.build_fold_cadence_features(train_idx, eval_idx, use_bridge=False, use_motif=True)
            xs_tr = scaler.fit_transform(xm_tr)
            xs_ev = scaler.transform(xm_ev)
            clf = XGBClassifier(n_estimators=140, max_depth=5, learning_rate=0.07, random_state=seed, n_jobs=1)
            clf.fit(xs_tr, y_enc)  # type: ignore[attr-defined]
            probs = clf.predict_proba(xs_ev)  # type: ignore[attr-defined]
        else:
            raise ValueError(f"Unknown baseline: {method}")

        probs = np.asarray(probs, dtype=np.float64)
        if probs.ndim == 1:
            probs = np.column_stack([1.0 - probs, probs])
        return probs
