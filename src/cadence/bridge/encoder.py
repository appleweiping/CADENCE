"""Component 1: Phase-Coupled Multi-Scale Brownian Bridge Encoder (PC-MBB)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..trace.eiu import segment_elementary_units
from ..trace.types import CanonicalTrace, ElementaryInteractionUnit
from .kinematics import eiu_state_matrix, extract_phase_kinematic_descriptors
from .wiener import IrregularBrownianBridge

BRIDGE_FEATURE_NAMES: tuple[str, ...] = (
    # Global episode bridge likelihoods (human vs reference prior)
    "episode_bridge_log_density",
    "episode_bridge_mahalanobis",
    "episode_bridge_max_jump",
    "episode_bridge_roughness",
    # Sub-goal medium-horizon (W=6 EIUs) bridge statistics
    "subgoal_bridge_density_mean",
    "subgoal_bridge_density_std",
    "subgoal_bridge_mahal_p90",
    # Micro-horizon (W=3 EIUs) bridge statistics
    "micro_bridge_density_mean",
    "micro_bridge_jump_max",
    # Scale-ratio bridge discrepancy (captures piecewise spline vs global planning mismatch)
    "multiscale_bridge_gap",
    # 16 phase-coupled neuromotor & cognitive-tempo descriptors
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


def _windowed_bridge_scores(
    bridge: IrregularBrownianBridge,
    states: NDArray[np.float64],
    ts: NDArray[np.float64],
    window: int,
    stride: int,
) -> list[dict[str, float]]:
    n = int(states.shape[0])
    if n < window:
        if n >= 3:
            return [bridge.score_trajectory(states, ts)]
        return []
    scores: list[dict[str, float]] = []
    for start in range(0, n - window + 1, stride):
        end = start + window
        scores.append(bridge.score_trajectory(states[start:end], ts[start:end]))
    return scores


@dataclass(slots=True)
class MultiScaleBridgeExtractor:
    """Fit multi-horizon Irregular Brownian Bridges on reference traces and extract 38-dim PC-MBB vectors."""

    shrinkage: float = 1e-2
    episode_bridge_: IrregularBrownianBridge = field(default_factory=IrregularBrownianBridge)
    subgoal_bridge_: IrregularBrownianBridge = field(default_factory=IrregularBrownianBridge)
    micro_bridge_: IrregularBrownianBridge = field(default_factory=IrregularBrownianBridge)
    fitted_: bool = False

    def fit(
        self,
        traces: Sequence[CanonicalTrace],
        presegmented_units: Sequence[Sequence[ElementaryInteractionUnit]] | None = None,
    ) -> MultiScaleBridgeExtractor:
        """Fit multi-scale bridge covariance matrices without using any task or test split labels."""

        ep_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        sub_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        mic_trajs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []

        for idx, tr in enumerate(traces):
            units = presegmented_units[idx] if presegmented_units is not None else segment_elementary_units(tr)
            states, ts = eiu_state_matrix(tr, units)
            if states.shape[0] >= 3:
                ep_trajs.append((states, ts))
            for start in range(0, max(0, states.shape[0] - 5), 3):
                seg_s = states[start : start + 6]
                seg_t = ts[start : start + 6]
                if seg_s.shape[0] >= 4:
                    sub_trajs.append((seg_s, seg_t))
            for start in range(0, max(0, states.shape[0] - 2), 2):
                seg_s = states[start : start + 3]
                seg_t = ts[start : start + 3]
                if seg_s.shape[0] == 3:
                    mic_trajs.append((seg_s, seg_t))

        self.episode_bridge_ = IrregularBrownianBridge(shrinkage=self.shrinkage)
        self.subgoal_bridge_ = IrregularBrownianBridge(shrinkage=self.shrinkage)
        self.micro_bridge_ = IrregularBrownianBridge(shrinkage=self.shrinkage)

        if ep_trajs:
            self.episode_bridge_.fit(ep_trajs)
        if sub_trajs:
            self.subgoal_bridge_.fit(sub_trajs)
        elif ep_trajs:
            self.subgoal_bridge_.fit(ep_trajs)
        if mic_trajs:
            self.micro_bridge_.fit(mic_trajs)
        elif ep_trajs:
            self.micro_bridge_.fit(ep_trajs)

        self.fitted_ = True
        return self

    def transform_one(
        self,
        trace: CanonicalTrace,
        units: Sequence[ElementaryInteractionUnit] | None = None,
    ) -> NDArray[np.float64]:
        """Extract the 38-dimensional PC-MBB vector for a single trace in O(Td) linear time."""

        eius = units if units is not None else segment_elementary_units(trace)
        states, ts = eiu_state_matrix(trace, eius)

        ep_scores = self.episode_bridge_.score_trajectory(states, ts)
        sub_list = _windowed_bridge_scores(self.subgoal_bridge_, states, ts, window=6, stride=3)
        mic_list = _windowed_bridge_scores(self.micro_bridge_, states, ts, window=3, stride=2)

        if sub_list:
            sub_dens = np.array([s["bridge_log_density"] for s in sub_list], dtype=np.float64)
            sub_mah = np.array([s["bridge_mahalanobis"] for s in sub_list], dtype=np.float64)
            sub_d_mean = float(np.mean(sub_dens))
            sub_d_std = float(np.std(sub_dens))
            sub_m_p90 = float(np.percentile(sub_mah, 90))
        else:
            sub_d_mean = ep_scores["bridge_log_density"]
            sub_d_std = 0.0
            sub_m_p90 = ep_scores["bridge_mahalanobis"]

        if mic_list:
            mic_dens = np.array([s["bridge_log_density"] for s in mic_list], dtype=np.float64)
            mic_jmp = np.array([s["bridge_max_jump"] for s in mic_list], dtype=np.float64)
            mic_d_mean = float(np.mean(mic_dens))
            mic_j_max = float(np.max(mic_jmp))
        else:
            mic_d_mean = ep_scores["bridge_log_density"]
            mic_j_max = ep_scores["bridge_max_jump"]

        # Multiscale discrepancy: local mimickers look plausible at micro scale (W=3) but diverge at subgoal/episode scale
        multiscale_gap = mic_d_mean - ep_scores["bridge_log_density"]

        kin = extract_phase_kinematic_descriptors(trace, eius)

        vec = np.array(
            [
                ep_scores["bridge_log_density"],
                ep_scores["bridge_mahalanobis"],
                ep_scores["bridge_max_jump"],
                ep_scores["bridge_Roughness"],
                sub_d_mean,
                sub_d_std,
                sub_m_p90,
                mic_d_mean,
                mic_j_max,
                multiscale_gap,
                kin["fitts_r2"],
                kin["fitts_residual_std"],
                kin["stroke_straightness_mean"],
                kin["stroke_straightness_std"],
                kin["peak_to_mean_speed_ratio"],
                kin["jerk_cv"],
                kin["turning_entropy_mean"],
                kin["teleport_commit_ratio"],
                kin["hover_verify_ratio"],
                kin["rollover_fraction"],
                kin["key_hold_cv"],
                kin["programmatic_fill_ratio"],
                kin["cross_action_phase_jump"],
                kin["stall_burst_bimodality"],
                kin["scroll_2d_drift_ratio"],
                kin["dom_depth_transition_std"],
                kin["tempo_iei_log_median"],
                kin["tempo_iei_log_iqr"],
                kin["tempo_iei_log_p10"],
                kin["tempo_iei_log_p90"],
                kin["tempo_pre_commit_log"],
                kin["tempo_pre_nav_log"],
                kin["tempo_context_slowdown"],
                kin["page_norm_event_density"],
                kin["page_norm_scroll_depth"],
                kin["page_norm_scroll_reversal"],
                kin["page_norm_link_commit_ratio"],
                kin["page_norm_spatial_dispersion"],
            ],
            dtype=np.float64,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=20.0, neginf=-20.0)

    def transform(
        self,
        traces: Sequence[CanonicalTrace],
        presegmented_units: Sequence[Sequence[ElementaryInteractionUnit]] | None = None,
    ) -> NDArray[np.float64]:
        out = np.zeros((len(traces), len(BRIDGE_FEATURE_NAMES)), dtype=np.float64)
        for idx, tr in enumerate(traces):
            u = presegmented_units[idx] if presegmented_units is not None else None
            out[idx] = self.transform_one(tr, u)
        return out
