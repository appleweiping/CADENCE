"""Component 4 (Part C): Bridge-Divergence Change-Point Auditor for Human<->Agent Co-Execution (KoLab-style)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from xgboost import XGBClassifier

from ..bridge.kinematics import eiu_state_matrix
from ..bridge.wiener import IrregularBrownianBridge
from ..motif.hypergraph import EIU_TO_ROLE, ROLE_INDEX
from ..trace.eiu import segment_elementary_units
from ..trace.types import EIU_INDEX, EIU_VOCAB, CanonicalTrace, ElementaryInteractionUnit


@dataclass(frozen=True, slots=True)
class TakeoverAuditResult:
    """Sub-episode Human<->Agent co-execution segmentation output."""

    unit_times_ms: NDArray[np.float64]
    unit_agent_probs: NDArray[np.float64]
    unit_actor_states: NDArray[np.int64]  # 0 = Human, 1 = Agent
    switch_unit_indices: list[int]
    switch_times_ms: list[float]
    event_actor_states: NDArray[np.int64]


@dataclass(slots=True)
class BridgeTakeoverSegmenter:
    """Localize exact Human<->Agent handoff boundaries via Dual-Bridge LLR + Penalized Viterbi Decoding."""

    window_units: int = 3
    switch_penalty: float = 0.72
    min_segment_units: int = 2
    human_bridge_: IrregularBrownianBridge = field(default_factory=IrregularBrownianBridge)
    agent_bridge_: IrregularBrownianBridge = field(default_factory=IrregularBrownianBridge)
    unit_clf_: XGBClassifier | None = None
    llr_center_: float = 0.0
    llr_scale_: float = 1.0
    fitted_: bool = False

    def fit(
        self,
        human_traces: Sequence[CanonicalTrace],
        agent_traces: Sequence[CanonicalTrace],
    ) -> BridgeTakeoverSegmenter:
        """Fit dual local Brownian bridges and calibrate per-unit emission posteriors."""

        h_segs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        a_segs: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        w = max(3, self.window_units)

        h_units_cache: list[tuple[CanonicalTrace, list[ElementaryInteractionUnit]]] = []
        a_units_cache: list[tuple[CanonicalTrace, list[ElementaryInteractionUnit]]] = []

        for tr in human_traces:
            u = segment_elementary_units(tr)
            h_units_cache.append((tr, u))
            s, t = eiu_state_matrix(tr, u)
            if s.shape[0] < w and s.shape[0] >= 3:
                h_segs.append((s, t))
            for k in range(0, max(0, s.shape[0] - w + 1), max(1, w // 2)):
                if s[k : k + w].shape[0] >= 3:
                    h_segs.append((s[k : k + w], t[k : k + w]))

        for tr in agent_traces:
            u = segment_elementary_units(tr)
            a_units_cache.append((tr, u))
            s, t = eiu_state_matrix(tr, u)
            if s.shape[0] < w and s.shape[0] >= 3:
                a_segs.append((s, t))
            for k in range(0, max(0, s.shape[0] - w + 1), max(1, w // 2)):
                if s[k : k + w].shape[0] >= 3:
                    a_segs.append((s[k : k + w], t[k : k + w]))

        if h_segs:
            self.human_bridge_ = IrregularBrownianBridge(shrinkage=2e-2).fit(h_segs)
        if a_segs:
            self.agent_bridge_ = IrregularBrownianBridge(shrinkage=2e-2).fit(a_segs)

        h_scores: list[float] = []
        a_scores: list[float] = []
        x_rows: list[NDArray[np.float64]] = []
        y_rows: list[NDArray[np.int64]] = []

        for tr, u in h_units_cache[:180]:
            if not u:
                continue
            h_scores.extend(self._raw_unit_agent_evidence(tr, u, smooth=False).tolist())
            xf = self._extract_unit_features(tr, u)
            x_rows.append(xf)
            y_rows.append(np.zeros((xf.shape[0],), dtype=np.int64))

        for tr, u in a_units_cache[:240]:
            if not u:
                continue
            a_scores.extend(self._raw_unit_agent_evidence(tr, u, smooth=False).tolist())
            xf = self._extract_unit_features(tr, u)
            x_rows.append(xf)
            y_rows.append(np.ones((xf.shape[0],), dtype=np.int64))

        if h_scores and a_scores:
            med_h = float(np.median(h_scores))
            med_a = float(np.median(a_scores))
            self.llr_center_ = 0.5 * (med_h + med_a)
            self.llr_scale_ = max(0.25, abs(med_a - med_h) / 3.0)

        if len(human_traces) >= 10 and len(agent_traces) >= 10 and x_rows:
            x_all = np.vstack(x_rows)
            y_all = np.concatenate(y_rows)
            n_pos = max(1, int(np.sum(y_all == 1)))
            n_neg = max(1, int(np.sum(y_all == 0)))
            sw = np.where(y_all == 0, float(len(y_all)) / (2.0 * n_neg), float(len(y_all)) / (2.0 * n_pos))
            clf = XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.80,
                reg_lambda=1.5,
                min_child_weight=2.0,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            )
            clf.fit(x_all, y_all, sample_weight=sw)
            self.unit_clf_ = clf
        else:
            self.unit_clf_ = None

        self.fitted_ = True
        return self

    @staticmethod
    def _unit_cue(u: ElementaryInteractionUnit) -> float:
        cue = 0.0
        if u.kind in {"instant_teleport", "programmatic_fill"}:
            cue += 2.2
        elif u.kind == "planner_stall":
            cue += 0.9 if u.duration_ms > 2200.0 else 0.15
        elif u.kind in {"hover_verify", "keystroke_rollover", "edit_backtrack"}:
            cue -= 2.1
        elif u.kind == "corrective_glide":
            cue -= 1.25
        elif u.kind == "dwell_commit":
            cue -= 0.7 if 35.0 <= u.duration_ms <= 260.0 else -0.4
        elif u.kind == "keystroke_flow":
            cue += 1.6 if u.mean_speed_px_s > 28.0 else -0.4
        return cue

    def _extract_unit_features(
        self,
        trace: CanonicalTrace,
        units: Sequence[ElementaryInteractionUnit],
    ) -> NDArray[np.float64]:
        """Extract 49-dimensional local Dual-Bridge + EIU kinematic + symmetric 1-hop context features."""

        m = len(units)
        n_eiu = len(EIU_VOCAB)
        dim = 8 + n_eiu + 12 + 8 + 8 + 1
        if m == 0:
            return np.zeros((0, dim), dtype=np.float64)

        states, ts = eiu_state_matrix(trace, units)
        w = max(3, self.window_units)
        half = w // 2
        has_bridges = self.human_bridge_.sigma_inv_ is not None and self.agent_bridge_.sigma_inv_ is not None
        out = np.zeros((m, dim), dtype=np.float64)

        for idx, u in enumerate(units):
            lo = max(0, idx - half)
            hi = min(m, lo + w)
            lo = max(0, hi - w)
            b_vec = np.zeros((8,), dtype=np.float64)
            if (hi - lo) >= 3 and has_bridges:
                sh = self.human_bridge_.score_trajectory(states[lo:hi], ts[lo:hi])
                sa = self.agent_bridge_.score_trajectory(states[lo:hi], ts[lo:hi])
                dh = sh["bridge_log_density"]
                da = sa["bridge_log_density"]
                mh = sh["bridge_mahalanobis"]
                ma = sa["bridge_mahalanobis"]
                b_vec[:] = (
                    dh,
                    da,
                    float(np.clip(da - dh, -8.0, 8.0)),
                    mh,
                    ma,
                    float(np.clip(mh - ma, -12.0, 12.0)),
                    sh["bridge_max_jump"],
                    sa["bridge_max_jump"],
                )

            col = 0
            out[idx, col : col + 8] = b_vec
            col += 8
            out[idx, col + EIU_INDEX[u.kind]] = 1.0
            col += n_eiu
            out[idx, col : col + 12] = (
                math.log1p(u.duration_ms),
                math.log1p(u.gap_before_ms),
                math.log1p(u.path_px),
                math.log1p(u.displacement_px),
                u.straightness,
                math.log1p(u.peak_speed_px_s),
                math.log1p(u.mean_speed_px_s),
                u.jerk_rms,
                u.turning_entropy,
                u.rollover_ratio,
                math.log1p(u.scroll_magnitude),
                float(u.raw_event_count),
            )
            col += 12

            if idx > 0:
                pu = units[idx - 1]
                out[idx, col + ROLE_INDEX[EIU_TO_ROLE[pu.kind]]] = 1.0
                out[idx, col + 5 : col + 8] = (
                    math.log1p(pu.duration_ms),
                    math.log1p(pu.gap_before_ms),
                    math.log1p(pu.mean_speed_px_s),
                )
            col += 8

            if idx + 1 < m:
                nu = units[idx + 1]
                out[idx, col + ROLE_INDEX[EIU_TO_ROLE[nu.kind]]] = 1.0
                out[idx, col + 5 : col + 8] = (
                    math.log1p(nu.duration_ms),
                    math.log1p(nu.gap_before_ms),
                    math.log1p(nu.mean_speed_px_s),
                )
            col += 8
            out[idx, col] = self._unit_cue(u)

        return np.nan_to_num(out, nan=0.0, posinf=20.0, neginf=-20.0)

    def _raw_unit_agent_evidence(
        self,
        trace: CanonicalTrace,
        units: Sequence[ElementaryInteractionUnit],
        *,
        smooth: bool = False,
    ) -> NDArray[np.float64]:
        """Combine sliding-window Dual-Bridge log-density ratio with local EIU cognitive-motor cues."""

        m = len(units)
        if m == 0:
            return np.zeros((0,), dtype=np.float64)

        states, ts = eiu_state_matrix(trace, units)
        w = max(3, self.window_units)
        half = w // 2
        evid = np.zeros((m,), dtype=np.float64)

        for idx, u in enumerate(units):
            lo = max(0, idx - half)
            hi = min(m, lo + w)
            lo = max(0, hi - w)
            bridge_llr = 0.0
            if (
                (hi - lo) >= 3
                and self.human_bridge_.sigma_inv_ is not None
                and self.agent_bridge_.sigma_inv_ is not None
            ):
                sh = self.human_bridge_.score_trajectory(states[lo:hi], ts[lo:hi])["bridge_log_density"]
                sa = self.agent_bridge_.score_trajectory(states[lo:hi], ts[lo:hi])["bridge_log_density"]
                bridge_llr = float(np.clip(sa - sh, -4.0, 4.0))

            evid[idx] = 0.55 * bridge_llr + 0.45 * self._unit_cue(u)

        if smooth and m >= 3:
            kernel = np.array([0.2, 0.6, 0.2], dtype=np.float64)
            evid = np.convolve(evid, kernel, mode="same")
        return evid

    def audit_trace(
        self,
        trace: CanonicalTrace,
    ) -> TakeoverAuditResult:
        """Segment a trace into Human (0) and Agent (1) intervals via exact O(M) Penalized Viterbi DP."""

        units = segment_elementary_units(trace)
        m = len(units)
        n_evs = len(trace.events)
        if m == 0:
            return TakeoverAuditResult(
                unit_times_ms=np.zeros((0,), dtype=np.float64),
                unit_agent_probs=np.zeros((0,), dtype=np.float64),
                unit_actor_states=np.zeros((0,), dtype=np.int64),
                switch_unit_indices=[],
                switch_times_ms=[],
                event_actor_states=np.zeros((n_evs,), dtype=np.int64),
            )

        raw_ev = self._raw_unit_agent_evidence(trace, units, smooth=False)
        z = (raw_ev - self.llr_center_) / self.llr_scale_
        analytic_probs = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

        if self.unit_clf_ is not None:
            u_feat = self._extract_unit_features(trace, units)
            clf_probs = self.unit_clf_.predict_proba(u_feat)[:, 1].astype(np.float64)
            probs = np.clip(0.80 * clf_probs + 0.20 * analytic_probs, 1e-5, 1.0 - 1e-5)
        else:
            probs = np.clip(analytic_probs, 1e-5, 1.0 - 1e-5)

        if self.switch_penalty <= 0.0:
            states = (probs >= 0.5).astype(np.int64)
        else:
            # Event-mass-weighted 2-state Penalized Viterbi / Potts decoding:
            # minimizes sum_t w_t * (-log p(s_t | u_t)) + lambda * I[s_t != s_{t-1}]
            eps = 1e-5
            weights = np.array(
                [
                    0.35
                    if u.kind == "planner_stall"
                    else float(np.clip(math.sqrt(float(max(1, u.raw_event_count))), 1.0, 3.8))
                    for u in units
                ],
                dtype=np.float64,
            )
            cost_h = weights * (-np.log(np.clip(1.0 - probs, eps, 1.0)))
            cost_a = weights * (-np.log(np.clip(probs, eps, 1.0)))

            dp = np.zeros((m, 2), dtype=np.float64)
            back = np.zeros((m, 2), dtype=np.int64)
            dp[0, 0] = cost_h[0]
            dp[0, 1] = cost_a[0]

            pen = self.switch_penalty
            for t in range(1, m):
                stay_0 = dp[t - 1, 0]
                flip_10 = dp[t - 1, 1] + pen
                if stay_0 <= flip_10:
                    dp[t, 0] = stay_0 + cost_h[t]
                    back[t, 0] = 0
                else:
                    dp[t, 0] = flip_10 + cost_h[t]
                    back[t, 0] = 1

                stay_1 = dp[t - 1, 1]
                flip_01 = dp[t - 1, 0] + pen
                if stay_1 <= flip_01:
                    dp[t, 1] = stay_1 + cost_a[t]
                    back[t, 1] = 1
                else:
                    dp[t, 1] = flip_01 + cost_a[t]
                    back[t, 1] = 0

            states = np.zeros((m,), dtype=np.int64)
            states[-1] = int(np.argmin(dp[-1]))
            for t in range(m - 1, 0, -1):
                states[t - 1] = back[t, states[t]]

            if self.min_segment_units > 1 and m >= 2 * self.min_segment_units:
                ev_counts = np.array([max(1, u.raw_event_count) for u in units], dtype=np.int64)
                states = self._prune_short_event_islands(states, ev_counts, self.min_segment_units, min_events=4)

        u_times = np.array([u.t_start_ms for u in units], dtype=np.float64)
        switches = [int(t) for t in range(1, m) if states[t] != states[t - 1]]
        switch_times = [float(units[t].t_start_ms) for t in switches]

        ev_states = np.zeros((n_evs,), dtype=np.int64)
        if n_evs > 0:
            u_ends = np.array([u.t_end_ms for u in units], dtype=np.float64)
            for e_idx, ev in enumerate(trace.events):
                pos = int(np.searchsorted(u_ends, ev.t_ms, side="left"))
                ev_states[e_idx] = states[min(m - 1, pos)]

        return TakeoverAuditResult(
            unit_times_ms=u_times,
            unit_agent_probs=probs,
            unit_actor_states=states,
            switch_unit_indices=switches,
            switch_times_ms=switch_times,
            event_actor_states=ev_states,
        )

    @staticmethod
    def _prune_short_event_islands(
        states: NDArray[np.int64],
        ev_counts: NDArray[np.int64],
        min_units: int,
        min_events: int = 4,
    ) -> NDArray[np.int64]:
        out = states.copy()
        n = int(out.shape[0])
        changed = True
        while changed:
            changed = False
            i = 0
            while i < n:
                j = i + 1
                while j < n and out[j] == out[i]:
                    j += 1
                tot_ev = int(np.sum(ev_counts[i:j]))
                if (j - i) < min_units and tot_ev < min_events and (i > 0 or j < n):
                    replacement = out[i - 1] if i > 0 else out[j]
                    out[i:j] = replacement
                    changed = True
                    break
                i = j
        return out

    @staticmethod
    def _prune_short_islands(states: NDArray[np.int64], min_len: int) -> NDArray[np.int64]:
        out = states.copy()
        n = int(out.shape[0])
        changed = True
        while changed:
            changed = False
            i = 0
            while i < n:
                j = i + 1
                while j < n and out[j] == out[i]:
                    j += 1
                if (j - i) < min_len and (i > 0 or j < n):
                    replacement = out[i - 1] if i > 0 else out[j]
                    out[i:j] = replacement
                    changed = True
                    break
                i = j
        return out
