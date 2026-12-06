"""Phase-space neuromotor kinematics, Fitts residuals, rollover dynamics & cross-boundary coupling."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ..trace.types import EIU_INDEX, CanonicalTrace, ElementaryInteractionUnit


def eiu_state_matrix(
    trace: CanonicalTrace,
    units: Sequence[ElementaryInteractionUnit],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Map an EIU sequence into an 8-dimensional continuous phase-space trajectory (T_u, 8) + timestamps.

    Dimensions are scale-normalized and free of any task/domain/actor metadata:
    0: log1p(gap_before_ms) / 10.0           (cognitive / inference planning rhythm)
    1: log1p(duration_ms) / 10.0             (motor execution dwell)
    2: normalized x_end in [0, 1]            (horizontal phase coordinate)
    3: normalized y_end in [0, 1]            (vertical phase coordinate)
    4: straightness in [0, 1]                (path efficiency)
    5: log1p(peak_speed_px_s) / 10.0         (ballistic peak velocity)
    6: jerk_rms / 10.0                       (neuromotor smoothness)
    7: structural modality code in [-1, 1]   (continuous motor-to-cognitive axis)
    """

    if not units:
        return np.zeros((1, 8), dtype=np.float64), np.zeros((1,), dtype=np.float64)

    vw = max(1.0, trace.viewport_w)
    vh = max(1.0, trace.viewport_h)
    n = len(units)
    mat = np.zeros((n, 8), dtype=np.float64)
    ts = np.zeros((n,), dtype=np.float64)
    vocab_span = max(1, len(EIU_INDEX) - 1)

    for idx, u in enumerate(units):
        mat[idx, 0] = math.log1p(u.gap_before_ms) / 10.0
        mat[idx, 1] = math.log1p(u.duration_ms) / 10.0
        mat[idx, 2] = min(1.5, max(-0.5, u.x_end / vw))
        mat[idx, 3] = min(1.5, max(-0.5, u.y_end / vh))
        mat[idx, 4] = u.straightness if u.path_px > 0.0 else min(1.0, u.scroll_magnitude / 400.0)
        mat[idx, 5] = math.log1p(u.peak_speed_px_s) / 10.0
        mat[idx, 6] = min(3.0, u.jerk_rms / 10.0)
        mat[idx, 7] = (2.0 * float(EIU_INDEX[u.kind]) / float(vocab_span)) - 1.0
        ts[idx] = 0.5 * (u.t_start_ms + u.t_end_ms)

    return mat, ts


def extract_phase_kinematic_descriptors(
    trace: CanonicalTrace,
    units: Sequence[ElementaryInteractionUnit],
) -> dict[str, float]:
    """Compute scale-invariant phase-space kinematics, Fitts coupling, rollover, tempo & cross-action continuity.

    Specifically captures Proposition 2's cross-action boundary jump signal that defeats
    piecewise behavioral mimickers (Ghost Cursor, B-Spline, Behavium) as well as intrinsic
    LLM cognitive-inference tempo and page-normalized navigation invariants across websites.
    """

    evs = trace.events
    if len(evs) < 2 or not units:
        return {
            "fitts_r2": 0.0,
            "fitts_residual_std": 0.0,
            "stroke_straightness_mean": 0.0,
            "stroke_straightness_std": 0.0,
            "peak_to_mean_speed_ratio": 0.0,
            "jerk_cv": 0.0,
            "turning_entropy_mean": 0.0,
            "teleport_commit_ratio": 0.0,
            "hover_verify_ratio": 0.0,
            "rollover_fraction": 0.0,
            "key_hold_cv": 0.0,
            "programmatic_fill_ratio": 0.0,
            "cross_action_phase_jump": 0.0,
            "stall_burst_bimodality": 0.0,
            "scroll_2d_drift_ratio": 0.0,
            "dom_depth_transition_std": 0.0,
            "tempo_iei_log_median": 0.0,
            "tempo_iei_log_iqr": 0.0,
            "tempo_iei_log_p10": 0.0,
            "tempo_iei_log_p90": 0.0,
            "tempo_pre_commit_log": 0.0,
            "tempo_pre_nav_log": 0.0,
            "tempo_context_slowdown": 1.0,
            "page_norm_event_density": 0.0,
            "page_norm_scroll_depth": 0.0,
            "page_norm_scroll_reversal": 0.0,
            "page_norm_link_commit_ratio": 0.0,
            "page_norm_spatial_dispersion": 0.0,
        }

    strokes = [
        u for u in units if u.kind in {"ballistic_seek", "corrective_glide", "hover_verify"} and u.duration_ms > 5.0
    ]
    commits = [u for u in units if u.kind in {"dwell_commit", "instant_teleport"}]
    teleports = [u for u in commits if u.kind == "instant_teleport"]
    hovers = [u for u in units if u.kind == "hover_verify"]

    # 1. Fitts's Law coupling: MT = a + b * log2(1 + D / W_eff) across sub-goal pointer strokes
    if len(strokes) >= 3:
        id_vals = np.array([math.log2(1.0 + u.displacement_px / 24.0) for u in strokes], dtype=np.float64)
        mt_vals = np.array([math.log1p(u.duration_ms) for u in strokes], dtype=np.float64)
        if float(np.std(id_vals)) > 1e-5 and float(np.std(mt_vals)) > 1e-5:
            corr = float(np.corrcoef(id_vals, mt_vals)[0, 1])
            fitts_r2 = corr * corr if math.isfinite(corr) else 0.0
            slope, intercept = np.polyfit(id_vals, mt_vals, 1)
            fitts_res_std = float(np.std(mt_vals - (slope * id_vals + intercept)))
        else:
            fitts_r2 = 0.0
            fitts_res_std = float(np.std(mt_vals))
    else:
        fitts_r2 = 0.0
        fitts_res_std = 0.0

    # 2. Stroke geometry & bell-shaped velocity profile (human peak/mean ~ 1.6-2.4; constant-speed bot ~ 1.0)
    if strokes:
        s_straight = np.array([u.straightness for u in strokes], dtype=np.float64)
        straight_mean = float(np.mean(s_straight))
        straight_std = float(np.std(s_straight))
        ratios = [u.peak_speed_px_s / max(1.0, u.mean_speed_px_s) for u in strokes if u.mean_speed_px_s > 1.0]
        pm_ratio = float(np.mean(ratios)) if ratios else 1.0
        jerks = np.array([u.jerk_rms for u in strokes], dtype=np.float64)
        j_mean = float(np.mean(jerks))
        jerk_cv = float(np.std(jerks) / j_mean) if j_mean > 1e-5 else 0.0
        turn_mean = float(np.mean([u.turning_entropy for u in strokes]))
    else:
        straight_mean = 0.0
        straight_std = 0.0
        click_ts = [e.t_ms for e in evs if e.event_type in {"click", "pointerdown"}]
        c_dts = np.log1p(np.maximum(0.0, np.diff(click_ts))) if len(click_ts) >= 2 else np.zeros((0,), dtype=np.float64)
        pm_ratio = float(np.mean(c_dts)) if c_dts.size >= 1 else 0.0
        jerk_cv = float(np.std(c_dts)) if c_dts.size >= 2 else 0.0
        raw_dts = np.maximum(0.0, np.diff([e.t_ms for e in evs])) if len(evs) >= 3 else np.zeros((0,), dtype=np.float64)
        turn_mean = float(np.std(np.log1p(raw_dts))) if raw_dts.size >= 2 else 0.0

    # 3. Keyboard rollover & hold variability
    key_units = [
        u for u in units if u.kind in {"keystroke_flow", "keystroke_rollover", "edit_backtrack", "programmatic_fill"}
    ]
    prog_units = [u for u in key_units if u.kind == "programmatic_fill"]
    roll_vals = [u.rollover_ratio for u in key_units if u.kind != "programmatic_fill"]
    rollover_fraction = float(np.mean(roll_vals)) if roll_vals else 0.0
    holds = [ev.hold_ms for ev in evs if ev.hold_ms is not None and ev.hold_ms > 0.0]
    if len(holds) >= 2:
        h_arr = np.array(holds, dtype=np.float64)
        key_hold_cv = float(np.std(h_arr) / max(1e-3, float(np.mean(h_arr))))
    else:
        kd_ts = [ev.t_ms for ev in evs if ev.event_type == "keydown"]
        key_hold_cv = float(np.std(np.log1p(np.maximum(0.0, np.diff(kd_ts))))) if len(kd_ts) >= 3 else 0.0

    # 4. Cross-action phase discontinuity (Proposition 2) & Intrinsic Cognitive Tempo Spectrum
    non_stall = [u for u in units if u.kind != "planner_stall"]
    if len(non_stall) >= 2:
        inter_gaps = np.array(
            [max(0.0, non_stall[k].t_start_ms - non_stall[k - 1].t_end_ms) for k in range(1, len(non_stall))],
            dtype=np.float64,
        )
        log_gaps = np.log1p(inter_gaps)
        tempo_med = float(np.median(log_gaps))
        tempo_iqr = float(np.percentile(log_gaps, 75) - np.percentile(log_gaps, 25))
        tempo_p10 = float(np.percentile(log_gaps, 10))
        tempo_p90 = float(np.percentile(log_gaps, 90))
        pre_commit = [
            math.log1p(max(0.0, non_stall[k].t_start_ms - non_stall[k - 1].t_end_ms))
            for k in range(1, len(non_stall))
            if non_stall[k].kind in {"dwell_commit", "instant_teleport"}
        ]
        pre_nav = [
            math.log1p(max(0.0, non_stall[k].t_start_ms - non_stall[k - 1].t_end_ms))
            for k in range(1, len(non_stall))
            if non_stall[k].kind == "focus_switch"
        ]
        commit_ts = [
            u.t_start_ms
            for u in non_stall
            if u.kind
            in {"dwell_commit", "instant_teleport", "keystroke_flow", "keystroke_rollover", "programmatic_fill"}
        ]
        inter_commit_mean = (
            float(np.mean(np.log1p(np.maximum(0.0, np.diff(commit_ts)))))
            if len(commit_ts) >= 2
            else math.log1p(trace.duration_ms / 1000.0)
        )
        tempo_pre_commit = float(np.median(pre_commit)) if pre_commit else tempo_med
        tempo_pre_nav = float(np.median(pre_nav)) if pre_nav else inter_commit_mean
        if len(log_gaps) >= 4:
            half = len(log_gaps) // 2
            tempo_slowdown = float(np.mean(log_gaps[half:])) / max(0.25, float(np.mean(log_gaps[:half])))
        else:
            tempo_slowdown = 1.0
    else:
        log_gaps = np.zeros((0,), dtype=np.float64)
        tempo_med = tempo_iqr = tempo_p10 = tempo_p90 = tempo_pre_commit = tempo_pre_nav = 0.0
        tempo_slowdown = 1.0

    if len(non_stall) >= 3:
        spatial_jumps = np.array(
            [
                math.hypot(non_stall[k].x_end - non_stall[k - 1].x_end, non_stall[k].y_end - non_stall[k - 1].y_end)
                / max(1.0, math.hypot(trace.viewport_w, trace.viewport_h))
                for k in range(1, len(non_stall))
            ],
            dtype=np.float64,
        )
        gap_diffs = np.abs(np.diff(log_gaps))
        cross_jump = float(np.mean(gap_diffs)) + float(np.std(spatial_jumps / (1.0 + log_gaps)))
        centered = log_gaps - float(np.mean(log_gaps))
        std_g = float(np.std(log_gaps))
        if std_g > 1e-5 and len(log_gaps) >= 4:
            m3 = float(np.mean((centered / std_g) ** 3))
            m4 = max(1.0, float(np.mean((centered / std_g) ** 4)))
            bimodality = min(2.0, (m3 * m3 + 1.0) / m4)
        else:
            bimodality = 0.0
    else:
        cross_jump = 0.0
        bimodality = 0.0

    # 5. 2D trackpad/wheel lateral drift, structural DOM depth & page-normalized navigation invariants
    scroll_evs = [ev for ev in evs if ev.event_type in {"scroll", "wheel", "beforeunload"}]
    if scroll_evs:
        sx_sum = sum(abs(ev.scroll_x) for ev in scroll_evs)
        sy_sum = sum(abs(ev.scroll_y) for ev in scroll_evs)
        scroll_drift = sx_sum / max(1.0, sx_sum + sy_sum)
        pcts = [
            (ev.scroll_pct / 100.0) if ev.scroll_pct is not None else min(1.0, abs(ev.scroll_y) / 1200.0)
            for ev in scroll_evs
        ]
        scroll_depth_norm = float(np.mean(pcts))
        if len(pcts) >= 3:
            d_pct = np.diff(pcts)
            revs = int(np.sum((d_pct[:-1] * d_pct[1:]) < -1e-4))
            scroll_rev_rate = float(revs) / float(len(pcts) - 1)
        else:
            scroll_rev_rate = 0.0
    else:
        scroll_drift = 0.0
        scroll_depth_norm = 0.0
        scroll_rev_rate = 0.0

    page_cnt = max(1, max((ev.page_epoch for ev in evs), default=1))
    page_ev_density = math.log1p(float(len(evs)) / float(page_cnt))
    click_evs = [ev for ev in evs if ev.event_type in {"click", "pointerdown"}]
    link_ratio = sum(1 for ev in click_evs if ev.is_link) / float(max(1, len(click_evs)))
    cxs = [ev.x / max(1.0, trace.viewport_w) for ev in click_evs if ev.x is not None]
    cys = [ev.y / max(1.0, trace.viewport_h) for ev in click_evs if ev.y is not None]
    spatial_disp = (float(np.std(cxs)) if len(cxs) >= 2 else 0.0) + (float(np.std(cys)) if len(cys) >= 2 else 0.0)

    depths = np.array([float(u.dom_depth) for u in units], dtype=np.float64)
    dom_std = float(np.std(np.diff(depths))) if len(depths) >= 2 else 0.0

    return {
        "fitts_r2": fitts_r2,
        "fitts_residual_std": fitts_res_std,
        "stroke_straightness_mean": straight_mean,
        "stroke_straightness_std": straight_std,
        "peak_to_mean_speed_ratio": min(10.0, pm_ratio),
        "jerk_cv": min(10.0, jerk_cv),
        "turning_entropy_mean": turn_mean,
        "teleport_commit_ratio": len(teleports) / max(1, len(commits)),
        "hover_verify_ratio": len(hovers) / max(1, len(units)),
        "rollover_fraction": rollover_fraction,
        "key_hold_cv": min(5.0, key_hold_cv),
        "programmatic_fill_ratio": len(prog_units) / max(1, len(key_units)),
        "cross_action_phase_jump": min(10.0, cross_jump),
        "stall_burst_bimodality": bimodality,
        "scroll_2d_drift_ratio": scroll_drift,
        "dom_depth_transition_std": min(15.0, dom_std),
        "tempo_iei_log_median": min(12.0, tempo_med),
        "tempo_iei_log_iqr": min(12.0, tempo_iqr),
        "tempo_iei_log_p10": min(12.0, tempo_p10),
        "tempo_iei_log_p90": min(12.0, tempo_p90),
        "tempo_pre_commit_log": min(12.0, tempo_pre_commit),
        "tempo_pre_nav_log": min(12.0, tempo_pre_nav),
        "tempo_context_slowdown": min(4.0, max(0.2, tempo_slowdown)),
        "page_norm_event_density": min(8.0, page_ev_density),
        "page_norm_scroll_depth": min(1.5, scroll_depth_norm),
        "page_norm_scroll_reversal": min(1.0, scroll_rev_rate),
        "page_norm_link_commit_ratio": link_ratio,
        "page_norm_spatial_dispersion": min(2.0, spatial_disp),
    }
