"""Evaluate CADENCE-CoExec (1,200 collaborative takeover episodes), 10-row Ablation Suite, Sensitivity Sweeps & Theorem 1 Scaling."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.fp_agent_loader import load_all_fp_agent_traces
from benchmarks.run_fp_agent_benchmark import load_or_build_fp_bank
from benchmarks.run_known_actions_benchmark import load_known_actions_corpus, load_or_build_ka_bank
from cadence.baselines.registry import BaselineSuiteRunner
from cadence.bridge.wiener import IrregularBrownianBridge, dense_bridge_log_density_reference
from cadence.calibration.takeover import BridgeTakeoverSegmenter
from cadence.evaluation.metrics import compute_classification_metrics, compute_takeover_metrics
from cadence.trace.eiu import segment_elementary_units
from cadence.trace.types import CanonicalEvent, CanonicalTrace


def _splice_coexec_episode(
    ep_idx: int,
    segments: list[tuple[CanonicalTrace, int]],
    mode: str,
    rng: np.random.Generator,
) -> CanonicalTrace:
    """Splice real sub-episodes from Human (0) and Agent (1) traces with continuous monotonic clock & spatial handoff."""

    combined_events: list[CanonicalEvent] = []
    step_labels: list[int] = []
    switches: list[int] = []

    cur_clock = 0.0
    last_x = 640.0
    last_y = 400.0
    seq_counter = 0

    for s_i, (src_tr, actor_lbl) in enumerate(segments):
        evs = src_tr.events
        # Pick a contiguous active slice of 18..48 raw events
        n_ev = len(evs)
        win = min(n_ev, int(rng.integers(20, 48)))
        start_off = int(rng.integers(0, max(1, n_ev - win + 1)))
        sub_evs = evs[start_off : start_off + win]
        if not sub_evs:
            continue

        if s_i > 0 and combined_events:
            switches.append(len(combined_events))
            # Realistic handoff pause (human reading agent state or agent booting tool)
            cur_clock += float(rng.uniform(450.0, 1900.0))

        t0 = sub_evs[0].t_ms
        for ev in sub_evs:
            seq_counter += 1
            t_new = cur_clock + max(0.0, ev.t_ms - t0)
            dx = (ev.x - last_x) if ev.x is not None else 0.0
            dy = (ev.y - last_y) if ev.y is not None else 0.0
            if ev.x is not None and ev.y is not None:
                last_x, last_y = ev.x, ev.y
            combined_events.append(
                CanonicalEvent(
                    seq=seq_counter,
                    t_ms=t_new,
                    event_type=ev.event_type,
                    x=ev.x,
                    y=ev.y,
                    dx=dx,
                    dy=dy,
                    scroll_x=ev.scroll_x,
                    scroll_y=ev.scroll_y,
                    scroll_pct=ev.scroll_pct,
                    button=ev.button,
                    key_class=ev.key_class,
                    key_token=ev.key_token,
                    hold_ms=ev.hold_ms,
                    repeat=ev.repeat,
                    dom_depth=ev.dom_depth,
                    tag_role=ev.tag_role,
                    is_link=ev.is_link,
                    page_epoch=ev.page_epoch,
                )
            )
            step_labels.append(actor_lbl)
        cur_clock = combined_events[-1].t_ms

    return CanonicalTrace(
        trace_id=f"coexec-{mode}-{ep_idx}",
        events=combined_events,
        viewport_w=1440.0,
        viewport_h=900.0,
        actor_type="hybrid",
        actor_family=mode,
        task_id=segments[0][0].task_id,
        domain_id=segments[0][0].domain_id,
        participant_group=f"coexec:{ep_idx}",
        source_dataset="cadence_coexec",
        ground_truth_switches=switches,
        step_actor_labels=step_labels,
    )


def _sliding_window_baseline_predict(
    clf: BaselineSuiteRunner,
    trace: CanonicalTrace,
    *,
    win_size: int = 14,
    stride: int = 4,
) -> tuple[np.ndarray, list[int]]:
    """Evaluate an episode-level baseline in a sliding event window to localize actor handoffs."""

    n = len(trace.events)
    if n == 0:
        return np.zeros((0,), dtype=np.int64), []
    votes = np.zeros((n,), dtype=np.float64)
    counts = np.zeros((n,), dtype=np.float64)

    sub_traces: list[CanonicalTrace] = []
    spans: list[tuple[int, int]] = []
    for start in range(0, max(1, n - win_size + 1), stride):
        end = min(n, start + win_size)
        sub_traces.append(
            CanonicalTrace(
                trace_id=f"{trace.trace_id}-w{start}",
                events=trace.events[start:end],
                viewport_w=trace.viewport_w,
                viewport_h=trace.viewport_h,
            )
        )
        spans.append((start, end))
    if spans[-1][1] < n:
        start = max(0, n - win_size)
        sub_traces.append(
            CanonicalTrace(
                trace_id=f"{trace.trace_id}-wend",
                events=trace.events[start:n],
                viewport_w=trace.viewport_w,
                viewport_h=trace.viewport_h,
            )
        )
        spans.append((start, n))

    probs = clf.predict_proba(sub_traces)[:, 1]
    for (s, e), p in zip(spans, probs, strict=False):
        votes[s:e] += float(p)
        counts[s:e] += 1.0

    avg_p = votes / np.maximum(counts, 1.0)
    pred_states = (avg_p >= 0.5).astype(np.int64)
    # Smooth tiny <4-event blips so sliding baselines get a fair shot
    pred_states = BridgeTakeoverSegmenter._prune_short_islands(pred_states, 4)
    pred_sw = [int(k) for k in range(1, n) if pred_states[k] != pred_states[k - 1]]
    return pred_states, pred_sw


def _heuristic_kinematic_changepoint(trace: CanonicalTrace) -> tuple[np.ndarray, list[int]]:
    """Heuristic speed/teleport/stall threshold change-point baseline."""

    units = segment_elementary_units(trace)
    n = len(trace.events)
    if not units or n == 0:
        return np.zeros((n,), dtype=np.int64), []
    u_states = np.array(
        [1 if u.kind in {"instant_teleport", "programmatic_fill", "planner_stall"} else 0 for u in units],
        dtype=np.int64,
    )
    u_states = BridgeTakeoverSegmenter._prune_short_islands(u_states, 3)
    u_ends = np.array([u.t_end_ms for u in units], dtype=np.float64)
    ev_states = np.zeros((n,), dtype=np.int64)
    for idx, ev in enumerate(trace.events):
        pos = int(np.searchsorted(u_ends, ev.t_ms, side="left"))
        ev_states[idx] = u_states[min(len(units) - 1, pos)]
    sw = [int(k) for k in range(1, n) if ev_states[k] != ev_states[k - 1]]
    return ev_states, sw


def main() -> None:
    import gc
    import pickle

    t_start = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    results_dir = repo_root / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path("/home/antigravity/cadence_data_private/coexec_stages_ckpt.pkl")
    ckpt: dict[str, Any] = pickle.load(ckpt_path.open("rb")) if ckpt_path.is_file() else {}

    def _save_ckpt() -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(ckpt, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(ckpt_path)

    # =========================================================================
    # Part 1: CADENCE-CoExec (1,200 Collaborative Human-Agent Takeover Episodes)
    # =========================================================================
    if "coexec_summary" in ckpt and "coexec_case_study" in ckpt:
        coexec_summary = ckpt["coexec_summary"]
        coexec_case_study = ckpt["coexec_case_study"]
        n_coexec_eps = int(ckpt["n_coexec_eps"])
        print("[1/4] Loaded cached CADENCE-CoExec results.", flush=True)
    else:
        print("[1/4] Constructing & evaluating CADENCE-CoExec (1,200 hybrid takeover episodes)...", flush=True)
        fp_traces = load_all_fp_agent_traces()
        humans = [tr for tr in fp_traces if tr.actor_family == "Human" and len(tr.events) >= 24]
        agents = [tr for tr in fp_traces if tr.actor_family != "Human" and len(tr.events) >= 20]

        rng = np.random.default_rng(2027)
        h_groups = sorted({tr.participant_group for tr in humans})
        rng.shuffle(h_groups)
        h_tr_groups = set(h_groups[: int(0.65 * len(h_groups))])

        h_train = [tr for tr in humans if tr.participant_group in h_tr_groups]
        h_test = [tr for tr in humans if tr.participant_group not in h_tr_groups]
        perm_a = rng.permutation(len(agents))
        cut_a = int(0.65 * len(agents))
        a_train = [agents[int(i)] for i in perm_a[:cut_a]]
        a_test = [agents[int(i)] for i in perm_a[cut_a:]]

        coexec_episodes: list[CanonicalTrace] = []
        for k in range(400):
            ht = h_test[int(rng.integers(0, len(h_test)))]
            at = a_test[int(rng.integers(0, len(a_test)))]
            coexec_episodes.append(_splice_coexec_episode(k, [(ht, 0), (at, 1)], "Human_to_Agent", rng))
        for k in range(400):
            at = a_test[int(rng.integers(0, len(a_test)))]
            ht = h_test[int(rng.integers(0, len(h_test)))]
            coexec_episodes.append(_splice_coexec_episode(400 + k, [(at, 1), (ht, 0)], "Agent_to_Human", rng))
        for k in range(400):
            ht1 = h_test[int(rng.integers(0, len(h_test)))]
            at1 = a_test[int(rng.integers(0, len(a_test)))]
            ht2 = h_test[int(rng.integers(0, len(h_test)))]
            at2 = a_test[int(rng.integers(0, len(a_test)))]
            segs = [(ht1, 0), (at1, 1), (ht2, 0)] if (k % 2 == 0) else [(at1, 1), (ht1, 0), (at2, 1)]
            coexec_episodes.append(_splice_coexec_episode(800 + k, segs, "Multi_Turn_CoExec", rng))

        tr_sub = h_train[:260] + a_train[:520]
        y_tr_sub = np.array([0] * min(260, len(h_train)) + [1] * min(520, len(a_train)), dtype=np.int64)

        seg_full = BridgeTakeoverSegmenter(window_units=3, switch_penalty=0.72, min_segment_units=2).fit(
            h_train[:260], a_train[:520]
        )
        seg_noviterbi = BridgeTakeoverSegmenter(window_units=3, switch_penalty=0.0, min_segment_units=1).fit(
            h_train[:260], a_train[:520]
        )
        clf_cua = BaselineSuiteRunner(method="Legacy-CUA23", seed=42).fit(tr_sub, y_tr_sub)
        clf_fp = BaselineSuiteRunner(method="FP-Agent", seed=42).fit(tr_sub, y_tr_sub)
        clf_ka = BaselineSuiteRunner(method="KnownActions-XGB", seed=42).fit(tr_sub, y_tr_sub)

        coexec_methods = (
            "Sliding-CUA23",
            "Sliding-KnownActions",
            "Sliding-FPAgent",
            "Heuristic-Kinematic-CP",
            "CADENCE-CPA (w/o Viterbi)",
            "CADENCE-CPA (Full)",
        )
        per_ep_metrics: dict[str, list[tuple[str, dict[str, float]]]] = {m: [] for m in coexec_methods}

        for ep in coexec_episodes:
            gt_states = np.array(ep.step_actor_labels, dtype=np.int64)
            gt_sw = ep.ground_truth_switches
            mode = ep.actor_family

            res_full = seg_full.audit_trace(ep)
            ev_sw_full = [
                int(i)
                for i in range(1, len(ep.events))
                if res_full.event_actor_states[i] != res_full.event_actor_states[i - 1]
            ]
            per_ep_metrics["CADENCE-CPA (Full)"].append(
                (
                    mode,
                    compute_takeover_metrics(
                        gt_states, res_full.event_actor_states, gt_sw, ev_sw_full, tolerance_events=5
                    ),
                )
            )

            res_nv = seg_noviterbi.audit_trace(ep)
            ev_sw_nv = [
                int(i)
                for i in range(1, len(ep.events))
                if res_nv.event_actor_states[i] != res_nv.event_actor_states[i - 1]
            ]
            per_ep_metrics["CADENCE-CPA (w/o Viterbi)"].append(
                (
                    mode,
                    compute_takeover_metrics(gt_states, res_nv.event_actor_states, gt_sw, ev_sw_nv, tolerance_events=5),
                )
            )

            st_hk, sw_hk = _heuristic_kinematic_changepoint(ep)
            per_ep_metrics["Heuristic-Kinematic-CP"].append(
                (mode, compute_takeover_metrics(gt_states, st_hk, gt_sw, sw_hk, tolerance_events=5))
            )

            for b_key, b_clf in (
                ("Sliding-CUA23", clf_cua),
                ("Sliding-KnownActions", clf_ka),
                ("Sliding-FPAgent", clf_fp),
            ):
                st_b, sw_b = _sliding_window_baseline_predict(b_clf, ep)
                per_ep_metrics[b_key].append(
                    (mode, compute_takeover_metrics(gt_states, st_b, gt_sw, sw_b, tolerance_events=5))
                )

        coexec_summary = {}
        for m in coexec_methods:
            all_d = [d for _, d in per_ep_metrics[m]]
            by_mode = {}
            for mode_name in ("Human_to_Agent", "Agent_to_Human", "Multi_Turn_CoExec"):
                sub_d = [d for md, d in per_ep_metrics[m] if md == mode_name]
                by_mode[mode_name] = {k: float(np.mean([x[k] for x in sub_d])) for k in sub_d[0]}
            coexec_summary[m] = {
                "overall": {k: float(np.mean([x[k] for x in all_d])) for k in all_d[0]},
                "by_paradigm": by_mode,
            }
            print(
                f"  {m:26s} | IoU={coexec_summary[m]['overall']['temporal_iou']:.4f} "
                f"| FrameAcc={coexec_summary[m]['overall']['frame_acc']:.4f} "
                f"| SwitchMAE={coexec_summary[m]['overall']['switch_mae']:.2f} "
                f"| F1@5={coexec_summary[m]['overall']['switch_f1_at_tol']:.4f}",
                flush=True,
            )

        rep_ep = coexec_episodes[802]
        rep_audit = seg_full.audit_trace(rep_ep)
        coexec_case_study = {
            "trace_id": rep_ep.trace_id,
            "ground_truth_switches": rep_ep.ground_truth_switches,
            "event_times_ms": [round(e.t_ms, 1) for e in rep_ep.events],
            "true_event_states": rep_ep.step_actor_labels,
            "pred_event_states": rep_audit.event_actor_states.tolist(),
            "unit_times_ms": np.round(rep_audit.unit_times_ms, 1).tolist(),
            "unit_agent_probs": np.round(rep_audit.unit_agent_probs, 4).tolist(),
            "pred_switch_times_ms": [round(t, 1) for t in rep_audit.switch_times_ms],
        }
        n_coexec_eps = len(coexec_episodes)
        ckpt["coexec_summary"] = coexec_summary
        ckpt["coexec_case_study"] = coexec_case_study
        ckpt["n_coexec_eps"] = n_coexec_eps
        _save_ckpt()
        del fp_traces, humans, agents, h_train, h_test, a_train, a_test, coexec_episodes
        gc.collect()

    # =========================================================================
    # Part 2: 10-Row Architectural & Mathematical Ablation Study (Sequential Banks)
    # =========================================================================
    ablation_configs: list[tuple[str, dict[str, Any]]] = [
        ("CADENCE (Full)", {}),
        ("w/o PC-MBB (Motif Only)", {"use_bridge": False}),
        ("w/o RC-IMH (Bridge Only)", {"use_motif": False}),
        ("w/o OCTD (No Task Deconfounding)", {"use_deconfound": False, "orth_strength": 0.0}),
        ("w/o STTC (No Test-Time Calibration)", {"use_sttc": False}),
        ("Uniform-Grid Bridge (u_k = k/T)", {"uniform_bridge": True}),
        ("Isotropic Bridge (Sigma = sigma^2 I)", {"isotropic_bridge": True}),
        ("Single-Triad Motifs Only (No Clause Hyperedges)", {"single_triad_only": True}),
        ("Neural GRL-SupCon Tower Only (beta=1.0)", {"neural_blend": 1.0}),
        ("Orthogonal Tree Branch Only (beta=0.0)", {"neural_blend": 0.0}),
    ]

    fp_ab_part: dict[str, dict[str, float]] = ckpt.get("fp_ab_part") or {}
    if len(fp_ab_part) < len(ablation_configs):
        print("[2a/4] Running FP-Agent LOTO 10-Row Ablations...", flush=True)
        fp_tr_list = load_all_fp_agent_traces()
        fp_tasks = np.array([tr.task_id for tr in fp_tr_list], dtype=object)
        fp_y = np.array([0 if tr.actor_family == "Human" else 1 for tr in fp_tr_list], dtype=np.int64)
        fp_groups = np.array([tr.participant_group for tr in fp_tr_list], dtype=object)
        n_fp = len(fp_tr_list)
        fp_bank = load_or_build_fp_bank(fp_tr_list)
        del fp_tr_list
        gc.collect()

        uniq_fp_tasks = sorted(set(fp_tasks.tolist()))
        h_all_g = sorted({str(g) for g, yb in zip(fp_groups, fp_y, strict=False) if yb == 0})
        rng_fp_ab = np.random.default_rng(2027)
        rng_fp_ab.shuffle(h_all_g)
        h_eval_g = set(h_all_g[: int(0.30 * len(h_all_g))])

        for ab_name, kw in ablation_configs:
            if ab_name in fp_ab_part:
                continue
            fp_loto_mets = []
            for ht in uniq_fp_tasks:
                tr_i = np.array(
                    [i for i in range(n_fp) if fp_tasks[i] != ht and (fp_y[i] == 1 or fp_groups[i] not in h_eval_g)],
                    dtype=np.int64,
                )
                ev_i = np.array(
                    [i for i in range(n_fp) if fp_tasks[i] == ht and (fp_y[i] == 1 or fp_groups[i] in h_eval_g)],
                    dtype=np.int64,
                )
                p_fp, _, _, _ = fp_bank.fit_predict_cadence(
                    tr_i, fp_y[tr_i], ev_i, human_class=0, epochs=36, seed=42, **kw
                )
                fp_loto_mets.append(compute_classification_metrics(fp_y[ev_i], p_fp))
            fp_ab_part[ab_name] = {
                "fp_loto_ba": float(np.mean([m["ba"] for m in fp_loto_mets])),
                "fp_loto_auroc": float(np.mean([m["auroc"] for m in fp_loto_mets])),
                "fp_loto_ece": float(np.mean([m["ece"] for m in fp_loto_mets])),
            }
            ckpt["fp_ab_part"] = fp_ab_part
            _save_ckpt()
        fp_bank.clear_cache()
        del fp_bank
        gc.collect()

    ablation_table: dict[str, dict[str, float]] = ckpt.get("ablation_table") or {}
    sensitivity: dict[str, dict[str, dict[str, float]]] = ckpt.get("sensitivity") or {}
    if len(ablation_table) < len(ablation_configs) or "neural_blend" not in sensitivity:
        print("[2b-3/4] Running KnownActions 10-Row Ablations & Hyperparameter Sensitivity Sweeps...", flush=True)
        ka_traces, ka_splits = load_known_actions_corpus()
        ka_tasks = np.array([tr.task_id for tr in ka_traces], dtype=object)
        ka_splits_arr = np.array(ka_splits, dtype=object)
        ka_agents = sorted({tr.actor_family for tr in ka_traces})
        ka_amap = {a: i for i, a in enumerate(ka_agents)}
        ka_y = np.array([ka_amap[tr.actor_family] for tr in ka_traces], dtype=np.int64)
        ka_bank_pkl = Path("/home/antigravity/cadence_data_private/known_actions_bank.pkl")
        if ka_bank_pkl.is_file():
            del ka_traces, ka_splits
            gc.collect()
            with ka_bank_pkl.open("rb") as fh:
                ka_bank = pickle.load(fh)
        else:
            ka_bank = load_or_build_ka_bank(ka_traces)
            del ka_traces, ka_splits
            gc.collect()

        rng_ab = np.random.default_rng(2027)
        h_dummy = list(range(90))
        rng_ab.shuffle(h_dummy)
        wiki_tr = np.where((ka_tasks == "2wikimultihop") & np.isin(ka_splits_arr, ["train", "val"]))[0]
        frames_all = np.where(ka_tasks == "frames")[0]
        frames_ev_sub = rng_ab.permutation(frames_all)[:3000]
        wiki_pooled = np.concatenate([wiki_tr, frames_all[3000:5200]])
        amazon_ev = np.where((ka_tasks == "webshop") & (ka_splits_arr == "test"))[0]

        for ab_name, kw in ablation_configs:
            if ab_name in ablation_table:
                continue
            p_ct, _, _, _ = ka_bank.fit_predict_cadence(
                wiki_tr, ka_y[wiki_tr], frames_ev_sub, human_class=None, epochs=36, seed=42, **kw
            )
            ct_met = compute_classification_metrics(ka_y[frames_ev_sub], p_ct)
            p_cs, _, _, _ = ka_bank.fit_predict_cadence(
                wiki_pooled, ka_y[wiki_pooled], amazon_ev, human_class=None, epochs=38, seed=42, **kw
            )
            cs_met = compute_classification_metrics(ka_y[amazon_ev], p_cs)
            ablation_table[ab_name] = {
                **fp_ab_part[ab_name],
                "ka_crosstask_f1": ct_met["macro_f1"],
                "ka_crosssite_f1": cs_met["macro_f1"],
                "ka_crosssite_ece": cs_met["ece"],
            }
            ckpt["ablation_table"] = ablation_table
            _save_ckpt()
            print(
                f"  Ablation {ab_name:44s} | FP-LOTO BA={ablation_table[ab_name]['fp_loto_ba']:.4f} "
                f"| KA-CrossTask F1={ablation_table[ab_name]['ka_crosstask_f1']:.4f} "
                f"| KA-CrossSite F1={ablation_table[ab_name]['ka_crosssite_f1']:.4f}",
                flush=True,
            )

        if "latent_dim" not in sensitivity:
            sensitivity["latent_dim"] = {}
            for d_lat in (8, 16, 32, 64, 128):
                p_s, _, _, _ = ka_bank.fit_predict_cadence(
                    wiki_pooled, ka_y[wiki_pooled], amazon_ev, human_class=None, latent_dim=d_lat, epochs=36, seed=42
                )
                sensitivity["latent_dim"][str(d_lat)] = compute_classification_metrics(ka_y[amazon_ev], p_s)
            ckpt["sensitivity"] = sensitivity
            _save_ckpt()

        if "orth_strength" not in sensitivity:
            sensitivity["orth_strength"] = {}
            for lam in (0.0, 0.25, 0.50, 0.70, 0.85, 1.0):
                p_s, _, _, _ = ka_bank.fit_predict_cadence(
                    wiki_pooled,
                    ka_y[wiki_pooled],
                    amazon_ev,
                    human_class=None,
                    use_deconfound=(lam > 0.0),
                    orth_strength=lam,
                    epochs=36,
                    seed=42,
                )
                sensitivity["orth_strength"][str(lam)] = compute_classification_metrics(ka_y[amazon_ev], p_s)
            ckpt["sensitivity"] = sensitivity
            _save_ckpt()

        if "neural_blend" not in sensitivity:
            sensitivity["neural_blend"] = {}
            for beta in (0.0, 0.25, 0.45, 0.70, 1.0):
                p_s, _, _, _ = ka_bank.fit_predict_cadence(
                    wiki_pooled, ka_y[wiki_pooled], amazon_ev, human_class=None, neural_blend=beta, epochs=36, seed=42
                )
                sensitivity["neural_blend"][str(beta)] = compute_classification_metrics(ka_y[amazon_ev], p_s)
            ckpt["sensitivity"] = sensitivity
            _save_ckpt()

        ka_bank.clear_cache()
        del ka_bank
        gc.collect()

    # =========================================================================
    # Part 4: Theorem 1 Exactness & Empirical Runtime Complexity (O(Td) vs O(T^3))
    # =========================================================================
    print("[4/4] Benchmarking Theorem 1 Exactness & Runtime Scaling (O(Td) vs O(T^3))...", flush=True)
    rng_sc = np.random.default_rng(42)
    d_state = 8
    ref_trajs = [
        (rng_sc.normal(size=(40, d_state)), np.cumsum(rng_sc.exponential(scale=120.0, size=40))) for _ in range(30)
    ]
    bridge = IrregularBrownianBridge(shrinkage=1e-2).fit(ref_trajs)
    assert bridge.sigma_ is not None

    scaling_bench: dict[str, dict[str, float]] = {}
    for t_len in (16, 32, 64, 128, 256, 512, 1024):
        s_mat = np.cumsum(rng_sc.normal(scale=0.15, size=(t_len + 1, d_state)), axis=0)
        t_vec = np.cumsum(rng_sc.uniform(8.0, 450.0, size=t_len + 1))

        # Exactness check
        fast_val = bridge.score_trajectory(s_mat, t_vec)["bridge_log_density"]
        dense_val = dense_bridge_log_density_reference(s_mat, t_vec, bridge.sigma_)
        abs_err = abs(fast_val - dense_val)

        n_reps = 60 if t_len <= 256 else 12
        t0_f = time.perf_counter()
        for _ in range(n_reps):
            bridge.score_trajectory(s_mat, t_vec)
        fast_ms = ((time.perf_counter() - t0_f) / float(n_reps)) * 1000.0

        t0_d = time.perf_counter()
        for _ in range(n_reps):
            dense_bridge_log_density_reference(s_mat, t_vec, bridge.sigma_)
        dense_ms = ((time.perf_counter() - t0_d) / float(n_reps)) * 1000.0

        scaling_bench[str(t_len)] = {
            "cadence_tridiagonal_ms": round(fast_ms, 5),
            "bbscore_dense_cholesky_ms": round(dense_ms, 5),
            "speedup_x": round(dense_ms / max(1e-6, fast_ms), 2),
            "max_abs_numerical_diff": float(abs_err),
        }
        print(
            f"  T={t_len:4d} | CADENCE O(Td)={fast_ms:.4f}ms | Dense O(T^3)={dense_ms:.4f}ms "
            f"| Speedup={dense_ms / max(1e-6, fast_ms):.1f}x | |diff|={abs_err:.2e}",
            flush=True,
        )

    summary = {
        "benchmark": "CADENCE-CoExec-and-Ablations",
        "evaluation_type": "real_gt",
        "coexec_n_episodes": n_coexec_eps,
        "coexec_results": coexec_summary,
        "coexec_case_study": coexec_case_study,
        "ablation_10row": ablation_table,
        "hyperparameter_sensitivity": sensitivity,
        "theorem1_complexity_scaling": scaling_bench,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }

    out_path = results_dir / "coexec_and_ablations.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved CoExec & Ablations benchmark results to {out_path} in {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
