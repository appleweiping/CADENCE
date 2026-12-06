"""Full-scale evaluation on KnownActions-14LLM (23,178 real episodes across 14 frontier LLMs & 5 web benchmarks).

Protocols:
1. 14-Way In-Domain Attribution (2WikiMultiHopQA, WebShop, WebGames)
2. 14-Way Cross-Task Transfer (2WikiMultiHopQA -> FRAMES [10,963 eps], WebShop -> DeepShop [2,055 eps])
3. 14-Way Cross-Site Zero-Shot Transfer (Wikipedia <-> Amazon)
4. 14-Fold Leave-One-LLM-Out Open-Set Detection & Calibrated Abstention (AUROC-OS, OSCR, AURC)
5. Adversarial Timing Delay Perturbation Sweep (max_delay_ms in {0, 500, 1000, 2500, 5000})
6. Early-Prefix Streaming Identification (first {5, 10, 15, 25, 40, 100}% events)
7. 14-LLM vs. Human Behavioral Homogenization & Cognitive Motif Collapse Analysis (ACL 2027 Special Theme)
"""

from __future__ import annotations

import glob
import json
import math
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from benchmarks.fast_fold_cache import PrecomputedTraceBank
from benchmarks.fp_agent_loader import load_all_fp_agent_traces
from cadence.baselines.registry import ALL_BASELINE_NAMES
from cadence.evaluation.metrics import (
    bootstrap_ci,
    compute_classification_metrics,
    compute_openset_and_abstention_metrics,
)
from cadence.motif.hypergraph import build_recursive_hypergraph
from cadence.motif.triad_motifs import (
    CANONICAL_TRIAD_MOTIFS,
    _extract_graph_motif_counts_and_depths,
)
from cadence.trace.eiu import segment_elementary_units
from cadence.trace.ingest import ingest_known_actions_episode
from cadence.trace.types import CanonicalEvent, CanonicalTrace

KA_DIR = Path("/home/antigravity/cadence_data_private/known_actions")
KA_TRACES_PKL = Path("/home/antigravity/cadence_data_private/known_actions_traces.pkl")
KA_CACHE_PKL = Path("/home/antigravity/cadence_data_private/known_actions_bank.pkl")

_INVALID_ERR_PATTERNS = (
    "credit balance is too low",
    "insufficient_quota",
    "invalid_api_key",
    "401 unauthorized",
    "402 payment",
    "failed to call ai model service",
)


def load_known_actions_corpus() -> tuple[list[CanonicalTrace], list[str]]:
    """Load all valid episodes across all 12 Parquet splits of CoffeeGitta/known-actions-traces."""

    if KA_TRACES_PKL.is_file():
        with KA_TRACES_PKL.open("rb") as fh:
            cached: tuple[list[CanonicalTrace], list[str]] = pickle.load(fh)
            return cached

    parquet_files = sorted(glob.glob(str(KA_DIR / "**" / "*.parquet"), recursive=True))
    if not parquet_files:
        raise FileNotFoundError(f"No Parquet splits found in {KA_DIR}")

    traces: list[CanonicalTrace] = []
    splits: list[str] = []
    skipped_api_err = 0

    for pf in parquet_files:
        tbl = pq.read_table(pf)
        for row in tbl.to_pylist():
            err = str(row.get("error") or "").lower()
            if any(p in err for p in _INVALID_ERR_PATTERNS):
                skipped_api_err += 1
                continue
            tr = ingest_known_actions_episode(row)
            if len(tr.events) < 2:
                skipped_api_err += 1
                continue
            ds_name = str(row.get("dataset_name") or "")
            sp = ds_name.rsplit("_", 1)[-1] if "_" in ds_name else "test"
            traces.append(tr)
            splits.append(sp)

    print(
        f"Loaded {len(traces)} valid KnownActions episodes (filtered {skipped_api_err} empty/API-error rows).",
        flush=True,
    )
    with KA_TRACES_PKL.open("wb") as fh:
        pickle.dump((traces, splits), fh, protocol=pickle.HIGHEST_PROTOCOL)
    return traces, splits


def load_or_build_ka_bank(traces: list[CanonicalTrace]) -> PrecomputedTraceBank:
    if KA_CACHE_PKL.is_file():
        with KA_CACHE_PKL.open("rb") as fh:
            bank: PrecomputedTraceBank = pickle.load(fh)
        if bank.n_traces == len(traces) and bank.kin_28.shape[1] == 28:
            return bank
    t0 = time.perf_counter()
    print(f"Building PrecomputedTraceBank over {len(traces)} KnownActions episodes...", flush=True)
    bank = PrecomputedTraceBank.build(traces)
    with KA_CACHE_PKL.open("wb") as fh:
        pickle.dump(bank, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Built & cached KnownActions bank in {time.perf_counter() - t0:.1f}s.", flush=True)
    return bank


def _perturb_trace_timing(tr: CanonicalTrace, max_delay_ms: float, rng: np.random.Generator) -> CanonicalTrace:
    if max_delay_ms <= 0.0 or len(tr.events) < 2:
        return tr
    cum = 0.0
    new_evs: list[CanonicalEvent] = [tr.events[0]]
    for ev in tr.events[1:]:
        cum += float(rng.uniform(0.0, max_delay_ms))
        new_evs.append(
            CanonicalEvent(
                seq=ev.seq,
                t_ms=ev.t_ms + cum,
                event_type=ev.event_type,
                x=ev.x,
                y=ev.y,
                dx=ev.dx,
                dy=ev.dy,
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
    return CanonicalTrace(
        trace_id=tr.trace_id,
        events=new_evs,
        viewport_w=tr.viewport_w,
        viewport_h=tr.viewport_h,
        actor_type=tr.actor_type,
        actor_family=tr.actor_family,
        task_id=tr.task_id,
        domain_id=tr.domain_id,
        participant_group=tr.participant_group,
        source_dataset=tr.source_dataset,
    )


def _truncate_trace_prefix(tr: CanonicalTrace, frac: float) -> CanonicalTrace:
    if frac >= 0.999 or len(tr.events) <= 2:
        return tr
    k = max(2, int(math.ceil(len(tr.events) * frac)))
    return CanonicalTrace(
        trace_id=tr.trace_id,
        events=tr.events[:k],
        viewport_w=tr.viewport_w,
        viewport_h=tr.viewport_h,
        actor_type=tr.actor_type,
        actor_family=tr.actor_family,
        task_id=tr.task_id,
        domain_id=tr.domain_id,
        participant_group=tr.participant_group,
        source_dataset=tr.source_dataset,
    )


def _eval_pair(
    bank: PrecomputedTraceBank,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    y_all: np.ndarray,
    methods: list[str],
    *,
    epochs: int = 44,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    y_tr = y_all[train_idx]
    y_ev = y_all[eval_idx]
    for m_name in methods:
        if m_name == "CADENCE":
            probs, _, _, _ = bank.fit_predict_cadence(
                train_idx, y_tr, eval_idx, human_class=None, epochs=epochs, seed=seed
            )
        else:
            probs = bank.fit_predict_baseline(m_name, train_idx, y_tr, eval_idx, seed=seed)
        met = compute_classification_metrics(y_ev, probs)
        lo, hi = bootstrap_ci(y_ev, probs, metric="macro_f1", n_boot=300, seed=seed)
        met["macro_f1_ci95_lo"] = lo
        met["macro_f1_ci95_hi"] = hi
        out[m_name] = met
    return out


def main() -> None:
    t_start = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    results_dir = repo_root / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path("/home/antigravity/cadence_data_private/ka_stages_ckpt.pkl")
    ckpt: dict[str, Any] = pickle.load(ckpt_path.open("rb")) if ckpt_path.is_file() else {}

    def _save_ka_ckpt() -> None:
        tmp = ckpt_path.with_suffix(".tmp")
        with tmp.open("wb") as fh:
            pickle.dump(ckpt, fh, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(ckpt_path)

    traces, splits = load_known_actions_corpus()
    need_bank = not all(
        k in ckpt for k in ("indomain_results", "cross_task_results", "cross_site_results", "openset_macro")
    )
    bank = load_or_build_ka_bank(traces) if need_bank else None

    agents = np.array([tr.actor_family for tr in traces], dtype=object)
    tasks = np.array([tr.task_id for tr in traces], dtype=object)
    splits_arr = np.array(splits, dtype=object)

    unique_agents = sorted(set(agents.tolist()))
    agent_map = {a: i for i, a in enumerate(unique_agents)}
    y_14 = np.array([agent_map[str(a)] for a in agents], dtype=np.int64)
    all_methods = list(ALL_BASELINE_NAMES) + ["CADENCE"]

    print(f"Evaluating {len(unique_agents)} frontier LLMs: {unique_agents}", flush=True)

    wiki_tr = np.where((tasks == "2wikimultihop") & np.isin(splits_arr, ["train", "val"]))[0]
    frames_ev = np.where(tasks == "frames")[0]
    frames_ev = frames_ev[np.isin(y_14[frames_ev], np.unique(y_14[wiki_tr]))]
    shop_tr = np.where((tasks == "webshop") & np.isin(splits_arr, ["train", "val"]))[0]
    dshop_ev = np.where(tasks == "deepshop")[0]
    dshop_ev = dshop_ev[np.isin(y_14[dshop_ev], np.unique(y_14[shop_tr]))]
    wiki_test_ev = np.where((tasks == "2wikimultihop") & (splits_arr == "test"))[0]
    amazon_test_ev = np.where((tasks == "webshop") & (splits_arr == "test"))[0]

    # 1. In-Domain 14-Way Attribution
    if "indomain_results" in ckpt:
        indomain_results = ckpt["indomain_results"]
        print("[1/7] Loaded cached In-Domain results.", flush=True)
    else:
        print("[1/7] Running 14-Way In-Domain Attribution...", flush=True)
        indomain_results = {}
        for ds in ("2wikimultihop", "webshop", "webgames"):
            tr_idx = np.where((tasks == ds) & np.isin(splits_arr, ["train", "val"]))[0]
            ev_idx = np.where((tasks == ds) & (splits_arr == "test"))[0]
            present = np.unique(y_14[tr_idx])
            ev_idx = ev_idx[np.isin(y_14[ev_idx], present)]
            indomain_results[ds] = _eval_pair(bank, tr_idx, ev_idx, y_14, all_methods)
            print(
                f"  In-Domain {ds:16s} | KnownActions-XGB F1={indomain_results[ds]['KnownActions-XGB']['macro_f1']:.4f} "
                f"| AgentLSTM F1={indomain_results[ds]['AgentLSTM']['macro_f1']:.4f} "
                f"| CADENCE F1={indomain_results[ds]['CADENCE']['macro_f1']:.4f}",
                flush=True,
            )
        ckpt["indomain_results"] = indomain_results
        _save_ka_ckpt()

    # 2. Cross-Task Transfer
    if "cross_task_results" in ckpt:
        cross_task_results = ckpt["cross_task_results"]
        print("[2/7] Loaded cached Cross-Task results.", flush=True)
    else:
        print("[2/7] Running 14-Way Cross-Task Transfer...", flush=True)
        cross_task_results = {
            "2wikimultihop_to_frames": _eval_pair(bank, wiki_tr, frames_ev, y_14, all_methods),
            "webshop_to_deepshop": _eval_pair(bank, shop_tr, dshop_ev, y_14, all_methods),
        }
        for pair_name, res in cross_task_results.items():
            print(
                f"  Cross-Task {pair_name:24s} | KnownActions-XGB F1={res['KnownActions-XGB']['macro_f1']:.4f} "
                f"| CADENCE F1={res['CADENCE']['macro_f1']:.4f}",
                flush=True,
            )
        ckpt["cross_task_results"] = cross_task_results
        _save_ka_ckpt()

    # 3. Cross-Site Zero-Shot Transfer
    if "cross_site_results" in ckpt:
        cross_site_results = ckpt["cross_site_results"]
        print("[3/7] Loaded cached Cross-Site results.", flush=True)
    else:
        print("[3/7] Running 14-Way Cross-Site Transfer (Wikipedia <-> Amazon)...", flush=True)
        rng_cs = np.random.default_rng(2027)
        frames_perm = rng_cs.permutation(frames_ev)[:2500]
        wiki_pooled_tr = np.concatenate([wiki_tr, frames_perm])
        dshop_perm = rng_cs.permutation(dshop_ev)
        amazon_pooled_tr = np.concatenate([shop_tr, dshop_perm[:1000]])

        cross_site_results = {
            "wikipedia_to_amazon": _eval_pair(bank, wiki_pooled_tr, amazon_test_ev, y_14, all_methods, epochs=42),
            "amazon_to_wikipedia": _eval_pair(bank, amazon_pooled_tr, wiki_test_ev, y_14, all_methods, epochs=42),
        }
        for pair_name, res in cross_site_results.items():
            print(
                f"  Cross-Site {pair_name:24s} | KnownActions-XGB F1={res['KnownActions-XGB']['macro_f1']:.4f} "
                f"| CADENCE F1={res['CADENCE']['macro_f1']:.4f}",
                flush=True,
            )
        ckpt["cross_site_results"] = cross_site_results
        _save_ka_ckpt()

    # 4. 14-Fold Leave-One-LLM-Out Open-Set Detection & Calibrated Abstention
    if "openset_per_llm" in ckpt and "openset_macro" in ckpt:
        openset_per_llm = ckpt["openset_per_llm"]
        openset_macro = ckpt["openset_macro"]
        print("[4/7] Loaded cached 14-Fold Open-Set results.", flush=True)
    else:
        print("[4/7] Running 14-Fold Leave-One-LLM-Out Open-Set & Selective Abstention...", flush=True)
        univ_tr_all = np.concatenate([wiki_tr, shop_tr])
        univ_ev_all = np.concatenate([wiki_test_ev, amazon_test_ev])

        openset_per_llm = ckpt.get("openset_partial") or {"KnownActions-XGB": {}, "AgentLSTM": {}, "CADENCE": {}}
        for c_idx, held_llm in enumerate(unique_agents):
            if held_llm in openset_per_llm["CADENCE"]:
                continue
            tr_known = univ_tr_all[y_14[univ_tr_all] != c_idx]
            ev_known = univ_ev_all[y_14[univ_ev_all] != c_idx]
            ev_unk = univ_ev_all[y_14[univ_ev_all] == c_idx]
            if len(ev_unk) < 5:
                continue
            ev_combined = np.concatenate([ev_known, ev_unk])
            classes_k, y_tr_remap = np.unique(y_14[tr_known], return_inverse=True)
            remap_dict = {int(orig): idx for idx, orig in enumerate(classes_k)}
            y_ev_known_remap = np.array([remap_dict[int(v)] for v in y_14[ev_known]], dtype=np.int64)

            probs_cad, _, nov_cad, _ = bank.fit_predict_cadence(
                tr_known, y_tr_remap, ev_combined, human_class=None, epochs=34, seed=300 + c_idx
            )
            openset_per_llm["CADENCE"][held_llm] = compute_openset_and_abstention_metrics(
                y_ev_known_remap, probs_cad[: len(ev_known)], nov_cad[: len(ev_known)], nov_cad[len(ev_known) :]
            )

            for b_name in ("KnownActions-XGB", "AgentLSTM"):
                p_b = bank.fit_predict_baseline(b_name, tr_known, y_tr_remap, ev_combined, seed=300 + c_idx)
                nov_b = 1.0 - np.max(p_b, axis=1)
                openset_per_llm[b_name][held_llm] = compute_openset_and_abstention_metrics(
                    y_ev_known_remap, p_b[: len(ev_known)], nov_b[: len(ev_known)], nov_b[len(ev_known) :]
                )
            ckpt["openset_partial"] = openset_per_llm
            _save_ka_ckpt()

        openset_macro = {
            m: {
                k: float(np.mean([d[k] for d in openset_per_llm[m].values()]))
                for k in ("auroc_os", "tpr_at_5fpr_os", "oscr", "aurc")
            }
            for m in openset_per_llm
        }
        print(
            f"  14-Fold Open-Set Macro AUROC-OS / OSCR / AURC -> "
            f"KnownActions-XGB={openset_macro['KnownActions-XGB']['auroc_os']:.4f}/{openset_macro['KnownActions-XGB']['oscr']:.4f}/{openset_macro['KnownActions-XGB']['aurc']:.4f} | "
            f"CADENCE={openset_macro['CADENCE']['auroc_os']:.4f}/{openset_macro['CADENCE']['oscr']:.4f}/{openset_macro['CADENCE']['aurc']:.4f}",
            flush=True,
        )
        ckpt["openset_per_llm"] = openset_per_llm
        ckpt["openset_macro"] = openset_macro
        _save_ka_ckpt()

    import gc

    if bank is not None:
        bank.clear_cache()
        del bank
    gc.collect()

    # 5. Adversarial Timing Delay Perturbation Sweep (0 .. 5000 ms) — fit ONCE on clean train+val!
    tr_clean_traces = [traces[i] for i in wiki_tr]
    ev_base_traces = [traces[i] for i in wiki_test_ev]
    y_w_tr = y_14[wiki_tr]
    y_w_ev = y_14[wiki_test_ev]

    if "delay_sweep" in ckpt:
        delay_sweep = ckpt["delay_sweep"]
        print("[5/7] Loaded cached Delay Perturbation Sweep.", flush=True)
    else:
        print("[5/7] Running Adversarial Timing Delay Perturbation Sweep...", flush=True)
        from cadence.baselines.registry import BaselineSuiteRunner
        from cadence.deconfound.model import CADENCEAuditor

        delay_levels = (0, 500, 1000, 2500, 5000)
        delay_sweep = {m: {} for m in ("KnownActions-XGB", "AgentLSTM", "ToS-HyperGAT", "CADENCE")}
        fitted_delay_models: dict[str, Any] = {
            "KnownActions-XGB": BaselineSuiteRunner(method="KnownActions-XGB", seed=42).fit(tr_clean_traces, y_w_tr),
            "AgentLSTM": BaselineSuiteRunner(method="AgentLSTM", seed=42).fit(tr_clean_traces, y_w_tr),
            "ToS-HyperGAT": BaselineSuiteRunner(method="ToS-HyperGAT", seed=42).fit(tr_clean_traces, y_w_tr),
            "CADENCE": CADENCEAuditor(epochs=36, seed=42).fit(tr_clean_traces, y_w_tr, human_class=None),
        }
        for d_ms in delay_levels:
            rng_d = np.random.default_rng(900 + d_ms)
            ev_pert = [_perturb_trace_timing(tr, float(d_ms), rng_d) for tr in ev_base_traces]
            for m_name, mdl in fitted_delay_models.items():
                p_d = mdl.predict_proba(ev_pert)
                delay_sweep[m_name][str(d_ms)] = compute_classification_metrics(y_w_ev, p_d)
            print(
                f"  Delay={d_ms:4d}ms | KnownActions-XGB F1={delay_sweep['KnownActions-XGB'][str(d_ms)]['macro_f1']:.4f} "
                f"| CADENCE F1={delay_sweep['CADENCE'][str(d_ms)]['macro_f1']:.4f}",
                flush=True,
            )
        del fitted_delay_models
        gc.collect()
        ckpt["delay_sweep"] = delay_sweep
        _save_ka_ckpt()

    # 6. Early-Prefix Streaming Detection ({10, 20, 35, 50, 75, 100}% of episode) — fit ONCE on full episodes!
    if "prefix_curve" in ckpt:
        prefix_curve = ckpt["prefix_curve"]
        print("[6/7] Loaded cached Early-Prefix Streaming Curve.", flush=True)
    else:
        print("[6/7] Running Zero-Retraining Streaming Early-Prefix Attribution Curve...", flush=True)
        from cadence.baselines.registry import BaselineSuiteRunner
        from cadence.deconfound.model import CADENCEAuditor

        prefix_fracs = (0.10, 0.20, 0.35, 0.50, 0.75, 1.00)
        stream_methods = ("KnownActions-XGB", "AgentLSTM", "BBScoreV2-Traj", "CADENCE")
        prefix_curve = {m: {} for m in stream_methods}
        fitted_stream_models: dict[str, Any] = {
            "KnownActions-XGB": BaselineSuiteRunner(method="KnownActions-XGB", seed=42).fit(tr_clean_traces, y_w_tr),
            "AgentLSTM": BaselineSuiteRunner(method="AgentLSTM", seed=42).fit(tr_clean_traces, y_w_tr),
            "BBScoreV2-Traj": BaselineSuiteRunner(method="BBScoreV2-Traj", seed=42).fit(tr_clean_traces, y_w_tr),
            "CADENCE": CADENCEAuditor(epochs=36, seed=42).fit(tr_clean_traces, y_w_tr, human_class=None),
        }
        for frac in prefix_fracs:
            label_k = f"{int(round(frac * 100))}pct"
            ev_pref = [_truncate_trace_prefix(tr, frac) for tr in ev_base_traces]
            for m_name, mdl in fitted_stream_models.items():
                p_pr = mdl.predict_proba(ev_pref)
                prefix_curve[m_name][label_k] = compute_classification_metrics(y_w_ev, p_pr)
            print(
                f"  Stream Prefix={label_k:6s} | KnownActions-XGB F1={prefix_curve['KnownActions-XGB'][label_k]['macro_f1']:.4f} "
                f"| BBScoreV2 F1={prefix_curve['BBScoreV2-Traj'][label_k]['macro_f1']:.4f} "
                f"| CADENCE F1={prefix_curve['CADENCE'][label_k]['macro_f1']:.4f}",
                flush=True,
            )
        del fitted_stream_models
        gc.collect()
        ckpt["prefix_curve"] = prefix_curve
        _save_ka_ckpt()

    # 7. Behavioral Homogenization & Cognitive Motif Collapse (14 LLMs vs Human)
    print("[7/7] Computing 14-LLM vs. Human Behavioral Homogenization & Motif Collapse...", flush=True)
    fp_all = load_all_fp_agent_traces()
    human_traces = [tr for tr in fp_all if tr.actor_family == "Human"]

    homogenization_report: dict[str, dict[str, Any]] = {}

    def _summarize_actor_motifs(sub_traces: list[CanonicalTrace]) -> dict[str, Any]:
        entropies: list[float] = []
        top1_concs: list[float] = []
        agg_counts = np.zeros((len(CANONICAL_TRIAD_MOTIFS),), dtype=np.float64)
        pooled_trigrams: Counter[str] = Counter()
        for tr in sub_traces:
            u = segment_elementary_units(tr)
            hg = build_recursive_hypergraph(u)
            cnt, _, ent = _extract_graph_motif_counts_and_depths(hg)
            entropies.append(ent)
            tot = float(np.sum(cnt))
            top1_concs.append(float(np.max(cnt / tot)) if tot > 0 else 1.0)
            agg_counts += cnt
            for idx_r in range(len(hg.roles) - 2):
                pooled_trigrams[f"{hg.roles[idx_r]}_{hg.roles[idx_r + 1]}_{hg.roles[idx_r + 2]}"] += 1
        p_tot = max(1, sum(pooled_trigrams.values()))
        corpus_ent = -sum((c / p_tot) * math.log2(c / p_tot) for c in pooled_trigrams.values()) / math.log2(125.0)
        dist = (agg_counts / max(1.0, float(np.sum(agg_counts)))).tolist()
        return {
            "n_episodes": len(sub_traces),
            "episode_motif_entropy_mean": float(np.mean(entropies)),
            "episode_motif_entropy_std": float(np.std(entropies)),
            "corpus_role_trigram_entropy": float(corpus_ent),
            "top1_motif_concentration": float(np.mean(top1_concs)),
            "distinct_role_trigrams_observed": len(pooled_trigrams),
            "canonical_motif_distribution": {
                m_name: round(float(val), 5) for m_name, val in zip(CANONICAL_TRIAD_MOTIFS, dist, strict=False)
            },
        }

    homogenization_report["Human_IRB_Reference"] = _summarize_actor_motifs(human_traces)
    for llm_name in unique_agents:
        sub_l = [traces[i] for i in range(len(traces)) if agents[i] == llm_name][:400]
        homogenization_report[llm_name] = _summarize_actor_motifs(sub_l)

    llm_corp_ents = [homogenization_report[a]["corpus_role_trigram_entropy"] for a in unique_agents]
    print(
        f"  Homogenization Corpus Motif Entropy -> Human={homogenization_report['Human_IRB_Reference']['corpus_role_trigram_entropy']:.4f} "
        f"vs. 14-LLM Mean={float(np.mean(llm_corp_ents)):.4f} (min={float(np.min(llm_corp_ents)):.4f}, max={float(np.max(llm_corp_ents)):.4f})",
        flush=True,
    )

    summary = {
        "benchmark": "KnownActions-14LLM",
        "evaluation_type": "real_gt",
        "n_valid_episodes": len(traces),
        "n_llm_agents": len(unique_agents),
        "llm_agents": unique_agents,
        "indomain_14way": indomain_results,
        "cross_task_14way": cross_task_results,
        "cross_site_14way": cross_site_results,
        "openset_leave_one_llm_out": {
            "macro_avg": openset_macro,
            "per_llm": openset_per_llm,
        },
        "timing_delay_perturbation_sweep": delay_sweep,
        "early_prefix_streaming_curve": prefix_curve,
        "behavioral_homogenization_analysis": homogenization_report,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }

    out_path = results_dir / "known_actions_14llm.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved KnownActions-14LLM benchmark results to {out_path} in {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
