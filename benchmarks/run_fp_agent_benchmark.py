"""Full-scale evaluation on FP-Agent-7.7K (all 7,728 real sessions across Human + 7 CUA families & 3 tasks).

Protocols:
1. 3-Fold LOTO (Leave-One-Task-Out) with 3-Fold Participant-Disjoint Human Cross-Fitting
2. 7-Fold LOAFO (Leave-One-Agent-Family-Out) + Unseen-Family Open-Set Detection
3. 21-Cell Joint LOAFO x LOTO Zero-Shot Generalization Grid
4. 8-Way Multi-Class Actor Attribution (Participant-Disjoint In-Domain & Cross-Task LOTO)
5. Causal Task-Confounding Audit (HSIC & Task-Probe Balanced Accuracy before vs. after OCTD + Latent Geometry)
"""

from __future__ import annotations

import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from benchmarks.fast_fold_cache import PrecomputedTraceBank
from benchmarks.fp_agent_loader import load_all_fp_agent_traces
from cadence.baselines.registry import ALL_BASELINE_NAMES
from cadence.deconfound.hsic import OrthogonalTaskDeconfounder, rbf_hsic
from cadence.evaluation.metrics import bootstrap_ci, compute_classification_metrics

BANK_CACHE_PKL = Path("/home/antigravity/cadence_data_private/fp_agent_7728_bank.pkl")
STAGE_CKPT_PKL = Path("/home/antigravity/cadence_data_private/fp_agent_stages_ckpt.pkl")


def load_or_build_fp_bank(traces: list[Any]) -> PrecomputedTraceBank:
    if BANK_CACHE_PKL.is_file():
        with BANK_CACHE_PKL.open("rb") as fh:
            bank: PrecomputedTraceBank = pickle.load(fh)
        if bank.n_traces == len(traces) and bank.kin_28.shape[1] == 28:
            return bank
    t0 = time.perf_counter()
    print(f"Building PrecomputedTraceBank over {len(traces)} FP-Agent sessions...", flush=True)
    bank = PrecomputedTraceBank.build(traces)
    with BANK_CACHE_PKL.open("wb") as fh:
        pickle.dump(bank, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Built & cached FP-Agent bank in {time.perf_counter() - t0:.1f}s.", flush=True)
    return bank


def _avg_metric_dicts(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = list(dicts[0].keys())
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


def _load_ckpt() -> dict[str, Any]:
    if STAGE_CKPT_PKL.is_file():
        with STAGE_CKPT_PKL.open("rb") as fh:
            data: dict[str, Any] = pickle.load(fh)
            return data
    return {}


def _save_ckpt(ckpt: dict[str, Any]) -> None:
    tmp = STAGE_CKPT_PKL.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        pickle.dump(ckpt, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(STAGE_CKPT_PKL)


def main() -> None:
    t_start = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[1]
    results_dir = repo_root / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    traces = load_all_fp_agent_traces()
    n_total = len(traces)
    bank = load_or_build_fp_bank(traces)
    ckpt = _load_ckpt()

    families = np.array([tr.actor_family for tr in traces], dtype=object)
    y_bin = np.array([0 if tr.actor_family == "Human" else 1 for tr in traces], dtype=np.int64)
    tasks = np.array([tr.task_id for tr in traces], dtype=object)
    groups = np.array([tr.participant_group for tr in traces], dtype=object)

    unique_tasks = sorted(set(tasks.tolist()))
    agent_families = sorted({str(f) for f in families if f != "Human"})
    all_8_classes = ["Human"] + agent_families
    cls8_map = {c: i for i, c in enumerate(all_8_classes)}
    y_8way = np.array([cls8_map[str(f)] for f in families], dtype=np.int64)

    all_methods = list(ALL_BASELINE_NAMES) + ["CADENCE"]

    print(
        f"Loaded {n_total} FP-Agent sessions | Tasks={unique_tasks} | Agent families={len(agent_families)}",
        flush=True,
    )

    rng = np.random.default_rng(2027)
    human_groups = sorted({str(g) for g, yb in zip(groups, y_bin, strict=False) if yb == 0})
    rng.shuffle(human_groups)
    h_folds = [set(arr.tolist()) for arr in np.array_split(np.array(human_groups, dtype=object), 3)]
    h_test_30 = set(human_groups[: int(round(0.30 * len(human_groups)))])

    # =========================================================================
    # 1. 3-Fold LOTO with 3-Fold Participant-Disjoint Human Cross-Fitting
    # =========================================================================
    if "loto_results" in ckpt:
        loto_results = ckpt["loto_results"]
        print("[1/5] Loaded cached 3-Fold LOTO results.", flush=True)
    else:
        print("[1/5] Running 3-Fold LOTO (participant-disjoint OOF over all 7,728 sessions)...", flush=True)
        loto_results = {m: {"per_task": {}} for m in all_methods}
        for held_task in unique_tasks:
            task_agent_idx = np.where((tasks == held_task) & (y_bin == 1))[0]
            rng_t = np.random.default_rng(100 + unique_tasks.index(held_task))
            perm_ta = rng_t.permutation(task_agent_idx)
            agent_subfolds = np.array_split(perm_ta, 3)

            oof_probs_by_m: dict[str, list[np.ndarray]] = {m: [] for m in all_methods}
            oof_y_list: list[np.ndarray] = []

            for k in range(3):
                held_h_set = h_folds[k]
                eval_h_idx = np.array(
                    [i for i in range(n_total) if tasks[i] == held_task and y_bin[i] == 0 and groups[i] in held_h_set],
                    dtype=np.int64,
                )
                eval_a_idx = agent_subfolds[k].astype(np.int64)
                eval_idx = np.concatenate([eval_h_idx, eval_a_idx])
                train_idx = np.array(
                    [
                        i
                        for i in range(n_total)
                        if tasks[i] != held_task and (y_bin[i] == 1 or groups[i] not in held_h_set)
                    ],
                    dtype=np.int64,
                )
                oof_y_list.append(y_bin[eval_idx])

                for m_name in all_methods:
                    if m_name == "CADENCE":
                        probs, _, _, _ = bank.fit_predict_cadence(
                            train_idx, y_bin[train_idx], eval_idx, human_class=0, seed=42 + k
                        )
                    else:
                        probs = bank.fit_predict_baseline(m_name, train_idx, y_bin[train_idx], eval_idx, seed=42 + k)
                    oof_probs_by_m[m_name].append(probs)

            y_task_full = np.concatenate(oof_y_list)
            for m_name in all_methods:
                p_task_full = np.vstack(oof_probs_by_m[m_name])
                met = compute_classification_metrics(y_task_full, p_task_full)
                lo, hi = bootstrap_ci(y_task_full, p_task_full, metric="ba", n_boot=400, seed=42)
                met["ba_ci95_lo"] = lo
                met["ba_ci95_hi"] = hi
                met["n_eval"] = int(len(y_task_full))
                loto_results[m_name]["per_task"][held_task] = met
            print(
                f"  Task={held_task:14s} | Legacy BA={loto_results['Legacy-CUA23']['per_task'][held_task]['ba']:.4f} "
                f"| FP-Agent BA={loto_results['FP-Agent']['per_task'][held_task]['ba']:.4f} "
                f"| CADENCE BA={loto_results['CADENCE']['per_task'][held_task]['ba']:.4f}",
                flush=True,
            )

        for m_name in all_methods:
            task_mets = [
                {k: v for k, v in d.items() if k != "n_eval"} for d in loto_results[m_name]["per_task"].values()
            ]
            loto_results[m_name]["macro_avg"] = _avg_metric_dicts(task_mets)
        ckpt["loto_results"] = loto_results
        _save_ckpt(ckpt)

    # =========================================================================
    # 2. 7-Fold LOAFO (Leave-One-Agent-Family-Out) + Unseen-Family Open-Set
    # =========================================================================
    h_train_idx = np.array([i for i in range(n_total) if y_bin[i] == 0 and groups[i] not in h_test_30], dtype=np.int64)
    h_eval_idx = np.array([i for i in range(n_total) if y_bin[i] == 0 and groups[i] in h_test_30], dtype=np.int64)

    if "loafo_results" in ckpt and "cadence_loafo_openset" in ckpt:
        loafo_results = ckpt["loafo_results"]
        cadence_loafo_openset = ckpt["cadence_loafo_openset"]
        print("[2/5] Loaded cached 7-Fold LOAFO results.", flush=True)
    else:
        print("[2/5] Running 7-Fold LOAFO across all 7 CUA families...", flush=True)
        loafo_results = ckpt.get("loafo_partial_res") or {m: {"per_family": {}} for m in all_methods}
        cadence_loafo_openset = ckpt.get("loafo_partial_os") or {}

        for f_idx, held_fam in enumerate(agent_families):
            if held_fam in cadence_loafo_openset:
                continue
            a_train_idx = np.array(
                [i for i in range(n_total) if y_bin[i] == 1 and families[i] != held_fam],
                dtype=np.int64,
            )
            a_eval_idx = np.array(
                [i for i in range(n_total) if families[i] == held_fam],
                dtype=np.int64,
            )
            train_idx = np.concatenate([h_train_idx, a_train_idx])
            eval_idx = np.concatenate([h_eval_idx, a_eval_idx])
            y_ev = y_bin[eval_idx]

            for m_name in all_methods:
                if m_name == "CADENCE":
                    probs, _, _, _ = bank.fit_predict_cadence(
                        train_idx, y_bin[train_idx], eval_idx, human_class=0, seed=100 + f_idx
                    )
                else:
                    probs = bank.fit_predict_baseline(m_name, train_idx, y_bin[train_idx], eval_idx, seed=100 + f_idx)
                met = compute_classification_metrics(y_ev, probs)
                lo, hi = bootstrap_ci(y_ev, probs, metric="ba", n_boot=300, seed=42)
                met["ba_ci95_lo"] = lo
                met["ba_ci95_hi"] = hi
                loafo_results[m_name]["per_family"][held_fam] = met

            rng_os = np.random.default_rng(700 + f_idx)
            perm_known = rng_os.permutation(train_idx)
            known_eval = perm_known[: min(300, len(perm_known) // 5)]
            known_train = perm_known[len(known_eval) :]
            os_eval = np.concatenate([known_eval, a_eval_idx])
            _, _, nov_scores, _ = bank.fit_predict_cadence(
                known_train, y_8way[known_train], os_eval, human_class=0, epochs=32, seed=200 + f_idx
            )
            os_y = np.concatenate([np.zeros(len(known_eval), dtype=np.int64), np.ones(len(a_eval_idx), dtype=np.int64)])
            cadence_loafo_openset[held_fam] = float(roc_auc_score(os_y, nov_scores))
            ckpt["loafo_partial_res"] = loafo_results
            ckpt["loafo_partial_os"] = cadence_loafo_openset
            _save_ckpt(ckpt)

            print(
                f"  Family={held_fam:15s} | Legacy BA={loafo_results['Legacy-CUA23']['per_family'][held_fam]['ba']:.4f} "
                f"| FP-Agent BA={loafo_results['FP-Agent']['per_family'][held_fam]['ba']:.4f} "
                f"| CADENCE BA={loafo_results['CADENCE']['per_family'][held_fam]['ba']:.4f} "
                f"| OpenSet AUROC={cadence_loafo_openset[held_fam]:.4f}",
                flush=True,
            )

        for m_name in all_methods:
            loafo_results[m_name]["macro_avg"] = _avg_metric_dicts(list(loafo_results[m_name]["per_family"].values()))
        ckpt["loafo_results"] = loafo_results
        ckpt["cadence_loafo_openset"] = cadence_loafo_openset
        _save_ckpt(ckpt)

    # =========================================================================
    # 3. 21-Cell Joint LOAFO x LOTO Grid (Zero-Shot Unseen Family AND Unseen Task)
    # =========================================================================
    joint_grid: dict[str, dict[str, Any]] = ckpt.get("joint_grid_partial") or {m: {"cells": {}} for m in all_methods}
    if "joint_grid_done" in ckpt:
        joint_grid = ckpt["joint_grid_done"]
        print("[3/5] Loaded cached 21-Cell Joint LOAFO x LOTO results.", flush=True)
    else:
        print("[3/5] Running 21-Cell Joint LOAFO x LOTO Zero-Shot Grid...", flush=True)
        for held_task in unique_tasks:
            for held_fam in agent_families:
                cell_key = f"{held_fam}__{held_task}"
                if cell_key in joint_grid["CADENCE"]["cells"]:
                    continue
                train_idx = np.array(
                    [
                        i
                        for i in range(n_total)
                        if tasks[i] != held_task
                        and (
                            (y_bin[i] == 0 and groups[i] not in h_test_30)
                            or (y_bin[i] == 1 and families[i] != held_fam)
                        )
                    ],
                    dtype=np.int64,
                )
                eval_idx = np.array(
                    [
                        i
                        for i in range(n_total)
                        if tasks[i] == held_task
                        and ((y_bin[i] == 0 and groups[i] in h_test_30) or families[i] == held_fam)
                    ],
                    dtype=np.int64,
                )
                y_ev = y_bin[eval_idx]
                for m_name in all_methods:
                    if m_name == "CADENCE":
                        probs, _, _, _ = bank.fit_predict_cadence(
                            train_idx, y_bin[train_idx], eval_idx, human_class=0, epochs=32, seed=42
                        )
                    else:
                        probs = bank.fit_predict_baseline(m_name, train_idx, y_bin[train_idx], eval_idx, seed=42)
                    joint_grid[m_name]["cells"][cell_key] = compute_classification_metrics(y_ev, probs)
                ckpt["joint_grid_partial"] = joint_grid
                _save_ckpt(ckpt)
            print(f"  Completed 7 Joint LOAFOxLOTO cells for held_task={held_task}", flush=True)

        for m_name in all_methods:
            joint_grid[m_name]["macro_avg_21_cells"] = _avg_metric_dicts(list(joint_grid[m_name]["cells"].values()))
        ckpt["joint_grid_done"] = joint_grid
        _save_ckpt(ckpt)

    print(
        f"  21-Cell Joint LOAFOxLOTO Macro BA -> Legacy={joint_grid['Legacy-CUA23']['macro_avg_21_cells']['ba']:.4f} "
        f"| FP-Agent={joint_grid['FP-Agent']['macro_avg_21_cells']['ba']:.4f} "
        f"| CADENCE={joint_grid['CADENCE']['macro_avg_21_cells']['ba']:.4f}",
        flush=True,
    )

    # =========================================================================
    # 4. 8-Way Multi-Class Attribution (In-Domain Participant-Disjoint & Cross-Task LOTO)
    # =========================================================================
    rng_8 = np.random.default_rng(2028)
    tr8_list: list[int] = [i for i in range(n_total) if y_bin[i] == 0 and groups[i] not in h_test_30]
    ev8_list: list[int] = [i for i in range(n_total) if y_bin[i] == 0 and groups[i] in h_test_30]
    for fam in agent_families:
        f_ids = np.where(families == fam)[0]
        p_ids = rng_8.permutation(f_ids)
        cut = int(0.75 * len(p_ids))
        tr8_list.extend(p_ids[:cut].tolist())
        ev8_list.extend(p_ids[cut:].tolist())
    tr8_idx = np.array(sorted(tr8_list), dtype=np.int64)
    ev8_idx = np.array(sorted(ev8_list), dtype=np.int64)

    if "attr_indomain" in ckpt and "attr_cross_task" in ckpt:
        attr_indomain = ckpt["attr_indomain"]
        attr_cross_task = ckpt["attr_cross_task"]
        print("[4/5] Loaded cached 8-Way Attribution results.", flush=True)
    else:
        print("[4/5] Running 8-Way Multi-Class Attribution (In-Domain & Cross-Task LOTO)...", flush=True)
        attr_indomain = {}
        for m_name in all_methods:
            if m_name == "CADENCE":
                p8, _, _, _ = bank.fit_predict_cadence(
                    tr8_idx, y_8way[tr8_idx], ev8_idx, human_class=0, epochs=42, seed=42
                )
            else:
                p8 = bank.fit_predict_baseline(m_name, tr8_idx, y_8way[tr8_idx], ev8_idx, seed=42)
            attr_indomain[m_name] = compute_classification_metrics(y_8way[ev8_idx], p8)

        attr_loto_per_m: dict[str, list[dict[str, float]]] = {m: [] for m in all_methods}
        for held_task in unique_tasks:
            tr_t = np.array(
                [i for i in range(n_total) if tasks[i] != held_task and (y_bin[i] == 1 or groups[i] not in h_test_30)],
                dtype=np.int64,
            )
            ev_t = np.array(
                [i for i in range(n_total) if tasks[i] == held_task and (y_bin[i] == 1 or groups[i] in h_test_30)],
                dtype=np.int64,
            )
            for m_name in all_methods:
                if m_name == "CADENCE":
                    p_t, _, _, _ = bank.fit_predict_cadence(tr_t, y_8way[tr_t], ev_t, human_class=0, epochs=40, seed=42)
                else:
                    p_t = bank.fit_predict_baseline(m_name, tr_t, y_8way[tr_t], ev_t, seed=42)
                attr_loto_per_m[m_name].append(compute_classification_metrics(y_8way[ev_t], p_t))

        attr_cross_task = {m: _avg_metric_dicts(attr_loto_per_m[m]) for m in all_methods}
        ckpt["attr_indomain"] = attr_indomain
        ckpt["attr_cross_task"] = attr_cross_task
        _save_ckpt(ckpt)

    print(
        f"  8-Way Macro-F1 (In-Domain / Cross-Task) -> FP-Agent={attr_indomain['FP-Agent']['macro_f1']:.4f}/{attr_cross_task['FP-Agent']['macro_f1']:.4f} "
        f"| CADENCE={attr_indomain['CADENCE']['macro_f1']:.4f}/{attr_cross_task['CADENCE']['macro_f1']:.4f}",
        flush=True,
    )

    # =========================================================================
    # 5. Causal Task-Confounding Audit (Theorem 3 Verification + t-SNE Geometry)
    # =========================================================================
    print("[5/5] Auditing HSIC & Task-Leakage Probe before vs. after OCTD...", flush=True)
    task_map = {t: i for i, t in enumerate(unique_tasks)}
    y_task_all = np.array([task_map[str(t)] for t in tasks], dtype=np.int64)

    x_tr_raw, x_ev_raw, _, _ = bank.build_fold_cadence_features(tr8_idx, ev8_idx, tr8_idx[y_8way[tr8_idx] == 0])
    sc_raw = StandardScaler()
    z_tr_raw = sc_raw.fit_transform(x_tr_raw)
    z_ev_raw = sc_raw.transform(x_ev_raw)

    octd = OrthogonalTaskDeconfounder(orth_strength=0.92, max_null_rank=16).fit(
        x_tr_raw, y_8way[tr8_idx], y_task_all[tr8_idx]
    )
    z_tr_orth = octd.transform(x_tr_raw, adaptive_center=False)
    z_ev_orth = octd.transform(x_ev_raw, adaptive_center=True)

    probe_raw = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(
        z_tr_raw, y_task_all[tr8_idx]
    )
    probe_orth = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(
        z_tr_orth, y_task_all[tr8_idx]
    )
    task_ba_before = float(balanced_accuracy_score(y_task_all[ev8_idx], probe_raw.predict(z_ev_raw)))
    task_ba_after = float(balanced_accuracy_score(y_task_all[ev8_idx], probe_orth.predict(z_ev_orth)))
    hsic_before = rbf_hsic(z_ev_raw, y_task_all[ev8_idx], max_samples=1200, seed=42)
    hsic_after = rbf_hsic(z_ev_orth, y_task_all[ev8_idx], max_samples=1200, seed=42)

    rng_vis = np.random.default_rng(42)
    vis_sub = rng_vis.choice(len(ev8_idx), size=min(600, len(ev8_idx)), replace=False)
    tsne_before = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(z_ev_raw[vis_sub])
    tsne_after = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(z_ev_orth[vis_sub])

    summary = {
        "benchmark": "FP-Agent-7.7K",
        "evaluation_type": "real_gt",
        "n_total_sessions": n_total,
        "tasks": unique_tasks,
        "classes_8way": all_8_classes,
        "class_counts": {c: int(np.sum(families == c)) for c in all_8_classes},
        "loto_binary": loto_results,
        "loafo_binary": loafo_results,
        "loafo_openset_auroc_cadence": {
            "per_family": cadence_loafo_openset,
            "macro_avg": float(np.mean(list(cadence_loafo_openset.values()))),
        },
        "loafo_x_loto_21cell": joint_grid,
        "attribution_8way_indomain": attr_indomain,
        "attribution_8way_cross_task": attr_cross_task,
        "causal_deconfounding_audit": {
            "task_probe_ba_before_octd": task_ba_before,
            "task_probe_ba_after_octd": task_ba_after,
            "chance_task_ba": 1.0 / float(len(unique_tasks)),
            "hsic_before_octd": hsic_before,
            "hsic_after_octd": hsic_after,
            "hsic_reduction_pct": float(100.0 * (1.0 - hsic_after / max(1e-9, hsic_before))),
            "tsne_sample": {
                "actor_class": y_8way[ev8_idx][vis_sub].tolist(),
                "task_idx": y_task_all[ev8_idx][vis_sub].tolist(),
                "before_xy": np.round(tsne_before, 4).tolist(),
                "after_xy": np.round(tsne_after, 4).tolist(),
            },
        },
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }

    out_path = results_dir / "fp_agent_7728.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved FP-Agent-7.7K benchmark results to {out_path} in {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
