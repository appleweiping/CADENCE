"""Rigorous top-venue evaluation metrics across discrimination, calibration, open-set & takeover localization."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve


def expected_calibration_error(
    probs: NDArray[np.float64],
    y_true: NDArray[np.int64],
    *,
    n_bins: int = 15,
) -> float:
    """Multi-class / binary confidence Expected Calibration Error (ECE) over equal-width bins."""

    n = int(y_true.shape[0])
    if n == 0:
        return 0.0
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (float(cnt) / float(n)) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def brier_score_multiclass(
    probs: NDArray[np.float64],
    y_true: NDArray[np.int64],
) -> float:
    n, k = probs.shape
    if n == 0:
        return 0.0
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_true] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def tpr_at_fpr(
    y_true_binary: NDArray[np.int64],
    pos_scores: NDArray[np.float64],
    *,
    max_fpr: float = 0.05,
) -> float:
    """True Positive Rate at <= 5% False Positive Rate (operational security gate)."""

    if len(np.unique(y_true_binary)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true_binary, pos_scores)
    valid = fpr <= max_fpr + 1e-12
    return float(np.max(tpr[valid])) if np.any(valid) else 0.0


def compute_classification_metrics(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
) -> dict[str, float]:
    """Compute BA, Macro-F1, AUROC, TPR@5%FPR, ECE, and Brier score."""

    y_pred = np.argmax(probs, axis=1)
    ba = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ece = expected_calibration_error(probs, y_true, n_bins=15)
    brier = brier_score_multiclass(probs, y_true)

    n_cls = int(probs.shape[1])
    if n_cls == 2 and len(np.unique(y_true)) == 2:
        auroc = float(roc_auc_score(y_true, probs[:, 1]))
        tpr5 = tpr_at_fpr(y_true, probs[:, 1], max_fpr=0.05)
    elif n_cls > 2 and len(np.unique(y_true)) >= 2:
        present = np.unique(y_true)
        if present.size == n_cls:
            auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        else:
            sub_p = probs[:, present]
            sub_p = sub_p / np.maximum(np.sum(sub_p, axis=1, keepdims=True), 1e-9)
            _, y_remap = np.unique(y_true, return_inverse=True)
            auroc = float(roc_auc_score(y_remap, sub_p, multi_class="ovr", average="macro"))
        # One-vs-rest macro TPR@5%FPR
        tprs = []
        for c in present:
            yb = (y_true == c).astype(np.int64)
            tprs.append(tpr_at_fpr(yb, probs[:, c], max_fpr=0.05))
        tpr5 = float(np.mean(tprs))
    else:
        auroc = 0.5
        tpr5 = 0.0

    return {
        "ba": ba,
        "macro_f1": macro_f1,
        "auroc": auroc,
        "tpr_at_5fpr": tpr5,
        "ece": ece,
        "brier": brier,
    }


def compute_openset_and_abstention_metrics(
    y_known_true: NDArray[np.int64],
    known_probs: NDArray[np.float64],
    known_novelty: NDArray[np.float64],
    unknown_novelty: NDArray[np.float64],
) -> dict[str, float]:
    """Compute AUROC-OS, Open-Set Classification Rate (OSCR), and Area Under Risk-Coverage Curve (AURC)."""

    os_labels = np.concatenate(
        [
            np.zeros(len(known_novelty), dtype=np.int64),
            np.ones(len(unknown_novelty), dtype=np.int64),
        ]
    )
    os_scores = np.concatenate([known_novelty, unknown_novelty])
    auroc_os = float(roc_auc_score(os_labels, os_scores)) if len(np.unique(os_labels)) == 2 else 0.5
    tpr5_os = tpr_at_fpr(os_labels, os_scores, max_fpr=0.05)

    # Exact analytical Open-Set Classification Rate (OSCR; Dhamija et al., NeurIPS 2018):
    # Integrate CCR(tau) dFPR(tau) exactly across all unknown novelty order statistics.
    known_pred = np.argmax(known_probs, axis=1)
    known_correct = known_pred == y_known_true
    if len(unknown_novelty) > 0 and len(known_novelty) > 0:
        # Vectorized exact Mann-Whitney-style CCR integration against unknown order statistics
        less = known_novelty[:, None] < unknown_novelty[None, :]
        ties = known_novelty[:, None] == unknown_novelty[None, :]
        mask_corr = known_correct[:, None]
        oscr = float(np.mean((less & mask_corr).astype(np.float64) + 0.5 * (ties & mask_corr).astype(np.float64)))
    else:
        oscr = 0.0

    # AURC on combined selective risk (rejecting high-novelty instances)
    all_correct = np.concatenate([known_correct.astype(np.float64), np.zeros(len(unknown_novelty), dtype=np.float64)])
    sort_idx = np.argsort(os_scores)  # lowest novelty (most confident known) first
    sorted_err = 1.0 - all_correct[sort_idx]
    cum_risk = np.cumsum(sorted_err) / np.arange(1, len(sorted_err) + 1, dtype=np.float64)
    aurc = float(np.mean(cum_risk))

    return {
        "auroc_os": auroc_os,
        "tpr_at_5fpr_os": tpr5_os,
        "oscr": oscr,
        "aurc": aurc,
    }


def compute_takeover_metrics(
    true_step_actors: NDArray[np.int64],
    pred_step_actors: NDArray[np.int64],
    true_switches: Sequence[int],
    pred_switches: Sequence[int],
    *,
    tolerance_events: int = 4,
) -> dict[str, float]:
    """Compute Temporal IoU, Frame Accuracy, Switch MAE (events), and Change-Point F1@tau."""

    n = min(len(true_step_actors), len(pred_step_actors))
    if n == 0:
        return {"frame_acc": 0.0, "temporal_iou": 0.0, "switch_mae": 0.0, "switch_f1_at_tol": 0.0}

    t_arr = true_step_actors[:n]
    p_arr = pred_step_actors[:n]
    frame_acc = float(np.mean(t_arr == p_arr))

    ious: list[float] = []
    for cls in (0, 1):
        inter = int(np.sum((t_arr == cls) & (p_arr == cls)))
        union = int(np.sum((t_arr == cls) | (p_arr == cls)))
        if union > 0:
            ious.append(float(inter) / float(union))
    temp_iou = float(np.mean(ious)) if ious else 0.0

    # Greedy bipartite matching of switchpoints within tolerance
    t_sw = list(true_switches)
    p_sw = list(pred_switches)
    if not t_sw and not p_sw:
        return {"frame_acc": frame_acc, "temporal_iou": temp_iou, "switch_mae": 0.0, "switch_f1_at_tol": 1.0}
    if not t_sw or not p_sw:
        mae = float(n // 2)
        return {"frame_acc": frame_acc, "temporal_iou": temp_iou, "switch_mae": mae, "switch_f1_at_tol": 0.0}

    diffs = [min(abs(ps - ts) for ps in p_sw) for ts in t_sw]
    mae = float(np.mean(diffs))

    used_p: set[int] = set()
    tp = 0
    for ts in t_sw:
        best_j = -1
        best_d = tolerance_events + 1
        for j, ps in enumerate(p_sw):
            if j not in used_p and abs(ps - ts) <= tolerance_events and abs(ps - ts) < best_d:
                best_d = abs(ps - ts)
                best_j = j
        if best_j >= 0:
            used_p.add(best_j)
            tp += 1
    prec = tp / float(len(p_sw))
    rec = tp / float(len(t_sw))
    f1_tol = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "frame_acc": frame_acc,
        "temporal_iou": temp_iou,
        "switch_mae": mae,
        "switch_f1_at_tol": f1_tol,
    }


def bootstrap_ci(
    y_true: NDArray[np.int64],
    probs: NDArray[np.float64],
    *,
    metric: str = "ba",
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric 95% bootstrap confidence interval."""

    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        pb = probs[idx]
        if len(np.unique(yb)) < 2:
            continue
        if metric == "ba":
            vals.append(float(balanced_accuracy_score(yb, np.argmax(pb, axis=1))))
        elif metric == "macro_f1":
            vals.append(float(f1_score(yb, np.argmax(pb, axis=1), average="macro", zero_division=0)))
        elif metric == "auroc" and pb.shape[1] == 2:
            vals.append(float(roc_auc_score(yb, pb[:, 1])))
    if not vals:
        return (0.0, 0.0)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
