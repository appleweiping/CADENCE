"""Tests for all 8 external/legacy baselines and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from cadence.baselines.registry import ALL_BASELINE_NAMES, BaselineSuiteRunner
from cadence.evaluation.metrics import (
    bootstrap_ci,
    compute_classification_metrics,
    compute_openset_and_abstention_metrics,
    compute_takeover_metrics,
)


@pytest.mark.parametrize("method", ALL_BASELINE_NAMES)
def test_all_eight_baselines_fit_and_predict_valid_posteriors(
    method: str,
    balanced_trace_corpus: tuple[list, np.ndarray],
) -> None:
    traces, y = balanced_trace_corpus
    runner = BaselineSuiteRunner(method=method, seed=42).fit(traces, y)
    probs = runner.predict_proba(traces)
    assert probs.shape == (len(traces), 2)
    assert np.all(np.isfinite(probs))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)


def test_classification_openset_and_takeover_metrics() -> None:
    y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.7, 0.3], [0.2, 0.8], [0.1, 0.9], [0.15, 0.85]])
    m = compute_classification_metrics(y, probs)
    assert m["ba"] == 1.0
    assert m["auroc"] == 1.0
    lo, hi = bootstrap_ci(y, probs, metric="ba", n_boot=50, seed=0)
    assert 0.8 <= lo <= hi <= 1.0

    os_m = compute_openset_and_abstention_metrics(
        y_known_true=y,
        known_probs=probs,
        known_novelty=np.array([-1.0, -0.8, -0.5, -0.9, -1.1, -0.7]),
        unknown_novelty=np.array([2.5, 3.1, 4.0]),
    )
    assert os_m["auroc_os"] == 1.0
    assert os_m["oscr"] >= 0.85

    tk_m = compute_takeover_metrics(
        true_step_actors=np.array([0] * 10 + [1] * 10, dtype=np.int64),
        pred_step_actors=np.array([0] * 11 + [1] * 9, dtype=np.int64),
        true_switches=[10],
        pred_switches=[11],
        tolerance_events=4,
    )
    assert tk_m["temporal_iou"] > 0.80
    assert tk_m["switch_f1_at_tol"] == 1.0
