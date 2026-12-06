"""Tests for Component 3: Orthogonal Causal Task Deconfounder (Theorem 3) & CADENCEAuditor."""

from __future__ import annotations

import numpy as np

from cadence.deconfound.hsic import OrthogonalTaskDeconfounder, rbf_hsic
from cadence.deconfound.model import CADENCEAuditor

from .conftest import make_agent_trace, make_human_trace


def test_theorem3_octd_reduces_task_hsic_while_preserving_actor_signal() -> None:
    rng = np.random.default_rng(42)
    n = 120
    actor = np.array([i % 2 for i in range(n)], dtype=np.int64)
    env = np.array([i % 3 for i in range(n)], dtype=np.int64)

    x = rng.normal(0.0, 0.4, size=(n, 16))
    # True actor signal in dims 0..2; strong task nuisance in dims 3..6
    x[:, 0] += 2.5 * actor
    x[:, 1] -= 2.0 * actor
    x[:, 3] += 4.0 * (env == 0)
    x[:, 4] -= 4.0 * (env == 1)
    x[:, 5] += 3.5 * (env == 2)

    hsic_before = rbf_hsic(x, env, seed=42)
    octd = OrthogonalTaskDeconfounder(orth_strength=0.95).fit(x, actor, env)
    z_orth = octd.transform(x, adaptive_center=True)
    hsic_after = rbf_hsic(z_orth, env, seed=42)

    assert hsic_after < hsic_before * 0.5
    # Actor separability on dim 0 remains strong
    assert float(np.mean(z_orth[actor == 1, 0]) - np.mean(z_orth[actor == 0, 0])) > 1.0


def test_cadence_auditor_end_to_end_and_ablations(balanced_trace_corpus: tuple[list, np.ndarray]) -> None:
    traces, y = balanced_trace_corpus
    auditor = CADENCEAuditor(epochs=12, seed=42).fit(traces, y, human_class=0)
    probs = auditor.predict_proba(traces)
    preds = auditor.predict(traces)
    assert probs.shape == (len(traces), 2)
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)
    assert float(np.mean(preds == y)) >= 0.85

    # Verify tower-ablation configurations also train and predict cleanly
    b_only = CADENCEAuditor(use_bridge=True, use_motif=False, epochs=8, seed=7).fit(traces, y, human_class=0)
    assert b_only.predict_proba(traces).shape == (len(traces), 2)

    m_only = CADENCEAuditor(use_bridge=False, use_motif=True, epochs=8, seed=7).fit(traces, y, human_class=0)
    assert m_only.predict_proba(traces).shape == (len(traces), 2)

    # Multi-class attribution mode
    mc_traces = (
        [make_human_trace(f"h-{i}", seed=i) for i in range(6)]
        + [make_agent_trace(f"a1-{i}", family="BotA", seed=50 + i) for i in range(6)]
        + [make_agent_trace(f"a2-{i}", family="BotB", seed=90 + i, bspline=True) for i in range(6)]
    )
    y_mc = np.array([0] * 6 + [1] * 6 + [2] * 6, dtype=np.int64)
    mc_aud = CADENCEAuditor(epochs=10, seed=11).fit(mc_traces, y_mc, human_class=0)
    assert mc_aud.predict_proba(mc_traces).shape == (18, 3)
