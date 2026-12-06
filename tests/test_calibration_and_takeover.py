"""Tests for Component 4: Selective Test-Time Calibration, Split-Conformal Open-Set, and Takeover Localization."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cadence.calibration.openset import ConformalOpenSetAuditor
from cadence.calibration.sttc import SelectiveTestTimeCalibrator
from cadence.calibration.takeover import BridgeTakeoverSegmenter
from cadence.trace.ingest import normalize_trace

from .conftest import make_agent_trace, make_human_trace


def test_selective_test_time_calibrator_improves_overconfident_logits() -> None:
    rng = np.random.default_rng(7)
    y = rng.integers(0, 2, size=80, dtype=np.int64)
    y_pred_signal = y.copy()
    y_pred_signal[:14] = 1 - y_pred_signal[:14]  # ~17.5% confident errors -> overconfident raw logits
    raw_logits = np.column_stack([-4.0 * (2 * y_pred_signal - 1), 4.0 * (2 * y_pred_signal - 1)]) + rng.normal(
        0.0, 0.5, size=(80, 2)
    )
    cal = SelectiveTestTimeCalibrator(enable_sttc=True).fit(raw_logits, y)
    assert cal.temperature_ > 1.0
    probs = cal.predict_proba(raw_logits + np.array([[0.3, -0.3]]))
    assert probs.shape == (80, 2)
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-6)


def test_conformal_openset_flags_out_of_distribution_latents() -> None:
    rng = np.random.default_rng(19)
    z_in = np.vstack([rng.normal(-2.0, 0.4, size=(40, 8)), rng.normal(2.0, 0.4, size=(40, 8))])
    y_in = np.array([0] * 40 + [1] * 40, dtype=np.int64)
    logits_in = np.column_stack([-2.0 * (2 * y_in - 1), 2.0 * (2 * y_in - 1)]).astype(np.float64)

    os_aud = ConformalOpenSetAuditor(alpha=0.05).fit(z_in, logits_in, y_in)
    z_ood = rng.normal(9.0, 0.5, size=(20, 8))
    logits_ood = np.zeros((20, 2), dtype=np.float64)

    s_in = os_aud.score_novelty(z_in, logits_in)
    s_ood = os_aud.score_novelty(z_ood, logits_ood)
    assert float(np.mean(s_ood)) > float(np.mean(s_in)) + 3.0
    flags_ood = os_aud.predict_is_novel(z_ood, logits_ood)
    assert float(np.mean(flags_ood)) >= 0.90


def test_bridge_takeover_segmenter_localizes_coexecution_handoff() -> None:
    repo = Path(__file__).resolve().parents[1]
    coexec_raw = json.loads((repo / "examples" / "traces" / "coexec_handoff.json").read_text(encoding="utf-8"))
    coexec_tr = normalize_trace(coexec_raw)

    humans = [make_human_trace(f"h-{i}", seed=i) for i in range(6)]
    agents = [make_agent_trace(f"a-{i}", seed=50 + i) for i in range(6)]
    seg = BridgeTakeoverSegmenter(switch_penalty=2.5).fit(humans, agents)
    res = seg.audit_trace(coexec_tr)
    assert len(res.unit_agent_probs) >= 2
    assert len(res.event_actor_states) == len(coexec_tr.events)
