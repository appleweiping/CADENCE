"""Property-based and mathematical verification tests for Theorem 1 (O(Td) Wiener Bridge) & Proposition 2."""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from cadence.bridge.encoder import BRIDGE_FEATURE_NAMES, MultiScaleBridgeExtractor
from cadence.bridge.wiener import IrregularBrownianBridge, dense_bridge_log_density_reference

from .conftest import make_agent_trace, make_human_trace


@settings(max_examples=30, deadline=None)
@given(
    n_pts=st.integers(min_value=4, max_value=35),
    dim=st.integers(min_value=2, max_value=8),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_theorem1_linear_time_matches_dense_inversion_exactly(n_pts: int, dim: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    # Random strictly irregular wall-clock intervals spanning 3 orders of magnitude
    dts = rng.exponential(scale=120.0, size=n_pts - 1) + 0.5
    ts = np.concatenate(([0.0], np.cumsum(dts)))
    states = rng.normal(loc=0.0, scale=1.5, size=(n_pts, dim))

    # Random symmetric positive-definite anisotropic covariance Sigma
    a_mat = rng.normal(size=(dim, dim))
    sigma = a_mat @ a_mat.T + 0.5 * np.eye(dim)

    bridge = IrregularBrownianBridge()
    bridge.sigma_ = sigma
    bridge.sigma_inv_ = np.linalg.inv(sigma)
    _, logdet = np.linalg.slogdet(sigma)
    bridge.logdet_sigma_ = float(logdet)
    bridge.dim_ = dim

    fast_score = bridge.score_trajectory(states, ts)["bridge_log_density"]
    dense_ref = dense_bridge_log_density_reference(states, ts, sigma)
    assert np.isclose(fast_score, dense_ref, rtol=1e-9, atol=1e-9)


def test_proposition2_cross_action_phase_jump_exposes_bspline_mimicry() -> None:
    humans = [make_human_trace(f"h-{i}", seed=i) for i in range(12)]
    bspline_bots = [make_agent_trace(f"b-{i}", seed=50 + i, bspline=True) for i in range(12)]

    ext = MultiScaleBridgeExtractor().fit(humans)
    xh = ext.transform(humans)
    xb = ext.transform(bspline_bots)

    assert xh.shape == (12, len(BRIDGE_FEATURE_NAMES))
    assert len(BRIDGE_FEATURE_NAMES) == 38
    # Episode bridge max jump (index 2) and cross_action_phase_jump (index 22) must be elevated on B-spline bots
    jump_idx = BRIDGE_FEATURE_NAMES.index("episode_bridge_max_jump")
    phase_idx = BRIDGE_FEATURE_NAMES.index("cross_action_phase_jump")
    assert float(np.mean(xb[:, jump_idx])) > float(np.mean(xh[:, jump_idx]))
    assert float(np.mean(xb[:, phase_idx])) > float(np.mean(xh[:, phase_idx]))
