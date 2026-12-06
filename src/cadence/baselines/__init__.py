"""Reference baseline frameworks for CADENCE benchmark comparisons."""

from __future__ import annotations

from .registry import (
    BaselineSuiteRunner,
    extract_fp_agent_50_features,
    extract_known_actions_29_features,
    extract_legacy_cua23_features,
)

ALL_BASELINE_NAMES: tuple[str, ...] = (
    "Legacy-CUA23",
    "FP-Agent",
    "KnownActions-XGB",
    "AgentLSTM",
    "BeCAPTCHA-Seq",
    "AgentShield-Kin",
    "BBScoreV2-Traj",
    "ToS-HyperGAT",
)

__all__ = [
    "ALL_BASELINE_NAMES",
    "BaselineSuiteRunner",
    "extract_fp_agent_50_features",
    "extract_known_actions_29_features",
    "extract_legacy_cua23_features",
]
