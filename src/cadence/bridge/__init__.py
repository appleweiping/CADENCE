"""Phase-Coupled Multi-Scale Brownian Bridge (PC-MBB) components."""

from __future__ import annotations

from .encoder import BRIDGE_FEATURE_NAMES, MultiScaleBridgeExtractor
from .kinematics import eiu_state_matrix, extract_phase_kinematic_descriptors
from .wiener import (
    IrregularBrownianBridge,
    bridge_residuals_and_increments,
    dense_bridge_log_density_reference,
)

__all__ = [
    "BRIDGE_FEATURE_NAMES",
    "IrregularBrownianBridge",
    "MultiScaleBridgeExtractor",
    "bridge_residuals_and_increments",
    "dense_bridge_log_density_reference",
    "eiu_state_matrix",
    "extract_phase_kinematic_descriptors",
]
