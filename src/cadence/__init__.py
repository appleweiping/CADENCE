"""CADENCE: Cognitive-Action Deconfounded Evolution Network for Calibrated Evaluation of Computer-Use Agents."""

from __future__ import annotations

__version__ = "1.0.0"

from .bridge.encoder import MultiScaleBridgeExtractor
from .bridge.wiener import IrregularBrownianBridge
from .calibration.openset import ConformalOpenSetAuditor
from .calibration.sttc import SelectiveTestTimeCalibrator
from .calibration.takeover import BridgeTakeoverSegmenter
from .deconfound.hsic import OrthogonalTaskDeconfounder, rbf_hsic
from .motif.triad_motifs import InteractionMotifExtractor
from .trace.eiu import segment_elementary_units
from .trace.ingest import normalize_trace
from .trace.types import CanonicalEvent, CanonicalTrace, ElementaryInteractionUnit

__all__ = [
    "__version__",
    "CanonicalEvent",
    "CanonicalTrace",
    "ConformalOpenSetAuditor",
    "ElementaryInteractionUnit",
    "InteractionMotifExtractor",
    "IrregularBrownianBridge",
    "MultiScaleBridgeExtractor",
    "OrthogonalTaskDeconfounder",
    "SelectiveTestTimeCalibrator",
    "BridgeTakeoverSegmenter",
    "normalize_trace",
    "rbf_hsic",
    "segment_elementary_units",
]
