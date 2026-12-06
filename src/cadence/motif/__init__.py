"""Recursive Cognitive-Interaction Motif Hypergraph (RC-IMH) components."""

from __future__ import annotations

from .hypergraph import (
    ROLE_VOCAB,
    RecursiveInteractionHypergraph,
    SubgoalHyperedge,
    build_recursive_hypergraph,
)
from .triad_motifs import CANONICAL_TRIAD_MOTIFS, InteractionMotifExtractor

__all__ = [
    "CANONICAL_TRIAD_MOTIFS",
    "InteractionMotifExtractor",
    "ROLE_VOCAB",
    "RecursiveInteractionHypergraph",
    "SubgoalHyperedge",
    "build_recursive_hypergraph",
]
