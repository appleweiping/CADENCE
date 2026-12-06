"""Trace ingestion, privacy sanitization, and EIU segmentation."""

from __future__ import annotations

from .eiu import segment_elementary_units
from .ingest import ingest_fp_agent_trial, ingest_known_actions_episode, normalize_trace
from .privacy import assert_no_leakage_keys, parse_structural_dom_target, sanitize_key_semantics
from .types import EIU_INDEX, EIU_VOCAB, CanonicalEvent, CanonicalTrace, ElementaryInteractionUnit

__all__ = [
    "EIU_INDEX",
    "EIU_VOCAB",
    "CanonicalEvent",
    "CanonicalTrace",
    "ElementaryInteractionUnit",
    "assert_no_leakage_keys",
    "ingest_fp_agent_trial",
    "ingest_known_actions_episode",
    "normalize_trace",
    "parse_structural_dom_target",
    "sanitize_key_semantics",
    "segment_elementary_units",
]
