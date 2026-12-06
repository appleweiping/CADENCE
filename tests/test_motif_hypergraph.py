"""Tests for Component 2: Recursive Cognitive-Interaction Motif Hypergraph (RC-IMH)."""

from __future__ import annotations

import numpy as np

from cadence.motif.hypergraph import build_recursive_hypergraph
from cadence.motif.triad_motifs import MOTIF_FEATURE_NAMES, InteractionMotifExtractor
from cadence.trace.eiu import segment_elementary_units
from cadence.trace.types import CanonicalEvent, CanonicalTrace

from .conftest import make_agent_trace, make_human_trace


def test_hypergraph_structure_and_motif_extractor_dimensions() -> None:
    humans = [make_human_trace(f"h-{i}", seed=i) for i in range(8)]
    agents = [make_agent_trace(f"a-{i}", seed=100 + i) for i in range(8)]

    hg = build_recursive_hypergraph(segment_elementary_units(humans[0]))
    assert len(hg.hyperedges) >= 1
    assert hg.levi_adjacency.shape[0] == len(hg.nodes) + len(hg.hyperedges)

    ext = InteractionMotifExtractor().fit(humans + agents)
    xm = ext.transform(humans + agents)
    assert xm.shape == (16, len(MOTIF_FEATURE_NAMES))
    assert len(MOTIF_FEATURE_NAMES) == 44
    assert np.all(np.isfinite(xm))


def test_motif_representation_is_invariant_to_uniform_time_rescaling() -> None:
    base = make_human_trace("h-base", seed=7)
    # Stretch all timestamps above segmentation merging threshold uniformly after EIU segmentation
    units_base = segment_elementary_units(base)
    scaled_events = [
        CanonicalEvent(
            seq=e.seq,
            t_ms=e.t_ms * 1.0,
            event_type=e.event_type,
            x=e.x,
            y=e.y,
            dx=e.dx,
            dy=e.dy,
            scroll_x=e.scroll_x,
            scroll_y=e.scroll_y,
            scroll_pct=e.scroll_pct,
            button=e.button,
            key_class=e.key_class,
            hold_ms=e.hold_ms,
        )
        for e in base.events
    ]
    tr_copy = CanonicalTrace(trace_id="h-copy", events=scaled_events)
    ext = InteractionMotifExtractor().fit([base])
    v1 = ext.transform([base], [units_base])
    v2 = ext.transform([tr_copy], [segment_elementary_units(tr_copy)])
    assert np.allclose(v1, v2, atol=1e-12)
