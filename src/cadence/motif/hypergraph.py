"""Recursive Cognitive-Interaction Hypergraph (Ubergraph) & Levi-Graph Lift (inspired by Kim et al., ACL 2024)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..trace.types import EIUKind, ElementaryInteractionUnit

CognitiveRole = str  # "P" (Plan), "S" (Seek), "V" (Verify), "C" (Commit), "R" (Revise)

ROLE_VOCAB: tuple[CognitiveRole, ...] = ("P", "S", "V", "C", "R")
ROLE_INDEX: dict[str, int] = {r: idx for idx, r in enumerate(ROLE_VOCAB)}

EIU_TO_ROLE: dict[EIUKind, CognitiveRole] = {
    "planner_stall": "P",
    "focus_switch": "P",
    "ballistic_seek": "S",
    "scroll_scan": "S",
    "corrective_glide": "V",
    "hover_verify": "V",
    "dwell_commit": "C",
    "instant_teleport": "C",
    "keystroke_flow": "C",
    "keystroke_rollover": "C",
    "programmatic_fill": "C",
    "edit_backtrack": "R",
}

COMMIT_TERMINALS: frozenset[EIUKind] = frozenset(
    {"dwell_commit", "instant_teleport", "programmatic_fill", "keystroke_flow", "keystroke_rollover"}
)


@dataclass(frozen=True, slots=True)
class SubgoalHyperedge:
    """Level-1 recursive hyperedge grouping preparatory satellites around a commit nucleus."""

    edge_id: int
    unit_indices: tuple[int, ...]
    nucleus_unit: int
    relation: str  # "verified_commit" | "direct_teleport" | "exploratory_scan" | "repair_cycle"
    dom_depth: int
    page_epoch: int
    depth_from_root: int


@dataclass(frozen=True, slots=True)
class RecursiveInteractionHypergraph:
    """3-Level Recursive Hypergraph (EIUs -> Subgoal Clauses -> Workflow Uber-Edges) + Levi Graph."""

    roles: tuple[CognitiveRole, ...]
    eiu_kinds: tuple[EIUKind, ...]
    subgoals: tuple[SubgoalHyperedge, ...]
    # Directed edges (src_id, dst_id, edge_label, node_depth) in the expanded Levi graph
    levi_edges: tuple[tuple[int, int, str, int], ...]
    levi_node_types: tuple[str, ...]
    levi_node_depths: tuple[int, ...]
    branching_factor: float
    satellite_to_nucleus_ratio: float

    @property
    def nodes(self) -> tuple[str, ...]:
        """Leaf EIU vertices (depth 3) in the Levi expansion."""

        return tuple(t for t, d in zip(self.levi_node_types, self.levi_node_depths, strict=False) if d == 3)

    @property
    def hyperedges(self) -> tuple[str, ...]:
        """Higher-order recursive hyperedge vertices (ROOT, workflow uber-edges, and subgoal clauses)."""

        return tuple(t for t, d in zip(self.levi_node_types, self.levi_node_depths, strict=False) if d < 3)

    @property
    def levi_adjacency(self) -> NDArray[np.float64]:
        """Directed adjacency matrix of the bipartite-plus-sequential Levi graph."""

        v = len(self.levi_node_types)
        adj = np.zeros((v, v), dtype=np.float64)
        for src, dst, _lbl, _d in self.levi_edges:
            if 0 <= src < v and 0 <= dst < v:
                adj[src, dst] = 1.0
        return adj


def build_recursive_hypergraph(
    units: Sequence[ElementaryInteractionUnit],
) -> RecursiveInteractionHypergraph:
    """Parse an EIU sequence into a Recursive Cognitive-Interaction Hypergraph and its Levi graph."""

    if not units:
        return RecursiveInteractionHypergraph(
            roles=(),
            eiu_kinds=(),
            subgoals=(),
            levi_edges=(),
            levi_node_types=("ROOT",),
            levi_node_depths=(0,),
            branching_factor=0.0,
            satellite_to_nucleus_ratio=0.0,
        )

    roles = tuple(EIU_TO_ROLE[u.kind] for u in units)
    kinds = tuple(u.kind for u in units)

    # 1. Partition EIUs into Level-1 Sub-goal Hyperedges anchored at commit actions or page switches
    subgoals: list[SubgoalHyperedge] = []
    buf: list[int] = []
    for idx, u in enumerate(units):
        buf.append(idx)
        epoch_changed = (idx + 1 < len(units)) and (units[idx + 1].page_epoch != u.page_epoch)
        is_terminal = u.kind in COMMIT_TERMINALS
        if is_terminal or epoch_changed or len(buf) >= 6 or idx == len(units) - 1:
            sub_roles = [roles[k] for k in buf]
            sub_kinds = [kinds[k] for k in buf]
            if "R" in sub_roles:
                rel = "repair_cycle"
            elif "V" in sub_roles and any(k in {"dwell_commit", "keystroke_rollover"} for k in sub_kinds):
                rel = "verified_commit"
            elif any(k in {"instant_teleport", "programmatic_fill"} for k in sub_kinds) and "V" not in sub_roles:
                rel = "direct_teleport"
            else:
                rel = "exploratory_scan"

            nucleus = buf[-1]
            subgoals.append(
                SubgoalHyperedge(
                    edge_id=len(subgoals),
                    unit_indices=tuple(buf),
                    nucleus_unit=nucleus,
                    relation=rel,
                    dom_depth=u.dom_depth,
                    page_epoch=u.page_epoch,
                    depth_from_root=2,
                )
            )
            buf = []

    # 2. Group Level-1 Subgoals into Level-2 Page/Workflow Uber-Edges and lift to Levi Graph
    # Node 0 = Episode ROOT (depth 0)
    # Nodes 1..W = Workflow Uber-Edges (depth 1)
    # Nodes W+1..W+S = Subgoal Hyperedges (depth 2)
    # Nodes W+S+1..W+S+N = Leaf EIU Nodes (depth 3)
    workflow_groups: list[list[int]] = []
    cur_wf: list[int] = []
    for sg in subgoals:
        if cur_wf and (sg.page_epoch != subgoals[cur_wf[-1]].page_epoch or len(cur_wf) >= 4):
            workflow_groups.append(cur_wf)
            cur_wf = []
        cur_wf.append(sg.edge_id)
    if cur_wf:
        workflow_groups.append(cur_wf)

    n_wf = len(workflow_groups)
    n_sg = len(subgoals)
    n_u = len(units)

    node_types: list[str] = ["ROOT"]
    node_depths: list[int] = [0]
    for wf_ids in workflow_groups:
        rels = {subgoals[sid].relation for sid in wf_ids}
        wf_type = "WF_MIXED" if len(rels) > 1 else f"WF_{next(iter(rels)).upper()}"
        node_types.append(wf_type)
        node_depths.append(1)
    for sg in subgoals:
        node_types.append(f"SG_{sg.relation.upper()}")
        node_depths.append(2)
    for idx in range(n_u):
        node_types.append(f"EIU_{roles[idx]}_{kinds[idx]}")
        node_depths.append(3)

    edges: list[tuple[int, int, str, int]] = []
    # Root -> Workflow edges & sequential workflow chain
    for w_idx, wf_sgs in enumerate(workflow_groups):
        w_node = 1 + w_idx
        edges.append((0, w_node, "hierarchy", 1))
        if w_idx > 0:
            edges.append((w_node - 1, w_node, "temporal_wf", 1))
        for pos, sg_id in enumerate(wf_sgs):
            sg_node = 1 + n_wf + sg_id
            sg = subgoals[sg_id]
            # Depth-elaboration vs flat-continuation discourse relation
            if pos > 0:
                prev_sg = subgoals[wf_sgs[pos - 1]]
                prev_sg_node = 1 + n_wf + wf_sgs[pos - 1]
                rel_lbl = (
                    "elaboration"
                    if sg.dom_depth > prev_sg.dom_depth
                    else ("backtrack" if sg.relation == "repair_cycle" else "continuation")
                )
                edges.append((prev_sg_node, sg_node, rel_lbl, 2))
            edges.append((w_node, sg_node, sg.relation, 2))

            # Subgoal -> Satellite & Nucleus EIU edges
            nuc_u_node = 1 + n_wf + n_sg + sg.nucleus_unit
            edges.append((sg_node, nuc_u_node, "nucleus", 3))
            for u_pos, u_idx in enumerate(sg.unit_indices):
                u_node = 1 + n_wf + n_sg + u_idx
                if u_idx != sg.nucleus_unit:
                    edges.append((sg_node, u_node, "satellite", 3))
                    edges.append((u_node, nuc_u_node, "supports", 3))
                if u_pos > 0:
                    prev_u_node = 1 + n_wf + n_sg + sg.unit_indices[u_pos - 1]
                    edges.append((prev_u_node, u_node, "sequential", 3))

    satellites = max(0, n_u - n_sg)
    sat_ratio = float(satellites) / float(max(1, n_sg))
    branching = float(n_u) / float(max(1, n_sg))

    return RecursiveInteractionHypergraph(
        roles=roles,
        eiu_kinds=kinds,
        subgoals=tuple(subgoals),
        levi_edges=tuple(edges),
        levi_node_types=tuple(node_types),
        levi_node_depths=tuple(node_depths),
        branching_factor=branching,
        satellite_to_nucleus_ratio=sat_ratio,
    )
