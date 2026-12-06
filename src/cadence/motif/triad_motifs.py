"""Component 2: Triad & Double-Triad Motif Extraction, MF-ITF, WHD & Homogenization Entropy (RC-IMH)."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..trace.eiu import segment_elementary_units
from ..trace.types import EIU_INDEX, EIU_VOCAB, CanonicalTrace, ElementaryInteractionUnit
from .hypergraph import (
    ROLE_INDEX,
    ROLE_VOCAB,
    RecursiveInteractionHypergraph,
    build_recursive_hypergraph,
)

# Canonical Cognitive-Action Single-Triad & Structural Hyperedge Motifs (completely timing-invariant)
CANONICAL_TRIAD_MOTIFS: tuple[str, ...] = (
    # Human characteristic bounded-rationality & verification motifs
    "TRI_S_V_C",  # Seek -> Verify -> Commit (Fitts ballistic + micro-hover verification)
    "TRI_V_C_S",  # Verify -> Commit -> Seek next target
    "TRI_C_R_C",  # Commit -> Revise/Backtrack -> Re-Commit (spontaneous error repair)
    "TRI_S_S_V",  # Multi-step reading/scroll scan -> Hover verify
    "TRI_P_S_V",  # Deliberate pause -> Seek -> Verify
    "TRI_C_C_ROLL",  # Overlapping rollover keystroke triad
    # Agent characteristic perception-planning-action (PPA) loop motifs
    "TRI_P_C_P",  # Planner Stall -> Direct Commit -> Planner Stall (classic VLM/LLM tool loop)
    "TRI_P_S_P",  # Planner Stall -> Single Scroll -> Planner Stall
    "TRI_C_P_C",  # Commit -> Inference Stall -> Commit (zero intermediate seek/verify)
    "TRI_TELE_CHAIN",  # Consecutive instant_teleport / programmatic_fill triads
    "TRI_P_TELE_P",  # Stall -> Instant Teleport -> Stall
    "TRI_S_C_P",  # Mechanical single-seek -> Commit -> Stall
    # Hypergraph structural encapsulation motifs (Double-Triad / Clause level)
    "HYP_VERIFIED_ELAB",  # verified_commit followed by depth-increasing elaboration
    "HYP_VERIFIED_CONT",  # verified_commit -> verified_commit chain
    "HYP_TELE_MONOCULTURE",  # direct_teleport -> direct_teleport monoculture chain
    "HYP_SCAN_VERIFY",  # exploratory_scan -> verified_commit synthesis
    "HYP_REPAIR_RECOVERY",  # repair_cycle -> verified_commit recovery
    "HYP_SCAN_TELEPORT",  # exploratory_scan -> direct_teleport (DOM/VLM jump after scroll)
)

MOTIF_INDEX: dict[str, int] = {m: idx for idx, m in enumerate(CANONICAL_TRIAD_MOTIFS)}


def _extract_graph_motif_counts_and_depths(
    hg: RecursiveInteractionHypergraph,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Count canonical Single/Double-Triad motifs, their Weighted Hierarchical Depth (WHD), and Shannon diversity."""

    m_dim = len(CANONICAL_TRIAD_MOTIFS)
    counts = np.zeros((m_dim,), dtype=np.float64)
    depth_sums = np.zeros((m_dim,), dtype=np.float64)

    roles = hg.roles
    kinds = hg.eiu_kinds
    n = len(roles)

    # 1. Leaf-level directed EIU triads (depth = 3 in Levi hierarchy)
    all_raw_triigrams: list[str] = []
    for k in range(n - 2):
        r_tri = f"{roles[k]}_{roles[k + 1]}_{roles[k + 2]}"
        k_slice = kinds[k : k + 3]
        all_raw_triigrams.append(r_tri)

        matched: list[str] = []
        if r_tri == "S_V_C":
            matched.append("TRI_S_V_C")
        elif r_tri == "V_C_S":
            matched.append("TRI_V_C_S")
        elif r_tri == "C_R_C" or "R" in (roles[k], roles[k + 1], roles[k + 2]) and "C" in (roles[k], roles[k + 2]):
            matched.append("TRI_C_R_C")
        elif r_tri == "S_S_V":
            matched.append("TRI_S_S_V")
        elif r_tri == "P_S_V":
            matched.append("TRI_P_S_V")
        elif r_tri == "P_C_P":
            matched.append("TRI_P_C_P")
        elif r_tri == "P_S_P":
            matched.append("TRI_P_S_P")
        elif r_tri == "C_P_C":
            matched.append("TRI_C_P_C")
        elif r_tri == "S_C_P":
            matched.append("TRI_S_C_P")

        if any(x == "keystroke_rollover" for x in k_slice):
            matched.append("TRI_C_C_ROLL")
        if sum(1 for x in k_slice if x in {"instant_teleport", "programmatic_fill"}) >= 2:
            matched.append("TRI_TELE_CHAIN")
        if roles[k] == "P" and kinds[k + 1] in {"instant_teleport", "programmatic_fill"} and roles[k + 2] == "P":
            matched.append("TRI_P_TELE_P")

        for m_name in matched:
            midx = MOTIF_INDEX[m_name]
            counts[midx] += 1.0
            depth_sums[midx] += 3.0

    # 2. Level-1 & Level-2 Sub-goal Clause Double-Triads (depth = 1.5 - 2.0 in Levi hierarchy)
    sgs = hg.subgoals
    for s_idx in range(len(sgs) - 1):
        cur_sg = sgs[s_idx]
        nxt_sg = sgs[s_idx + 1]
        pair = (cur_sg.relation, nxt_sg.relation)
        h_depth = 1.5 if cur_sg.page_epoch != nxt_sg.page_epoch else 2.0

        h_matched: list[str] = []
        if cur_sg.relation == "verified_commit" and nxt_sg.dom_depth > cur_sg.dom_depth:
            h_matched.append("HYP_VERIFIED_ELAB")
        if pair == ("verified_commit", "verified_commit"):
            h_matched.append("HYP_VERIFIED_CONT")
        if pair == ("direct_teleport", "direct_teleport"):
            h_matched.append("HYP_TELE_MONOCULTURE")
        if pair == ("exploratory_scan", "verified_commit"):
            h_matched.append("HYP_SCAN_VERIFY")
        if cur_sg.relation == "repair_cycle" and nxt_sg.relation in {"verified_commit", "exploratory_scan"}:
            h_matched.append("HYP_REPAIR_RECOVERY")
        if pair == ("exploratory_scan", "direct_teleport"):
            h_matched.append("HYP_SCAN_TELEPORT")

        for m_name in h_matched:
            midx = MOTIF_INDEX[m_name]
            counts[midx] += 1.0
            depth_sums[midx] += h_depth

    # 3. Structural Motif Homogenization Entropy (normalized over fixed 5^3 = 125 role-trigram space)
    if all_raw_triigrams:
        tri_counter = Counter(all_raw_triigrams)
        tot = len(all_raw_triigrams)
        raw_ent = -sum((c / tot) * math.log2(c / tot) for c in tri_counter.values())
        norm_ent = raw_ent / math.log2(125.0)
    else:
        norm_ent = 0.0

    avg_depths = np.where(counts > 0.0, depth_sums / np.maximum(counts, 1.0), 0.0)
    return counts, avg_depths, norm_ent


def _levi_spectral_readout(hg: RecursiveInteractionHypergraph) -> NDArray[np.float64]:
    """2-hop normalized Levi-Graph message passing readout over cognitive role & relation channels (10-dim)."""

    out = np.zeros((10,), dtype=np.float64)
    n_roles = len(ROLE_VOCAB)
    if not hg.roles:
        return out

    # Role stationary distribution (5-dim)
    for r in hg.roles:
        out[ROLE_INDEX[r]] += 1.0
    out[:n_roles] /= float(len(hg.roles))

    # 2-hop transition concentrations & hyperedge relation ratios (5-dim)
    n_sg = max(1, len(hg.subgoals))
    rel_counts = Counter(sg.relation for sg in hg.subgoals)
    out[5] = rel_counts.get("verified_commit", 0) / float(n_sg)
    out[6] = rel_counts.get("direct_teleport", 0) / float(n_sg)
    out[7] = rel_counts.get("exploratory_scan", 0) / float(n_sg)
    out[8] = rel_counts.get("repair_cycle", 0) / float(n_sg)
    # Upper-vs-lower hierarchy ratio in Levi graph (analogous to Threads of Subtlety Sec 5.2)
    upper_edges = sum(1 for e in hg.levi_edges if e[3] <= 2)
    out[9] = float(upper_edges) / float(max(1, len(hg.levi_edges)))
    return out


@dataclass(slots=True)
class InteractionMotifExtractor:
    """Fit MF-ITF corpus weights on training hypergraphs and extract 52-dim timing-invariant RC-IMH vectors."""

    idf_: NDArray[np.float64] = field(default_factory=lambda: np.ones((len(CANONICAL_TRIAD_MOTIFS),), dtype=np.float64))
    fitted_: bool = False

    @property
    def feature_names(self) -> tuple[str, ...]:
        mf_names = tuple(f"mfitf_{m.lower()}" for m in CANONICAL_TRIAD_MOTIFS)
        whd_names = tuple(f"whd_{m.lower()}" for m in CANONICAL_TRIAD_MOTIFS[:6])
        eiu_hist = tuple(f"eiu_freq_{k}" for k in EIU_VOCAB[:6])
        levi_names = (
            "role_plan_freq",
            "role_seek_freq",
            "role_verify_freq",
            "role_commit_freq",
            "role_revise_freq",
            "sg_verified_ratio",
            "sg_teleport_ratio",
            "sg_scan_ratio",
            "sg_repair_ratio",
            "levi_upper_edge_ratio",
            "hypergraph_branching_factor",
            "satellite_to_nucleus_ratio",
            "motif_homogenization_entropy",
            "top1_motif_concentration",
        )
        return mf_names + whd_names + eiu_hist + levi_names

    def fit(
        self,
        traces: Sequence[CanonicalTrace],
        presegmented_units: Sequence[Sequence[ElementaryInteractionUnit]] | None = None,
    ) -> InteractionMotifExtractor:
        """Compute Inverse Graph/Task Frequency IDF(m, G) = log((1 + |G|) / (1 + df(m))) on training traces."""

        m_dim = len(CANONICAL_TRIAD_MOTIFS)
        doc_freq = np.zeros((m_dim,), dtype=np.float64)
        n_docs = len(traces)

        for idx, tr in enumerate(traces):
            units = presegmented_units[idx] if presegmented_units is not None else segment_elementary_units(tr)
            hg = build_recursive_hypergraph(units)
            counts, _, _ = _extract_graph_motif_counts_and_depths(hg)
            doc_freq += (counts > 0.0).astype(np.float64)

        self.idf_ = np.log((1.0 + float(n_docs)) / (1.0 + doc_freq)) + 1.0
        self.fitted_ = True
        return self

    def transform_one(
        self,
        trace: CanonicalTrace,
        units: Sequence[ElementaryInteractionUnit] | None = None,
    ) -> NDArray[np.float64]:
        """Extract timing-invariant 44-dimensional RC-IMH vector for a single trace."""

        eius = units if units is not None else segment_elementary_units(trace)
        hg = build_recursive_hypergraph(eius)
        counts, avg_depths, norm_ent = _extract_graph_motif_counts_and_depths(hg)

        total_motifs = max(1.0, float(np.sum(counts)))
        mf = counts / total_motifs
        mfitf = mf * self.idf_
        whd_human_six = mf[:6] * avg_depths[:6]

        # Key EIU structural proportions (first 6 primitives: ballistic, corrective, hover, dwell, teleport, keystroke_flow)
        eiu_counts = np.zeros((len(EIU_VOCAB),), dtype=np.float64)
        for u in eius:
            eiu_counts[EIU_INDEX[u.kind]] += 1.0
        eiu_freq6 = eiu_counts[:6] / float(max(1, len(eius)))

        levi_vec = _levi_spectral_readout(hg)
        top1_conc = float(np.max(mf)) if float(np.sum(counts)) > 0 else 1.0

        summary_tail = np.array(
            [
                min(10.0, hg.branching_factor),
                min(10.0, hg.satellite_to_nucleus_ratio),
                norm_ent,
                top1_conc,
            ],
            dtype=np.float64,
        )
        vec = np.concatenate([mfitf, whd_human_six, eiu_freq6, levi_vec, summary_tail])
        out_vec: NDArray[np.float64] = np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0)
        return out_vec

    def transform(
        self,
        traces: Sequence[CanonicalTrace],
        presegmented_units: Sequence[Sequence[ElementaryInteractionUnit]] | None = None,
    ) -> NDArray[np.float64]:
        dim = len(self.feature_names)
        out = np.zeros((len(traces), dim), dtype=np.float64)
        for idx, tr in enumerate(traces):
            u = presegmented_units[idx] if presegmented_units is not None else None
            out[idx] = self.transform_one(tr, u)
        return out


MOTIF_FEATURE_NAMES: tuple[str, ...] = InteractionMotifExtractor().feature_names
