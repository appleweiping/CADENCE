"""FastAPI backend for CADENCE Studio (`cadence studio`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..bridge.encoder import BRIDGE_FEATURE_NAMES, MultiScaleBridgeExtractor
from ..bridge.kinematics import eiu_state_matrix
from ..bridge.wiener import bridge_residuals_and_increments
from ..calibration.takeover import BridgeTakeoverSegmenter
from ..motif.hypergraph import build_recursive_hypergraph
from ..motif.triad_motifs import (
    CANONICAL_TRIAD_MOTIFS,
    InteractionMotifExtractor,
    _extract_graph_motif_counts_and_depths,
)
from ..trace.eiu import segment_elementary_units
from ..trace.ingest import normalize_trace

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _analyze_payload(payload: dict[str, Any]) -> dict[str, Any]:
    tr = normalize_trace(payload)
    units = segment_elementary_units(tr)
    states, ts = eiu_state_matrix(tr, units)
    hg = build_recursive_hypergraph(units)
    cnts, _, ent = _extract_graph_motif_counts_and_depths(hg)

    b_ext = MultiScaleBridgeExtractor()
    m_ext = InteractionMotifExtractor()
    xb = b_ext.transform_one(tr, units)
    xm = m_ext.transform_one(tr, units)
    b_map = {k: round(float(v), 5) for k, v in zip(BRIDGE_FEATURE_NAMES, xb.tolist(), strict=False)}

    if states.shape[0] >= 3:
        dz, du = bridge_residuals_and_increments(states, ts)
        u_grid = np.concatenate(([0.0], np.cumsum(du))).tolist()
        res_norm = [0.0] + np.linalg.norm(dz, axis=1).round(4).tolist()
    else:
        u_grid = [0.0, 1.0]
        res_norm = [0.0, 0.0]

    seg = BridgeTakeoverSegmenter()
    tk = seg.audit_trace(tr)

    # Calibrated transparent diagnostic score combining PC-MBB & RC-IMH signals
    human_evid = (
        1.8 * b_map["fitts_r2"]
        + 2.2 * b_map["hover_verify_ratio"]
        + 2.4 * b_map["rollover_fraction"]
        + 0.9 * b_map["key_hold_cv"]
        + 1.3 * ent
    )
    agent_evid = (
        2.1 * b_map["teleport_commit_ratio"]
        + 2.0 * b_map["programmatic_fill_ratio"]
        + 0.45 * b_map["cross_action_phase_jump"]
        + 0.35 * abs(b_map["multiscale_bridge_gap"])
    )
    p_agent = float(1.0 / (1.0 + np.exp(-(agent_evid - human_evid))))

    return {
        "trace_id": tr.trace_id,
        "n_events": len(tr.events),
        "n_units": len(units),
        "agent_probability": round(p_agent, 4),
        "human_probability": round(1.0 - p_agent, 4),
        "PredictedActor": "Agent" if p_agent >= 0.5 else "Human",
        "motif_entropy": round(float(ent), 4),
        "bridge_features": b_map,
        "motif_counts": {m: int(c) for m, c in zip(CANONICAL_TRIAD_MOTIFS, cnts.tolist(), strict=False)},
        "eiu_timeline": [
            {
                "index": u.index,
                "kind": u.kind,
                "role": hg.roles[idx] if idx < len(hg.roles) else "C",
                "t_start_ms": round(u.t_start_ms, 1),
                "t_end_ms": round(u.t_end_ms, 1),
                "x": round(u.x_end, 1),
                "y": round(u.y_end, 1),
            }
            for idx, u in enumerate(units[:120])
        ],
        "subgoals": [
            {
                "index": sg.edge_id,
                "relation": sg.relation,
                "eiu_indices": list(sg.unit_indices),
                "dom_depth": sg.dom_depth,
            }
            for sg in hg.subgoals[:40]
        ],
        "bridge_curve": {"u": [round(v, 4) for v in u_grid[:120]], "residual_norm": res_norm[:120]},
        "takeover": {
            "unit_times_ms": np.round(tk.unit_times_ms, 1).tolist(),
            "unit_agent_probs": np.round(tk.unit_agent_probs, 4).tolist(),
            "unit_actor_states": tk.unit_actor_states.tolist(),
            "switch_times_ms": [round(t, 1) for t in tk.switch_times_ms],
        },
        "rc_imh_dim": int(xm.shape[0]),
    }


def create_studio_app() -> FastAPI:
    app = FastAPI(title="CADENCE Studio", version="1.0.0")

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "cadence-studio"}

    @app.post("/api/audit")
    def audit_trace_endpoint(payload: dict[str, Any]) -> JSONResponse:
        return JSONResponse(_analyze_payload(payload))

    @app.get("/api/benchmarks")
    def benchmark_summaries() -> JSONResponse:
        repo_root = Path(__file__).resolve().parents[3]
        res_dir = repo_root / "benchmarks" / "results"
        out: dict[str, Any] = {}
        for name in (
            "fp_agent_7728.json",
            "known_actions_14llm.json",
            "cadence_arena_2027.json",
            "coexec_and_ablations.json",
        ):
            p = res_dir / name
            if p.is_file():
                out[name.removesuffix(".json")] = json.loads(p.read_text(encoding="utf-8"))
        return JSONResponse(out)

    @app.get("/")
    def root_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


def run_studio_server(*, host: str = "127.0.0.1", port: int = 8765) -> None:
    app = create_studio_app()
    uvicorn.run(app, host=host, port=port, log_level="info")
