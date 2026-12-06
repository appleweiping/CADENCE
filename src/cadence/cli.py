"""Command-line interface for CADENCE (`cadence` entrypoint)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .bridge.encoder import BRIDGE_FEATURE_NAMES, MultiScaleBridgeExtractor
from .calibration.takeover import BridgeTakeoverSegmenter
from .motif.hypergraph import build_recursive_hypergraph
from .motif.triad_motifs import InteractionMotifExtractor
from .schemas import validate_trace_payload
from .trace.eiu import segment_elementary_units
from .trace.ingest import normalize_trace


def _cmd_doctor() -> int:
    report = {
        "package": "cadence",
        "version": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "modules": {
            "pc_mbb_dim": len(BRIDGE_FEATURE_NAMES),
            "rc_imh_dim": len(InteractionMotifExtractor().feature_names),
            "status": "ok",
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def _cmd_validate(trace_path: Path) -> int:
    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    errors = validate_trace_payload(payload)
    if errors:
        print(json.dumps({"valid": False, "errors": errors}, indent=2), file=sys.stderr)
        return 1
    tr = normalize_trace(payload)
    units = segment_elementary_units(tr)
    print(
        json.dumps(
            {
                "valid": True,
                "trace_id": tr.trace_id,
                "n_events": len(tr.events),
                "n_eius": len(units),
                "privacy_clean": True,
            },
            indent=2,
        )
    )
    return 0


def _cmd_extract(trace_path: Path, output_path: Path | None) -> int:
    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    tr = normalize_trace(payload)
    units = segment_elementary_units(tr)
    hg = build_recursive_hypergraph(units)

    bridge_ext = MultiScaleBridgeExtractor()
    motif_ext = InteractionMotifExtractor()
    xb = bridge_ext.transform_one(tr, units)
    xm = motif_ext.transform_one(tr, units)

    result = {
        "trace_id": tr.trace_id,
        "actor_type": tr.actor_type,
        "actor_family": tr.actor_family,
        "n_events": len(tr.events),
        "n_elementary_units": len(units),
        "hypergraph_subgoals": len(hg.subgoals),
        "hypergraph_branching_factor": round(hg.branching_factor, 4),
        "pc_mbb_features": {
            name: round(float(val), 6) for name, val in zip(BRIDGE_FEATURE_NAMES, xb.tolist(), strict=False)
        },
        "rc_imh_features": {
            name: round(float(val), 6) for name, val in zip(motif_ext.feature_names, xm.tolist(), strict=False)
        },
    }
    text = json.dumps(result, indent=2) + "\n"
    if output_path is not None:
        output_path.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


def _cmd_takeover(trace_path: Path) -> int:
    payload = json.loads(trace_path.read_text(encoding="utf-8"))
    tr = normalize_trace(payload)
    seg = BridgeTakeoverSegmenter()
    audit = seg.audit_trace(tr)
    out = {
        "trace_id": tr.trace_id,
        "n_events": len(tr.events),
        "n_units": int(len(audit.unit_times_ms)),
        "switch_unit_indices": audit.switch_unit_indices,
        "switch_times_ms": [round(t, 2) for t in audit.switch_times_ms],
        "agent_unit_fraction": round(float(audit.unit_actor_states.mean()) if len(audit.unit_actor_states) else 0.0, 4),
    }
    print(json.dumps(out, indent=2))
    return 0


def _cmd_studio(host: str, port: int) -> int:
    from .studio.server import run_studio_server

    run_studio_server(host=host, port=port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cadence",
        description="CADENCE: Cognitive-Action Deconfounded Evolution Network for Calibrated Evaluation of Computer-Use Agents",
    )
    parser.add_argument("--version", action="version", version=f"cadence {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Inspect CADENCE environment and feature module dimensions")

    p_val = sub.add_parser("validate", help="Validate a cadence-trace-v2 JSON file for schema and zero-PII compliance")
    p_val.add_argument("trace", type=Path, help="Path to trace JSON file")

    p_ext = sub.add_parser("extract", help="Extract PC-MBB Brownian bridge and RC-IMH motif hypergraph features")
    p_ext.add_argument("trace", type=Path, help="Path to trace JSON file")
    p_ext.add_argument("-o", "--output", type=Path, default=None, help="Optional output JSON path")

    p_tak = sub.add_parser(
        "takeover", help="Segment sub-episode Human<->Agent handoff boundaries via Dual-Bridge Viterbi"
    )
    p_tak.add_argument("trace", type=Path, help="Path to trace JSON file")

    p_stu = sub.add_parser("studio", help="Launch interactive white-background CADENCE Studio web workbench")
    p_stu.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_stu.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "doctor":
        return _cmd_doctor()
    if args.command == "validate":
        return _cmd_validate(args.trace)
    if args.command == "extract":
        return _cmd_extract(args.trace, args.output)
    if args.command == "takeover":
        return _cmd_takeover(args.trace)
    if args.command == "studio":
        return _cmd_studio(args.host, args.port)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
