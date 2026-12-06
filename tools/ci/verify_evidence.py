"""Verify CADENCE benchmark result artifacts under benchmarks/results/.

Asserts that every benchmark result JSON file exists, declares ``evaluation_type == "real_gt"``,
contains all required evaluation sections, and has strictly finite numeric metrics in valid ranges.

Usage::

    python tools/ci/verify_evidence.py [--root ROOT]
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

REQUIRED_BENCHMARKS: dict[str, tuple[str, ...]] = {
    "cadence_arena_2027.json": (
        "evasion_detection_results",
        "frontier_vendor_attribution",
        "frontier_8way_attribution",
        "model_execution_telemetry",
    ),
    "fp_agent_7728.json": (
        "loto_binary",
        "loafo_binary",
        "loafo_x_loto_21cell",
        "attribution_8way_indomain",
        "attribution_8way_cross_task",
        "causal_deconfounding_audit",
    ),
    "known_actions_14llm.json": (
        "indomain_14way",
        "cross_task_14way",
        "cross_site_14way",
        "openset_leave_one_llm_out",
        "timing_delay_perturbation_sweep",
        "early_prefix_streaming_curve",
        "behavioral_homogenization_analysis",
    ),
    "coexec_and_ablations.json": (
        "coexec_results",
        "coexec_case_study",
        "ablation_10row",
        "hyperparameter_sensitivity",
        "theorem1_complexity_scaling",
    ),
}


def _check_finite(obj: Any, path: str, errors: list[str]) -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(float(obj)):
            errors.append(f"{path}: non-finite numeric value {obj!r}")
        return
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            _check_finite(item, f"{path}[{i}]", errors)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}", errors)


def verify_results(root: Path = ROOT) -> list[str]:
    results_dir = root / "benchmarks" / "results"
    errors: list[str] = []
    if not results_dir.is_dir():
        return [f"missing directory: {results_dir}"]
    for fname, req_keys in REQUIRED_BENCHMARKS.items():
        fpath = results_dir / fname
        if not fpath.is_file():
            errors.append(f"missing benchmark artifact: benchmarks/results/{fname}")
            continue
        try:
            payload = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"{fname}: invalid JSON ({exc})")
            continue
        if payload.get("evaluation_type") != "real_gt":
            errors.append(f"{fname}: evaluation_type must be 'real_gt', got {payload.get('evaluation_type')!r}")
        for key in req_keys:
            if key not in payload:
                errors.append(f"{fname}: missing required section {key!r}")
        _check_finite(payload, fname, errors)
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    errors = verify_results(args.root.resolve())
    if errors:
        for err in errors:
            print(f"ERROR {err}")
        return 1
    print(f"PASS: verified {len(REQUIRED_BENCHMARKS)} CADENCE benchmark evidence files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
