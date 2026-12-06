"""Fast, memory-safe streaming loader & private cache for all 7,728 real FP-Agent sessions."""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import ijson
from ijson.common import ObjectBuilder

from cadence.trace.ingest import ingest_fp_agent_trial
from cadence.trace.types import CanonicalTrace

RAW_FP_PATH = Path("/home/antigravity/cadence_data_private/fp_agent/raw_dataset.json")
CACHED_TRACES_PKL = Path("/home/antigravity/cadence_data_private/fp_agent_7728_traces.pkl")


def load_all_fp_agent_traces(*, force_rebuild: bool = False) -> list[CanonicalTrace]:
    """Stream all 7,728 real OSF FP-Agent sessions once and cache CanonicalTraces outside git."""

    if CACHED_TRACES_PKL.is_file() and not force_rebuild:
        with CACHED_TRACES_PKL.open("rb") as fh:
            cached: list[CanonicalTrace] = pickle.load(fh)
        return cached

    if not RAW_FP_PATH.is_file():
        raise FileNotFoundError(f"Missing real FP-Agent dataset at {RAW_FP_PATH}")

    t0 = time.perf_counter()
    traces: list[CanonicalTrace] = []
    family: str | None = None
    src_builder: Any | None = None
    beh_builder: Any | None = None
    src_depth = 0
    beh_depth = 0
    cur_source: dict[str, Any] = {}
    cur_beh: list[Any] = []
    in_item = False

    with RAW_FP_PATH.open("rb") as handle:
        for prefix, event, value in ijson.parse(handle):
            if prefix == "" and event == "map_key":
                family = str(value)
                continue
            if family is None:
                continue

            item_prefix = f"{family}.item"
            if prefix == item_prefix and event == "start_map":
                in_item = True
                cur_source = {}
                cur_beh = []
                continue
            if prefix == item_prefix and event == "end_map" and in_item:
                in_item = False
                tr = ingest_fp_agent_trial(
                    family,
                    {"source": cur_source, "behavioral_data": cur_beh},
                    source_dataset="fp_agent",
                )
                traces.append(tr)
                if len(traces) % 1000 == 0:
                    print(
                        f"  Streamed {len(traces)}/7728 FP-Agent sessions ({time.perf_counter() - t0:.1f}s)...",
                        flush=True,
                    )
                continue

            if not in_item:
                continue

            src_prefix = f"{item_prefix}.source"
            if prefix == src_prefix and event == "start_map" and src_builder is None:
                src_builder = ObjectBuilder()
                src_depth = 0
            if src_builder is not None and (prefix == src_prefix or prefix.startswith(src_prefix + ".")):
                src_builder.event(event, value)
                if event in {"start_map", "start_array"}:
                    src_depth += 1
                elif event in {"end_map", "end_array"}:
                    src_depth -= 1
                if src_depth == 0:
                    cur_source = src_builder.value
                    src_builder = None
                continue

            beh_prefix = f"{item_prefix}.behavioral_data"
            if prefix == beh_prefix and event == "start_array" and beh_builder is None:
                beh_builder = ObjectBuilder()
                beh_depth = 0
            if beh_builder is not None and (prefix == beh_prefix or prefix.startswith(beh_prefix + ".")):
                beh_builder.event(event, value)
                if event in {"start_map", "start_array"}:
                    beh_depth += 1
                elif event in {"end_map", "end_array"}:
                    beh_depth -= 1
                if beh_depth == 0:
                    cur_beh = beh_builder.value
                    beh_builder = None

    CACHED_TRACES_PKL.parent.mkdir(parents=True, exist_ok=True)
    with CACHED_TRACES_PKL.open("wb") as out_fh:
        pickle.dump(traces, out_fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        f"Cached {len(traces)} real FP-Agent CanonicalTraces to {CACHED_TRACES_PKL} in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return traces


if __name__ == "__main__":
    all_tr = load_all_fp_agent_traces()
    print(f"Total sessions: {len(all_tr)}")
