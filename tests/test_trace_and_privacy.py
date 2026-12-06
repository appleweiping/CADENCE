"""Unit tests for canonical trace normalization, privacy validation, EIU segmentation, and schemas."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cadence.schemas import load_schema, schema_names
from cadence.trace.eiu import segment_elementary_units
from cadence.trace.ingest import ingest_fp_agent_trial, ingest_known_actions_episode, normalize_trace
from cadence.trace.privacy import PrivacyViolationError, assert_privacy_clean, coarsen_key_class

from .conftest import make_agent_trace, make_human_trace


def test_bundled_schemas_load_cleanly() -> None:
    names = schema_names()
    assert "cadence-trace-v2" in names
    schema = load_schema("cadence-trace-v2")
    assert schema["$schema"].startswith("https://json-schema.org/")


def test_privacy_rejects_raw_text_cookies_and_query_urls() -> None:
    clean = {
        "schema_version": "cadence-trace-v2",
        "trace_id": "t-1",
        "events": [{"seq": 1, "t_ms": 0.0, "type": "click", "x": 100.0, "y": 200.0}],
    }
    assert_privacy_clean(clean)

    with pytest.raises(PrivacyViolationError):
        assert_privacy_clean({"trace_id": "bad", "events": [{"typed_text": "secret"}]})

    with pytest.raises(PrivacyViolationError):
        assert_privacy_clean({"trace_id": "bad2", "url": "https://example.com/path?token=abc", "events": []})


def test_coarsen_key_class_categories() -> None:
    assert coarsen_key_class("Backspace") == "correction"
    assert coarsen_key_class("ArrowDown") == "cursor_key"
    assert coarsen_key_class("Enter") == "navigation_key"
    assert coarsen_key_class("Shift") == "modifier"
    assert coarsen_key_class(" ") == "whitespace"
    assert coarsen_key_class("a") == "alnum"
    assert coarsen_key_class(".") == "punctuation"


def test_normalize_trace_and_examples() -> None:
    repo = Path(__file__).resolve().parents[1]
    for name in ("human_session.json", "coexec_handoff.json", "minimal-session.json", "minimal-session-v2.json"):
        payload = json.loads((repo / "examples" / "traces" / name).read_text(encoding="utf-8"))
        tr = normalize_trace(payload)
        assert len(tr.events) >= 1
        units = segment_elementary_units(tr)
        assert len(units) >= 1


def test_ingest_fp_agent_and_known_actions_adapters() -> None:
    fp_raw = {
        "source": {"task_name": "Shopping P01", "trial_index": 1, "viewport_width": 1440, "viewport_height": 900},
        "behavioral_data": [
            {"timestamp": 1000.0, "type": "mousemove", "x": 100, "y": 120},
            {"timestamp": 1045.0, "type": "mousemove", "x": 220, "y": 240},
            {"timestamp": 1150.0, "type": "mousedown", "x": 220, "y": 240, "button": 0},
            {"timestamp": 1220.0, "type": "mouseup", "x": 220, "y": 240, "button": 0},
            {"timestamp": 1225.0, "type": "click", "x": 220, "y": 240},
        ],
    }
    tr_fp = ingest_fp_agent_trial("Human", fp_raw)
    assert tr_fp.actor_type == "human"
    assert tr_fp.task_id == "Shopping"
    assert len(tr_fp.events) == 5

    ka_row = {
        "episode_id": "ep-42",
        "model": "claude-sonnet-4.5",
        "dataset_name": "webshop_test",
        "events": json.dumps(
            [
                {"timestamp": 0.0, "event_type": "navigation"},
                {"timestamp": 850.0, "event_type": "scroll", "scroll_pct": 42.0},
                {"timestamp": 1920.0, "event_type": "click", "x": 512.0, "y": 310.0, "is_link": True},
            ]
        ),
    }
    tr_ka = ingest_known_actions_episode(ka_row)
    assert tr_ka.actor_family == "claude-sonnet-4.5"
    assert len(tr_ka.events) == 3


def test_eiu_segmentation_distinguishes_human_verify_vs_agent_stall() -> None:
    h_units = segment_elementary_units(make_human_trace(seed=3))
    a_units = segment_elementary_units(make_agent_trace(seed=4))
    h_kinds = {u.kind for u in h_units}
    a_kinds = {u.kind for u in a_units}
    assert "dwell_commit" in h_kinds
    assert "planner_stall" in a_kinds
