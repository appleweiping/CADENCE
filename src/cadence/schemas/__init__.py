"""JSON Schema registry and privacy-safe validation for cadence-trace-v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from ..trace.privacy import PrivacyViolationError, assert_trace_privacy_clean

SCHEMA_DIR = Path(__file__).resolve().parent
SCHEMA_PATH = SCHEMA_DIR / "cadence-trace-v2.schema.json"


def schema_names() -> tuple[str, ...]:
    """Return sorted stems of all bundled JSON Schemas."""

    return tuple(sorted(p.name.removesuffix(".schema.json") for p in SCHEMA_DIR.glob("*.schema.json")))


def load_schema(name: str = "cadence-trace-v2") -> dict[str, Any]:
    """Load a bundled JSON Schema by stem name."""

    stem = name.removesuffix(".schema.json")
    target = SCHEMA_DIR / f"{stem}.schema.json"
    if not target.is_file():
        raise FileNotFoundError(f"Unknown schema: {name}")
    data: dict[str, Any] = json.loads(target.read_text(encoding="utf-8"))
    return data


def load_trace_schema() -> dict[str, Any]:
    return load_schema("cadence-trace-v2")


def validate_trace_payload(payload: dict[str, Any]) -> list[str]:
    """Validate payload against cadence-trace-v2 JSON Schema and strict zero-PII privacy rules."""

    schema = load_trace_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors = [
        f"{'.'.join(str(p) for p in err.path) or '<root>'}: {err.message}" for err in validator.iter_errors(payload)
    ]
    try:
        assert_trace_privacy_clean(payload)
    except (PrivacyViolationError, ValueError) as exc:
        errors.append(f"privacy_violation: {exc}")
    return errors
