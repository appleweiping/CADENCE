"""Privacy & anti-leakage boundary verification for CADENCE traces."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from urllib.parse import urlsplit

FORBIDDEN_MODEL_INPUT_KEYS: frozenset[str] = frozenset(
    {
        "actor_id",
        "actor_label",
        "actor_type",
        "actor_family",
        "agent_family",
        "agent_id",
        "browser",
        "capture_adapter",
        "class_label",
        "dataset_name",
        "domain_id",
        "episode_id",
        "executor",
        "ground_truth",
        "is_trusted",
        "model_family",
        "os",
        "participant_code",
        "participant_group",
        "participant_id",
        "predicted_answer",
        "question",
        "record_ref",
        "session_id",
        "source_class",
        "source_dataset",
        "source_file",
        "start_url",
        "task_group",
        "task_id",
        "task_name",
        "trial_index",
        "url",
        "visitorId",
        "website_version",
    }
)

STRUCTURAL_CONTROL_KEYS: frozenset[str] = frozenset(
    {
        "Enter",
        "Tab",
        "Escape",
        "Backspace",
        "Delete",
        "ArrowUp",
        "ArrowDown",
        "ArrowLeft",
        "ArrowRight",
        "Home",
        "End",
        "PageUp",
        "PageDown",
        "Shift",
        "Control",
        "Alt",
        "Meta",
    }
)

_CSS_DEPTH_SPLIT_RE = re.compile(r"\s*>\s*")
_TAG_PREFIX_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9-]*")


def sanitize_key_semantics(raw_key: object | None, explicit_class: str | None = None) -> tuple[str, str]:
    """Map raw key metadata into privacy-safe (key_class, ephemeral_pairing_token) without storing content."""

    if explicit_class == "correction":
        return "correction", "tok:correction"
    if raw_key is None:
        return explicit_class or "unknown", f"tok:{explicit_class or 'unknown'}"

    key_str = str(raw_key)
    if key_str == "<redacted>":
        return "redacted", "tok:redacted"
    if key_str in {"Backspace", "Delete"}:
        return "correction", "tok:correction"
    if key_str in {"Enter", "Tab", "Escape"}:
        return "navigation_key", f"tok:{key_str.lower()}"
    if key_str.startswith("Arrow") or key_str in {"Home", "End", "PageUp", "PageDown"}:
        return "cursor_key", "tok:cursor"
    if key_str in {"Shift", "Control", "Alt", "Meta", "CapsLock"}:
        return "modifier", f"tok:mod:{key_str.lower()}"
    if key_str in {" ", "Space", "Spacebar"}:
        return "whitespace", "tok:ws"

    # Ephemeral salted digest allows down-up pairing within a trace while never retaining printable text.
    digest = hashlib.blake2s(key_str.encode("utf-8", "replace"), digest_size=6).hexdigest()
    if len(key_str) == 1 and key_str.isdigit():
        return "digit", f"tok:d:{digest}"
    if len(key_str) == 1 and key_str.isalpha():
        return "letter", f"tok:l:{digest}"
    if key_str == "char":
        return "letter", "tok:char"
    return explicit_class or "symbol", f"tok:s:{digest}"


def parse_structural_dom_target(selector_or_tag: object | None) -> tuple[int, str]:
    """Extract only privacy-safe DOM nesting depth and coarse semantic tag role from a selector/tag."""

    if not selector_or_tag:
        return 0, "generic"
    raw = str(selector_or_tag).strip()
    if not raw or raw == "document" or raw == "window":
        return 0, "document"
    parts = _CSS_DEPTH_SPLIT_RE.split(raw)
    depth = len(parts)
    leaf = parts[-1].strip()
    match = _TAG_PREFIX_RE.match(leaf)
    tag = match.group(0).lower() if match else "generic"
    if tag in {"input", "textarea", "select", "option"}:
        role = "form_control"
    elif tag in {"button", "summary"}:
        role = "button"
    elif tag in {"a", "nav"}:
        role = "link"
    elif tag in {"p", "article", "section", "main", "div", "span", "li", "td", "th"}:
        role = "content"
    else:
        role = "generic"
    return min(depth, 32), role


def sanitize_origin_epoch(url: object | None) -> str:
    """Strip scheme queries, fragments, and user tokens, keeping only coarse structural path depth."""

    if not url:
        return ""
    parsed = urlsplit(str(url))
    if not parsed.netloc and not parsed.path:
        return ""
    segments = [seg for seg in parsed.path.split("/") if seg]
    return f"{parsed.netloc.lower()}/d{len(segments)}"


class PrivacyViolationError(ValueError):
    """Raised when a trace payload contains raw PII, unredacted text, cookies, or unsanitized URLs."""


FORBIDDEN_PAYLOAD_PII_KEYS: frozenset[str] = frozenset(
    {
        "typed_text",
        "raw_text",
        "input_value",
        "password",
        "cookie",
        "cookies",
        "clipboard_text",
        "auth_token",
        "authorization",
        "dom_html",
        "innerhtml",
        "outerhtml",
    }
)


def coarsen_key_class(raw_key: object | None) -> str:
    """Coarsen a raw keyboard key into a zero-PII structural category."""

    if raw_key is None:
        return "unknown"
    key_str = str(raw_key)
    if key_str in {"Backspace", "Delete"}:
        return "correction"
    if key_str.startswith("Arrow") or key_str in {"Home", "End", "PageUp", "PageDown"}:
        return "cursor_key"
    if key_str in {"Enter", "Tab", "Escape"}:
        return "navigation_key"
    if key_str in {"Shift", "Control", "Alt", "Meta", "CapsLock"}:
        return "modifier"
    if key_str in {" ", "Space", "Spacebar"}:
        return "whitespace"
    if key_str == "char" or (len(key_str) == 1 and key_str.isalnum()):
        return "alnum"
    return "punctuation"


def _walk_privacy(node: object, path: str = "<root>") -> None:
    if isinstance(node, Mapping):
        for k_raw, val in node.items():
            k = str(k_raw)
            k_low = k.lower()
            cur = f"{path}.{k}"
            if k_low in FORBIDDEN_PAYLOAD_PII_KEYS:
                raise PrivacyViolationError(f"Forbidden PII field at {cur}")
            if k_low in {"url", "page_url", "href", "start_url", "page_origin"} and isinstance(val, str) and val:
                parsed = urlsplit(val)
                if parsed.query or parsed.fragment or parsed.username or parsed.password:
                    raise PrivacyViolationError(f"Unsanitized URL query/fragment/credentials at {cur}")
            _walk_privacy(val, cur)
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            _walk_privacy(item, f"{path}[{idx}]")


def assert_privacy_clean(payload: Mapping[str, object]) -> None:
    """Verify that a serialized trace payload contains zero raw text, cookies, or query/credential URLs."""

    _walk_privacy(payload)


assert_trace_privacy_clean = assert_privacy_clean


def assert_no_leakage_keys(feature_mapping: Mapping[str, object]) -> None:
    """Fail closed if any audit/identity key appears in a model input mapping."""

    leaked = FORBIDDEN_MODEL_INPUT_KEYS.intersection(feature_mapping.keys())
    if leaked:
        joined = ", ".join(sorted(leaked))
        raise ValueError(f"Leakage guard tripped on forbidden feature key(s): {joined}")
