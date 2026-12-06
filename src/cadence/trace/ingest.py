"""Multi-source privacy-safe trace ingestion into CanonicalTrace."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .privacy import parse_structural_dom_target, sanitize_key_semantics, sanitize_origin_epoch
from .types import CanonicalEvent, CanonicalTrace


def _finite(val: object, default: float = 0.0) -> float:
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _opt_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        out = float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _as_map(val: object) -> Mapping[str, Any]:
    if isinstance(val, Mapping):
        return val
    return {}


def normalize_trace(
    payload: Mapping[str, Any],
    *,
    source_dataset: str = "cadence",
) -> CanonicalTrace:
    """Ingest cadence-trace-v2, cui-trace-v2, KnownActions, or raw event payloads into CanonicalTrace."""

    if "dom_trace" in payload or "dom_events_json" in payload:
        return ingest_known_actions_episode(payload, source_dataset=source_dataset)
    if "behavioral_data" in payload:
        src_map = _as_map(payload.get("source"))
        family = str(src_map.get("class_label") or "unknown")
        return ingest_fp_agent_trial(family, payload, source_dataset=source_dataset)

    metadata = _as_map(payload.get("metadata"))
    raw_events = payload.get("events")
    if not isinstance(raw_events, Sequence) or isinstance(raw_events, (str, bytes)):
        raw_events = []

    events: list[CanonicalEvent] = []
    prev_x: float | None = None
    prev_y: float | None = None
    last_t = 0.0
    viewport_w = 1280.0
    viewport_h = 800.0

    for idx, raw in enumerate(raw_events, start=1):
        if not isinstance(raw, Mapping):
            continue
        t_raw = _finite(raw.get("t_session_ms", raw.get("monotonic_ms", raw.get("t_ms", 0.0))))
        t_ms = max(last_t, t_raw)
        last_t = t_ms

        vp = _as_map(raw.get("viewport"))
        if vp:
            vw = _opt_float(vp.get("width", vp.get("w")))
            vh = _opt_float(vp.get("height", vp.get("h")))
            if vw and vw > 0:
                viewport_w = vw
            if vh and vh > 0:
                viewport_h = vh

        ev_type = str(raw.get("type") or raw.get("event_type") or "unknown").lower()
        ptr = _as_map(raw.get("pointer"))
        x = _opt_float(ptr.get("client_x", ptr.get("x", raw.get("x"))))
        y = _opt_float(ptr.get("client_y", ptr.get("y", raw.get("y"))))
        dx = (x - prev_x) if (x is not None and prev_x is not None) else 0.0
        dy = (y - prev_y) if (y is not None and prev_y is not None) else 0.0
        if x is not None and y is not None:
            prev_x, prev_y = x, y

        whl = _as_map(raw.get("wheel"))
        scr = _as_map(raw.get("scroll"))
        scroll_x = _finite(whl.get("delta_x", scr.get("scroll_x", raw.get("scroll_x", 0.0))))
        scroll_y = _finite(whl.get("delta_y", scr.get("scroll_y", raw.get("scroll_y", 0.0))))
        scroll_pct = _opt_float(scr.get("pct", raw.get("scroll_pct")))

        kbd = _as_map(raw.get("keyboard"))
        key_class: str | None = None
        key_token: str | None = None
        if ev_type in {"keydown", "keyup"}:
            explicit_kc = kbd.get("key_class", raw.get("key_class"))
            key_class, key_token = sanitize_key_semantics(
                kbd.get("key", raw.get("key")),
                str(explicit_kc) if explicit_kc else None,
            )

        target = _as_map(raw.get("target"))
        selector_hint = target.get("selector_hint") or target.get("tag") or raw.get("selector")
        dom_depth, tag_role = parse_structural_dom_target(selector_hint)
        raw_dd = target.get("dom_depth", raw.get("dom_depth"))
        if isinstance(raw_dd, int) and raw_dd > 0:
            dom_depth = int(raw_dd)

        btn_raw = ptr.get("button")
        events.append(
            CanonicalEvent(
                seq=idx,
                t_ms=t_ms,
                event_type=ev_type,
                x=x,
                y=y,
                dx=dx,
                dy=dy,
                scroll_x=scroll_x,
                scroll_y=scroll_y,
                scroll_pct=scroll_pct,
                button=int(btn_raw) if isinstance(btn_raw, int) else None,
                key_class=key_class,
                key_token=key_token,
                hold_ms=_opt_float(kbd.get("hold_ms", raw.get("hold_ms"))),
                repeat=bool(kbd.get("repeat", raw.get("repeat", False))),
                dom_depth=dom_depth,
                tag_role=tag_role,
                is_link=(tag_role == "link" or bool(raw.get("is_link", False))),
                page_epoch=int(_finite(raw.get("document_epoch", raw.get("page_epoch", 1)), 1.0)),
            )
        )

    trace_id = str(metadata.get("session_id") or payload.get("trace_id") or "trace-0")
    actor_type = str(metadata.get("actor_type") or payload.get("actor_type") or "unknown")
    actor_family = str(metadata.get("agent_family") or payload.get("actor_family") or actor_type)
    task_id = str(metadata.get("task_id") or payload.get("task_id") or "unknown")
    domain_id = str(sanitize_origin_epoch(metadata.get("page_origin")) or payload.get("domain_id") or task_id)
    participant_group = str(metadata.get("participant_id") or payload.get("participant_group") or trace_id)
    switches = [int(v) for v in payload.get("ground_truth_switches", [])]
    step_labels = [int(v) for v in payload.get("step_actor_labels", [])]

    return CanonicalTrace(
        trace_id=trace_id,
        events=events,
        viewport_w=viewport_w,
        viewport_h=viewport_h,
        actor_type=actor_type,
        actor_family=actor_family,
        task_id=task_id,
        domain_id=domain_id,
        participant_group=participant_group,
        source_dataset=source_dataset,
        ground_truth_switches=switches,
        step_actor_labels=step_labels,
    )


def ingest_fp_agent_trial(
    family: str,
    trial: Mapping[str, Any],
    *,
    source_dataset: str = "fp_agent",
) -> CanonicalTrace:
    """Stream-convert an FP-Agent raw trial while preserving full sub-ms kinematics, rollover, paste & DOM depth."""

    source = _as_map(trial.get("source"))
    task_name = str(source.get("task_name") or "unknown")
    task_prefix = task_name.split()[0] if task_name else "unknown"
    trial_idx = int(_finite(source.get("trial_index"), 0.0))

    # Fix W3 from audit: trial_index is a per-(family, task) independent episode counter for agents;
    # only Human shares participant hash across tasks!
    if family == "Human":
        parts = task_name.split()
        ptoken = parts[1] if len(parts) >= 2 else f"human-{trial_idx}"
        participant_group = "human:" + hashlib.sha256(ptoken.encode("utf-8")).hexdigest()[:16]
        actor_type = "human"
    else:
        participant_group = (
            f"agent:{family}:{task_prefix}:{trial_idx}:"
            + hashlib.sha256(str(source.get("source_file", trial_idx)).encode("utf-8")).hexdigest()[:10]
        )
        actor_type = "agent"

    raw_frames: list[tuple[float, int, Sequence[Any], int]] = []
    order = 0
    page_epoch = 0
    last_page = ""
    flat_type_map = {
        "mousemove": "mm",
        "pointermove": "mm",
        "mousedown": "md",
        "pointerdown": "md",
        "mouseup": "mu",
        "pointerup": "mu",
        "click": "c",
    }
    for req in trial.get("behavioral_data", []):
        if not isinstance(req, Mapping):
            continue
        if "req_body" not in req and ("type" in req or "timestamp" in req):
            order += 1
            t_val = _finite(req.get("timestamp", req.get("t_ms", 0.0)), 0.0)
            ft = flat_type_map.get(str(req.get("type", "")).lower(), str(req.get("type", "")))
            sel = str(req.get("selector", "div"))
            if ft in {"md", "mu"}:
                synth_frame: Sequence[Any] = (
                    ft,
                    sel,
                    int(_finite(req.get("button", 0))),
                    req.get("x", 0.0),
                    req.get("y", 0.0),
                    t_val,
                )
            else:
                synth_frame = (ft, sel, req.get("x", 0.0), req.get("y", 0.0), t_val)
            raw_frames.append((t_val, order, synth_frame, 1))
            continue
        body_raw = req.get("req_body")
        body = json.loads(body_raw) if isinstance(body_raw, str) else body_raw
        if not isinstance(body, Mapping):
            continue
        src_page = sanitize_origin_epoch(body.get("sourcePage"))
        if src_page != last_page:
            page_epoch += 1
            last_page = src_page
        for frame in body.get("eventFrames", []):
            if isinstance(frame, Sequence) and len(frame) >= 2:
                order += 1
                t_val = _finite(frame[-1], 0.0)
                raw_frames.append((t_val, order, frame, max(1, page_epoch)))

    raw_frames.sort(key=lambda item: (item[0], item[1]))

    events: list[CanonicalEvent] = []
    prev_x: float | None = None
    prev_y: float | None = None
    down_times: dict[str, float] = {}
    last_t = 0.0

    for seq_idx, (t_raw, _ord, frame, epoch) in enumerate(raw_frames, start=1):
        t_ms = max(last_t, t_raw)
        last_t = t_ms
        kind = str(frame[0])
        selector = frame[1] if len(frame) >= 3 and isinstance(frame[1], str) else None
        dom_depth, tag_role = parse_structural_dom_target(selector)

        if kind == "mm" and len(frame) >= 4:
            x = _finite(frame[-3])
            y = _finite(frame[-2])
            dx = (x - prev_x) if prev_x is not None else 0.0
            dy = (y - prev_y) if prev_y is not None else 0.0
            prev_x, prev_y = x, y
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="pointermove",
                    x=x,
                    y=y,
                    dx=dx,
                    dy=dy,
                    dom_depth=dom_depth,
                    tag_role=tag_role,
                    is_link=(tag_role == "link"),
                    page_epoch=epoch,
                )
            )
        elif kind in {"md", "mu"} and len(frame) >= 5:
            btn = int(_finite(frame[-4], 0.0))
            x = _finite(frame[-3])
            y = _finite(frame[-2])
            dx = (x - prev_x) if prev_x is not None else 0.0
            dy = (y - prev_y) if prev_y is not None else 0.0
            prev_x, prev_y = x, y
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="pointerdown" if kind == "md" else "pointerup",
                    x=x,
                    y=y,
                    dx=dx,
                    dy=dy,
                    button=btn,
                    dom_depth=dom_depth,
                    tag_role=tag_role,
                    is_link=(tag_role == "link"),
                    page_epoch=epoch,
                )
            )
        elif kind == "c":
            cx_opt = _opt_float(frame[-3]) if len(frame) >= 4 else prev_x
            cy_opt = _opt_float(frame[-2]) if len(frame) >= 4 else prev_y
            dx = (cx_opt - prev_x) if (cx_opt is not None and prev_x is not None) else 0.0
            dy = (cy_opt - prev_y) if (cy_opt is not None and prev_y is not None) else 0.0
            if cx_opt is not None and cy_opt is not None:
                prev_x, prev_y = cx_opt, cy_opt
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="click",
                    x=cx_opt,
                    y=cy_opt,
                    dx=dx,
                    dy=dy,
                    dom_depth=dom_depth,
                    tag_role=tag_role,
                    is_link=(tag_role == "link"),
                    page_epoch=epoch,
                )
            )
        elif kind in {"kd", "ku"} and len(frame) >= 3:
            raw_key = frame[1] if len(frame) == 3 else frame[-3]
            repeat = False if len(frame) == 3 else bool(frame[-2])
            k_cls, k_tok = sanitize_key_semantics(raw_key)
            hold_ms: float | None = None
            if kind == "kd":
                if not repeat:
                    down_times[k_tok] = t_ms
            else:
                t_down = down_times.pop(k_tok, None)
                if t_down is not None and 0.0 <= (t_ms - t_down) <= 10_000.0:
                    hold_ms = t_ms - t_down
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="keydown" if kind == "kd" else "keyup",
                    key_class=k_cls,
                    key_token=k_tok,
                    hold_ms=hold_ms,
                    repeat=repeat,
                    dom_depth=dom_depth,
                    tag_role=tag_role,
                    page_epoch=epoch,
                )
            )
        elif kind == "sc":
            sy = _finite(frame[-3]) if len(frame) >= 4 else 0.0
            sx = _finite(frame[-2]) if len(frame) >= 5 else 0.0
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="scroll",
                    scroll_x=sx,
                    scroll_y=sy,
                    dom_depth=dom_depth,
                    tag_role=tag_role,
                    page_epoch=epoch,
                )
            )
        elif kind == "se":
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="scroll",
                    dom_depth=dom_depth,
                    tag_role=tag_role,
                    page_epoch=epoch,
                )
            )
        elif kind == "p":
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="paste",
                    dom_depth=dom_depth,
                    tag_role="form_control",
                    page_epoch=epoch,
                )
            )
        elif kind == "i":
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="input",
                    dom_depth=dom_depth,
                    tag_role="form_control",
                    page_epoch=epoch,
                )
            )
        elif kind == "ch":
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="change",
                    dom_depth=dom_depth,
                    tag_role="form_control",
                    page_epoch=epoch,
                )
            )

    trace_id = f"fp-{family}-{task_prefix}-{trial_idx}"
    return CanonicalTrace(
        trace_id=trace_id,
        events=events,
        viewport_w=1440.0,
        viewport_h=900.0,
        actor_type=actor_type,
        actor_family=family,
        task_id=task_prefix,
        domain_id=task_prefix.lower(),
        participant_group=participant_group,
        source_dataset=source_dataset,
    )


def ingest_known_actions_episode(
    row: Mapping[str, Any],
    *,
    source_dataset: str = "known_actions",
) -> CanonicalTrace:
    """Ingest a Known-By-Their-Actions episode (Parquet row or raw episode dict) into CanonicalTrace."""

    raw_dom_json = row.get("dom_events_json", row.get("events"))
    if isinstance(raw_dom_json, str):
        raw_events = json.loads(raw_dom_json)
    elif isinstance(raw_dom_json, Sequence):
        raw_events = raw_dom_json
    else:
        dom_trace = _as_map(row.get("dom_trace"))
        raw_events = dom_trace.get("events", [])

    events: list[CanonicalEvent] = []
    prev_x: float | None = None
    prev_y: float | None = None
    last_t = 0.0
    page_epoch = 1

    for seq_idx, ev in enumerate(raw_events, start=1):
        if not isinstance(ev, Mapping):
            continue
        t_raw = _finite(ev.get("t_episode", ev.get("t", ev.get("timestamp", 0.0))))
        t_ms = max(last_t, t_raw)
        last_t = t_ms

        raw_type = str(ev.get("type") or ev.get("event_type") or "unknown").lower()
        if raw_type in {"navigate", "navigation"}:
            page_epoch += 1
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="navigation",
                    page_epoch=page_epoch,
                )
            )
        elif raw_type == "beforeunload":
            pct = _opt_float(ev.get("pct", ev.get("scroll_pct")))
            sy = _finite(ev.get("scrollY", 0.0))
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="beforeunload",
                    scroll_y=sy,
                    scroll_pct=pct,
                    page_epoch=page_epoch,
                )
            )
        elif raw_type == "click":
            x = _opt_float(ev.get("x"))
            y = _opt_float(ev.get("y"))
            dx = (x - prev_x) if (x is not None and prev_x is not None) else 0.0
            dy = (y - prev_y) if (y is not None and prev_y is not None) else 0.0
            if x is not None and y is not None:
                prev_x, prev_y = x, y
            dom_depth, tag_role = parse_structural_dom_target(ev.get("target_tag"))
            is_link = bool(ev.get("href")) or bool(ev.get("is_link")) or tag_role == "link"
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="click",
                    x=x,
                    y=y,
                    dx=dx,
                    dy=dy,
                    dom_depth=max(1, dom_depth),
                    tag_role="link" if is_link else tag_role,
                    is_link=is_link,
                    page_epoch=page_epoch,
                )
            )
        elif raw_type == "scroll":
            sy = _finite(ev.get("scrollY", 0.0))
            pct = _opt_float(ev.get("pct", ev.get("scroll_pct")))
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="scroll",
                    scroll_y=sy,
                    scroll_pct=pct,
                    page_epoch=page_epoch,
                )
            )
        elif raw_type == "keydown":
            k_cls, k_tok = sanitize_key_semantics(ev.get("key"))
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="keydown",
                    key_class=k_cls,
                    key_token=k_tok,
                    tag_role="form_control",
                    page_epoch=page_epoch,
                )
            )
        elif raw_type == "focus":
            dom_depth, tag_role = parse_structural_dom_target(ev.get("target_tag"))
            events.append(
                CanonicalEvent(
                    seq=seq_idx,
                    t_ms=t_ms,
                    event_type="focusin",
                    dom_depth=max(1, dom_depth),
                    tag_role=tag_role,
                    page_epoch=page_epoch,
                )
            )

    meta = _as_map(row.get("meta"))
    agent_id = str(row.get("agent_id") or row.get("model") or meta.get("agent_id") or "unknown")
    ds_name = str(row.get("dataset_name") or meta.get("dataset") or "unknown")
    base_task = ds_name.rsplit("_", 1)[0] if "_" in ds_name else ds_name
    start_url = str(row.get("start_url") or meta.get("start_url") or "")
    domain_id = "wikipedia" if "wikipedia" in start_url else ("amazon" if "amazon" in start_url else base_task)
    ep_id = str(row.get("episode_id") or "ep-0")

    return CanonicalTrace(
        trace_id=f"ka-{agent_id}-{ds_name}-{ep_id}",
        events=events,
        viewport_w=1280.0,
        viewport_h=800.0,
        actor_type="agent",
        actor_family=agent_id,
        task_id=base_task,
        domain_id=domain_id,
        participant_group=f"{agent_id}:{ep_id}",
        source_dataset=source_dataset,
    )
