"""Shared deterministic trace fixtures for CADENCE unit and property tests."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cadence.trace.types import CanonicalEvent, CanonicalTrace


def make_human_trace(trace_id: str = "h-0", task_id: str = "Shopping", seed: int = 0) -> CanonicalTrace:
    rng = np.random.default_rng(seed)
    events: list[CanonicalEvent] = []
    t = 0.0
    seq = 0
    x, y = 160.0, 140.0
    for step in range(5):
        tx = float(rng.uniform(180.0, 1080.0))
        ty = float(rng.uniform(120.0, 680.0))
        for k in range(1, 9):
            frac = k / 8.0
            ease = 1.0 - (1.0 - frac) ** 2.2
            nx = x + (tx - x) * ease + float(rng.normal(0.0, 3.0 * (1.0 - frac)))
            ny = y + (ty - y) * ease + float(rng.normal(0.0, 3.0 * (1.0 - frac)))
            t += float(rng.uniform(22.0, 48.0))
            seq += 1
            events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointermove", x=nx, y=ny, dx=nx - x, dy=ny - y))
            x, y = nx, ny
        # Hover verification micro-dwell
        t += float(rng.uniform(95.0, 210.0))
        seq += 1
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerdown", x=tx, y=ty, button=0))
        t += float(rng.uniform(55.0, 110.0))
        seq += 1
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerup", x=tx, y=ty, button=0))
        t += 4.0
        seq += 1
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="click", x=tx, y=ty, button=0))
        if step % 2 == 1:
            for ch_idx in range(4):
                t += float(rng.uniform(65.0, 145.0))
                hold = float(rng.uniform(60.0, 130.0))
                seq += 1
                events.append(
                    CanonicalEvent(
                        seq=seq,
                        t_ms=t,
                        event_type="keydown",
                        key_class="correction" if ch_idx == 2 else "alnum",
                        hold_ms=hold,
                    )
                )
                seq += 1
                events.append(CanonicalEvent(seq=seq, t_ms=t + hold * 0.7, event_type="keyup", key_class="alnum"))
        else:
            t += float(rng.uniform(80.0, 180.0))
            seq += 1
            events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="scroll", scroll_y=240.0, scroll_pct=35.0))

    return CanonicalTrace(
        trace_id=trace_id,
        events=events,
        viewport_w=1280.0,
        viewport_h=800.0,
        actor_type="human",
        actor_family="Human",
        task_id=task_id,
        participant_group=f"p-{seed}",
    )


def make_agent_trace(
    trace_id: str = "a-0",
    task_id: str = "Shopping",
    family: str = "CUA-Bot",
    seed: int = 100,
    bspline: bool = False,
) -> CanonicalTrace:
    rng = np.random.default_rng(seed)
    events: list[CanonicalEvent] = []
    t = 0.0
    seq = 0
    x, y = 640.0, 400.0
    for step in range(5):
        # Multi-second LLM planning stall
        t += float(rng.uniform(1400.0, 2900.0))
        tx = float(math.floor(rng.uniform(200.0, 1000.0)))
        ty = float(math.floor(rng.uniform(150.0, 650.0)))
        if bspline:
            for k in range(1, 7):
                u = k / 6.0
                s_u = 10 * u**3 - 15 * u**4 + 6 * u**5
                nx = x + (tx - x) * s_u
                ny = y + (ty - y) * s_u
                t += 28.0
                seq += 1
                events.append(
                    CanonicalEvent(seq=seq, t_ms=t, event_type="pointermove", x=nx, y=ny, dx=nx - x, dy=ny - y)
                )
                x, y = nx, ny
        seq += 1
        t += 6.0
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerdown", x=tx, y=ty, button=0))
        seq += 1
        t += 3.0
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerup", x=tx, y=ty, button=0))
        seq += 1
        t += 1.0
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="click", x=tx, y=ty, button=0))
        x, y = tx, ty
        if step == 2:
            for _ in range(5):
                t += 12.0
                seq += 1
                events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="keydown", key_class="alnum", hold_ms=2.0))
                seq += 1
                events.append(CanonicalEvent(seq=seq, t_ms=t + 2.0, event_type="input"))
    return CanonicalTrace(
        trace_id=trace_id,
        events=events,
        viewport_w=1280.0,
        viewport_h=800.0,
        actor_type="agent",
        actor_family=family,
        task_id=task_id,
        participant_group=f"ag-{seed}",
    )


@pytest.fixture
def balanced_trace_corpus() -> tuple[list[CanonicalTrace], np.ndarray]:
    tasks = ("Shopping", "Flight-booking", "Forums")
    traces: list[CanonicalTrace] = []
    labels: list[int] = []
    for i in range(18):
        traces.append(make_human_trace(f"h-{i}", task_id=tasks[i % 3], seed=i))
        labels.append(0)
    for i in range(18):
        traces.append(make_agent_trace(f"a-{i}", task_id=tasks[i % 3], seed=200 + i))
        labels.append(1)
    return traces, np.array(labels, dtype=np.int64)
