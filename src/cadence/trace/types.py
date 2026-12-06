"""Canonical zero-PII UI interaction trace and Elementary Interaction Unit (EIU) types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

EIUKind = Literal[
    "ballistic_seek",
    "corrective_glide",
    "hover_verify",
    "dwell_commit",
    "instant_teleport",
    "keystroke_flow",
    "keystroke_rollover",
    "edit_backtrack",
    "programmatic_fill",
    "scroll_scan",
    "focus_switch",
    "planner_stall",
]

EIU_VOCAB: tuple[EIUKind, ...] = (
    "ballistic_seek",
    "corrective_glide",
    "hover_verify",
    "dwell_commit",
    "instant_teleport",
    "keystroke_flow",
    "keystroke_rollover",
    "edit_backtrack",
    "programmatic_fill",
    "scroll_scan",
    "focus_switch",
    "planner_stall",
)

EIU_INDEX: dict[str, int] = {kind: idx for idx, kind in enumerate(EIU_VOCAB)}

RAW_EVENT_KINDS: tuple[str, ...] = (
    "pointermove",
    "pointerdown",
    "pointerup",
    "click",
    "dblclick",
    "contextmenu",
    "wheel",
    "scroll",
    "keydown",
    "keyup",
    "input",
    "paste",
    "change",
    "focusin",
    "focusout",
    "navigation",
    "beforeunload",
)


@dataclass(frozen=True, slots=True)
class CanonicalEvent:
    """Privacy-reduced, adapter-agnostic interaction event on a monotonic timeline."""

    seq: int
    t_ms: float
    event_type: str
    x: float | None = None
    y: float | None = None
    dx: float = 0.0
    dy: float = 0.0
    scroll_x: float = 0.0
    scroll_y: float = 0.0
    scroll_pct: float | None = None
    button: int | None = None
    key_class: str | None = None
    key_token: str | None = None
    hold_ms: float | None = None
    repeat: bool = False
    dom_depth: int = 0
    tag_role: str = "generic"
    is_link: bool = False
    page_epoch: int = 1


@dataclass(frozen=True, slots=True)
class ElementaryInteractionUnit:
    """Cognitively grounded Elementary Interaction Unit (EIU) segmented from raw DOM/OS events."""

    index: int
    kind: EIUKind
    t_start_ms: float
    t_end_ms: float
    gap_before_ms: float
    duration_ms: float
    path_px: float
    displacement_px: float
    straightness: float
    peak_speed_px_s: float
    mean_speed_px_s: float
    jerk_rms: float
    turning_entropy: float
    rollover_ratio: float
    scroll_magnitude: float
    dom_depth: int
    page_epoch: int
    raw_event_count: int
    x_end: float = 0.0
    y_end: float = 0.0


@dataclass(slots=True)
class CanonicalTrace:
    """Normalized episode container keeping audit metadata strictly isolated from model inputs."""

    trace_id: str
    events: list[CanonicalEvent]
    viewport_w: float = 1280.0
    viewport_h: float = 800.0
    # Audit-only fields — never passed to feature extractors or neural encoders
    actor_type: str = "unknown"
    actor_family: str = "unknown"
    task_id: str = "unknown"
    domain_id: str = "unknown"
    participant_group: str = "unknown"
    source_dataset: str = "unknown"
    ground_truth_switches: list[int] = field(default_factory=list)
    step_actor_labels: list[int] = field(default_factory=list)

    @property
    def duration_ms(self) -> float:
        if len(self.events) < 2:
            return 0.0
        return max(0.0, self.events[-1].t_ms - self.events[0].t_ms)
