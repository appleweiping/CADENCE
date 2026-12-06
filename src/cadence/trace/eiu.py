"""Synchronous DOM-Cascade Deduplicator & 12-Type Elementary Interaction Unit (EIU) Segmenter."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from .types import CanonicalTrace, EIUKind, ElementaryInteractionUnit


def _turning_entropy(pts: Sequence[tuple[float, float, float]]) -> float:
    """Normalized 8-bin Shannon entropy over fixed angular vocabulary (fixes audit flaw W6)."""

    angles: list[float] = []
    for i in range(1, len(pts)):
        dx = pts[i][1] - pts[i - 1][1]
        dy = pts[i][2] - pts[i - 1][2]
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            angles.append(math.atan2(dy, dx))
    if len(angles) < 2:
        return 0.0
    bins: list[int] = []
    for i in range(1, len(angles)):
        delta = (angles[i] - angles[i - 1] + math.pi) % (2.0 * math.pi) - math.pi
        b = min(7, max(0, int((delta + math.pi) / (2.0 * math.pi) * 8.0)))
        bins.append(b)
    counts = Counter(bins)
    total = len(bins)
    ent = -sum((c / total) * math.log2(c / total) for c in counts.values())
    return ent / 3.0  # Fixed log2(8) = 3.0 denominator


def _jerk_rms(pts: Sequence[tuple[float, float, float]]) -> float:
    """Root-mean-square normalized jerk along a sub-goal pointer stroke."""

    if len(pts) < 4:
        return 0.0
    vels: list[tuple[float, float, float]] = []
    for i in range(1, len(pts)):
        dt_s = max(1e-3, (pts[i][0] - pts[i - 1][0]) / 1000.0)
        vx = (pts[i][1] - pts[i - 1][1]) / dt_s
        vy = (pts[i][2] - pts[i - 1][2]) / dt_s
        vels.append((0.5 * (pts[i][0] + pts[i - 1][0]), vx, vy))
    accs: list[tuple[float, float, float]] = []
    for i in range(1, len(vels)):
        dt_s = max(1e-3, (vels[i][0] - vels[i - 1][0]) / 1000.0)
        ax = (vels[i][1] - vels[i - 1][1]) / dt_s
        ay = (vels[i][2] - vels[i - 1][2]) / dt_s
        accs.append((0.5 * (vels[i][0] + vels[i - 1][0]), ax, ay))
    jerks_sq: list[float] = []
    for i in range(1, len(accs)):
        dt_s = max(1e-3, (accs[i][0] - accs[i - 1][0]) / 1000.0)
        jx = (accs[i][1] - accs[i - 1][1]) / dt_s
        jy = (accs[i][2] - accs[i - 1][2]) / dt_s
        jerks_sq.append(math.log1p(math.hypot(jx, jy)) ** 2)
    return math.sqrt(sum(jerks_sq) / len(jerks_sq)) if jerks_sq else 0.0


def segment_elementary_units(
    trace: CanonicalTrace,
    *,
    pause_stall_ms: float = 1200.0,
    stroke_break_ms: float = 260.0,
) -> list[ElementaryInteractionUnit]:
    """Segment a raw CanonicalTrace into cognitively meaningful, cascade-clean EIUs.

    Resolves audit flaws W4 and W5:
    - Collapses synchronous DOM dispatch cascades (pointerdown+focusin+pointerup+click,
      keydown+beforeinput+input+keyup) so artificial 0-1ms browser dispatch latencies never
      pollute inter-action timing.
    - Computes pointer straightness, speed, turning entropy, and jerk per pause-bounded stroke
      rather than across the entire multi-minute session.
    - Explicitly distinguishes human keystroke rollover bursts (DOWN-DOWN-UP-UP) from mechanical
      non-overlapping typing and programmatic paste/change fills.
    """

    evs = trace.events
    if not evs:
        return []

    units: list[ElementaryInteractionUnit] = []
    n = len(evs)
    pos_dts = sorted(evs[k].t_ms - evs[k - 1].t_ms for k in range(1, n) if (evs[k].t_ms - evs[k - 1].t_ms) > 1.0)
    med_dt = pos_dts[len(pos_dts) // 2] if pos_dts else 0.0
    eff_stall_ms = max(pause_stall_ms, 2.35 * med_dt)
    i = 0
    last_unit_end = evs[0].t_ms
    last_x = evs[0].x or 0.0
    last_y = evs[0].y or 0.0

    def _emit(
        kind: EIUKind,
        t0: float,
        t1: float,
        gap: float,
        path_px: float = 0.0,
        disp_px: float = 0.0,
        straight: float = 0.0,
        peak_v: float = 0.0,
        mean_v: float = 0.0,
        jerk: float = 0.0,
        turn_ent: float = 0.0,
        rollover: float = 0.0,
        scroll_mag: float = 0.0,
        dom_depth: int = 0,
        epoch: int = 1,
        raw_cnt: int = 1,
        xe: float = 0.0,
        ye: float = 0.0,
    ) -> None:
        units.append(
            ElementaryInteractionUnit(
                index=len(units),
                kind=kind,
                t_start_ms=t0,
                t_end_ms=max(t0, t1),
                gap_before_ms=max(0.0, gap),
                duration_ms=max(0.0, t1 - t0),
                path_px=path_px,
                displacement_px=disp_px,
                straightness=min(1.0, max(0.0, straight)),
                peak_speed_px_s=peak_v,
                mean_speed_px_s=mean_v,
                jerk_rms=jerk,
                turning_entropy=turn_ent,
                rollover_ratio=min(1.0, max(0.0, rollover)),
                scroll_magnitude=scroll_mag,
                dom_depth=dom_depth,
                page_epoch=epoch,
                raw_event_count=raw_cnt,
                x_end=xe,
                y_end=ye,
            )
        )

    while i < n:
        ev = evs[i]
        gap = max(0.0, ev.t_ms - last_unit_end)

        # Insert explicit cognitive/planner stall unit when a macro pause occurs before an action
        if units and gap >= eff_stall_ms:
            _emit(
                "planner_stall",
                t0=last_unit_end,
                t1=ev.t_ms,
                gap=0.0,
                dom_depth=ev.dom_depth,
                epoch=ev.page_epoch,
                raw_cnt=0,
                xe=last_x,
                ye=last_y,
            )
            last_unit_end = ev.t_ms
            gap = 0.0

        # 1. Pointer movement stroke
        if ev.event_type == "pointermove":
            pts: list[tuple[float, float, float]] = []
            j = i
            while j < n and evs[j].event_type == "pointermove":
                if j > i and (evs[j].t_ms - evs[j - 1].t_ms) > stroke_break_ms:
                    break
                ev_x = evs[j].x
                ev_y = evs[j].y
                px = ev_x if ev_x is not None else last_x
                py = ev_y if ev_y is not None else last_y
                pts.append((evs[j].t_ms, px, py))
                j += 1

            t0 = pts[0][0]
            t1 = pts[-1][0]
            dur_s = max(1e-3, (t1 - t0) / 1000.0)
            seg_dists = [math.hypot(pts[k][1] - pts[k - 1][1], pts[k][2] - pts[k - 1][2]) for k in range(1, len(pts))]
            path_px = sum(seg_dists)
            disp_px = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
            straight = (disp_px / path_px) if path_px > 1e-6 else 1.0
            step_speeds = [
                seg_dists[k - 1] / max(1e-3, (pts[k][0] - pts[k - 1][0]) / 1000.0) for k in range(1, len(pts))
            ]
            peak_v = max(step_speeds) if step_speeds else 0.0
            mean_v = (path_px / dur_s) if len(pts) > 1 else 0.0
            turn_ent = _turning_entropy(pts)
            jerk = _jerk_rms(pts)

            # Classify stroke into ballistic seek, micro-hover verify, or corrective glide
            if path_px < 24.0 and (t1 - t0) >= 80.0:
                kind: EIUKind = "hover_verify"
            elif disp_px >= 90.0 and straight >= 0.82:
                kind = "ballistic_seek"
            else:
                kind = "corrective_glide"

            last_x, last_y = pts[-1][1], pts[-1][2]
            _emit(
                kind,
                t0,
                t1,
                gap,
                path_px=path_px,
                disp_px=disp_px,
                straight=straight,
                peak_v=peak_v,
                mean_v=mean_v,
                jerk=jerk,
                turn_ent=turn_ent,
                dom_depth=evs[j - 1].dom_depth,
                epoch=evs[j - 1].page_epoch,
                raw_cnt=(j - i),
                xe=last_x,
                ye=last_y,
            )
            last_unit_end = t1
            i = j
            continue

        # 2. Click / pointerdown-pointerup commit cascade (absorbs synchronous focusin/pointerup/click)
        if ev.event_type in {"pointerdown", "click", "dblclick", "contextmenu"}:
            t0 = ev.t_ms
            t1 = ev.t_ms
            cx = ev.x if ev.x is not None else last_x
            cy = ev.y if ev.y is not None else last_y
            jump_dist = math.hypot(cx - last_x, cy - last_y)
            had_recent_move = bool(
                units
                and units[-1].kind in {"ballistic_seek", "corrective_glide", "hover_verify"}
                and (t0 - units[-1].t_end_ms) <= 350.0
            )
            j = i + 1
            while (
                j < n
                and (evs[j].t_ms - t0) <= 320.0
                and evs[j].event_type in {"focusin", "pointerup", "click", "pointermove"}
            ):
                jx = evs[j].x
                jy = evs[j].y
                if evs[j].event_type == "pointermove":
                    mx = jx if jx is not None else cx
                    my = jy if jy is not None else cy
                    if math.hypot(mx - cx, my - cy) > 8.0:
                        break
                t1 = max(t1, evs[j].t_ms)
                if jx is not None and jy is not None:
                    cx, cy = jx, jy
                j += 1

            dwell = t1 - t0
            is_teleport = (not had_recent_move and jump_dist > 36.0) or (
                dwell < 1.5 and ev.event_type == "pointerdown" and j == i + 1
            )
            ckind: EIUKind = "instant_teleport" if is_teleport else "dwell_commit"
            last_x, last_y = cx, cy
            _emit(
                ckind,
                t0,
                t1,
                gap,
                path_px=jump_dist,
                disp_px=jump_dist,
                straight=1.0 if jump_dist > 0 else 0.0,
                dom_depth=ev.dom_depth,
                epoch=ev.page_epoch,
                raw_cnt=(j - i),
                xe=last_x,
                ye=last_y,
            )
            last_unit_end = t1
            i = j
            continue

        # 3. Programmatic paste / direct DOM input/change without physical keydown
        if ev.event_type in {"paste", "input", "change"}:
            t0 = ev.t_ms
            t1 = ev.t_ms
            j = i + 1
            while j < n and evs[j].event_type in {"paste", "input", "change"} and (evs[j].t_ms - t1) <= 150.0:
                t1 = evs[j].t_ms
                j += 1
            _emit(
                "programmatic_fill",
                t0,
                t1,
                gap,
                dom_depth=ev.dom_depth,
                epoch=ev.page_epoch,
                raw_cnt=(j - i),
                xe=last_x,
                ye=last_y,
            )
            last_unit_end = t1
            i = j
            continue

        # 4. Keyboard typing / rollover / edit backtrack burst (absorbs synchronous input/keyup cascades)
        if ev.event_type in {"keydown", "keyup"}:
            t0 = ev.t_ms
            t1 = ev.t_ms
            j = i
            active_keys: set[str] = set()
            keydown_count = 0
            rollover_events = 0
            correction_count = 0
            holds: list[float] = []

            while j < n and evs[j].event_type in {"keydown", "keyup", "input", "change"}:
                if j > i and (evs[j].t_ms - t1) > 650.0:
                    break
                cur = evs[j]
                t1 = max(t1, cur.t_ms)
                if cur.event_type == "keydown":
                    keydown_count += 1
                    tok = cur.key_token or f"k{j}"
                    if active_keys and tok not in active_keys:
                        rollover_events += 1
                    active_keys.add(tok)
                    if cur.key_class == "correction":
                        correction_count += 1
                elif cur.event_type == "keyup":
                    tok = cur.key_token or ""
                    active_keys.discard(tok)
                    if cur.hold_ms is not None:
                        holds.append(cur.hold_ms)
                j += 1

            roll_ratio = rollover_events / max(1, keydown_count)
            corr_ratio = correction_count / max(1, keydown_count)
            if corr_ratio >= 0.25 and correction_count >= 1:
                kkind: EIUKind = "edit_backtrack"
            elif roll_ratio >= 0.12 or (holds and (max(holds) - min(holds)) > 35.0 and len(holds) >= 3):
                kkind = "keystroke_rollover"
            else:
                kkind = "keystroke_flow"

            _emit(
                kkind,
                t0,
                t1,
                gap,
                rollover=roll_ratio,
                mean_v=(keydown_count / max(1e-3, (t1 - t0) / 1000.0)) if t1 > t0 else 0.0,
                dom_depth=ev.dom_depth,
                epoch=ev.page_epoch,
                raw_cnt=(j - i),
                xe=last_x,
                ye=last_y,
            )
            last_unit_end = t1
            i = j
            continue

        # 5. Scroll / wheel scan burst
        if ev.event_type in {"scroll", "wheel"}:
            t0 = ev.t_ms
            t1 = ev.t_ms
            j = i
            total_mag = 0.0
            prev_pct = ev.scroll_pct
            lateral_drift = 0.0
            while j < n and evs[j].event_type in {"scroll", "wheel"}:
                if j > i and (evs[j].t_ms - t1) > 450.0:
                    break
                cur = evs[j]
                t1 = max(t1, cur.t_ms)
                step_mag = math.hypot(cur.scroll_x, cur.scroll_y)
                if step_mag == 0.0 and cur.scroll_pct is not None and prev_pct is not None:
                    step_mag = abs(cur.scroll_pct - prev_pct) * 10.0
                if cur.scroll_pct is not None:
                    prev_pct = cur.scroll_pct
                total_mag += step_mag
                lateral_drift += abs(cur.scroll_x)
                j += 1
            _emit(
                "scroll_scan",
                t0,
                t1,
                gap,
                scroll_mag=total_mag,
                straight=(1.0 / (1.0 + lateral_drift)) if total_mag > 0 else 1.0,
                dom_depth=ev.dom_depth,
                epoch=ev.page_epoch,
                raw_cnt=(j - i),
                xe=last_x,
                ye=last_y,
            )
            last_unit_end = t1
            i = j
            continue

        # 6. Navigation / focus / lifecycle switch
        _emit(
            "focus_switch",
            ev.t_ms,
            ev.t_ms,
            gap,
            dom_depth=ev.dom_depth,
            epoch=ev.page_epoch,
            raw_cnt=1,
            xe=last_x,
            ye=last_y,
        )
        last_unit_end = ev.t_ms
        i += 1

    return units
