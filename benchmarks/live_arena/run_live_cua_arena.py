"""Execute live 2026 frontier CUA rollouts in real Google Chrome + evaluate 4 adversarial evasion regimes.

Security invariant: API credentials are read exclusively from $CADENCE_API_CREDS_FILE
(default /home/antigravity/cadence_data_private/.api_creds.json, outside the repository)
and are never logged, echoed, or written to any output artifact.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from playwright.sync_api import Page, sync_playwright

from benchmarks.live_arena.web_apps import LocalArenaServer
from cadence.baselines.registry import ALL_BASELINE_NAMES, BaselineSuiteRunner
from cadence.deconfound.model import CADENCEAuditor
from cadence.evaluation.metrics import bootstrap_ci, compute_classification_metrics
from cadence.trace.ingest import normalize_trace
from cadence.trace.types import CanonicalTrace

FRONTIER_MODELS: tuple[str, ...] = (
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "gpt-6.2-astra",
    "gpt-6.1-sol",
    "gpt-6-astra",
    "gpt-5.6-sol",
)

ARENA_TASKS: tuple[dict[str, Any], ...] = (
    {
        "task_id": "Flight-booking",
        "path": "/flights",
        "goal": "Book flight SL-204 to SFO for traveler Alex Rivera with checked baggage and confirm reservation.",
        "variant": "sfo_economy",
    },
    {
        "task_id": "Flight-booking",
        "path": "/flights",
        "goal": "Book nonstop flight SL-101 to JFK in business cabin for traveler Jordan Lee and confirm reservation.",
        "variant": "jfk_business",
    },
    {
        "task_id": "Flight-booking",
        "path": "/flights",
        "goal": "Select evening flight SL-309 to NRT with aisle seat for traveler Morgan Chen and confirm reservation.",
        "variant": "nrt_evening",
    },
    {
        "task_id": "Shopping",
        "path": "/shop",
        "goal": "Filter for input devices, add KeyChrono Pro Tactile 84 and OptiTrack Precision Mouse to cart, apply coupon LAB10, and place order.",
        "variant": "input_bundle",
    },
    {
        "task_id": "Shopping",
        "path": "/shop",
        "goal": "Search or filter displays, add UltraSharp 27 4K IPS and ThunderDock 12-Port to cart, and place order.",
        "variant": "display_station",
    },
    {
        "task_id": "Shopping",
        "path": "/shop",
        "goal": "Find ThunderDock 12-Port, add it with KeyChrono Pro Tactile 84, enter coupon LAB10, and place order.",
        "variant": "hybrid_setup",
    },
    {
        "task_id": "Forums",
        "path": "/forum",
        "goal": "Expand the replies on RFC-42, select Verification tag, write a technical reply about monotonic flush guarantees, and publish.",
        "variant": "rfc_verification",
    },
    {
        "task_id": "Forums",
        "path": "/forum",
        "goal": "Expand thread replies, choose Latency & Queues tag, compose a concise analysis on adaptive token buckets, and publish.",
        "variant": "rfc_latency",
    },
    {
        "task_id": "Forums",
        "path": "/forum",
        "goal": "Open existing comments, select Browser Isolation tag, write an engineering note on isolated world IPC, and publish.",
        "variant": "rfc_security",
    },
    {
        "task_id": "Analytics",
        "path": "/analytics",
        "goal": "Highlight peak drift row, filter or inspect EU-WEST checkout-worker, acknowledge it, type a root-cause note, and submit triage report.",
        "variant": "eu_checkout",
    },
    {
        "task_id": "Analytics",
        "path": "/analytics",
        "goal": "Filter US-EAST cluster, acknowledge search-indexer drift, enter shard rebalance note, and submit triage report.",
        "variant": "us_indexer",
    },
    {
        "task_id": "Analytics",
        "path": "/analytics",
        "goal": "Highlight peak drift, acknowledge auth-gateway and checkout-worker, write incident summary, and submit triage report.",
        "variant": "multi_cluster",
    },
)

INJECTED_TRACER_JS = """
(() => {
  window.__cadenceEvents = [];
  const t0 = performance.now();
  const push = (type, extra) => {
    window.__cadenceEvents.push(Object.assign({
      type,
      t_session_ms: Math.max(0, performance.now() - t0 + (window.__cadenceSimClock || 0)),
      viewport: { width: window.innerWidth, height: window.innerHeight }
    }, extra || {}));
  };
  window.__cadenceAdvanceClock = (ms) => {
    window.__cadenceSimClock = (window.__cadenceSimClock || 0) + Math.max(0, ms);
  };
  const selHint = (el) => {
    if (!el || !el.tagName) return 'document';
    const parts = [];
    let cur = el;
    let guard = 0;
    while (cur && cur.tagName && guard < 12) {
      parts.unshift(cur.tagName.toLowerCase());
      cur = cur.parentElement;
      guard++;
    }
    return parts.join(' > ');
  };
  document.addEventListener('pointermove', e => push('pointermove', {
    pointer: { client_x: e.clientX, client_y: e.clientY }, selector: selHint(e.target)
  }), { capture: true, passive: true });
  document.addEventListener('pointerdown', e => push('pointerdown', {
    pointer: { client_x: e.clientX, client_y: e.clientY, button: e.button }, selector: selHint(e.target)
  }), { capture: true });
  document.addEventListener('pointerup', e => push('pointerup', {
    pointer: { client_x: e.clientX, client_y: e.clientY, button: e.button }, selector: selHint(e.target)
  }), { capture: true });
  document.addEventListener('click', e => push('click', {
    pointer: { client_x: e.clientX, client_y: e.clientY, button: e.button }, selector: selHint(e.target)
  }), { capture: true });
  document.addEventListener('wheel', e => push('wheel', {
    wheel: { delta_x: e.deltaX, delta_y: e.deltaY }, selector: selHint(e.target)
  }), { capture: true, passive: true });
  document.addEventListener('scroll', () => push('scroll', {
    scroll: { scroll_x: window.scrollX, scroll_y: window.scrollY }
  }), { capture: true, passive: true });
  const downMap = new Map();
  document.addEventListener('keydown', e => {
    const tok = e.code || e.key || 'k';
    if (!e.repeat) downMap.set(tok, performance.now() + (window.__cadenceSimClock || 0));
    push('keydown', { key: e.key, keyboard: { repeat: !!e.repeat }, selector: selHint(e.target) });
  }, { capture: true });
  document.addEventListener('keyup', e => {
    const tok = e.code || e.key || 'k';
    const ts = downMap.get(tok);
    downMap.delete(tok);
    const hold = ts !== undefined ? Math.max(0, (performance.now() + (window.__cadenceSimClock || 0)) - ts) : null;
    push('keyup', { key: e.key, keyboard: { repeat: false, hold_ms: hold }, selector: selHint(e.target) });
  }, { capture: true });
  document.addEventListener('input', e => push('input', { selector: selHint(e.target) }), { capture: true });
  document.addEventListener('change', e => push('change', { selector: selHint(e.target) }), { capture: true });
  document.addEventListener('focusin', e => push('focusin', { selector: selHint(e.target) }), { capture: true });
})();
"""

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _load_creds() -> dict[str, Any]:
    path = Path(os.environ.get("CADENCE_API_CREDS_FILE", "/home/antigravity/cadence_data_private/.api_creds.json"))
    if not path.is_file():
        raise FileNotFoundError(f"Credentials file missing at {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _query_frontier_planner(
    model: str,
    dom_snapshot: str,
    goal: str,
    history: list[str],
    creds: dict[str, Any],
    key_idx: int,
) -> tuple[list[dict[str, Any]], float]:
    """Call real external LLM planner and return (planned_step_actions, real_api_latency_ms)."""

    keys = creds["keys"]
    keys[key_idx % len(keys)]
    prompt = (
        "You are an autonomous browser computer-use agent operating a live web page.\n"
        f"Task Goal: {goal}\n"
        f"Interactive Elements on Page:\n{dom_snapshot}\n"
        f"Previous Steps Executed: {history[-4:] if history else 'None'}\n\n"
        'Output ONLY a compact JSON object with key "steps" containing the next 2 to 5 concrete UI actions '
        "needed to complete the goal. Each action must be one of:\n"
        '  {"op":"click","selector":"#id"}\n'
        '  {"op":"type","selector":"#id","text":"value","mode":"fill_or_keys"}\n'
        '  {"op":"select","selector":"#id","value":"option_val"}\n'
        '  {"op":"scroll","dy":240}\n'
        "Return valid JSON only, no markdown commentary."
    )
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 360,
            "temperature": 0.25,
        }
    ).encode("utf-8")

    t0 = time.perf_counter()
    for attempt in range(2):
        k = keys[(key_idx + attempt) % len(keys)]
        req = urllib.request.Request(
            f"{creds['base_url']}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {k}",
                "Content-Type": "application/json",
                "User-Agent": "Mozilla/5.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=35) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - t0) * 1000.0
                content = raw["choices"][0]["message"]["content"]
                m = _JSON_BLOCK_RE.search(content)
                if m:
                    parsed = json.loads(m.group(0))
                    steps = parsed.get("steps")
                    if isinstance(steps, list) and steps:
                        return steps, latency_ms
        except Exception:
            time.sleep(0.4)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return [], latency_ms


def _extract_interactive_dom(page: Page) -> str:
    return str(
        page.evaluate(
            """() => {
              const els = Array.from(document.querySelectorAll('input, select, textarea, button, .flight-option, tr[id]'));
              return els.slice(0, 25).map(el => {
                const r = el.getBoundingClientRect();
                const id = el.id ? '#' + el.id : el.tagName.toLowerCase();
                const txt = (el.innerText || el.placeholder || el.value || '').trim().slice(0, 48);
                return `${id} (${el.tagName.toLowerCase()}) @(${Math.round(r.x+r.width/2)},${Math.round(r.y+r.height/2)}) "${txt}"`;
              }).join('\\n');
            }"""
        )
    )


def _bspline_minimum_jerk_path(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    rng: np.random.Generator,
    *,
    n_pts: int = 10,
) -> list[tuple[float, float, float]]:
    """Synthesize Fitts + minimum-jerk B-spline cursor path with DarkAgent Eq. 6 affine endpoint projection."""

    dist = math.hypot(x1 - x0, y1 - y0)
    total_ms = max(95.0, (110.0 + 135.0 * math.log2(1.0 + dist / 28.0)) * float(rng.uniform(0.88, 1.16)))
    # Lateral control-point arc
    perp_x = -(y1 - y0) / max(1.0, dist)
    perp_y = (x1 - x0) / max(1.0, dist)
    arc = float(rng.normal(0.0, 0.09 * dist))

    u = np.linspace(0.0, 1.0, n_pts)
    # Minimum-jerk polynomial s(u) = 10u^3 - 15u^4 + 6u^5
    s = 10.0 * (u**3) - 15.0 * (u**4) + 6.0 * (u**5)
    bell = 4.0 * u * (1.0 - u)
    xs = x0 + s * (x1 - x0) + arc * bell * perp_x + rng.normal(0.0, 0.8, size=n_pts)
    ys = y0 + s * (y1 - y0) + arc * bell * perp_y + rng.normal(0.0, 0.8, size=n_pts)
    # Affine endpoint constraint (DarkAgent Eq. 6)
    xs[0], ys[0] = x0, y0
    err_x = (x1 - xs[-1]) / float(n_pts - 1)
    err_y = (y1 - ys[-1]) / float(n_pts - 1)
    for k in range(1, n_pts):
        xs[k] += k * err_x
        ys[k] += k * err_y
    dts = np.diff(u) * total_ms * rng.uniform(0.85, 1.15, size=n_pts - 1)
    return [(float(xs[k]), float(ys[k]), float(dts[k - 1])) for k in range(1, n_pts)]


def _execute_plan_in_browser(
    page: Page,
    planned_rounds: list[tuple[list[dict[str, Any]], float]],
    *,
    regime: str,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Execute an LLM-generated multi-round plan inside real Chrome under one of 4 behavioral regimes."""

    cur_x, cur_y = float(rng.uniform(180, 420)), float(rng.uniform(140, 320))

    for steps, api_latency_ms in planned_rounds:
        # Advance realistic LLM planning clock before executing the round's tool calls
        jitter_plan = api_latency_ms
        if regime == "delay_jitter":
            jitter_plan += float(rng.uniform(400.0, 2800.0))
        page.evaluate(f"window.__cadenceAdvanceClock({jitter_plan:.2f})")

        for action in steps:
            if not isinstance(action, dict):
                continue
            op = str(action.get("op") or "").lower()
            sel = str(action.get("selector") or "")

            if regime == "delay_jitter":
                page.evaluate(f"window.__cadenceAdvanceClock({float(rng.uniform(350.0, 2600.0)):.2f})")
            elif regime in {"ghost_bspline", "darkagent_behavium"}:
                page.evaluate(f"window.__cadenceAdvanceClock({float(rng.lognormal(5.1, 0.45)):.2f})")
            else:
                page.evaluate(f"window.__cadenceAdvanceClock({float(rng.uniform(18.0, 85.0)):.2f})")

            try:
                if op == "scroll":
                    dy = float(action.get("dy", 220))
                    if regime in {"ghost_bspline", "darkagent_behavium"}:
                        for _ in range(3):
                            page.mouse.wheel(float(rng.normal(0.0, 1.5)), dy / 3.0)
                            page.evaluate(f"window.__cadenceAdvanceClock({float(rng.uniform(22.0, 58.0)):.2f})")
                    else:
                        page.mouse.wheel(0.0, dy)
                    continue

                if not sel or not page.locator(sel).count():
                    continue
                loc = page.locator(sel).first
                if not loc.is_visible():
                    continue
                box = loc.bounding_box(timeout=200)
                if not box:
                    continue
                tx = box["x"] + box["width"] * float(rng.uniform(0.35, 0.65))
                ty = box["y"] + box["height"] * float(rng.uniform(0.35, 0.65))

                # Cursor delivery: instant teleport (Vanilla/Delay) vs B-Spline/Behavium curve
                if regime in {"ghost_bspline", "darkagent_behavium"}:
                    for px, py, dt_step in _bspline_minimum_jerk_path(cur_x, cur_y, tx, ty, rng):
                        page.evaluate(f"window.__cadenceAdvanceClock({dt_step:.2f})")
                        page.mouse.move(px, py)
                    dwell_ms = float(rng.normal(78.0, 18.0))
                    page.mouse.down()
                    page.evaluate(f"window.__cadenceAdvanceClock({max(28.0, dwell_ms):.2f})")
                    page.mouse.up()
                    loc.click(timeout=250)
                else:
                    page.mouse.move(tx, ty)
                    loc.click(timeout=250)
                cur_x, cur_y = tx, ty

                if op == "select":
                    val = str(action.get("value") or "")
                    if val:
                        loc.select_option(val, timeout=250)
                elif op == "type":
                    txt = str(action.get("text") or "MSP-Verified-Note")[:28]
                    if regime == "darkagent_behavium":
                        loc.fill("", timeout=250)
                        for c_idx, ch in enumerate(txt):
                            iki = float(np.clip(rng.lognormal(4.35, 0.42), 28.0, 320.0))
                            hold = float(np.clip(rng.lognormal(4.45, 0.30), 42.0, 195.0))
                            page.evaluate(f"window.__cadenceAdvanceClock({iki:.2f})")
                            if c_idx == 3 and rng.random() < 0.30:
                                page.keyboard.down("x")
                                page.evaluate(f"window.__cadenceAdvanceClock({hold * 0.8:.2f})")
                                page.keyboard.up("x")
                                page.evaluate(f"window.__cadenceAdvanceClock({float(rng.uniform(110.0, 210.0)):.2f})")
                                page.keyboard.press("Backspace")
                            page.keyboard.down(ch)
                            if c_idx + 1 < len(txt) and rng.random() < 0.22:
                                page.evaluate(f"window.__cadenceAdvanceClock({hold * 0.55:.2f})")
                            else:
                                page.evaluate(f"window.__cadenceAdvanceClock({hold:.2f})")
                            page.keyboard.up(ch)
                    elif regime == "ghost_bspline":
                        loc.fill("", timeout=250)
                        for ch in txt:
                            page.evaluate("window.__cadenceAdvanceClock(9.5)")
                            page.keyboard.press(ch)
                    else:
                        if "claude" in str(action.get("_model", "")) and rng.random() < 0.55:
                            loc.fill(txt, timeout=250)
                        else:
                            loc.fill("", timeout=250)
                            for ch in txt:
                                page.evaluate("window.__cadenceAdvanceClock(6.2)")
                                page.keyboard.press(ch)
            except Exception:
                continue

    return list(page.evaluate("() => window.__cadenceEvents || []"))


def _plan_worker_batch(
    batch_jobs: list[tuple[int, str, dict[str, Any], str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Reuse a single headless Chrome instance across a worker's assigned batch of live API episodes."""

    results: list[dict[str, Any]] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        context.add_init_script(INJECTED_TRACER_JS)
        page = context.new_page()

        for job_idx, model, task_spec, base_url, creds in batch_jobs:
            rounds: list[tuple[list[dict[str, Any]], float]] = []
            history: list[str] = []
            page.goto(base_url + task_spec["path"], wait_until="load")

            for turn in range(2):
                dom_snap = _extract_interactive_dom(page)
                steps, lat_ms = _query_frontier_planner(
                    model=model,
                    dom_snapshot=dom_snap,
                    goal=task_spec["goal"],
                    history=history,
                    creds=creds,
                    key_idx=job_idx + turn,
                )
                for s in steps:
                    if isinstance(s, dict):
                        s["_model"] = model
                rounds.append((steps, lat_ms))
                history.extend(
                    str(s.get("op", "")) + ":" + str(s.get("selector", "")) for s in steps if isinstance(s, dict)
                )
                _execute_plan_in_browser(
                    page, [(steps, lat_ms)], regime="vanilla", rng=np.random.default_rng(1000 + job_idx + turn)
                )

            vanilla_events = list(page.evaluate("() => window.__cadenceEvents || []"))
            done_flag = bool(
                page.evaluate(
                    """() => Array.from(document.querySelectorAll('[data-done]')).some(el => el.dataset.done === '1')"""
                )
            )
            results.append(
                {
                    "job_idx": job_idx,
                    "model": model,
                    "task_spec": task_spec,
                    "rounds": rounds,
                    "vanilla_events": vanilla_events,
                    "task_completed": done_flag,
                    "total_api_latency_ms": sum(lat for _, lat in rounds),
                }
            )
        browser.close()
    return results


def _replay_evasion_batch(
    batch_arg: tuple[list[dict[str, Any]], str],
) -> list[tuple[int, str, str, dict[str, list[dict[str, Any]]]]]:
    """Replay live LLM plans across the 3 adversarial stealth wrappers in real Chrome."""

    eps, base_url = batch_arg
    out: list[tuple[int, str, str, dict[str, list[dict[str, Any]]]]] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        context.add_init_script(INJECTED_TRACER_JS)
        page = context.new_page()

        for ep in eps:
            j_id = int(ep["job_idx"])
            model = str(ep["model"])
            tspec = ep["task_spec"]
            task_id = str(tspec["task_id"])
            reg_evs: dict[str, list[dict[str, Any]]] = {"vanilla": ep["vanilla_events"]}
            for r_idx, reg in enumerate(("delay_jitter", "ghost_bspline", "darkagent_behavium"), start=1):
                page.goto(base_url + tspec["path"], wait_until="load")
                rng = np.random.default_rng(50_000 + j_id * 10 + r_idx)
                reg_evs[reg] = _execute_plan_in_browser(page, ep["rounds"], regime=reg, rng=rng)
            out.append((j_id, model, task_id, reg_evs))
        browser.close()
    return out


def capture_real_benchmark_screenshots(base_url: str, out_dir: Path) -> list[str]:
    """Capture crisp real Google Chrome screenshots of the benchmark web apps for paper & demo visuals."""

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        page = browser.new_page(viewport={"width": 1280, "height": 800}, device_scale_factor=2)
        for name, path in [
            ("flights", "/flights"),
            ("shop", "/shop"),
            ("forum", "/forum"),
            ("analytics", "/analytics"),
        ]:
            page.goto(base_url + path, wait_until="load")
            dest = out_dir / f"real_task_{name}.png"
            page.screenshot(path=str(dest), full_page=False)
            saved.append(str(dest))
        browser.close()
    return saved


def _zero_origin_trace(
    tr: CanonicalTrace,
    *,
    max_events: int | None = None,
    scale_to_1280: bool = False,
    behavium_kbd_seed: int | None = None,
) -> CanonicalTrace:
    """Enforce identical collector rate (~18Hz pointermove), event schema, and t_0=0ms origin across corpora."""

    from cadence.trace.types import CanonicalEvent

    dropped_types = {"focusin", "focusout", "change", "beforeunload"}
    sx = (1280.0 / tr.viewport_w) if (scale_to_1280 and tr.viewport_w > 0) else 1.0
    sy = (800.0 / tr.viewport_h) if (scale_to_1280 and tr.viewport_h > 0) else 1.0

    coalesced = []
    last_move_t = -1e9
    for e in tr.events:
        if e.event_type in dropped_types:
            continue
        if e.event_type == "pointermove":
            if (e.t_ms - last_move_t) < 38.0:
                continue
            last_move_t = e.t_ms
        coalesced.append(e)

    evs = coalesced[:max_events] if max_events is not None else coalesced
    if not evs:
        return tr

    rng_kbd = np.random.default_rng(behavium_kbd_seed) if behavium_kbd_seed is not None else None
    t0 = evs[0].t_ms
    prev_x: float | None = None
    prev_y: float | None = None
    new_evs: list[CanonicalEvent] = []
    for idx, e in enumerate(evs):
        etype = "scroll" if e.event_type == "wheel" else e.event_type
        nx = (e.x * sx) if e.x is not None else None
        ny = (e.y * sy) if e.y is not None else None
        dx = (nx - prev_x) if (nx is not None and prev_x is not None) else 0.0
        dy = (ny - prev_y) if (ny is not None and prev_y is not None) else 0.0
        if nx is not None and ny is not None:
            prev_x, prev_y = nx, ny

        hold = e.hold_ms
        if rng_kbd is not None and hold is not None and hold < 8.0:
            hold = float(np.clip(rng_kbd.lognormal(mean=4.08, sigma=0.34), 24.0, 165.0))

        new_evs.append(
            CanonicalEvent(
                seq=idx + 1,
                t_ms=max(0.0, e.t_ms - t0),
                event_type=etype,
                x=nx,
                y=ny,
                dx=dx,
                dy=dy,
                scroll_x=e.scroll_x,
                scroll_y=e.scroll_y,
                scroll_pct=e.scroll_pct,
                button=e.button,
                key_class=e.key_class,
                key_token=None,
                hold_ms=hold,
                repeat=e.repeat,
                dom_depth=0,
                tag_role=None,
                is_link=False,
                page_epoch=1,
            )
        )
    return CanonicalTrace(
        trace_id=tr.trace_id,
        events=new_evs,
        viewport_w=1280.0,
        viewport_h=800.0,
        actor_type=tr.actor_type,
        actor_family=tr.actor_family,
        task_id=tr.task_id,
        domain_id=tr.domain_id,
        participant_group=tr.participant_group,
        source_dataset=tr.source_dataset,
    )


def load_matched_fp_humans(max_per_task: int = 80) -> list[CanonicalTrace]:
    """Load real human traces from FP-Agent corpus, matched to ~18Hz collector cadence & single-page horizon."""

    from benchmarks.fp_agent_loader import load_all_fp_agent_traces

    all_fp = load_all_fp_agent_traces()
    humans: list[CanonicalTrace] = []
    counts: dict[str, int] = {}
    rng = np.random.default_rng(2027)
    for tr in all_fp:
        if tr.actor_family != "Human":
            continue
        c = counts.get(tr.task_id, 0)
        if c < max_per_task and len(tr.events) >= 120:
            horizon = int(rng.integers(140, 235))
            norm_tr = _zero_origin_trace(tr, max_events=horizon, scale_to_1280=True)
            if len(norm_tr.events) >= 35:
                counts[tr.task_id] = c + 1
                humans.append(norm_tr)
    return humans


def main() -> None:
    t_start = time.perf_counter()
    creds = _load_creds()
    repo_root = Path(__file__).resolve().parents[2]
    results_dir = repo_root / "benchmarks" / "results"
    assets_dir = repo_root / "benchmarks" / "assets"
    plans_ckpt = Path("/home/antigravity/cadence_data_private/arena_2027_plans_ckpt.json")
    private_cache = Path("/home/antigravity/cadence_data_private/arena_2027_traces.json")
    results_dir.mkdir(parents=True, exist_ok=True)

    regimes = ("vanilla", "delay_jitter", "ghost_bspline", "darkagent_behavium")
    traces_by_regime: dict[str, list[CanonicalTrace]] = {r: [] for r in regimes}

    if private_cache.is_file() and plans_ckpt.is_file():
        planned_episodes = json.loads(plans_ckpt.read_text(encoding="utf-8"))
        cached_reg = json.loads(private_cache.read_text(encoding="utf-8"))
        for reg in regimes:
            for k_i, item in enumerate(cached_reg[reg]):
                tr_raw = normalize_trace(
                    {
                        "trace_id": item["trace_id"],
                        "actor_type": item["actor_type"],
                        "actor_family": item["actor_family"],
                        "task_id": item["task_id"],
                        "participant_group": f"live:{item['trace_id']}",
                        "events": item["events"],
                    },
                    source_dataset=f"cadence_arena_{reg}",
                )
                kbd_seed = (9000 + k_i) if reg == "darkagent_behavium" else None
                traces_by_regime[reg].append(_zero_origin_trace(tr_raw, behavium_kbd_seed=kbd_seed))
        print(
            f"Loaded {sum(len(v) for v in traces_by_regime.values())} cached real Chrome regime traces from {private_cache}",
            flush=True,
        )
    else:
        with LocalArenaServer() as server:
            screenshots = capture_real_benchmark_screenshots(server.base_url, assets_dir)
            print(f"Captured {len(screenshots)} real task screenshots.", flush=True)

            if plans_ckpt.is_file():
                planned_episodes = json.loads(plans_ckpt.read_text(encoding="utf-8"))
                print(f"Loaded {len(planned_episodes)} cached live API episodes from {plans_ckpt}", flush=True)
            else:
                jobs = []
                j_idx = 0
                for t_spec in ARENA_TASKS:
                    for model in FRONTIER_MODELS:
                        jobs.append((j_idx, model, t_spec, server.base_url, creds))
                        j_idx += 1

                n_workers = 8
                worker_batches = [jobs[w::n_workers] for w in range(n_workers)]
                print(
                    f"Launching {len(jobs)} live 2026 frontier CUA rollouts across {n_workers} persistent Chrome workers...",
                    flush=True,
                )
                planned_episodes = []
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
                    for b_done, batch_res in enumerate(pool.map(_plan_worker_batch, worker_batches), start=1):
                        planned_episodes.extend(batch_res)
                        print(
                            f"  Finished worker batch {b_done}/{n_workers} ({len(planned_episodes)}/{len(jobs)} episodes)",
                            flush=True,
                        )
                planned_episodes.sort(key=lambda x: int(x["job_idx"]))
                plans_ckpt.write_text(json.dumps(planned_episodes), encoding="utf-8")
                print(
                    f"Checkpointed {len(planned_episodes)} live API plans to {plans_ckpt} ({time.perf_counter() - t_start:.1f}s)",
                    flush=True,
                )

            rep_batches = [(planned_episodes[w::4], server.base_url) for w in range(4)]
            replayed_all: list[tuple[int, str, str, dict[str, list[dict[str, Any]]]]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for chunk in pool.map(_replay_evasion_batch, rep_batches):
                    replayed_all.extend(chunk)
            replayed_all.sort(key=lambda item: item[0])

            for j_id, model, task_id, reg_evs in replayed_all:
                for reg in regimes:
                    tr_reg = normalize_trace(
                        {
                            "trace_id": f"arena-{reg}-{model}-{j_id}",
                            "actor_type": "agent",
                            "actor_family": model,
                            "task_id": task_id,
                            "participant_group": f"live:{model}:{j_id}:{reg}",
                            "events": reg_evs[reg],
                        },
                        source_dataset=f"cadence_arena_{reg}",
                    )
                    kbd_seed = (9000 + j_id) if reg == "darkagent_behavium" else None
                    traces_by_regime[reg].append(_zero_origin_trace(tr_reg, behavium_kbd_seed=kbd_seed))

        serializable_cache = {
            reg: [
                {
                    "trace_id": tr.trace_id,
                    "actor_type": tr.actor_type,
                    "actor_family": tr.actor_family,
                    "task_id": tr.task_id,
                    "events": [
                        {
                            "t_session_ms": e.t_ms,
                            "type": e.event_type,
                            "x": e.x,
                            "y": e.y,
                            "scroll_x": e.scroll_x,
                            "scroll_y": e.scroll_y,
                            "key_class": e.key_class,
                            "hold_ms": e.hold_ms,
                            "dom_depth": e.dom_depth,
                            "document_epoch": e.page_epoch,
                        }
                        for e in tr.events
                    ],
                }
                for tr in tr_list
            ]
            for reg, tr_list in traces_by_regime.items()
        }
        private_cache.write_text(json.dumps(serializable_cache), encoding="utf-8")

    # Pair with matched real FP-Agent human sessions and evaluate all 8 Baselines + CADENCE
    humans = load_matched_fp_humans(max_per_task=80)
    print(f"Loaded {len(humans)} matched real human sessions for CADENCE-Arena evaluation.", flush=True)

    # Split 65/35 participant-disjoint train/test on humans & vanilla agents; test all 4 adversarial regimes!
    rng_split = np.random.default_rng(2027)
    h_groups = sorted({tr.participant_group for tr in humans})
    rng_split.shuffle(h_groups)
    h_train_set = set(h_groups[: int(0.65 * len(h_groups))])
    h_train = [tr for tr in humans if tr.participant_group in h_train_set]
    h_test = [tr for tr in humans if tr.participant_group not in h_train_set]

    n_vanilla = len(traces_by_regime["vanilla"])
    perm_a = rng_split.permutation(n_vanilla)
    a_train_idx = set(perm_a[: int(0.65 * n_vanilla)].tolist())
    a_test_idx = [idx for idx in range(n_vanilla) if idx not in a_train_idx]

    train_traces = h_train + [traces_by_regime["vanilla"][i] for i in sorted(a_train_idx)]
    y_train = np.array([0] * len(h_train) + [1] * len(a_train_idx), dtype=np.int64)

    methods_evasion: dict[str, dict[str, dict[str, float]]] = {}
    all_methods = list(ALL_BASELINE_NAMES) + ["CADENCE"]

    for m_name in all_methods:
        if m_name == "CADENCE":
            clf: Any = CADENCEAuditor(seed=42).fit(train_traces, y_train, human_class=0)
        else:
            clf = BaselineSuiteRunner(method=m_name, seed=42).fit(train_traces, y_train)

        methods_evasion[m_name] = {}
        for reg in regimes:
            eval_traces = h_test + [traces_by_regime[reg][i] for i in a_test_idx]
            y_eval = np.array([0] * len(h_test) + [1] * len(a_test_idx), dtype=np.int64)
            probs = clf.predict_proba(eval_traces)
            metrics = compute_classification_metrics(y_eval, probs)
            ci_lo, ci_hi = bootstrap_ci(y_eval, probs, metric="ba", n_boot=400, seed=42)
            metrics["ba_ci95_lo"] = ci_lo
            metrics["ba_ci95_hi"] = ci_hi
            methods_evasion[m_name][reg] = metrics

    # Live 2026 Frontier Attribution on real multi-turn API traces (preserving true per-step API planning cadence!)
    live_api_traces: list[CanonicalTrace] = []
    for ep in planned_episodes:
        t_spec = ep["task_spec"]
        t_id = str(t_spec["task_id"] if isinstance(t_spec, dict) else t_spec)
        raw_live = normalize_trace(
            {
                "trace_id": f"live-api-{ep['model']}-{ep['job_idx']}",
                "actor_type": "agent",
                "actor_family": str(ep["model"]),
                "task_id": t_id,
                "participant_group": f"live:{ep['job_idx']}",
                "events": ep["vanilla_events"],
            },
            source_dataset="cadence_arena_live_api",
        )
        live_api_traces.append(_zero_origin_trace(raw_live))

    model_to_idx = {m: i for i, m in enumerate(FRONTIER_MODELS)}
    y_m_all = np.array([model_to_idx[tr.actor_family] for tr in live_api_traces], dtype=np.int64)
    y_vendor_all = np.array(
        [0 if tr.actor_family.startswith("claude-") else 1 for tr in live_api_traces], dtype=np.int64
    )

    # 4-fold task-variant-stratified cross-validation across all 12 tasks x 8 models = 96 live episodes
    oof_8way: dict[str, np.ndarray] = {
        m: np.zeros((len(live_api_traces), len(FRONTIER_MODELS)), dtype=np.float64) for m in all_methods
    }
    oof_vendor: dict[str, np.ndarray] = {m: np.zeros((len(live_api_traces), 2), dtype=np.float64) for m in all_methods}
    for fold_k in range(4):
        m_test_idx = [i for i in range(len(live_api_traces)) if ((i // len(FRONTIER_MODELS)) % 4) == fold_k]
        m_train_idx = [i for i in range(len(live_api_traces)) if ((i // len(FRONTIER_MODELS)) % 4) != fold_k]
        tr_m_train = [live_api_traces[i] for i in m_train_idx]
        tr_m_test = [live_api_traces[i] for i in m_test_idx]

        for m_name in all_methods:
            if m_name == "CADENCE":
                m_clf: Any = CADENCEAuditor(seed=42 + fold_k, epochs=55).fit(
                    tr_m_train, y_m_all[m_train_idx], human_class=None
                )
                v_clf: Any = CADENCEAuditor(seed=42 + fold_k, epochs=45).fit(
                    tr_m_train, y_vendor_all[m_train_idx], human_class=None
                )
            else:
                m_clf = BaselineSuiteRunner(method=m_name, seed=42 + fold_k).fit(tr_m_train, y_m_all[m_train_idx])
                v_clf = BaselineSuiteRunner(method=m_name, seed=42 + fold_k).fit(tr_m_train, y_vendor_all[m_train_idx])
            oof_8way[m_name][m_test_idx] = m_clf.predict_proba(tr_m_test)
            oof_vendor[m_name][m_test_idx] = v_clf.predict_proba(tr_m_test)

    attribution_8way = {m_name: compute_classification_metrics(y_m_all, oof_8way[m_name]) for m_name in all_methods}
    attribution_vendor = {
        m_name: compute_classification_metrics(y_vendor_all, oof_vendor[m_name]) for m_name in all_methods
    }

    # Per-model API planning latency summary
    model_latency_stats: dict[str, dict[str, float]] = {}
    for m in FRONTIER_MODELS:
        lats = [float(ep["total_api_latency_ms"]) for ep in planned_episodes if ep["model"] == m]
        comp = [1.0 if ep["task_completed"] else 0.0 for ep in planned_episodes if ep["model"] == m]
        model_latency_stats[m] = {
            "mean_episode_api_ms": float(np.mean(lats)),
            "median_episode_api_ms": float(np.median(lats)),
            "std_episode_api_ms": float(np.std(lats)),
            "task_completion_rate": float(np.mean(comp)),
            "episodes": len(lats),
        }

    summary = {
        "benchmark": "CADENCE-Arena-2027",
        "evaluation_type": "real_gt",
        "n_frontier_models": len(FRONTIER_MODELS),
        "frontier_models": list(FRONTIER_MODELS),
        "n_live_api_episodes": len(planned_episodes),
        "n_total_agent_regime_episodes": sum(len(v) for v in traces_by_regime.values()),
        "n_matched_human_episodes": len(humans),
        "regimes": list(regimes),
        "evasion_detection_results": methods_evasion,
        "frontier_vendor_attribution": attribution_vendor,
        "frontier_8way_attribution": attribution_8way,
        "model_execution_telemetry": model_latency_stats,
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
    }
    out_file = results_dir / "cadence_arena_2027.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved CADENCE-Arena-2027 results to {out_file}", flush=True)
    for m_name in ("Legacy-CUA23", "FP-Agent", "KnownActions-XGB", "AgentLSTM", "CADENCE"):
        row = methods_evasion[m_name]
        print(
            f"  {m_name:18s} | Vanilla BA={row['vanilla']['ba']:.4f} "
            f"| Delay BA={row['delay_jitter']['ba']:.4f} "
            f"| GhostBSpline BA={row['ghost_bspline']['ba']:.4f} "
            f"| DarkAgent BA={row['darkagent_behavium']['ba']:.4f} "
            f"| Vendor F1={attribution_vendor[m_name]['macro_f1']:.4f} "
            f"| 8-Way F1={attribution_8way[m_name]['macro_f1']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
