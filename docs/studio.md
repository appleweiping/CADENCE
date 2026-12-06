# CADENCE Studio & CLI Guide

## Command-Line Interface (`cadence`)

Install `CADENCE` in editable or release mode (`pip install -e .`), then invoke the `cadence` CLI:

```bash
cadence doctor
cadence validate examples/traces/human_session.json
cadence extract examples/traces/human_session.json
cadence takeover examples/traces/coexec_handoff.json
```

### Subcommands

- `cadence doctor` — Verifies runtime dependencies, vector/bridge dimensions, and module status.
- `cadence validate <trace.json>` — Validates a trace file against `cadence-trace-v2` / `cui-trace-v2` contracts and enforces zero-PII invariants.
- `cadence extract <trace.json> [-o out.json]` — Segments Elementary Interaction Units (`EIUs`) and extracts the 82-dimensional `[PC-MBB (38d) || RC-IMH (44d)]` behavioral representation.
- `cadence takeover <trace.json>` — Runs penalized dynamic-programming change-point localization to detect `Human <-> Agent` control handoffs within a hybrid session.
- `cadence studio [--host 127.0.0.1] [--port 8765]` — Starts the loopback-only `CADENCE Studio` interactive web workbench.

## Standalone Interactive Demo

A zero-dependency standalone build of `CADENCE Studio` is also shipped at [demo/index.html](../demo/index.html) and features four interactive workspaces:

1. **Live Behavioral Sandbox** — Real-time Fitts' Law $R^2$, keystroke rollover, $O(Td)$ Wiener bridge residual curve, and live EIU/triad motif extraction.
2. **Human vs. CUA vs. DarkAgent Bridge Replay** — Side-by-side trajectory comparison illustrating Proposition 2 cross-action phase decoupling.
3. **Recursive Motif Hypergraph (`RC-IMH`)** — Interactive exploration of human exploratory triads versus frontier LLM `PAUSE -> COMMIT -> PAUSE` motif monoculture.
4. **Co-Execution Takeover Timeline (`STTC-CPA`)** — Step-by-step visualization of mid-episode `Human -> Agent -> Human` takeover localization.
