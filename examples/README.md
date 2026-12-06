# Example Traces

`examples/traces/` provides canonical, zero-PII browser interaction traces for testing the `cadence` CLI, JSON Schema validators, and `CADENCE Studio`:

- `human_session.json` — Naturalistic consented human browser episode exhibiting Fitts' Law cursor deceleration, pre-click hover verification, and overlapping keystroke rollover (`cadence-trace-v2`).
- `coexec_handoff.json` — Hybrid co-execution episode containing a mid-session `Human -> Agent` control handoff localized by `cadence takeover` (`cadence-trace-v2`).
- `minimal-session.json` and `minimal-session-v2.json` — Minimal schema-conformance fixtures for the Chrome Manifest V3 `CADENCE Trace Recorder` (`cui-trace-v1` and `cui-trace-v2`).

## Quick Validation

```bash
cadence validate examples/traces/human_session.json
cadence extract examples/traces/human_session.json
cadence takeover examples/traces/coexec_handoff.json
```
