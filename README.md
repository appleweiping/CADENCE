<div align="center">

# CADENCE

### Cognitive-Action Deconfounded Evolution Network for Calibrated Evaluation of Computer-Use Agents

[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-1d4ed8.svg)](pyproject.toml)
[![Typechecked: mypy --strict](https://img.shields.io/badge/mypy-strict%20100%25-2563eb.svg)](pyproject.toml)
[![Coverage: 83.5% Branch](https://img.shields.io/badge/Coverage-83.5%25%20Branch-059669.svg)](pyproject.toml)
[![Chrome MV3 Recorder](https://img.shields.io/badge/Chrome%20MV3-v1.0.0-d97706.svg)](extension/app/manifest.json)
[![Episodes Evaluated: 32,655](https://img.shields.io/badge/Benchmarks-32%2C655%20Real%20Episodes-7c3aed.svg)](benchmarks/results/fp_agent_7728.json)

**[English](README.md) · [简体中文](README.zh-CN.md) · [Documentation](docs/index.md) · [Interactive Demo](demo/index.html) · [Papers (`NeurIPS` / `ACL` / `CVPR`)](papers/neurips2027/neurips2027_cadence.pdf)**

</div>

---

**CADENCE** is an end-to-end stochastic, hypergraph-structural, and contrast-deconfounded framework for **privacy-preserving behavioral evaluation of autonomous Computer-Use Agents (CUAs)**, **multi-LLM backbone attribution**, **split-conformal open-set abstention**, and **sub-episode human↔agent takeover localization**.

Operating strictly on structural spatial-temporal telemetry (**zero raw text, zero URLs, zero screenshots**), CADENCE bridges continuous neuromotor stochastic processes with hierarchical cognitive-action discourse motifs to defeat coordinated stealth mimicry (`GhostCursor` cubic B-splines, `DarkAgent`/`Behavium` joint motor-tempo wrappers) while generalizing zero-shot across unseen agent frameworks, tasks, and websites.

<p align="center">
  <img src="assets/cadence_framework.png" alt="CADENCE System Architecture" width="98%">
</p>

---

## Key Capabilities & Theoretical Foundations

| Pillar | Module | Core Formulation | Empirical Impact |
| :--- | :--- | :--- | :--- |
| **1. Stochastic Bridge Kinematics** | [`PC-MBB`](src/cadence/bridge/wiener.py) | Exact $\mathcal{O}(Td^2)$ ($\mathcal{O}(T)$ linear in $T$ for fixed $d=8$) irregular-time anisotropic pinned Wiener precision factorization & shrinkage covariance estimation (**Theorem 1**) | **$323.99\times$ speedup** at $T=1024$ (`0.55 ms` vs. `177.48 ms`, $\|\Delta\| < 10^{-14}$); exposes micro-vs.-episode multiscale spline mimicry gaps |
| **2. Hierarchical Action Discourse** | [`RC-IMH`](src/cadence/motif/hypergraph.py) | Three-level Recursive Interaction Hypergraph (`Leaf EIUs -> Sub-Goal Clauses -> Page-Epoch Uber-Edges`) lifted to a directed Levi graph (`MF-ITF`, `WHD`, $H_{\text{role}}$) | **Timing-invariant** (+17.00 Macro-F1 under `Jitter-500ms`); uncovers a universal **34.94% mean motif diversity collapse** across 14 frontier LLMs |
| **3. Contrast Environment Deconfounding** | [`OCTD`](src/cadence/deconfound/hsic.py) | Symmetric contrast contraction $P_{\text{orth}}$ on $C_\gamma = S_{E\mid A} - \gamma S_{A\mid E}$ (**Theorem 2**) paired with **dual-geometry fusion** (subspace-contracted GRL-SupCon network + coordinate-masked trees) | Cuts kernel RBF-HSIC task confounding by **92.13%** (`0.0176 -> 0.0014`) and cross-task calibration error by **71.43%** |
| **4. Conformal & Takeover Auditing** | [`STTC-CPA`](src/cadence/calibration/takeover.py) | Selective test-time anchor calibration, **Gödel $t$-norm split-conformal human manifold gate** (**Proposition 1**), Mahalanobis-Helmholtz novelty, and $\mathcal{O}(M)$ Viterbi takeover decoding | **96.45% BA** against `DarkAgent` mimicry, **97.93%** unseen-family open-set AUROC, and **85.31% Temporal IoU** on sub-episode handoffs |

---

## Interactive Workbench (`CADENCE Studio`)

CADENCE ships with **CADENCE Studio** ([`src/cadence/studio/server.py`](src/cadence/studio/server.py) and standalone zero-dependency [`demo/index.html`](demo/index.html)), an interactive pure-white analytical workbench featuring four live diagnostic views:

1. **Live Behavioral Sandbox** — Real-time Fitts' Law $R^2$, overlapping keystroke rollover, irregular-time Brownian bridge residual curves, and live EIU/motif extraction in your browser.
2. **Human vs. CUA vs. DarkAgent Bridge Replay** — Side-by-side phase-coupled trajectory inspection showing how multiscale bridge discrepancies $\Delta_{\text{ms}}$ expose local spline wrappers.
3. **Recursive Motif Hypergraph (`RC-IMH`) Explorer** — Visual comparison of human bounded-rationality exploration/verification clauses (`TRI_S_V_C`, `TRI_C_R_C`) against frontier LLM `Plan -> Commit -> Plan` motif monoculture.
4. **Co-Execution Takeover Timeline (`CADENCE-CPA`)** — Sub-episode Dual-Bridge posterior $P(\text{Agent})$ and penalized Viterbi switch-point localization on hybrid human-agent sessions.

<p align="center">
  <img src="assets/cadence_studio_demo.png" alt="CADENCE Studio Interactive Workbench" width="96%">
</p>

---

## Benchmark Suite & State-of-the-Art Results (32,655 Real Episodes)

All quantitative claims are backed by reproducible JSON artifacts in [`benchmarks/results/`](benchmarks/results/fp_agent_7728.json) and verified automatically via `python tools/ci/verify_evidence.py`:

### 1. Adversarial Stealth Evasion & Zero-Shot CUA Detection ([`cadence_arena_2027.json`](benchmarks/results/cadence_arena_2027.json), [`fp_agent_7728.json`](benchmarks/results/fp_agent_7728.json))

| Method | Arena-2027 `GhostCursor` (BA % ↑) | Arena-2027 `DarkAgent` (BA % ↑) | FP-Agent 3-Fold `LOTO` (ECE % ↓) | 21-Cell `LOAFO × LOTO` (BA % ↑) | 21-Cell `LOAFO × LOTO` (AUROC % ↑) | 21-Cell `LOAFO × LOTO` (ECE % ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy-CUA23 | 82.35 | 50.00 | 16.83 | 81.65 | 86.35 | 27.15 |
| BeCAPTCHA-Seq | 59.60 | 49.31 | 4.79 | 93.50 | 99.39 | 8.02 |
| AgentLSTM | 89.71 | 55.88 | 8.65 | 80.84 | 82.69 | 14.00 |
| KnownActions-XGB | 72.06 | 50.00 | 6.00 | 94.25 | 99.43 | 7.39 |
| AgentShield-Kin | 82.35 | 50.00 | 8.68 | 98.98 | 99.91 | 12.11 |
| FP-Agent | 72.06 | 50.00 | 1.01 | 98.76 | 99.99 | 1.54 |
| BBScoreV2-Traj | 50.00 | 50.00 | 0.99 | 99.02 | 99.93 | 1.08 |
| ToS-HyperGAT | 66.18 | 61.76 | 2.02 | 97.65 | 99.24 | 2.06 |
| **CADENCE (Ours)** | **97.92** | **96.45** | **0.78** | **99.03** | **100.00** | **0.63** |
| **Relative improvement** | **+9.15%** | **+56.17%** | **+21.21%** | **+0.01%** | **+0.01%** | **+41.67%** |

- **Conformal Specificity–Robustness Operating Point**: Enforcing Proposition 1's finite-sample split-conformal human gate ($\alpha_{\text{H}} = 0.0150$) maintains **97.92% BA** (`100.00% AUROC`) on unperturbed `Vanilla` and `Arena-Delay` traces (`98.37%` 3-fold `LOTO` BA, `99.27%` 7-fold `LOAFO` BA) while defeating unseen `GhostCursor` and `DarkAgent` mimicry.
- **Zero-Shot Unseen-Family Open-Set Detection (`AUROC-OS`)**: **97.93% mean** across all 7 held-out CUA frameworks (`ChatGPT Agent 99.73%`, `Skyvern 99.69%`, `Manus 99.35%`, `Claude 99.21%`, `Browser Use 98.08%`, `Atlas Agent 95.19%`, `Comet 94.26%`).

### 2. 14-LLM Backbone Attribution & Collaborative Takeover Localization ([`known_actions_14llm.json`](benchmarks/results/known_actions_14llm.json), [`coexec_and_ablations.json`](benchmarks/results/coexec_and_ablations.json))

| 14-LLM Attribution ($N=23,103$) | `2Wiki` ECE (%) ↓ | `WebShop` F1 (%) ↑ | `WebShop` ECE (%) ↓ | `2Wiki -> FRAMES` F1 (%) ↑ | `WebShop -> DeepShop` F1 (%) ↑ | `Wiki -> Amazon` F1 (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy-CUA23 | 7.04 | 56.95 | 7.63 | 35.05 | 41.60 | 22.13 |
| BeCAPTCHA-Seq | 3.86 | 19.10 | 3.82 | 14.45 | 14.50 | 10.62 |
| AgentLSTM | 7.27 | 53.34 | 14.40 | 29.57 | 36.77 | 20.46 |
| BBScoreV2-Traj | 4.11 | 47.99 | 3.80 | 32.03 | 25.57 | 10.43 |
| ToS-HyperGAT | 8.34 | 51.83 | 6.23 | 33.01 | 35.92 | 12.26 |
| AgentShield-Kin | 17.34 | 69.04 | 15.23 | 39.41 | 51.33 | 26.60 |
| KnownActions-XGB | 3.28 | 78.97 | 3.35 | 41.25 | 56.09 | 29.17 |
| FP-Agent | 3.63 | 79.85 | 4.31 | 42.70 | 57.63 | 29.27 |
| **CADENCE (Ours)** | **3.10** | **80.47** | **2.61** | **53.95** | **57.81** | **30.58** |
| **Relative improvement** | **+5.49%** | **+0.78%** | **+22.09%** | **+26.35%** | **+0.31%** | **+4.48%** |

- **Timing-Obfuscation Resilience (`Jitter-500ms`)**: Under 500.00 ms random per-action delay injection, CADENCE sustains **62.37% Macro-F1**, outperforming KnownActions-XGB (`45.37%`), ToS-HyperGAT (`39.68%`), and AgentLSTM (`37.50%`) by **+37.47% relative improvement** (+17.00 points).

| Collaborative Takeover Auditor (`CADENCE-CoExec`, $N=1,200$) | Temporal IoU (%) ↑ | Frame Accuracy (%) ↑ | Switch F1@5 (%) ↑ |
| :--- | :---: | :---: | :---: |
| Sliding-FPAgent | 24.93 | 49.87 | 0.00 |
| Heuristic-CP | 30.03 | 51.85 | 10.24 |
| Sliding-CUA23 | 59.65 | 74.26 | 39.47 |
| Sliding-KnownActions | 60.52 | 75.41 | 40.80 |
| **CADENCE-CPA (Ours)** | **85.31** | **91.55** | **78.91** |
| **Relative improvement** | **+40.96%** | **+21.40%** | **+93.41%** |

---

## Installation & Executable Quickstart

### 1. Install the Python Package

```bash
python3 -m pip install -e ".[dev]"
```

### 2. Verify CLI & Audit Sample Traces

<!-- readme-check: run -->
```bash
cadence doctor
cadence validate examples/traces/human_session.json
cadence extract examples/traces/human_session.json -o human_features.json
cadence takeover examples/traces/coexec_handoff.json
```

### 3. Launch `CADENCE Studio`

```bash
cadence studio --host 127.0.0.1 --port 8765
```

Or open the standalone zero-server workbench directly via [`demo/index.html`](demo/index.html).

### 4. Chrome Manifest V3 `CADENCE Trace Recorder`

`extension/` contains the MV3 browser telemetry extension with strict client-side keystroke coarsening (`ALPHA`, `DIGIT`, `PUNCT`, `NAV`, `MOD`, `EDIT`) and zero raw text/URL capture:

```bash
npm --prefix extension ci
npm --prefix extension run lint
npm --prefix extension run test
npm --prefix extension run package
```

---

## Repository Architecture

```text
CADENCE/
├── assets/                     # Pure-white system architecture & CADENCE Studio figures
├── benchmarks/                 # Full-scale benchmark runners & verified JSON evidence (32,655 episodes)
│   └── results/                # cadence_arena_2027, fp_agent_7728, known_actions_14llm, coexec_and_ablations
├── demo/                       # Standalone zero-dependency CADENCE Studio web application
├── docs/                       # Architecture, CLI, studio, Chrome MV3 recorder, CI, and release docs
├── examples/traces/            # Canonical zero-PII sample traces (human_session, coexec_handoff)
├── extension/                  # Chrome Manifest V3 CADENCE Trace Recorder (v1.0.0) + E2E suite
├── papers/                     # Three companion manuscripts + LaTeX sources & vector figures
│   ├── neurips2027/            # Unified theory, deconfounding, conformal gate & 4-benchmark suite
│   ├── acl2027/                # Action discourse hypergraphs & 14-LLM behavioral homogenization
│   └── cvpr2027/               # Visual GUI neuromotor bridge forensics & stealth evasion
├── src/cadence/                # Core Python library (strict mypy, 83.5% branch coverage)
│   ├── schemas/                # JSON Schema (Draft 2020-12) contracts for zero-PII telemetry
│   ├── bridge/                 # PC-MBB: exact O(Td^2) tridiagonal irregular Wiener bridge & encoder
│   ├── motif/                  # RC-IMH: 3-level recursive hypergraph, Levi lift & 18 triad/clause motifs
│   ├── deconfound/             # OCTD: contrast scatter contraction, RBF-HSIC & dual-tower GRL-SupCon net
│   ├── calibration/            # STTC-CPA: selective test-time calibration, Gödel gate & Viterbi takeover
│   ├── baselines/              # 8 external & classical baselines under unified fit/predict_proba API
│   └── studio/                 # Loopback HTTP workbench server & REST API
└── tools/ci/                   # Evidence, version, README, GitHub Actions pin, and secret-scan gates
```

---

## Companion Manuscripts (`papers/`)

1. **NeurIPS 2027** — [*CADENCE: Cognitive-Action Deconfounded Evolution Network for Calibrated Evaluation of Computer-Use Agents*](papers/neurips2027/neurips2027_cadence.pdf) ([LaTeX source](papers/neurips2027/main.tex))
2. **ACL 2027** — [*CADENCE: Deconfounded Discourse Motifs and Behavioral Homogenization in Language-Driven Computer-Use Agents*](papers/acl2027/acl2027_cadence.pdf) ([LaTeX source](papers/acl2027/main.tex))
3. **CVPR 2027** — [*CADENCE: Phase-Coupled Neuromotor Bridges and Causal Deconfounding for Visual Computer-Use Agent Forensics*](papers/cvpr2027/cvpr2027_cadence.pdf) ([Supplement](papers/cvpr2027/cvpr2027_cadence_supplement.pdf), [LaTeX source](papers/cvpr2027/main.tex))

---

## Quality, Reproducibility & Security Gates

Run the complete local verification suite via `nox` ([`noxfile.py`](noxfile.py)):

```bash
nox -s lint
nox -s typecheck
nox -s tests
nox -s node
nox -s evidence
nox -s docs
```

- **Privacy & Ethics**: All telemetry schemas and browser capture pipelines enforce strict client-side structural anonymization with zero PII, keystroke content, or pixel retention. See [`SECURITY.md`](SECURITY.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **License**: Released under the [MIT License](LICENSE).
