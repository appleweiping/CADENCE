# Changelog

All notable changes to CADENCE are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and version numbers follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-06

### Added

- **Native `CADENCE` Architecture (`src/cadence/`)**: Complete paradigm and codebase overhaul into **CADENCE** (*Cognitive-Action Deconfounded Evolution Network for Calibrated Evaluation of Computer-Use Agents*).
  - **Component 1 — Phase-Coupled Multi-Scale Irregular Brownian Bridge (`PC-MBB`, `cadence.bridge`)**: Exact $O(Td)$ linear-time irregular-grid anisotropic Wiener bridge MLE and standardized log-density (Theorem 1), multi-scale episode/sub-trajectory/micro-action bridge residuals, cross-action phase-jump detector defeating per-action B-spline mimickers (Proposition 2), Fitts' Law index-of-difficulty residuals, and scale-invariant cognitive-tempo descriptors.
  - **Component 2 — Recursive Cognitive-Interaction Motif Hypergraph (`RC-IMH`, `cadence.motif`)**: Timing-invariant 3-level recursive interaction hypergraph over Elementary Interaction Units (`EIU`), 18 Single/Double-Triad Motif-Frequency Inverse-Trace-Frequency (`MF-ITF`) features, Weighted Hyperedge Depth (`WHD`), Levi bipartite incidence readout, and behavioral homogenization entropy.
  - **Component 3 — Orthogonal Causal Task Deconfounder (`OCTD`, `cadence.deconfound`)**: Closed-form within-class task/environment nuisance subspace projection paired with dual-tower Gradient Reversal + Supervised Contrastive learning and a generative split-conformal Human Reference Manifold Gate (Theorem 3).
  - **Component 4 — Selective Test-Time Calibration & Conformal Co-Execution Localization (`STTC-CPA`, `cadence.calibration`)**: Confidence-gated anchor-balanced covariate drift re-centering, split-conformal Mahalanobis + Helmholtz free-energy open-set abstention, and penalized dynamic-programming `Human <-> Agent` takeover change-point segmentation.
- **8 Unified Baselines (`cadence.baselines`)**: Faithful implementations of `Legacy-CUA23`, `FP-Agent`, `KnownActions-XGB`, `AgentLSTM`, `BeCAPTCHA-Seq`, `AgentShield-Kin`, `BBScoreV2-Traj`, and `ToS-HyperGAT`.
- **4 Full-Scale Evaluation Suites (`benchmarks/`)**:
  - `CADENCE-Arena-2027` (live 2026 frontier CUA rollouts across 8 Claude-5 and GPT-6 models and 4 adversarial stealth regimes).
  - `FP-Agent-7.7K` (7,728 sessions across 3-fold `LOTO`, 7-fold `LOAFO`, 21-cell `LOAFO x LOTO`, 8-way attribution, and `OCTD` causal task-confounding audit).
  - `KnownActions-14LLM` (23,178 episodes across 14 frontier LLMs and 5 web benchmarks, cross-task/cross-site transfer, 14-fold open-set abstention, delay sweep, early-prefix streaming, and behavioral homogenization audit).
  - `CADENCE-CoExec-1.2K` (1,200 hybrid `Human <-> Agent` takeover episodes, 10-row mathematical ablation suite, sensitivity sweeps, and Theorem 1 runtime verification).
- **Interactive Workbench (`CADENCE Studio`)**: Pure white-background interactive web studio (`cadence studio` CLI server and standalone `demo/index.html`) plus `cadence` CLI (`doctor`, `validate`, `extract`, `takeover`, `studio`).
- **Chrome Manifest V3 Extension (`CADENCE Trace Recorder` v1.0.0)**: Upgraded consent-first zero-PII browser telemetry recorder emitting `cadence-trace-v2` / `cui-trace-v2` envelopes.
- **Three 2027 Conference Paper Editions (`papers/{neurips2027,acl2027,cvpr2027}/`)**: Complete LaTeX sources, compiled PDFs, technical appendices, and cross-family verification audits.

### Removed

- Legacy `src/computer_use_agent/` 23-feature package and archived `0/27` pilot scaffolding under `research/`.
