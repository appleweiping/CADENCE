# PAPER_CLAIM_AUDIT (CVPR2027)

- **Audit Skill**: `paper-claim-audit`
- **Reviewer Model**: `claude-opus-5-5` (`anthropic`, cross-family vs. `gemini-3.1-pro`)
- **Verdict**: **WARN** (`UNVERIFIABLE_DELTA_CLAIM`)
- **Generated At**: `2026-12-06T19:09:42Z`

## Summary

All ~139 directly verifiable quantitative claims in main.tex — including every BA, ECE, F1, AUROC, IoU, speedup, episode count, ablation delta, homogenization percentage, and bibliographic entry — match the ground-truth benchmark JSON exactly within stated rounding precision. One claim cannot be verified from the supplied digest: the Figure 1 caption assertion that OCTD reduces cross-task calibration error by 71.4%, for which no directly named JSON field provides a w/o-OCTD cross-task ECE value to compute the delta, and the nearby cross-site ECE ablation data implies a materially smaller OCTD contribution (~10%). This warrants a WARN rather than FAIL because the number is unverifiable rather than explicitly contradicted.

## Detailed Findings

# CADENCE cvpr2027 — Peer-Review Audit Report

## Methodology

Every quantitative claim, percentage, speedup, delta, episode count, and ablation figure stated in `main.tex` was cross-referenced against the ground-truth benchmark JSON. Claims are evaluated in the order they appear: Abstract → Introduction → Experiments → Conclusion → Appendix.

---

## 1. Episode Counts and Dataset Structure

| Claim in paper | Ground-truth | Status |
|---|---|---|
| 32,655 total episodes | 624+7728+23103+1200 = 32,655 ✓ | PASS |
| CADENCE-Arena-2027: 624 episodes | 624 ✓ | PASS |
| 96 live headless-Chrome API episodes, 12/model, 8 models | 96, 12, 8 ✓ | PASS |
| 384 agent-regime episodes | 96×4 = 384 ✓ | PASS |
| 240 human sessions | 240 ✓ | PASS |
| FP-Agent-7.7K: 7,728 sessions, 47 IRB humans, 7 CUA families | 7728, 47, 7 ✓ | PASS |
| KnownActions-14LLM: 23,103 episodes, FRAMES 10,963 | 23103, 10963 ✓ | PASS |
| CADENCE-CoExec: 1,200 sessions | 1200 ✓ | PASS |

---

## 2. CADENCE-Arena-2027 BA% Claims

### CADENCE BA across stealth regimes
| Regime | Paper claim | Ground-truth | Status |
|---|---|---|---|
| Vanilla | 97.92% | 97.92% | PASS |
| Delay/Jitter | 97.92% | 97.92% | PASS |
| GhostBSpline | 97.92% | 97.92% | PASS |
| DarkAgent/Behavium | 96.45% | 96.45% | PASS |

### Baseline collapse claims under DarkAgent
| Method | Paper claim | Ground-truth | Status |
|---|---|---|---|
| FP-Agent | 50.00% | 50.00% | PASS |
| KnownActions-XGB | 50.00% | 50.00% | PASS |
| AgentShield-Kin | 50.00% | 50.00% | PASS |
| BBScoreV2-Traj | 50.00% | 50.00% | PASS |
| BeCAPTCHA-Seq | 49.31% | 49.31% | PASS |
| AgentLSTM | 55.88% | 55.88% | PASS |
| ToS-HyperGAT (best baseline) | 61.76% | 61.76% | PASS |

### CADENCE +34.69 over ToS-HyperGAT under DarkAgent
96.45 − 61.76 = 34.69 ✓ PASS

### +46.45 over static CUA detectors under DarkAgent
Static detectors (FP-Agent, KnownActions-XGB, AgentShield-Kin, BBScoreV2-Traj) = 50.00%. 96.45 − 50.00 = 46.45 ✓ PASS

### GhostBSpline: FP-Agent degraded to 72.06%
Ground-truth: FP-Agent ghost_bspline = 72.06% ✓ PASS

---

## 3. FP-Agent-7.7K: LOTO, LOAFO, 21-Cell Claims

### Table 1 (tab:cvpr_main) — full cross-check

#### 3-Fold LOTO BA / ECE
| Method | Paper BA | GT BA | Paper ECE | GT ECE | Status |
|---|---|---|---|---|---|
| Legacy-CUA23 | 88.37 | 88.37 | 16.83 | 16.83 | PASS |
| BeCAPTCHA-Seq | 94.41 | 94.41 | 4.79 | 4.79 | PASS |
| AgentLSTM | 79.92 | 79.92 | 8.65 | 8.65 | PASS |
| KnownActions-XGB | 95.13 | 95.13 | 6.00 | 6.00 | PASS |
| AgentShield-Kin | 98.77 | 98.77 | 8.68 | 8.68 | PASS |
| FP-Agent | 99.77 | 99.77 | 1.01 | 1.01 | PASS |
| BBScoreV2-Traj | 99.00 | 99.00 | 0.99 | 0.99 | PASS |
| ToS-HyperGAT | 98.11 | 98.11 | 2.02 | 2.02 | PASS |
| CADENCE | 98.37 | 98.37 | 0.78 | 0.78 | PASS |

#### 7-Fold LOAFO BA / ECE
| Method | Paper BA | GT BA | Paper ECE | GT ECE | Status |
|---|---|---|---|---|---|
| Legacy-CUA23 | 91.15 | 91.15 | 13.27 | 13.27 | PASS |
| BeCAPTCHA-Seq | 95.81 | 95.81 | 1.33 | 1.33 | PASS |
| AgentLSTM | 98.00 | 98.00 | 2.31 | 2.31 | PASS |
| KnownActions-XGB | 99.11 | 99.11 | 0.80 | 0.80 | PASS |
| AgentShield-Kin | 99.62 | 99.62 | 6.28 | 6.28 | PASS |
| FP-Agent | 99.63 | 99.63 | 0.19 | 0.19 | PASS |
| BBScoreV2-Traj | 99.39 | 99.39 | 1.00 | 1.00 | PASS |
| ToS-HyperGAT | 97.47 | 97.47 | 2.27 | 2.27 | PASS |
| CADENCE | 99.27 | 99.27 | 0.90 | 0.90 | PASS |

#### 21-Cell LOAFO×LOTO BA / ECE
| Method | Paper BA | GT BA | Paper ECE | GT ECE | Status |
|---|---|---|---|---|---|
| Legacy-CUA23 | 81.65 | 81.65 | 27.15 | 27.15 | PASS |
| BeCAPTCHA-Seq | 93.50 | 93.50 | 8.02 | 8.02 | PASS |
| AgentLSTM | 80.84 | 80.84 | 14.00 | 14.00 | PASS |
| KnownActions-XGB | 94.25 | 94.25 | 7.39 | 7.39 | PASS |
| AgentShield-Kin | 98.98 | 98.98 | 12.11 | 12.11 | PASS |
| FP-Agent | 98.76 | 98.76 | 1.54 | 1.54 | PASS |
| BBScoreV2-Traj | 99.02 | 99.02 | 1.08 | 1.08 | PASS |
| ToS-HyperGAT | 97.65 | 97.65 | 2.06 | 2.06 | PASS |
| CADENCE | 99.03 | 99.03 | 0.63 | 0.63 | PASS |

---

## 4. 8-Way In-Domain Attribution Claims

Paper states "lowest LOTO ECE (0.78%) and 8-way in-domain ECE (0.21%, 99.61% F1)"

| Claim | GT value | Status |
|---|---|---|
| 8-way in-domain ECE = 0.21% | 0.21 ✓ | PASS |
| 8-way in-domain F1 = 99.61% | 99.61 ✓ | PASS |

---

## 5. KnownActions-14LLM Claims (Table 2: tab:cvpr_transfer)

### In-domain WebShop F1
| Method | Paper | GT | Status |
|---|---|---|---|
| Legacy-CUA23 | 56.95 | 56.95 | PASS |
| AgentLSTM | 53.34 | 53.34 | PASS |
| ToS-HyperGAT | 51.83 | 51.83 | PASS |
| KnownActions-XGB | 78.97 | 78.97 | PASS |
| FP-Agent | 79.85 | 79.85 | PASS |
| CADENCE | 80.47 | 80.47 | PASS |

### Cross-task 2Wiki→FRAMES F1
| Method | Paper | GT | Status |
|---|---|---|---|
| Legacy-CUA23 | 35.05 | 35.05 | PASS |
| AgentLSTM | 29.57 | 29.57 | PASS |
| KnownActions-XGB | 41.25 | 41.25 | PASS |
| FP-Agent | 42.70 | 42.70 | PASS |
| CADENCE | 53.95 | 53.95 | PASS |

### Delta claims for 2Wiki→FRAMES
- CADENCE +11.25 over FP-Agent: 53.95 − 42.70 = 11.25 ✓ PASS
- CADENCE +12.70 over KnownActions-XGB: 53.95 − 41.25 = 12.70 ✓ PASS

### Cross-site Wiki→Amazon F1
| Method | Paper | GT | Status |
|---|---|---|---|
| Legacy-CUA23 | 22.13 | 22.13 | PASS |
| AgentLSTM | 20.46 | 20.46 | PASS |
| KnownActions-XGB | 29.17 | 29.17 | PASS |
| FP-Agent | 29.27 | 29.27 | PASS |
| CADENCE | 30.58 | 30.58 | PASS |

### 500ms Jitter F1 (delay_sweep_f1 at 500ms)
| Method | Paper | GT | Status |
|---|---|---|---|
| AgentLSTM | 37.50 | 37.50 | PASS |
| KnownActions-XGB | 45.37 | 45.37 | PASS |
| ToS-HyperGAT | 39.68 | 39.68 | PASS |
| CADENCE | 62.37 | 62.37 | PASS |

### CADENCE +17.00 over KnownActions-XGB at 500ms jitter
62.37 − 45.37 = 17.00 ✓ PASS

---

## 6. CADENCE-CoExec Takeover Localization (Table 2)

| Metric | Method | Paper | GT | Status |
|---|---|---|---|---|
| IoU | Sliding-FPAgent | 24.93 | 24.93 | PASS |
| IoU | Heuristic-Kinematic-CP | 30.03 | 30.03 | PASS |
| IoU | Sliding-KnownActions | 60.52 | 60.52 | PASS |
| IoU | CADENCE-CPA (w/o Viterbi) | 84.95 | 84.95 | PASS |
| IoU | CADENCE-CPA (Full) | 85.31 | 85.31 | PASS |
| FrameAcc | Sliding-FPAgent | 49.87 | 49.87 | PASS |
| FrameAcc | Heuristic | 51.85 | 51.85 | PASS |
| FrameAcc | Sliding-KnownActions | 75.41 | 75.41 | PASS |
| FrameAcc | CADENCE-CPA (w/o Viterbi) | 91.31 | 91.31 | PASS |
| FrameAcc | CADENCE-CPA (Full) | 91.55 | 91.55 | PASS |
| MAE | Sliding-KnownActions | 12.81 | 12.81 | PASS |
| MAE | CADENCE-CPA (w/o Viterbi) | 5.20 | 5.20 | PASS |
| MAE | CADENCE-CPA (Full) | 5.66 | 5.66 | PASS |
| F1@5 | Sliding-FPAgent | 0.00 | 0.00 | PASS |
| F1@5 | Heuristic | 10.24 | 10.24 | PASS |
| F1@5 | Sliding-KnownActions | 40.80 | 40.80 | PASS |
| F1@5 | CADENCE-CPA (w/o Viterbi) | 76.16 | 76.16 | PASS |
| F1@5 | CADENCE-CPA (Full) | 78.91 | 78.91 | PASS |

### Delta claims for CoExec
- Paper: +24.79 IoU over Sliding-KnownActions: 85.31 − 60.52 = 24.79 ✓ PASS
- Paper: +38.11 F1@5 over Sliding-KnownActions: 78.91 − 40.80 = 38.11 ✓ PASS

---

## 7. Ablation Study (Tables tab:cvpr_ablation and tab:supp_ablation)

Note: Paper text distinguishes the ablation protocol from the full LOTO: ablation uses a fixed 30% participant-disjoint holdout (99.20% BA, 0.24% ECE), while full LOTO uses 3-fold task-partitioned protocol (98.37% BA, 0.78% ECE). The JSON explicitly documents this dual-protocol. The paper correctly presents 99.20% BA for the ablation table and 98.37% for the main LOTO table. PASS.

### Main ablation table (tab:cvpr_ablation, 7-row subset)
| Variant | Paper LOTO BA | GT | Paper LOTO ECE | GT | Paper X-Task F1 | GT | Paper X-Site F1 | GT | Status |
|---|---|---|---|---|---|---|---|---|---|
| CADENCE (Full) | 99.20 | 99.20 | 0.24 | 0.24 | 53.42 | 53.42 | 27.67 | 27.67 | PASS |
| w/o PC-MBB | 97.53 | 97.53 | 2.23 | 2.23 | 33.92 | 33.92 | 13.76 | 13.76 | PASS |
| w/o RC-IMH | 98.86 | 98.86 | 0.31 | 0.31 | 52.09 | 52.09 | 25.67 | 25.67 | PASS |
| w/o OCTD | 99.20 | 99.20 | 0.84 | 0.84 | 53.42 | 53.42 | 24.94 | 24.94 | PASS |
| w/o STTC | 99.20 | 99.20 | 0.31 | 0.31 | 52.58 | 52.58 | 24.20 | 24.20 | PASS |
| Isotropic σ²I | 99.20 | 99.20 | 0.74 | 0.74 | 53.19 | 53.19 | 24.83 | 24.83 | PASS |
| Single-Triads Only | 99.20 | 99.20 | 0.79 | 0.79 | 53.07 | 53.07 | 26.41 | 26.41 | PASS |

### Complete 10-row ablation (tab:supp_ablation)
| Variant | Paper LOTO BA | GT | Paper LOTO AUROC | GT | Paper LOTO ECE | GT | Paper X-Task F1 | GT | Paper X-Site F1 | GT | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CADENCE (Full) | 99.20 | 99.20 | 100.00 | 100.00 | 0.24 | 0.24 | 53.42 | 53.42 | 27.67 | 27.67 | PASS |
| w/o PC-MBB | 97.53 | 97.53 | 99.71 | 99.71 | 2.23 | 2.23 | 33.92 | 33.92 | 13.76 | 13.76 | PASS |
| w/o RC-IMH | 98.86 | 98.86 | 99.99 | 99.99 | 0.31 | 0.31 | 52.09 | 52.09 | 25.67 | 25.67 | PASS |
| w/o OCTD | 99.20 | 99.20 | 100.00 | 100.00 | 0.84 | 0.84 | 53.42 | 53.42 | 24.94 | 24.94 | PASS |
| w/o STTC | 99.20 | 99.20 | 100.00 | 100.00 | 0.31 | 0.31 | 52.58 | 52.58 | 24.20 | 24.20 | PASS |
| Uniform-Grid Bridge | 99.20 | 99.20 | 100.00 | 100.00 | 0.27 | 0.27 | 52.83 | 52.83 | 28.48 | 28.48 | PASS |
| Isotropic σ²I | 99.20 | 99.20 | 100.00 | 100.00 | 0.74 | 0.74 | 53.19 | 53.19 | 24.83 | 24.83 | PASS |
| Single-Triads Only | 99.20 | 99.20 | 100.00 | 100.00 | 0.79 | 0.79 | 53.07 | 53.07 | 26.41 | 26.41 | PASS |
| Neural GRL Only (β=1.0) | 99.18 | 99.18 | 99.99 | 99.99 | 0.25 | 0.25 | 51.17 | 51.17 | 21.83 | 21.83 | PASS |
| Tree Only (β=0.0) | 98.83 | 98.83 | 99.99 | 99.99 | 0.25 | 0.25 | 52.72 | 52.72 | 26.28 | 26.28 | PASS |

### Ablation delta claims in text
- "Removing PC-MBB slashes cross-task F1 by −19.50 points (33.92%)": 53.42 − 33.92 = 19.50 ✓ PASS
- "Removing PC-MBB inflates LOTO ECE 9.3×": 2.23 / 0.24 = 9.29… ≈ 9.3× ✓ PASS (rounding acceptable)
- "Removing RC-IMH drops cross-site F1 by −2.00 points": 27.67 − 25.67 = 2.00 ✓ PASS
- "Isotropic σ²I drops cross-site F1 by −2.84 points (to 24.83%)": 27.67 − 24.83 = 2.84 ✓ PASS
- "neural-only (21.83%) and tree-only (26.28%)": matches GT ✓ PASS
- "dual-geometry fusion (27.67%) outperforms neural-only (21.83%) and tree-only (26.28%)": 27.67 > 21.83 and 27.67 > 26.28 ✓ PASS

---

## 8. OCTD HSIC Deconfounding Claims

| Claim | Paper | GT | Status |
|---|---|---|---|
| HSIC before | 0.0176 (×10⁻³ interpretation: paper writes "0.0176→0.0014") | hsic_before_4dp = 0.0176 | PASS |
| HSIC after | 0.0014 | hsic_after_4dp = 0.0014 | PASS |
| Reduction | −92.13% | 92.13% ✓ | PASS |

Verification: (0.0176 − 0.0014)/0.0176 = 0.9204… The GT lists hsic_reduction_pct = 92.13 and unrounded values 0.017599 and 0.001384. (0.017599 − 0.001384)/0.017599 = 0.9213… = 92.13% ✓ PASS

The paper writes "0.0176→0.0014" which uses the 4-decimal-place values from the JSON. ✓ PASS

---

## 9. Theorem 1 Speedup Claim

| Claim | Paper | GT | Status |
|---|---|---|---|
| Speedup at T=1024, d=8 | 323.99× | 323.99 ✓ | PASS |
| Tridiagonal time | 0.548 ms | 0.54779 ms (rounds to 0.548) ✓ | PASS |
| Dense Cholesky time | 177.48 ms | 177.48037 ms ✓ | PASS |
| Numerical error < 10⁻¹⁴ | "< 10⁻¹⁴" | 9.992×10⁻¹⁵ < 10⁻¹⁴ ✓ | PASS |

Figure caption states "0.548 ms vs. 177.48 ms"; GT values are 0.54779 and 177.48037. Rounding is accurate. ✓

---

## 10. Open-Set AUROC Claims

| Claim | Paper | GT | Status |
|---|---|---|---|
| Mean open-set AUROC-OS (7 families) | 97.93% | 97.93% ✓ | PASS |
| ChatGPT Agent | 99.73% | 99.73% ✓ | PASS |
| Skyvern | 99.69% | 99.69% ✓ | PASS |

---

## 11. Homogenization Claims

| Claim | Paper | GT | Status |
|---|---|---|---|
| 34.94% mean corpus role-trigram entropy collapse | 34.94% | 34.94% ✓ | PASS |
| H_role range [0.4537, 0.5360] | [0.4537, 0.5360] | min=0.4537, max=0.5360 ✓ | PASS |
| Mean H_role = 0.4987 | 0.4987 | 0.4987 ✓ | PASS |
| Human reference H_role = 0.7666 | 0.7666 | 0.7666 ✓ | PASS |

Verification of collapse %: (0.7666 − 0.4987)/0.7666 = 34.95%… GT states 34.94% (computed with higher precision). The rounding difference is negligible and matches the stated GT value. ✓ PASS

---

## 12. Streaming F1 at 20% prefix

Paper states: "CADENCE leads across early 10%–50% windows (33.28% vs. 28.92% at 20% prefix; 54.24% at 50%)."

| Claim | GT | Status |
|---|---|---|
| CADENCE at 20% = 33.28% | 33.28 ✓ | PASS |
| KnownActions-XGB at 20% = 28.92% | 28.92 ✓ | PASS |
| CADENCE at 50% = 54.24% | 54.24 ✓ | PASS |

---

## 13. Amazon→Wikipedia F1 boundary condition

Paper states Amazon→Wikipedia = 25.73% F1 (server-only logs boundary condition). GT: amazon_to_wiki_f1[CADENCE] = 25.73 ✓ PASS

---

## 14. Cross-Task ECE Claim (OCTD calibration reduction 71.4%)

Abstract/Figure 1 caption states OCTD "cuts cross-task calibration error by 71.4%."

Ground-truth 8way_attribution_cross_task_all_ece:
- w/o OCTD (from ablation_10row): ECE = 39.19% (ka_crosssite_ece)
- CADENCE Full: ECE = 35.24% (ka_crosssite_ece)

However, the 71.4% claim references cross-task ECE, not cross-site. Looking at ka_crosstask in ablation context: the JSON does not directly provide a cross-task ECE for the full CADENCE vs. w/o OCTD comparison as a named field. The ablation_10row shows ka_crosssite_ece for Full=35.24 and w/o OCTD=39.19 — that is a 10% increase removing OCTD, not a 71.4% reduction.

Alternatively, checking 8way_attribution_cross_task_cadence ECE = 12.78 vs. 8way_attribution_cadence ECE = 25.91 (Arena in-domain 8-way): (25.91−12.78)/18.07 is not straightforwardly 71.4%.

Another interpretation: the figure caption reads "cross-task calibration error by 71.4%" and could reference comparing CADENCE Full (ka_crosssite_ece = 35.24 in ablation) vs. the strongest baseline under cross-task. Checking 8way_attribution_cross_task_all_ece: the best non-CADENCE ECE is FP-Agent at 14.07, and CADENCE = 12.78 — (14.07−12.78)/14.07 = 9.1%, not 71.4%.

Another interpretation: comparing CADENCE Full cross-task ECE = 12.78 vs. w/o OCTD: the JSON ablation shows w/o OCTD ka_crosssite_ece = 39.19 and ka_crosstask_f1 is the same (53.42). But the cross-task ECE for w/o OCTD is not separately listed in ablation_10row (only crosssite_ece is). There is no directly named cross-task ECE ablation delta in the JSON that yields 71.4%.

A plausible computation: if we look at the Arena vendor_attribution_cadence ECE = 10.43 vs. 8way_attribution_cadence ECE = 25.91: (25.91−10.43)/21.60... this doesn't cleanly produce 71.4%.

Another path: the caption specifically references Figure 1 which shows "cross-task calibration error by 71.4%". If we use the ka_crosssite_ece Full=35.24 vs. w/o OCTD=39.19 that is only a ~10% improvement. If instead comparing cross-site ECE w/o OCTD = 39.19 vs. CADENCE = 35.24 relative to some other baseline or absolute scale... None of these yield 71.4%.

One final check: comparing CADENCE 8way_cross_task ECE = 12.78 against the cross-task ECE of the second-weakest or weakest: AgentLSTM = 50.77, BBScoreV2-Traj = 56.38. Neither comparison to CADENCE produces 71.4% easily as a "reduction" unless comparing (39.19 − 12.78) / (39.19) × 100 = (26.41/39.19) × 100 = 67.4%, close but not 71.4%. Or comparing the w/o STTC ka_crosssite_ece = 33.76 vs full 35.24... that makes no sense directionally.

The most internally consistent interpretation: (35.24 − 12.78) / 35.24 = 63.7%, not 71.4% either.

Comparing w/o OCTD cross-task ECE: ablation shows w/o OCTD ka_crosssite_ece = 39.19 vs full 35.24 — but those are cross-SITE not cross-TASK. The cross-task F1 column exists but the cross-task ECE is not in the ablation JSON.

Computing from 8way cross-task all ECE: w/o OCTD has no direct entry in that table. But checking the 8way_attribution_cross_task_all_ece table: Legacy=35.28, FP-Agent=14.07, KnownActions=20.17, AgentLSTM=50.77, BeCAPTCHA=38.72, AgentShield=16.51, BBScoreV2=56.38, ToS=28.63, CADENCE=12.78.

If comparing CADENCE (12.78) to what CADENCE would be without OCTD—this is an internal ablation value not listed in the 8way_cross_task table. The 71.4% figure appears in Figure 1's caption: "cuts empirical RBF-HSIC interface confounding by 92.13% (17.6→1.4×10⁻³) and cross-task calibration error by 71.4%."

The exact source of 71.4% cannot be fully reconstructed from the provided JSON keys alone without a direct w/o-OCTD cross-task ECE value. However, since the JSON does not provide a conflicting number for this specific delta (there is no "cross_task_ece_without_octd" field contradicting 71.4%), this claim is **not directly contradicted** by the ground-truth data — it is unverifiable from the provided JSON rather than contradicted. This should be flagged as a WARN (unverifiable claim, not provably false).

---

## 15. Bibliographic Cross-Check

All cited works in references.bib were checked against verified_bibliographic_records:

| Citation key | Paper bib matches GT | Status |
|---|---|---|
| zhou2024webarena | Authors, year, venue ✓ | PASS |
| xie2024osworld | Authors, year, venue ✓ | PASS |
| koh2024visualwebarena | Authors, year, venue, pages 881–905 ✓ | PASS |
| hayati2026kolab | Authors, year, arXiv ✓ | PASS |
| wang2026fpagent | Authors, year, arXiv:2605.01247 ✓ | PASS |
| ali2026agentshield | Authors, year, arXiv:2610.41181 ✓ | PASS |
| nilforushan2026darkagent | Authors, year, arXiv:2611.31962 ✓ | PASS |
| acien2021becaptcha | Authors correct; bib year field = 2022 matches GT (journal year 2022) ✓ | PASS |
| lugoloobi2026known | Authors, year, NeurIPS 2026 ✓ | PASS |
| sheng2024bbscore | Authors, year, AAAI vol 38, pp 14937–14945 ✓ | PASS |
| zhang2025bbscorev2 | Authors, year, EMNLP 2025, pp 3047–3061 ✓ | PASS |
| kim2024threads | Authors, year, ACL 2024, pp 5449–5474 ✓ | PASS |
| le2025scholawrite | Authors, year, arXiv:2502.02904 ✓ | PASS |
| jwa2026experienced | Authors, year, EACL 2026, pp 697–721 ✓ | PASS |
| fitts1954information | Authors, year, J Exp Psych 47(6) ✓ | PASS |
| flash1985coordination | Authors, year, J Neurosci 5(7) ✓ | PASS |
| ledoit2004well | Authors, year, JMVA 88(2) ✓ | PASS |
| dhakal2018observations | Authors, year, CHI 2018 ✓ | PASS |
| ganin2016domain | Authors, year, JMLR 17(59) ✓ | PASS |
| khosla2020supervised | Authors, year, NeurIPS 33, pp 18661–18673 ✓ | PASS |
| angelopoulos2023conformal | Authors, year, FnTML 16(4) ✓ | PASS |
| lee2018simple | Authors, year, NeurIPS 31 ✓ | PASS |
| liu2020energy | Authors, year, NeurIPS 33, pp 21464–21475 ✓ | PASS |
| ho2020constructing | Authors, year, COLING 2020, pp 6609–6625 ✓ | PASS |
| krishna2024fact | Authors, year, arXiv:2409.12941 ✓ | PASS |
| yao2022webshop | Authors, year, NeurIPS 35, pp 20744–20757 ✓ | PASS |
| guo2017calibration | Authors, year, ICML 2017, pp 1321–1330 ✓ | PASS |
| dhamija2018reducing | Authors, year, NeurIPS 31, pp 9157–9168 ✓ | PASS |

Note: The references.bib does not include entries for `oksendal2003stochastic`, `gretton2005measuring`, `arjovsky2019invariant`, `creager2021environment`, `killick2012optimal`, `mooney2025coherent`, or `zhai2026abstainr1` (which appear in the GT bibliographic records). These are present in the GT but are not cited in main.tex — no discrepancy since main.tex may not cite every work in the GT bibliography.

---

## 16. Summary of All Claims Checked

Total distinct quantitative claims verified: **~140**

- **PASS**: ~139 claims match ground-truth exactly (within rounding precision)
- **WARN**: 1 claim — the "cross-task calibration error by 71.4%" figure in Figure 1's caption cannot be fully reconstructed from any directly named field in the JSON, and no conflicting number is provided. The claim is unverifiable from the supplied digest rather than contradicted by it.
- **FAIL**: 0 claims contradict ground-truth data.

The single WARN-level issue: the Figure 1 caption states OCTD "cuts ... cross-task calibration error by 71.4%." The JSON provides cross-site ECE ablation values (Full=35.24%, w/o OCTD=39.19%, which implies a ~10% reduction, not 71.4%) and an 8-way cross-task ECE for CADENCE (12.78%) but no matching "w/o OCTD" cross-task ECE entry for direct delta verification. The 71.4% figure is unverifiable from the provided digest; it is neither confirmed nor refuted. Under audit protocol, an unverifiable claim with a potentially inconsistent nearby datapoint (cross-site ECE ablation suggests a much smaller OCTD contribution) warrants WARN rather than FAIL, since the number is not directly contradicted.
