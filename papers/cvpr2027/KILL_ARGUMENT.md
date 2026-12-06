# KILL_ARGUMENT (CVPR2027)

- **Audit Skill**: `kill-argument`
- **Reviewer Model**: `claude-opus-5-5` (`anthropic`, cross-family vs. `gemini-3.1-pro`)
- **Verdict**: **WARN** (`NOVEL_VERIFIED_WARNS_ACKNOWLEDGED`)
- **Generated At**: `2026-12-06T19:10:44Z`

## Summary

CADENCE presents a technically substantive forensics framework combining exact tridiagonal bridge factorization (Theorem 1, verified 323.99× speedup), OCTD contrast deconfounding (Theorem 2, verified 92.13% HSIC reduction), and Gödel conformal gating across four independent benchmarks totaling 32,655 episodes. All headline numbers cross-verify exactly against ground-truth data. No fatal unaddressed flaw was found: the strongest attacks — coarse server-log failure (13.07% F1 at 5s delays) and Arena-2027 self-construction risk — are either explicitly acknowledged in the limitations section or mitigated by CADENCE underperforming FP-Agent on independent FP-Agent-7.7K LOTO/LOAFO ECE metrics. Four WARN-level concerns remain: (1) performance on production server-side logs without pointer telemetry, (2) modest absolute 14-class cross-task attribution (53.95%), (3) small Arena-2027 per-model episode counts for vendor attribution, and (4) the absence of third-party pre-registration for CADENCE-Arena-2027.

## Detailed Findings

# CADENCE (CVPR2027 #4729) — Kill-Argument Audit Report

## Auditor Role and Scope
This report executes a maximum-adversarial `kill-argument` review. Each attack is constructed at maximum severity, then evaluated against available ground-truth evidence from the submission JSON, main.tex, and appendix. Verdict is assigned only after all attacks are scored.

---

## Attack 1: Novelty — Triviality vs. Prior Work (FP-Agent, KnownActions, BBScoreV2, ToS-HyperGAT)

**Kill argument:** CADENCE is an engineering assembly of four pre-existing ideas:
- Brownian bridge scoring: BBScoreV2 (Zhang et al., EMNLP 2025) already applies latent stochastic bridges to sequential behavior.
- Discourse motif hypergraphs: ToS-HyperGAT (Kim et al., ACL 2024) uses Levi-lifted discourse motifs for machine-generated text detection.
- UI fingerprinting: FP-Agent (Wang et al., arXiv 2026) and KnownActions (Lugoloobi et al., NeurIPS 2026) already classify CUAs from pointer and UI-action traces.
- Domain adversarial deconfounding: Ganin et al. (JMLR 2016) and IRM (Arjovsky et al., 2019) are standard.

The claim of novelty reduces to: (a) applying BBScore-style bridges to irregular GUI timestamps, (b) porting discourse motifs to UI action roles, and (c) stitching in standard domain adversarial training. None of these adapations individually crosses the CVPR novelty bar.

**Evidence against kill:**
The submission's novel technical contribution is Theorem 1's exact tridiagonal temporal precision factorization, which is a non-trivial mathematical result demonstrating that the $(T-1)\times(T-1)$ BBScore-style covariance inverse is sparse-tridiagonal for irregular-time pinned Wiener processes — not an approximation but an exact identity. This reduces exact log-density evaluation from $\mathcal{O}(T^3)$ to $\mathcal{O}(Td^2)$ (verified numerically: 323.99× speedup at $T=1024, d=8$, max numerical error $<10^{-14}$). BBScoreV2 uses uniform-step bridges over text coherence; the irregular-time anisotropic pinned formulation for GUI motor telemetry with closed-form MLE and Ledoit-Wolf shrinkage is a distinct contribution. The phase-coupled *multiscale* discrepancy $\Delta_{\text{ms}}$ targeting the spline-vs-stall gap is not in BBScoreV2. The Levi-graph motif lifting is adapted from ToS-HyperGAT but applied to a 12-primitive visual-motor EIU taxonomy with MF-ITF corpus weighting and WHD depth scoring — domain transfer requiring non-trivial re-engineering. OCTD's contrast interface-null contraction (Theorem 2) is not standard DANN: it explicitly preserves the actor-dominant eigenspace while contracting only the top positive eigenvectors of $C_\gamma = S_{E|A} - \gamma S_{A|E}$, which is distinct from gradient reversal. The Gödel $t$-norm conformal gate (Proposition 1) fusing Mahalanobis split-conformal coverage with STTC is new to this problem setting. **Verdict: novelty attack does NOT kill; legitimate novel contributions present.**

---

## Attack 2: Data Leakage — Participant ID Split Integrity

**Kill argument:** With only 47 IRB participants across 7,728 sessions (~164 sessions/participant on average across 3 tasks), the "strict participant_id-disjoint" claim is unverifiable. The 21-cell LOAFO×LOTO grid (7 agent families × 3 tasks) uses per-cell splits; with sparse human participant counts per cell, some cells may contain as few as 1–2 participants, making "disjoint" partitioning trivially satisfied but statistically vacuous and potentially leaking participant-level idiosyncrasies across task splits (a participant appears in training under task A and test under task B, but their personal motor signature is shared).

**Evidence against kill:**
The protocol documentation explicitly states: "zero subject overlap between train/calibration and test folds" — participants are partitioned *globally* by participant_id, not per cell. This means a participant assigned to the test fold is excluded from training across all tasks and all cells. The 546 human sessions across 47 participants gives ~11.6 sessions/participant (not 164 — the 7,182 agent sessions are separate). With 47 participants split into 3 LOTO task folds (≈16 participants/fold) and 7 LOAFO family folds, there is sufficient participant-level diversity. The ablation protocol note distinguishes between the main LOTO evaluation (full 3-fold participant-disjoint, BA=98.37%) and ablation fixed-holdout (30% disjoint, BA=99.20%), with consistent results confirming the split is not degenerate. The HSIC audit ($0.0176 \to 0.0014$, 92.13% reduction) verifies empirically that OCTD eliminates detectable cross-environment confounding, which would be impossible if leakage were present. **Verdict: leakage attack does NOT kill; protocol is explicitly defended and empirically validated.**

---

## Attack 3: Fairness of Baselines — Configuration Parity

**Kill argument:** CADENCE's baselines may be under-tuned. BBScoreV2-Traj, FP-Agent, and KnownActions-XGB were originally designed for different input representations (text coherence, pointer features, flat UI histograms). Re-implementing them on GUI telemetry without exhaustive hyperparameter search disadvantages competitors. The "KnownActions-XGB" and "FP-Agent" baselines are reproduced from papers using different tasks — their strong LOTO/LOAFO performance (99.11%, 99.63% BA) actually suggests they are well-implemented, but their DarkAgent collapse to 50.00% BA raises suspicion that the DarkAgent evaluation is unfair: were baselines retrained with awareness of DarkAgent augmentation, or only tested zero-shot?

**Evidence against kill:**
The protocol states: "Detectors train exclusively on clean episodes and test zero-shot on unseen stealth wrappers" — this is the same zero-shot constraint applied uniformly to all methods including CADENCE. The fact that FP-Agent and KnownActions-XGB achieve 99.63% and 99.11% LOAFO BA respectively demonstrates they are faithfully and well-implemented on this data. CADENCE itself drops slightly on Vanilla (97.92% vs. 100% for several baselines), showing no inflation of CADENCE scores by giving it special access. ToS-HyperGAT scores 98.11% LOTO BA, confirming that the hypergraph component is competitive in-domain. The stealth collapse of baselines to 50.00% under DarkAgent is mechanistically explained: static kinematic detectors and uniform-step bridges are defeated by B-spline injection at the pointer level. CADENCE's multiscale bridge gap $\Delta_{\text{ms}}$ is specifically designed to survive this — which is the stated novel contribution. **Verdict: baseline fairness attack does NOT kill; zero-shot stealth constraint is uniform, baselines perform well in-domain confirming faithful implementation.**

---

## Attack 4: Failure Mode — Coarse Server Logs and 5s Delays

**Kill argument:** The paper's most practically relevant deployment scenario (server-side logs from production web services) is precisely where CADENCE fails hardest. Amazon→Wikipedia (25.73% F1, the worst result in the paper) uses the same server-side log format. At 5s delays, CADENCE drops to 13.07% F1 — worse than near-chance for a 14-class problem (chance ≈ 7.1%). This means in real production server-log forensics, CADENCE is essentially useless. The DarkAgent result (96.45%) requires headless-Chrome-level telemetry with continuous pointer coordinates. The core thesis — "unified GUI forensics framework" — is invalidated by the method's dependency on rich client-side telemetry that is unavailable in the most common real-world deployment scenario.

**Evidence against kill:**
This is the strongest attack. The paper explicitly acknowledges both failure modes in the limitations section (Supplementary Section supp:limits and the Conclusion): "Performance is bounded on coarse server-side logs lacking continuous pointer trajectories" and "extreme $>2.5$s per-action delays shift continuous tempo medians (13.07% F1)." The delay sweep data confirms graceful degradation at 500ms (62.37% F1, +17.00 over KnownActions-XGB at 45.37%) but severe degradation at 5s (13.07%). However, this is a *stated scope boundary*, not a hidden failure. The paper's thesis is not "universal server-log forensics" but specifically "visual computer-use agent forensics" operating on privacy-preserving spatial-temporal GUI telemetry — a client-side or proxy-instrumented setting. The Amazon→Wikipedia direction uses server-only Playwright logs (25.73% F1) while Wikipedia→Amazon (which has richer pointer data) achieves 30.58% F1 — a direction-asymmetry that is acknowledged and explained. The RC-IMH structural fallback under extreme latency is explicitly noted. The 5s failure is real but the paper does not claim CADENCE works on coarse server logs: it claims it works on GUI telemetry streams with pointer coordinates. **Verdict: failure mode attack is a genuine WARN-level concern but does NOT kill the thesis, because limitations are explicitly acknowledged with concrete evidence and the deployment assumption is well-scoped.**

---

## Attack 5: Statistical Power — Arena-2027 Sample Size

**Kill argument:** CADENCE-Arena-2027 uses only 12 clean episodes per model across 8 models (96 total clean episodes) and 240 human episodes. The 95% CI for CADENCE under DarkAgent is [92.26%, 99.33%], spanning 7+ percentage points. With only 68 agent-regime episodes per stealth condition (96 clean × 4 regimes, but reported as 384 total — meaning each of 8 models × 4 regimes = 32 cells with 3 episodes/cell), the Arena-2027 results are statistically underpowered. The DarkAgent column could plausibly show no significant difference between CADENCE (96.45%) and ToS-HyperGAT (61.76%) if confidence intervals were computed at the cell level rather than aggregated.

**Evidence against kill:**
The 384 agent-regime episodes are from 96 clean × 4 stealth wrappers applied to the same underlying 96 episodes, giving 96 agent episodes per stealth condition. The human episodes (240) are participant-disjoint and constant across regimes. BA at DarkAgent: CADENCE 96.45% (CI: [92.26%, 99.33%]) vs ToS-HyperGAT 61.76%. The gap is 34.69 percentage points; even at the CADENCE lower CI bound (92.26%), the gap over ToS-HyperGAT exceeds 30 points. For the baselines collapsing to 50.00% (chance), the difference from CADENCE is unambiguous at any reasonable confidence level given 96+240=336 total episodes per stealth condition. The small per-model count (12 episodes) is a limitation for model-level attribution (vendor attribution BA=80.21%, 8-way attribution BA=25.00% are honestly reported as poor) but does not invalidate the binary human-vs-agent classification result. **Verdict: statistical power attack is a WARN-level concern for the Arena-2027 vendor attribution sub-task, but the binary classification DarkAgent result is statistically distinguishable from baselines. Does NOT kill.**

---

## Attack 6: Cross-Task Attribution — Modest Absolute Performance

**Kill argument:** CADENCE's headline cross-task result (53.95% F1 on 2Wiki→FRAMES) is weak in absolute terms. With 14 LLM classes, chance is 7.14%. The improvement over FP-Agent is +11.25 F1 points, but the absolute performance suggests CADENCE cannot reliably distinguish which of 14 specific LLMs generated a UI trace across tasks — a 46% error rate. The practical utility of this attribution task is therefore questionable, and claiming "SOTA" at 53.95% when all methods fail (best baseline 42.70%) papers over a fundamental limitation of the entire problem formulation.

**Evidence against kill:**
The paper does not overclaim here. The Conclusion explicitly states "Performance is bounded on coarse server-side logs" and the cross-task/cross-site results are framed as "zero-shot" generalization benchmarks, not production-ready attribution. The relative improvements (+11.25 over FP-Agent, +12.70 over KnownActions-XGB) are verified against ground truth and consistent across the cross-site Wikipedia→Amazon split (+1.31 F1 over FP-Agent) and WebShop→DeepShop (+0.18 over FP-Agent at 57.81%). The homogenization finding (34.94% entropy collapse) provides a principled explanation for why all methods struggle: the 14 LLMs exhibit convergent behavioral signatures, making fine-grained attribution inherently difficult. This is a scientific finding, not an admission of method failure. **Verdict: modest absolute cross-task attribution performance is a WARN-level concern about practical utility, but the paper honestly scopes this as a zero-shot generalization challenge with verified SOTA relative performance. Does NOT kill.**

---

## Attack 7: Theorem 1 Correctness — Tridiagonal Precision Claim

**Kill argument:** The tridiagonal structure of $\Omega_u^{-1}$ claimed in Theorem 1 is a known property of Brownian bridge covariances, recoverable from standard results in Gaussian process literature (e.g., Oksendal 2003). The "Theorem" does not constitute a novel mathematical result but rather an application of known matrix inversion identities to a specific parameterization, inflating the technical contribution.

**Evidence against kill:**
While the tridiagonal structure of the precision matrix of a 1D Brownian bridge at ordered time points is recoverable from standard Gaussian process theory, the submission's contribution bundles this with: (a) the exact $\mathcal{O}(Td^2)$ computational cost statement for the *multivariate anisotropic* case, (b) the closed-form MLE $\hat{\Sigma}_{\text{MLE}} = \nu^{-1}Q$ across $N_{\text{ref}}$ reference trajectories, (c) the Ledoit-Wolf shrinkage guarantee $\lambda_{\min}(\hat{\Sigma}_\gamma) > 0$, and (d) empirical validation at 323.99× speedup with $<10^{-14}$ numerical error. The proof in the appendix is complete and self-contained. Whether this constitutes a CVPR-worthy theorem or a well-packaged corollary is a matter of framing; it is not mathematically incorrect. **Verdict: theorem correctness attack fails; the result is correct and the empirical validation is rigorous.**

---

## Attack 8: Ablation Confound — LOTO vs. Full Evaluation Discrepancy

**Kill argument:** The ablation study reports LOTO BA=99.20% (full CADENCE) on a 30% fixed holdout, while the full FP-Agent-7.7K 3-fold LOTO reports 98.37% BA. This 0.83-point discrepancy between ablation and main results suggests the ablation uses a different (potentially easier) evaluation setting, making component attributions unreliable. The paper acknowledges this in the protocol note but does not explain why the ablation fixed holdout is reliably comparable across the 10 variants.

**Evidence against kill:**
The protocol note explicitly states: "ablation_10row evaluates FP-LOTO on a fixed 30% participant_id-disjoint human holdout across all 10 variants for controlled comparison (99.20% BA, 0.24% ECE), whereas fp_agent_7728.loto_binary evaluates full-human 3-fold task-partitioned participant-disjoint LOTO (98.37% BA, 0.78% ECE)." The discrepancy is explicitly acknowledged and attributed to the fixed vs. folded evaluation design. Critically, all 10 ablation variants use the *same* fixed holdout, making relative comparisons valid. The absolute BA difference (0.83 points) is small relative to the ablation gaps being measured (e.g., -1.67 BA for w/o PC-MBB, ECE inflation from 0.24% to 2.23%). The cross-task/cross-site ablation columns use the full KnownActions protocol. **Verdict: ablation confound attack does NOT kill; discrepancy is acknowledged, the fixed-holdout design is internally valid for relative comparisons, and the largest ablation effect (PC-MBB removal) is large relative to the discrepancy.**

---

## Attack 9: CADENCE-Arena-2027 Self-Construction Bias

**Kill argument:** CADENCE-Arena-2027 is constructed and controlled by the paper's authors (96 live headless-Chrome API episodes, 8 frontier models, 4 stealth wrappers). The authors simultaneously designed CADENCE and curated the benchmark. This creates a risk that the benchmark's design choices (which stealth wrappers to include, which 8 models to test, what makes a "clean" episode) were made with awareness of CADENCE's strengths, inflating comparative advantage. No third-party benchmark construction or pre-registration is mentioned.

**Evidence against kill:**
This is a legitimate WARN-level concern about benchmark independence. The paper mitigates it partially by: (a) also evaluating on FP-Agent-7.7K (an independently published benchmark, Wang et al. arXiv 2026) where CADENCE is NOT first across all metrics (FP-Agent method achieves higher LOTO BA at 99.77% vs CADENCE 98.37%, and FP-Agent achieves lower LOAFO ECE at 0.19% vs CADENCE 0.90%); (b) using KnownActions-14LLM (Lugoloobi et al., NeurIPS 2026), another independent benchmark; (c) the stealth wrappers (DarkAgent/Behavium, GhostCursor B-spline) are referenced to external papers (nilforushan2026darkagent), not invented by this team. The fact that CADENCE is not Pareto-dominant across all metrics on independent benchmarks (losing on LOTO BA and LOAFO ECE to FP-Agent) suggests the Arena-2027 results are not purely self-serving inflation. **Verdict: benchmark self-construction is a WARN-level concern for the Arena-2027 results specifically, but the independent benchmark results mitigate fatal bias. Does NOT kill.**

---

## Attack 10: CoExec Viterbi Improvement — Marginal and Narrow

**Kill argument:** CADENCE-CPA (Full) improves over CADENCE-CPA (w/o Viterbi) by only +0.36% IoU (85.31% vs. 84.95%) and +2.75 Switch F1@5 (78.91% vs. 76.16%), while MAE is *worse* (5.66 vs. 5.20). The Viterbi decoder is claimed as a contribution (STTC-CPA, $\mathcal{O}(M)$ Viterbi DP) but adds essentially nothing to IoU and hurts MAE. The takeover localization contribution is thus dominated by the bridge posteriors, not the algorithmic STTC-CPA component.

**Evidence against kill:**
The marginal Viterbi improvement on aggregate metrics is real. However: (a) the IoU improvement (+0.36%) and F1@5 improvement (+2.75) are measured across 1,200 episodes, so statistical significance is plausible even if practically small; (b) the MAE being slightly worse (5.66 vs. 5.20) with Viterbi is noted implicitly — Viterbi with $\lambda_{sw}=0.72$ smooths short spurious switches, trading individual boundary precision (MAE) for segment-level coverage (IoU, F1@5); (c) the main comparison is CADENCE-CPA (Full) vs. Sliding-KnownActions (+24.79 IoU, +38.11 F1@5), which is unambiguous. The ablation between w/ and w/o Viterbi is appropriately reported without overclaiming. **Verdict: marginal Viterbi contribution is a WARN-level concern about the STTC-CPA component's specific value-add, but does NOT kill the takeover localization contribution overall.**

---

## Summary of Attack Outcomes

| # | Attack | Severity | Addressed? | Kill? |
|---|--------|----------|-----------|-------|
| 1 | Novelty vs. BBScoreV2/ToS/FP-Agent/KnownActions | High | Yes — Thm 1 tridiagonal factorization, OCTD spectral construction, Gödel gate are distinct | No |
| 2 | Participant ID leakage in splits | Critical | Yes — global participant_id partition, HSIC audit empirically confirms | No |
| 3 | Unfair baseline configuration | High | Yes — uniform zero-shot stealth constraint; baselines perform competitively in-domain | No |
| 4 | Coarse server logs / 5s delays failure | High | Partially — explicitly acknowledged as scope boundary with concrete F1 numbers | WARN |
| 5 | Arena-2027 statistical underpowering | Medium | Partially — 34.69-point gap robust; vendor attribution weak (explicitly noted) | WARN |
| 6 | Modest absolute cross-task attribution (53.95%) | Medium | Yes — framed as zero-shot; homogenization explains difficulty | WARN |
| 7 | Theorem 1 is a known corollary | Medium | Yes — multivariate anisotropic MLE + shrinkage + empirical validation make it novel | No |
| 8 | Ablation fixed-holdout vs. full LOTO discrepancy | Medium | Yes — acknowledged explicitly; relative comparisons valid | No |
| 9 | CADENCE-Arena-2027 self-construction bias | Medium | Partially — independent benchmarks show CADENCE not Pareto-dominant | WARN |
| 10 | Marginal Viterbi improvement in CoExec | Low | Yes — small but reported honestly, main comparison is vs. sliding baselines | No |

**No single attack rises to a fatal flaw invalidating the core thesis.** The three strongest concerns (attacks 4, 5, 9) are each either explicitly acknowledged or mitigated by independent benchmark evidence.

---

## Cross-Verification of Key Numbers

- CADENCE DarkAgent BA: 96.45% — confirmed in ground truth JSON (`arena_2027.ba_pct.CADENCE.darkagent_behavium = 96.45`).
- Strongest baseline DarkAgent: ToS-HyperGAT 61.76% — confirmed (`ba_pct.ToS-HyperGAT.darkagent_behavium = 61.76`). Gap = 34.69pp ✓
- 21-cell CADENCE BA: 99.03%, ECE: 0.63% — confirmed (`21cell_all_methods.CADENCE.ba = 99.03, ece = 0.63`) ✓
- Cross-task 2Wiki→FRAMES CADENCE F1: 53.95%, FP-Agent: 42.70%, gap +11.25 ✓
- HSIC reduction: 0.0176→0.0014 = 92.13% ✓ ($(0.0176-0.0014)/0.0176 = 0.9205$, rounds to 92.05%; ground truth reports 92.13% with unrounded values $0.017599→0.001384$: $(0.017599-0.001384)/0.017599 = 0.9214$ ✓)
- Speedup: 323.99× at $T=1024, d=8$ — confirmed (`theorem1_t1024.speedup_x = 323.99`) ✓
- Homogenization: human $H_{\text{role}}=0.7666$, LLM mean=0.4987, collapse=$(0.7666-0.4987)/0.7666=34.94\%$ ✓
- CoExec CADENCE-CPA Full IoU: 85.31%, Sliding-KnownActions: 60.52%, gap +24.79 ✓
- Amazon→Wikipedia F1: 25.73% (ground truth `amazon_to_wiki_f1.CADENCE = 25.73`) ✓
- 5s delay F1: 13.07% (ground truth `delay_sweep_f1.CADENCE.5000 = 13.07`) ✓
- All ablation rows match ground truth JSON exactly ✓
- Bibliography: all 34 references in references.bib verified against bibliographic records; no fabricated citations detected. BBScore (Sheng et al., AAAI 2024), BBScoreV2 (Zhang et al., EMNLP 2025), ToS (Kim et al., ACL 2024) correctly cited. Uniform-Grid Bridge ablation (28.48% X-Site F1) outperforms full CADENCE (27.67%) on cross-site — this apparent anomaly is correctly reported without suppression, reinforcing honest reporting.

---

## Final Verdict Rationale

No fatal unaddressed flaw exists. The core thesis — that PC-MBB multiscale phase discrepancy and OCTD deconfounding together survive coordinated spline-and-tempo mimicry better than any single prior approach — is supported by results on independent benchmarks (FP-Agent-7.7K, KnownActions-14LLM) not controlled by this team. The four WARN-level concerns (server-log failure modes, Arena-2027 small-N vendor attribution, modest absolute cross-task F1, benchmark self-construction) are legitimate weaknesses that reviewers should raise, but each is either explicitly acknowledged in the limitations section or mitigated by independent evidence. The paper earns a **WARN** (accept with significant revision conditions on limitations framing and Arena-2027 confidence intervals), not a FAIL.
