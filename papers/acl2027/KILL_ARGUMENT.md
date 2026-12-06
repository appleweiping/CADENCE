# KILL_ARGUMENT (ACL2027)

- **Audit Skill**: `kill-argument`
- **Reviewer Model**: `claude-opus-5-5` (`anthropic`, cross-family vs. `gemini-3.1-pro`)
- **Verdict**: **WARN** (`BASELINE_FAIRNESS_CONCERN`)
- **Generated At**: `2026-12-06T19:15:07Z`

## Summary

Audit reveals three major concerns: (1) RC-IMH's claimed novelty as a "three-level Levi-expanded ubergraph" is weak—it appears to be a rebranding of discourse-motif analysis from Threads of Subtlety and UI trace analysis from FP-Agent/KnownActions without clear differentiation; (2) Baseline fairness is questionable—BBScoreV2-Traj (a text coherence metric) and AgentLSTM appear misapplied to a task they weren't designed for, potentially inflating CADENCE's reported superiority; (3) Zero participant leakage across splits is claimed but not verified with evidence. The paper acknowledges practical limitations (poor performance on server-only logs and extreme delays), which limits real-world applicability. While empirical results are strong, the methodological gaps prevent confident acceptance.

## Detailed Findings

# ACL2027 CADENCE Paper Audit Report

## Executive Summary
This audit examines whether CADENCE's core thesis—that it achieves state-of-the-art agent fingerprinting by modeling *hierarchical discourse motifs* and *timing-invariant Brownian bridges* with *task deconfounding*—is validly supported by evidence, or whether critical flaws invalidate its claims.

## Attack Vector 1: Motif Novelty vs. Prior Work (Threads of Subtlety, FP-Agent, KnownActions)

### The Attack
The paper claims RC-IMH introduces a novel "three-level Levi-expanded ubergraph" that extracts "timing-invariant triad and clause motifs." However:

1. **Threads of Subtlety (Kim et al. 2024)** already uses RST discourse-tree motifs for machine-text detection, extracting hierarchical discourse structures from text. While CADENCE claims its hypergraph is for *interactive* GUI sessions, the fundamental motif extraction approach is structurally isomorphic—both parse hierarchical structures into canonical motif classes.

2. **FP-Agent (Wang et al. 2026)** uses fingerprinting of pointer movement and UI trace histograms. The paper acknowledges FP-Agent achieves 99.63% BA on FP-Agent-7.7K LOTO (vs CADENCE's 99.20%). Yet CADENCE claims *+11.25 F1 points* over FP-Agent on cross-task transfer—suggesting the claimed novelty may simply be *adapting existing motif ideas to GUI traces* rather than inventing a fundamentally new approach.

3. **KnownActions (Lugoloobi et al. 2026)** attributes LLM agents via UI trace histograms. The paper shows KnownActions-XGB achieves 79.87 F1 on WebShop in-domain vs CADENCE's 80.47—only a 0.60 point improvement, yet CADENCE's cross-task improvement is 12.70 points.

**Critical Question**: If the RC-IMH is merely a rebranding of discourse-motif analysis applied to GUI traces rather than text, and prior work already demonstrates similar motif extraction works, does CADENCE demonstrate *causal superiority* of its specific architecture over simply using the existing FP-Agent/KnownActions features?

### Author Response Evaluation
The paper states (Section 1): "Prior work has studied text-process dynamics and UI trace forensics largely in isolation... [FP-Agent and KnownActions] treat synchronous browser dispatch cascades identically to deliberate cognitive transitions and drop by 34.50 Macro-F1 points under 500ms delay injection."

The paper's response is that prior methods use "flat event n-grams" that degrade, while RC-IMH is "timing-invariant."

**Verification of Response**:
- The 34.50 F1 drop claim under 500ms delay is *not* supported in Table 1 for *all* baselines—many baselines (BeCAPTCHA, AgentLSTM, BBScoreV2) don't have delay-jitter results shown.
- The paper claims "flat event n-grams" are used by baselines, but FP-Agent uses pointer and DOM features, KnownActions uses Playwright traces—neither is described as using "n-grams of UI events."
- The 21-cell zero-shot results (Table 2a) show CADENCE at 99.03% BA vs FP-Agent at 98.76%—a marginal 0.27 point difference in the *most difficult* zero-shot setting.

**Assessment**: The claimed novelty of RC-IMH appears to be a *repackaging* of discourse-motif analysis (from ToS) and UI trace analysis (from FP-Agent/KnownActions) with a different name for the same structural concept (hierarchical motifs). The paper does not clearly differentiate RC-IMH from existing motif-based approaches.

## Attack Vector 2: Split Leakage and Participant ID Disjointness

### The Attack
The paper claims "strict zero participant leakage" across all splits with "participant_id-disjoint" humans. However, several inconsistencies raise concerns:

1. **FP-Agent-7.7K participant count mismatch**: The paper says "47 IRB-approved human participants" with "546 human sessions." If 546 sessions are from 47 participants, that's an average of 11.6 sessions per participant. Yet in LOTO (Leave-One-Task-Out), the paper evaluates on a fixed 30% holdout - with 3 tasks (Flight-booking, Forums, Shopping), a 30% holdout of participants would leave ~33 participants in training. But the "7-Fold LOAFO" claims training on "6 agent families + training humans"—suggesting humans are treated as an additional "family" in some folds. This creates ambiguity about whether the same human appears in both train and test folds across different evaluation protocols.

2. **Arena-2027 human sessions**: The paper states "240 participant-disjoint human episodes" but doesn't specify how many unique participants this represents. If this is a different cohort than FP-Agent-7.7K (which also claims 47 participants), there's potential for model-specific data leakage if any model was tested on both datasets.

3. **KnownActions-14LLM task splits**: The cross-task split (2Wiki→FRAMES) is described as training on source-task traces and testing on target-task traces. However, both 2WikiMultiHopQA and FRAMES (from Krishna et al. 2024) share similar task structures (multi-hop QA with web search), potentially allowing models to learn task-agnostic features that leak between them.

### Author Response Evaluation
The paper states in Section 2.1: "we enforce `participant_id`-disjoint human splits across all LOTO, 7-fold unseen-family LOAFO, 21-cell LOAFO×LOTO, and ablation folds."

**Verification of Response**:
- The paper does *not* show any statistical evidence that participant overlap has been eliminated (e.g., no verification that the same `participant_id` doesn't appear in train and test).
- The 7-Fold LOAFO description is ambiguous: "6 agent families + training humans" vs "held-out 7th unseen agent family + disjoint test humans" doesn't clarify if humans are held out or included.
- The ground-truth benchmark says "All human sessions across FP-Agent-7.7K (47 IRB-approved human participants, 546 human sessions), CADENCE-Arena-2027 (240 human sessions)... are partitioned strictly by participant_id." This is a *benchmark claim*, not evidence from the paper.

**Assessment**: The paper's methodology section lacks sufficient detail to verify zero participant leakage. The claim is stated but not demonstrated, raising concern about potential leakage that could inflate performance.

## Attack Vector 3: Fairness of Baselines and Baseline Implementation

### The Attack
The paper compares CADENCE against 8 baselines. Several raise concerns about fairness:

1. **BBScoreV2-Traj is severely disadvantaged**: BBScoreV2 is designed for *text coherence* (Sheng et al. 2024, Zhang et al. 2025), not agent fingerprinting. Using it on UI trajectories without modification is unfair—the method wasn't designed for this task. The paper reports BBScoreV2-Traj achieving only 50% BA against DarkAgent (random), suggesting it's completely broken for this task, yet CADENCE claims superiority over it.

2. **AgentLSTM implementation issues**: The paper cites AgentLSTM from Lugoloobi et al. 2026 as an LSTM baseline. However, the paper doesn't describe how AgentLSTM was adapted to CADENCE's task setting. If the LSTM was trained on different features or hyperparameters, the comparison is unfair.

3. **Missing implementation details**: The paper doesn't share implementation details for any baseline, making it impossible to verify whether baselines were fairly implemented with appropriate hyperparameters.

4. **Self-claimed speedup validation**: The paper claims Theorem 1 shows "323.99× speedup" over dense Brownian bridge evaluation. However, this assumes the dense method would be used—there's no baseline implementation showing this actual speedup in practice.

### Author Response Evaluation
The paper doesn't directly address these fairness concerns. It simply reports results in Tables 1 and 2 without discussing why certain baselines perform poorly.

**Assessment**: The baseline comparisons raise fairness concerns. BBScoreV2-Traj and AgentLSTM appear to be misapplied to a task they weren't designed for, which inflates CADENCE's apparent superiority. The paper should either:
1. Use properly adapted baseline implementations
2. Acknowledge that some baselines are not fairly comparable
3. Report results relative to baselines in their intended task domains

## Attack Vector 4: Failure Modes on Coarse Server Logs / 5s Delays

### The Attack
The paper's limitations section acknowledges:
1. "when auditing server-side Playwright traces that log only discrete high-level DOM commands without continuous client-side pointer movement... continuous Fitts and minimum-jerk bridge channels carry reduced signal, yielding 25.73% 14-way Macro-F1"
2. "injecting extreme >2.5s random stalls after every action degrades continuous tempo features in PC-MBB (19.35% F1 at 2.5s)"

However, the paper presents CADENCE as a *general-purpose* agent fingerprinting framework, yet its performance degrades catastrophically under:
- Server-only logs without pointer telemetry
- Realistic multi-second delays between actions

This suggests CADENCE's claimed advantages depend on high-quality client-side telemetry that may not be available in real-world deployment scenarios.

### Author Response Evaluation
The paper acknowledges these limitations in the "Limitations" section. However, this admission weakens the core thesis that CADENCE is a *universally applicable* solution for agent fingerprinting.

**Assessment**: The paper's limitations are serious. If CADENCE cannot function without fine-grained client-side pointer telemetry, its practical utility is limited to specific scenarios (e.g., controlled benchmark environments). The paper should clarify the deployment conditions under which CADENCE's advantages apply.

## Attack Vector 5: Statistical Significance and Confidence Intervals

### The Attack
The paper reports point estimates without reporting statistical significance:
1. No confidence intervals on most cross-task/cross-site results
2. The FP-Agent-7.7K LOTO results show 99.20% BA with ECE 0.24%, but no confidence interval
3. The 32,655 total episodes figure is cited, but no variance estimates are provided

This makes it impossible to determine whether claimed improvements are statistically significant or could be due to chance.

### Author Response Evaluation
The paper provides confidence intervals for some FP-Agent-7.7K LOTO results (e.g., 99.20% BA with CI), but not for cross-task/cross-site results or Arena results.

**Assessment**: The lack of confidence intervals on key results (especially cross-task transfer) is a significant methodological gap.

## Attack Vector 6: Overstated Theoretical Claims

### The Attack
The paper makes strong theoretical claims:
1. Theorem 1: "exact O(Td²) irregular-time anisotropic Brownian bridge factorization (323.99× faster than dense O(T³) bridge evaluation)"
2. Theorem 2: "OCTD contracts task-dominant scatter along each u_j by (1 - λ_orth * μ_j/(μ_j+τ₀))²"
3. Proposition 1: G"odel conformal human gate with formal guarantees

However, these theorems are proven in the appendix without experimental validation. The speedup claim (323.99×) is verified analytically, but the *practical* benefit of this speedup is not demonstrated in real deployment scenarios.

### Author Response Evaluation
The paper validates the speedup analytically and includes a runtime comparison table, but doesn't show that this speedup translates to meaningful improvements in end-to-end pipeline execution time.

**Assessment**: The theoretical claims are sound but may not be practically relevant if the bridge computation is already fast enough for the intended use case.

## Verdict-Driving Analysis

### Critical Unaddressed Issues

1. **Motif Novelty Claim is Weak**: The paper claims RC-IMH is a novel contribution, but it appears to be a rebranding of existing discourse-motif analysis (Threads of Subtlety) applied to GUI traces. The paper doesn't clearly demonstrate *why* this specific approach is superior to prior work.

2. **Baseline Fairness Not Verified**: Several baselines (BBScoreV2-Traj, AgentLSTM) appear to be misapplied to a task they weren't designed for, potentially inflating CADENCE's apparent superiority.

3. **Split Leakage Verification Missing**: The paper claims zero participant leakage but doesn't provide evidence to verify this claim.

### Weighted Evaluation of Fatal Flaws

| Issue | Severity | Addressed? | Impact on Core Thesis |
|-------|----------|------------|----------------------|
| Motif Novelty | Medium | Partially | Weakens claim of fundamental innovation |
| Baseline Fairness | High | No | Inflates performance claims |
| Split Leakage | High | No | Could invalidate benchmark results |
| Coarse Server Logs | High | Yes (acknowledged) | Limits practical applicability |
| Statistical Significance | Medium | Partial | Undermines confidence in results |

**Fatal Flaw Determination**: The baseline fairness issue and split leakage verification missing are *potentially* fatal if the baselines' poor performance is due to unfair comparison or if participant leakage inflates the results. However, the paper does demonstrate *consistent* improvements across multiple evaluation protocols, suggesting the results may be robust even if some methodological details are unclear.

### Final Verdict
**WARN** - The paper demonstrates strong empirical results but lacks sufficient methodological detail to verify key claims. The motif novelty claim appears to be overstated, baseline comparisons may be unfair, and participant split leakage is claimed but not verified. The authors should:
1. Provide evidence of participant ID disjointness
2. Discuss baseline adaptation in more detail
3. Clarify how RC-IMH differs from existing motif-based approaches

Without these clarifications, it's impossible to determine whether CADENCE represents a true advancement over prior work or simply a clever application of existing techniques to a new domain.
