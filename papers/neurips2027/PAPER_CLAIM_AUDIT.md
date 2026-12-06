# PAPER_CLAIM_AUDIT (NEURIPS2027)

- **Audit Skill**: `paper-claim-audit`
- **Reviewer Model**: `gpt-6.2-astra` (`openai`, cross-family vs. `gemini-3.1-pro`)
- **Verdict**: **WARN** (`CLAIMS_MATCH_WITH_SCOPE_AND_EVIDENCE_GAPS`)
- **Generated At**: `2026-12-06T20:27:50Z`

## Summary

The manuscript's numeric result tables and headline margins agree with the benchmark digest, including the 32,655-entry total, 99.03% balanced accuracy on the strict 21-cell grid, and 323.99× per-trajectory timing ratio. The full-corpus wording needs to account for the explicitly sampled analyses, and performance leads should retain their metric, comparator, and split boundaries. The digest does not substantiate several auxiliary claims, including the qualitative handoff trace, exact bootstrap configuration, and end-to-end runtime and memory figures.

## Detailed Findings

## 1. Audit scope and result

I compared the supplied `neurips2027/main.tex` and `references.bib` with the benchmark digest. The numerical result cells and the headline empirical comparisons agree with their corresponding digest entries. The remaining findings concern claim scope and evidence coverage, especially the blanket no-subsampling wording, the distinction between point-estimate leads and statistical superiority, and assertions that require episode-level traces or reproducibility artifacts.

## 2. Dataset counts and split protocols

| Benchmark | Verification |
|---|---|
| CADENCE-Arena-2027 | 8 models × 12 clean runs = 96 clean episodes. Across four regimes this yields 384 agent-regime entries, including the 96 Vanilla entries. Adding 240 human sessions gives 624 entries. The clean-only training and zero-shot evaluation on unseen wrappers match the digest. |
| FP-Agent-7.7K | 546 human sessions from 47 participants + 7,182 agent sessions = 7,728. The seven agent families and three tasks agree with the digest. The 7-fold LOAFO protocol holds out one family per fold. The 21-cell grid holds out both one family and one task, leaving 6 × 2 = 12 eligible agent family–task pairs per cell. The held-out task is excluded from all training actors, the held-out family is excluded across all training tasks, and test humans are participant-disjoint. The approximately 342 held-out family–task agent episodes per cell agree with the digest. |
| KnownActions-14LLM | 23,103 valid episodes across 14 LLMs and five tasks, including 10,963 FRAMES episodes. The stated cross-task and cross-site comparisons use source-only training and target-only testing. The balanced homogenization analysis draws 14 × 400 = 5,600 agent episodes from the existing corpus and uses the 546-session human reference. |
| CADENCE-CoExec | 400 human-to-agent + 400 agent-to-human + 400 multi-turn episodes = 1,200. Participant disjointness is supported. The stated 840/360 counts are arithmetically consistent with 70%/30%, but the digest does not verify that allocation. |
| Four-benchmark total | 624 + 7,728 + 23,103 + 1,200 = 32,655 episode entries. |

The setup phrase “without dataset subsampling” is accurate only when scoped to the full-corpus benchmark totals. The manuscript explicitly reports a balanced 5,600-episode homogenization sample and identifies the cross-task ablation as a FRAMES subset. The fixed participant-disjoint 30% human holdout also distinguishes the ablation from the main FP-Agent LOTO evaluation.

## 3. Arena and FP-Agent detection

- **Arena and FP-Agent comparison table.** All 90 numeric cells agree with the digest across nine methods, four Arena BA columns, and the BA/ECE pairs for 3-fold LOTO, 7-fold LOAFO, and the strict 21-cell grid. The displayed best and second distinct values agree with the entries.
- **Arena prose, abstract, and conclusion.** CADENCE BA is 97.92% on Vanilla, Delay, and GhostBSpline and 96.45% on DarkAgent. The cited baseline scores and the 72.06%–82.35% GhostBSpline range for FP-Agent and AgentShield-Kin agree. The GhostBSpline lead is 97.92 − 89.71 = 8.21 points. DarkAgent leads are 96.45 − 55.88 = 40.57 points over AgentLSTM, 96.45 − 50.00 = 46.45 over FP-Agent and AgentShield-Kin, and 96.45 − 61.76 = 34.69 over ToS-HyperGAT. AgentLSTM is the highest-scoring dedicated detector, and ToS-HyperGAT is the highest-scoring external comparator overall on DarkAgent. CADENCE's DarkAgent AUROC and ECE are 98.86% and 6.24%.
- **FP-Agent split-specific results.** On the strict 21-cell grid, CADENCE leads at 99.03% BA, 100.00% AUROC, and 0.63% ECE. The runner-up BA is 99.02%, a 0.01-point gap. The text explicitly calls this a point-estimate lead in the main comparison, which is the scope supported by the digest. On main LOTO, CADENCE has 98.37% BA, 99.96% AUROC, and the lowest ECE at 0.78%, with a Legacy-CUA23-to-CADENCE ECE ratio of 16.83/0.78 ≈ 21.6. The three task-level BAs match and average to 98.37% at the reported precision. All seven family-level BAs match and average to 99.27%, and LOAFO AUROC is 99.99%.
- **Attribution and open set.** FP-Agent 8-way in-domain Macro-F1/ECE are 99.61%/0.21%. Cross-task Macro-F1/BA/ECE are 66.47%/72.79%/12.78%, and 12.78% is the lowest ECE among the nine methods. All seven reported unseen-family AUROCs match and average to 97.93%. Arena vendor and 8-way attribution Macro-F1 values of 80.19% and 23.97% match. The attribution scores alone do not establish the proposed explanation involving sibling checkpoints.

## 4. KnownActions transfer, streaming, and timing

- **Attribution table and prose.** All 32 populated KnownActions result cells in the joint attribution/CoExec table match. On WebShop, the reported CADENCE, KnownActions-XGB, and FP-Agent F1/ECE pairs match. On 2Wiki→FRAMES, CADENCE achieves 53.95% Macro-F1 and 55.93% BA. The F1 margins are 53.95 − 42.70 = 11.25 points and 53.95 − 41.25 = 12.70 points. CADENCE leads WebShop→DeepShop at 57.81% F1 and Wikipedia→Amazon at 30.58% F1 and 33.70% BA. The reverse-direction limitation also matches, with 25.73% for CADENCE and 34.69% for Legacy-CUA23. The digest supports the directional performance gap. Establishing its cause would require evidence isolating pointer-trace availability.
- **Streaming.** CADENCE leads the four methods in the digest at the evaluated 10%, 20%, 35%, and 50% prefixes. The cited 21.02%, 33.28%, and 54.24% CADENCE values and the 28.92% comparison at 20% match. KnownActions-XGB leads at the evaluated 75% and 100% prefixes.
- **Timing sweep.** At 500 ms, KnownActions-XGB drops from 79.87% to 45.37%, a 34.50-point decrease, and CADENCE scores 62.37%, a 17.00-point lead. CADENCE/KnownActions-XGB scores are 33.78%/42.05% at 1.0 s, 19.35%/33.74% at 2.5 s, and 13.07%/20.45% at 5.0 s. The stated deterioration is supported at these tested settings. The sweep does not isolate the normalized bridge clock as the cause or measure the proposed fallback's effectiveness.
- **Other boundaries.** The WebGames comparison matches at 37.21% F1 and 5.65% ECE for CADENCE versus 40.54% F1 and 14.36% ECE for KnownActions-XGB. The ECE ratio is 14.36/5.65 ≈ 2.54. On 14-fold unseen-LLM evaluation, CADENCE's 64.21% AUROC-OS and 54.44% OSCR match, as do KnownActions-XGB's 66.42% and 59.00%.

## 5. CoExec and ablations

All 24 CoExec metric cells match. The full model reports 85.31% temporal IoU, 91.55% frame accuracy, 5.66-event switch MAE, and 78.91% switch F1@5. Sliding-KnownActions is the best external comparator on IoU and switch F1@5, yielding gains of 85.31 − 60.52 = 24.79 points and 78.91 − 40.80 = 38.11 points. The full model improves IoU by 0.36 points, frame accuracy by 0.24 points, and switch F1@5 by 2.75 points over its no-Viterbi variant. The no-Viterbi variant has the better switch MAE, at 5.20 versus 5.66 events. These metrics support localization within the stated tolerance and a measurable boundary error. The qualitative example's 3.3 s and 20.1 s handoffs, 0.17-to-0.94 probability change, and absence of interior flips require the underlying trace or rendered figure.

All 40 displayed ablation cells match. The full ablation baseline of 99.20% BA and 0.24% ECE belongs to the fixed 30% participant-disjoint human holdout. The 98.37% BA and 0.78% ECE in the main comparison belong to the full-human 3-fold LOTO evaluation. Recomputed deltas below use variant minus full model and are in percentage points.

| Variant | FP-LOTO BA | FP-LOTO ECE | KA cross-task F1 | KA cross-site F1 |
|---|---:|---:|---:|---:|
| Without PC-MBB | −1.67 | +1.99 | −19.50 | −13.91 |
| Without RC-IMH | −0.34 | +0.07 | −1.33 | −2.00 |
| Without OCTD | 0.00 | +0.60 | 0.00 | −2.73 |
| Without STTC | 0.00 | +0.07 | −0.84 | −3.47 |
| Uniform-grid bridge | 0.00 | +0.03 | −0.59 | +0.81 |
| Isotropic bridge | 0.00 | +0.50 | −0.23 | −2.84 |
| Single-triad motifs | 0.00 | +0.55 | −0.35 | −1.26 |
| Neural-only | −0.02 | +0.01 | −2.25 | −5.84 |
| Tree-only | −0.37 | +0.01 | −0.70 | −1.39 |

The quoted ECE ratios are correct: 2.23/0.24 ≈ 9.3, 0.84/0.24 = 3.5, and 0.79/0.24 ≈ 3.29. The OCTD relative ECE reduction is (0.84 − 0.24)/0.84 ≈ 71.4%. The full model beats both single branches on cross-site F1, while the uniform-grid variant has the highest cross-site F1 in this ablation. Calibration benefits depend on the benchmark and metric. The digest's cross-site ECE increases from 33.76% without STTC to 35.24% with the full model, even as cross-site F1 improves. The ablation substantiates the specific gains reported in the manuscript and warrants keeping broader claims about component complementarity tied to the measured outcomes.

## 6. HSIC, homogenization, sensitivity, and runtime

- **HSIC.** The exact values, 0.017598842999272012 and 0.0013843404232798842, give a 92.1339% relative reduction. The reported 92.13% and the displayed endpoints of 0.0176 and 0.0014 round correctly. The percentage uses the unrounded inputs. This is an empirical RBF-HSIC result. The monotonicity result in the proof concerns linear-kernel HSIC.
- **Homogenization.** The human corpus entropy is 0.7666, with 121 observed trigrams out of 125. The 14 LLM corpus entropies span 0.4537–0.5360 and average approximately 0.498736 from the per-actor values, which rounds to 0.4987. The relative reduction against the human reference rounds to 34.94%. All 45 reported values across the 15 actor triples match their digest entries for corpus entropy, top-1 motif concentration, and distinct trigram count. The model range of 26–40 distinct trigrams agrees. The reduction applies to normalized corpus-level role-trigram entropy on the sampled corpora.
- **Sensitivity.** Across the five latent dimensions, sampled Macro-F1 and AUROC round to the stated ranges of 0.277–0.286 and 0.808–0.813. Macro-F1 rises at every sampled OCTD strength, from 0.2494 to 0.2866. This monotonicity is specific to Macro-F1 and the sampled settings. The blend values at 0.25 and 0.45, their F1 advantage over both single-branch endpoints, BA of 0.2987 at 0.25, and the lowest blend-sweep ECE of 0.3524 at 0.45 all match. Uniform 14-class BA chance is 1/14 ≈ 0.0714.
- **Bridge timing.** The digest reports 0.54779 ms and 177.48037 ms at T = 1024, supporting the displayed 0.548 ms and 177.48 ms and the ratio 177.48037/0.54779 ≈ 323.99×. The maximum absolute difference is 9.992007221626409 × 10⁻¹⁵, which rounds to 9.99 × 10⁻¹⁵ and is below 10⁻¹⁴. The manuscript specifies d = 8, while the timing record lacks a channel-dimension field. The speedup measures a per-trajectory comparison against the tested dense implementation. The linear-in-T operation count assumes fixed d and precomputed channel covariance terms. Extending the timing result to an end-to-end runtime or to all Brownian-bridge implementations requires additional evidence.

## 7. Bibliography and evidence coverage

The supplied bibliography agrees with the corresponding verified records on the author lists as represented, titles, publication years, and bibliographic identifiers where supplied. The `acien2021becaptcha` key contains 2021, while its publication-year field correctly reports 2022. A few entries cite preprint versions where the digest also records a later venue. The bibliography metadata alone does not establish the FP-Agent 54-feature count or the manuscript's claims about prior implementations materializing dense inverses.

The digest cannot independently confirm the Arena checkpoint roster, stratified five-fold Arena and KnownActions implementation details, the CoExec train/test allocation, the 300–400 bootstrap resample count, the exact event tolerance encoded by `switch_f1_at_tol`, the qualitative session trace, or the contents of the linked figure files. It also does not verify the checklist's end-to-end runtime under 45 minutes, memory use of at most 8 GiB, deterministic reproduction, zero PII capture, or the claimed public provenance and licensing of all human traces. The digest supplies some 95% confidence intervals and confirms participant-disjoint splits, but participant disjointness alone does not establish the joint exchangeability required by the conformal human gate. Architecture dimensions and hyperparameters are manuscript specifications with no independent implementation record in the supplied evidence. The feature totals are internally consistent at 10 + 28 = 38, 18 + 6 + 6 + 10 + 4 = 44, and 38 + 44 = 82.

## 8. Verdict basis

The benchmark-supported result cells, headline deltas, corpus totals, and microbenchmark ratio agree with the supplied evidence. A warning is warranted for wording that could extend full-corpus coverage to subset analyses, for causal and localization interpretations that go beyond the measured endpoints, and for exact protocol, figure, and checklist details that require additional artifacts. The reported numbers establish the claimed leads as benchmark point estimates.
