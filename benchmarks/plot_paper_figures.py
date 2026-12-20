"""Generate all publication-grade vector PDF + 300-DPI PNG figures on pure #FFFFFF white backgrounds from real benchmark JSONs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Enforce strict pure white (#FFFFFF) backgrounds and clean vector fonts across all figures
plt.rcParams.update(
    {
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

PALETTE = {
    "CADENCE": "#1D4ED8",
    "FP-Agent": "#0F766E",
    "KnownActions-XGB": "#D97706",
    "AgentLSTM": "#7C3AED",
    "Legacy-CUA23": "#64748B",
    "ToS-HyperGAT": "#0284C7",
    "BBScoreV2-Traj": "#EA580C",
    "Human": "#0F766E",
    "Agent": "#BE123C",
}

CANONICAL_ACTOR_LABELS: dict[str, str] = {
    "Human_IRB_Reference": "Human Reference",
    "claude_opus_4_6": "claude-opus-4-6",
    "gemini_3_1": "gemini-3.1",
    "gemini_3_flash": "gemini-3-flash",
    "gemma-4-31B-it": "gemma-4-31B-it",
    "gemma_4_26B_A4B_it": "gemma-4-26B-A4B-it",
    "glm_4.6v": "glm-4.6v",
    "glm_4.6v_flash": "glm-4.6v-flash",
    "gpt_5_4": "gpt-5.4",
    "qwen3_5_27b": "qwen3.5-27b",
    "qwen3_5_9b": "qwen3.5-9b",
    "qwen3vl_30b_a3b": "qwen3vl-30b-a3b",
    "qwen3vl_8b": "qwen3vl-8b",
    "seed_2_lite": "seed-2-lite",
    "uitars_7b": "uitars-7b",
}

PDF_CLEAN_METADATA: dict[str, str | None] = {
    "Creator": None,
    "Producer": None,
    "Author": None,
    "Title": None,
    "CreationDate": None,
}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight", facecolor="#FFFFFF", metadata=PDF_CLEAN_METADATA)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig1_teaser(
    fp: dict[str, Any],
    ka: dict[str, Any],
    arena: dict[str, Any],
    coexec: dict[str, Any],
    out_dir: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.85), gridspec_kw={"width_ratios": [1.34, 0.92]})

    # Left: 5-pillar generalization & evasion comparison (%) — all 5 methods evaluated on all 5 pillars
    pillars = [
        "Cross-Task\n(FP-LOTO BA)",
        "Zero-Shot Grid\n(LOAFO×LOTO)",
        "Stealth Mimicry\n(DarkAgent BA)",
        "Cross-Task 14-LLM\n(2Wiki→FRAMES)",
        "Cross-Site 14-LLM\n(Wiki→Amazon)",
    ]
    methods = ["Legacy-CUA23", "FP-Agent", "KnownActions-XGB", "AgentLSTM", "CADENCE"]
    x = np.arange(len(pillars))
    width = 0.15

    for idx, m in enumerate(methods):
        vals = [
            100.0 * fp["loto_binary"][m]["macro_avg"]["ba"],
            100.0 * fp["loafo_x_loto_21cell"][m]["macro_avg_21_cells"]["ba"],
            100.0 * arena["evasion_detection_results"][m]["darkagent_behavium"]["ba"],
            100.0 * ka["cross_task_14way"]["2wikimultihop_to_frames"][m]["macro_f1"],
            100.0 * ka["cross_site_14way"]["wikipedia_to_amazon"][m]["macro_f1"],
        ]
        offset = (idx - 2) * width
        bars = ax1.bar(
            x + offset,
            vals,
            width=width * 0.92,
            label=m,
            color=PALETTE[m],
            edgecolor="#0F172A" if m == "CADENCE" else "none",
            linewidth=0.8 if m == "CADENCE" else 0.0,
            alpha=0.95 if m == "CADENCE" else 0.82,
        )
        if m == "CADENCE":
            for b in bars:
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    b.get_height() + 1.2,
                    f"{b.get_height():.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color="#1D4ED8",
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(pillars, fontsize=7.9)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 123)
    ax1.grid(axis="y")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) SOTA Generalization Across Shift & Coordinated Mimicry")
    ax1.legend(ncol=3, loc="upper right", fontsize=7.3)

    # Right: Causal Deconfounding & Calibration Audit (OCTD + STTC)
    audit = fp["causal_deconfounding_audit"]
    ab = coexec["ablation_10row"]
    categories = [
        "Task Confound\n10³×HSIC (↓)",
        "Cross-Task ECE\n10³×ECE (↓)",
        "Cross-Site 14-LLM\nMacro-F1 % (↑)",
    ]
    before_vals = [
        1000.0 * audit["hsic_before_octd"],
        1000.0 * ab["w/o OCTD (No Task Deconfounding)"]["fp_loto_ece"],
        100.0 * ab["w/o OCTD (No Task Deconfounding)"]["ka_crosssite_f1"],
    ]
    after_vals = [
        1000.0 * audit["hsic_after_octd"],
        1000.0 * ab["CADENCE (Full)"]["fp_loto_ece"],
        100.0 * ab["CADENCE (Full)"]["ka_crosssite_f1"],
    ]
    x2 = np.arange(len(categories))
    w2 = 0.34
    b_bef = ax2.bar(x2 - w2 / 2, before_vals, width=w2, label="Confounded (w/o OCTD)", color="#E11D48", alpha=0.84)
    b_aft = ax2.bar(x2 + w2 / 2, after_vals, width=w2, label="CADENCE (With OCTD)", color="#1D4ED8", alpha=0.95)
    for bars_g, clr in ((b_bef, "#9F1239"), (b_aft, "#1D4ED8")):
        for b in bars_g:
            ax2.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + 0.6,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold",
                color=clr,
            )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(categories, fontsize=7.9)
    ax2.set_ylabel("Scaled Metric Value")
    ax2.set_ylim(0, 35.5)
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) Contrast Task Deconfounding (OCTD)")
    ax2.legend(loc="upper left", fontsize=7.4)

    fig.tight_layout()
    _save(fig, out_dir, "fig1_cvpr_teaser")


def plot_fig2_evasion_and_transfer(
    ka: dict[str, Any],
    arena: dict[str, Any],
    out_dir: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 3.8))

    regimes = ["vanilla", "delay_jitter", "ghost_bspline", "darkagent_behavium"]
    reg_labels = ["Vanilla", "Arena-Delay", "GhostCursor", "DarkAgent"]
    methods = ["Legacy-CUA23", "FP-Agent", "KnownActions-XGB", "AgentLSTM", "BBScoreV2-Traj", "CADENCE"]

    x = np.arange(len(regimes))
    for m in methods:
        ys = [100.0 * arena["evasion_detection_results"][m][r]["ba"] for r in regimes]
        lw = 2.6 if m == "CADENCE" else 1.5
        mk = "o" if m == "CADENCE" else "s"
        ax1.plot(x, ys, marker=mk, linewidth=lw, label=m, color=PALETTE[m])
    ax1.axhline(50.0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels, fontsize=8.4)
    ax1.set_ylabel("Balanced Accuracy (%)")
    ax1.set_ylim(42, 104)
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("(a) Live Frontier CUA Adversarial Evasion")
    ax1.legend(loc="lower left", ncol=2, fontsize=7.4)

    # Panel (b): KnownActions 14-LLM Transfer Matrix
    settings = [
        ("2Wiki\n(In-Domain)", ka["indomain_14way"]["2wikimultihop"]),
        ("WebShop\n(In-Domain)", ka["indomain_14way"]["webshop"]),
        ("2Wiki→\nFRAMES", ka["cross_task_14way"]["2wikimultihop_to_frames"]),
        ("WebShop→\nDeepShop", ka["cross_task_14way"]["webshop_to_deepshop"]),
        ("Wiki→\nAmazon", ka["cross_site_14way"]["wikipedia_to_amazon"]),
        ("Amazon→\nWiki", ka["cross_site_14way"]["amazon_to_wikipedia"]),
    ]
    sub_m = ["KnownActions-XGB", "FP-Agent", "AgentLSTM", "ToS-HyperGAT", "CADENCE"]
    x2 = np.arange(len(settings))
    w = 0.15
    for idx, m in enumerate(sub_m):
        vals = [100.0 * d[m]["macro_f1"] for _, d in settings]
        ax2.bar(x2 + (idx - 2) * w, vals, width=w * 0.92, label=m, color=PALETTE[m])
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for lbl, _ in settings], fontsize=7.6)
    ax2.set_ylabel("14-Way Macro-F1 (%)")
    ax2.set_ylim(0, 102)
    ax2.grid(axis="y")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("(b) 14-LLM In-Domain, Cross-Task & Cross-Site Attribution")
    ax2.legend(loc="upper right", ncol=2, fontsize=7.3)

    fig.tight_layout()
    _save(fig, out_dir, "fig2_evasion_and_transfer")


def plot_fig3_deconfounding_tsne(fp: dict[str, Any], out_dir: Path) -> None:
    audit = fp["causal_deconfounding_audit"]
    sample = audit["tsne_sample"]
    before = np.array(sample["before_xy"])
    after = np.array(sample["after_xy"])
    t_idx = np.array(sample["task_idx"])
    task_names = fp["tasks"]
    t_colors = ["#E11D48", "#0D9488", "#D97706", "#6D28D9"]

    drop_pct = 100.0 * (1.0 - audit["hsic_after_octd"] / max(1e-8, audit["hsic_before_octd"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.6))
    for k, t_name in enumerate(task_names):
        mask = t_idx == k
        ax1.scatter(
            before[mask, 0],
            before[mask, 1],
            s=14,
            alpha=0.72,
            color=t_colors[k % len(t_colors)],
            label=f"Task: {t_name}",
        )
        ax2.scatter(
            after[mask, 0], after[mask, 1], s=14, alpha=0.72, color=t_colors[k % len(t_colors)], label=f"Task: {t_name}"
        )

    ax1.set_title(f"(a) Before OCTD: Task-Separated Islands\n(Kernel RBF-HSIC = {audit['hsic_before_octd']:.4f})")
    ax2.set_title(
        f"(b) After OCTD: Task-Null Projected Geometry\n(Kernel RBF-HSIC = {audit['hsic_after_octd']:.4f}, −{drop_pct:.2f}% Confounding)"
    )
    for ax in (ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="best", fontsize=7.8)

    fig.tight_layout()
    _save(fig, out_dir, "fig3_deconfounding_tsne")


def plot_fig4_homogenization_spectrum(ka: dict[str, Any], out_dir: Path) -> None:
    hom = ka["behavioral_homogenization_analysis"]
    actors = ["Human_IRB_Reference"] + sorted([k for k in hom if k != "Human_IRB_Reference"])
    canonical_names = [CANONICAL_ACTOR_LABELS.get(a, a) for a in actors]
    ents = [hom[a]["corpus_role_trigram_entropy"] for a in actors]
    concs = [100.0 * hom[a]["top1_motif_concentration"] for a in actors]

    order = np.argsort(ents)[::-1]
    names_sorted = [canonical_names[i] for i in order]
    ents_sorted = [ents[i] for i in order]
    concs_sorted = [concs[i] for i in order]
    colors = ["#0F766E" if names_sorted[i] == "Human Reference" else "#1D4ED8" for i in range(len(order))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.0), gridspec_kw={"width_ratios": [1.34, 0.9]})
    y_pos = np.arange(len(names_sorted))
    ax1.barh(y_pos, ents_sorted, color=colors, height=0.68, alpha=0.9)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names_sorted, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlabel("Normalized Role-Trigram Diversity Entropy $H_{\\mathrm{role}}$ (↑ More Diverse)")
    ax1.set_title("(a) Behavioral Homogenization Across 14 Frontier LLMs vs. Humans")
    ax1.grid(axis="x")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.scatter(ents_sorted[1:], concs_sorted[1:], s=52, color="#BE123C", alpha=0.85, label="14 Frontier LLMs")
    ax2.scatter([ents_sorted[0]], [concs_sorted[0]], s=115, marker="*", color="#0F766E", label="Human Reference")
    ax2.set_xlabel("Corpus Role-Trigram Entropy $H_{\\mathrm{role}}$")
    ax2.set_ylabel("Top-1 Motif Concentration (%)")
    ax2.set_title("(b) Diversity vs. Motif Monoculture")
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="best")

    fig.tight_layout()
    _save(fig, out_dir, "fig4_homogenization_spectrum")


def plot_fig5_streaming_delay_openset(ka: dict[str, Any], fp: dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.5, 3.55))

    # (a) Zero-retraining streaming early prefix curve
    pcts = ["10pct", "20pct", "35pct", "50pct", "75pct", "100pct"]
    x_p = [10, 20, 35, 50, 75, 100]
    for m in ("KnownActions-XGB", "AgentLSTM", "BBScoreV2-Traj", "CADENCE"):
        ys = [100.0 * ka["early_prefix_streaming_curve"][m][p]["macro_f1"] for p in pcts]
        ax1.plot(
            x_p,
            ys,
            marker="o" if m == "CADENCE" else "s",
            linewidth=2.4 if m == "CADENCE" else 1.4,
            label=m,
            color=PALETTE[m],
        )
    ax1.set_xlabel("Observed Episode Prefix (%)")
    ax1.set_ylabel("14-Way Macro-F1 (%)")
    ax1.set_title("(a) Zero-Retraining Streaming Prefix")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.2)

    # (b) Timing delay sweep
    delays = ["0", "500", "1000", "2500", "5000"]
    x_d = [0, 0.5, 1.0, 2.5, 5.0]
    for m in ("KnownActions-XGB", "AgentLSTM", "ToS-HyperGAT", "CADENCE"):
        ys = [100.0 * ka["timing_delay_perturbation_sweep"][m][d]["macro_f1"] for d in delays]
        ax2.plot(
            x_d,
            ys,
            marker="o" if m == "CADENCE" else "^",
            linewidth=2.4 if m == "CADENCE" else 1.4,
            label=m,
            color=PALETTE[m],
        )
    ax2.set_xlabel("Max Injected Per-Action Delay (seconds)")
    ax2.set_ylabel("14-Way Macro-F1 (%)")
    ax2.set_title("(b) Timing-Obfuscation Resilience")
    ax2.grid(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.2)

    # (c) Unseen-CUA-Family Open-Set AUROC-OS across 7 held-out families
    os_map = fp["loafo_openset_auroc_cadence"]["per_family"]
    cua_fams = sorted(os_map.keys())
    cua_os = [100.0 * float(os_map[f]) for f in cua_fams]
    xf = np.arange(len(cua_fams))
    ax3.bar(xf, cua_os, color="#1D4ED8", width=0.62, alpha=0.92, label="CADENCE Conformal Open-Set")
    ax3.axhline(
        float(np.mean(cua_os)),
        color="#0F766E",
        linestyle="--",
        linewidth=1.2,
        label=f"Mean = {np.mean(cua_os):.2f}%",
    )
    ax3.set_xticks(xf)
    ax3.set_xticklabels(cua_fams, rotation=26, ha="right", fontsize=7.4)
    ax3.set_ylabel("Open-Set AUROC-OS (%)")
    ax3.set_ylim(85, 102)
    ax3.set_title("(c) Zero-Shot Unseen-Family Open-Set")
    ax3.grid(axis="y")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(loc="lower right", fontsize=7.2)

    fig.tight_layout()
    _save(fig, out_dir, "fig5_streaming_delay_openset")


def plot_fig6_coexec_and_scaling(coexec: dict[str, Any], out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.3, 3.6), gridspec_kw={"width_ratios": [1.22, 0.94]})

    case = coexec["coexec_case_study"]
    raw_u_t = np.array(case["unit_times_ms"], dtype=np.float64) / 1000.0
    u_p = np.array(case["unit_agent_probs"], dtype=np.float64)
    keep_mask = np.ones(len(raw_u_t), dtype=bool)
    for k in range(1, len(raw_u_t)):
        if abs(raw_u_t[k] - raw_u_t[k - 1]) < 1e-3:
            keep_mask[k - 1] = False
    u_t = raw_u_t[keep_mask]
    u_p = u_p[keep_mask]

    ev_t = np.array(case["event_times_ms"]) / 1000.0
    gt_s = np.array(case["true_event_states"])

    ax1.fill_between(ev_t, 0, gt_s, step="post", color="#E11D48", alpha=0.14, label="Ground-Truth Agent Interval")
    ax1.plot(u_t, u_p, color="#1D4ED8", marker="o", markersize=3.5, linewidth=2.2, label="CADENCE Dual-Bridge P(Agent)")
    for k_i, sw_ms in enumerate(case["pred_switch_times_ms"]):
        ax1.axvline(
            sw_ms / 1000.0,
            color="#D97706",
            linestyle="--",
            linewidth=1.8,
            label="Detected Viterbi Handoff" if k_i == 0 else None,
        )
    ax1.set_xlabel("Session Time (seconds)")
    ax1.set_ylabel("Agent Control Probability")
    ax1.set_ylim(-0.04, 1.08)
    ax1.set_title("(a) Sub-Episode Human↔Agent Takeover Localization")
    ax1.grid(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.5)

    # (b) Theorem 1 O(Td^2) vs O(T^3 + T^2 d) scaling
    sc = coexec["theorem1_complexity_scaling"]
    ts = [int(k) for k in sc]
    fast_ms = [sc[str(k)]["cadence_tridiagonal_ms"] for k in ts]
    dense_ms = [sc[str(k)]["bbscore_dense_cholesky_ms"] for k in ts]
    speedup = sc["1024"]["speedup_x"]
    ax2.loglog(
        ts,
        dense_ms,
        marker="s",
        linewidth=2.0,
        color="#E11D48",
        label="Dense Matrix $\\mathcal{O}(T^3 + T^2 d)$ [BBScoreV2]",
    )
    ax2.loglog(
        ts,
        fast_ms,
        marker="o",
        linewidth=2.3,
        color="#1D4ED8",
        label="Tridiagonal Precision $\\mathcal{O}(Td^2)$ [CADENCE]",
    )
    ax2.set_xlabel("Episode Trajectory Length $T$ (log scale)")
    ax2.set_ylabel("Inference Latency per Trace (ms, log)")
    ax2.set_title(f"(b) Theorem 1 Exact Linear-Time Scaling ({speedup:.2f}×)")
    ax2.grid(True, which="both")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.3)

    fig.tight_layout()
    _save(fig, out_dir, "fig6_coexec_and_scaling")


def plot_fig7_sensitivity(coexec: dict[str, Any], out_dir: Path) -> None:
    sens = coexec["hyperparameter_sensitivity"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.2))

    d_keys = [int(k) for k in sens["latent_dim"]]
    d_vals = [100.0 * sens["latent_dim"][str(k)]["macro_f1"] for k in d_keys]
    ax1.plot(d_keys, d_vals, marker="o", linewidth=2.2, color="#1D4ED8")
    ax1.set_xlabel("Latent Dimension $d_{\\mathrm{lat}}$")
    ax1.set_ylabel("Cross-Site Macro-F1 (%)")
    ax1.set_title("(a) Bottleneck Dimension $d_{\\mathrm{lat}}$")
    ax1.grid(True)

    l_keys = [float(k) for k in sens["orth_strength"]]
    l_vals = [100.0 * sens["orth_strength"][str(k)]["macro_f1"] for k in sens["orth_strength"]]
    ax2.plot(l_keys, l_vals, marker="o", linewidth=2.2, color="#0F766E")
    ax2.set_xlabel("OCTD Contraction Strength $\\lambda_{\\mathrm{orth}}$")
    ax2.set_ylabel("Cross-Site Macro-F1 (%)")
    ax2.set_title("(b) Task Contraction $\\lambda_{\\mathrm{orth}}$")
    ax2.grid(True)

    b_keys = [float(k) for k in sens["neural_blend"]]
    b_vals = [100.0 * sens["neural_blend"][str(k)]["macro_f1"] for k in sens["neural_blend"]]
    ax3.plot(b_keys, b_vals, marker="o", linewidth=2.2, color="#6D28D9")
    ax3.set_xlabel("Dual-Tower Neural Weight $\\beta$")
    ax3.set_ylabel("Cross-Site Macro-F1 (%)")
    ax3.set_title("(c) Neural-Tree Fusion Weight $\\beta$")
    ax3.grid(True)

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    _save(fig, out_dir, "fig7_ablation_sensitivity")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    res_dir = repo_root / "benchmarks" / "results"
    out_dir = repo_root / "papers" / "shared_figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    fp = _load_json(res_dir / "fp_agent_7728.json")
    ka = _load_json(res_dir / "known_actions_14llm.json")
    arena = _load_json(res_dir / "cadence_arena_2027.json")
    coexec = _load_json(res_dir / "coexec_and_ablations.json")

    plot_fig1_teaser(fp, ka, arena, coexec, out_dir)
    plot_fig2_evasion_and_transfer(ka, arena, out_dir)
    plot_fig3_deconfounding_tsne(fp, out_dir)
    plot_fig4_homogenization_spectrum(ka, out_dir)
    plot_fig5_streaming_delay_openset(ka, fp, out_dir)
    plot_fig6_coexec_and_scaling(coexec, out_dir)
    plot_fig7_sensitivity(coexec, out_dir)
    print(f"Generated all 7 publication vector PDF + 300-DPI PNG figures in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
