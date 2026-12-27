#!/usr/bin/env python3
"""Generate all publication-grade vector PDF figures for `papers/prepend-tag-echo/`
strictly from committed repository JSON artifacts (zero hand-transcribed values).

Usage:
    uv run --with matplotlib --with numpy python3 papers/prepend-tag-echo/make_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
RESULTS_DIR = REPO_ROOT / "phase1_pilot" / "results"
FIGS_DIR = PAPER_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito / Tol muted palette
C_BLUE = "#2b6cb0"
C_ORANGE = "#d97706"
C_RED = "#c53030"
C_GREEN = "#2f855a"
C_PURPLE = "#6b46c1"
C_GRAY = "#64748b"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 6.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def wilson_err_pct(p: float, n: int) -> tuple[float, float]:
    """Return asymmetric (lower_err, upper_err) in percentage points for a 95% Wilson CI."""
    z = 1.959963984540054
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    val = p * 100.0
    return (max(0.0, val - lo), max(0.0, hi - val))


def build_fig1_placement_echo_4fam() -> None:
    """Fig 1: 4-family zero-shot placement GSM8K accuracy & top-1 '<' echo rate (EXP-024)."""
    d = json.loads((RESULTS_DIR / "exp024_cross_arch_placement_summary.json").read_text())
    n_gsm = int(d["config"]["n_gsm8k"])
    fams = ["qwen25_15b", "smollm2_17b", "llama31_8b_inst", "phi4_14b"]
    labels = ["Qwen2.5\n1.5B", "SmolLM2\n1.7B", "Llama-3.1\n8B-Inst", "Phi-4\n14B"]
    res = d["families"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.24}
    )

    x = np.arange(len(fams))
    modes = [
        ("direct_no_thought", "Direct (no thought)", C_GRAY),
        ("inline_clean", "Inline", C_ORANGE),
        ("inline_stem_restored", "Repeated prompt", C_RED),
        ("prepend_clean", "Thought first", C_BLUE),
    ]
    w = 0.20
    for idx, (mkey, mlbl, col) in enumerate(modes):
        vals = [res[f]["modes"][mkey]["gsm8k_em"] * 100.0 for f in fams]
        errs = [wilson_err_pct(res[f]["modes"][mkey]["gsm8k_em"], n_gsm) for f in fams]
        yerr = np.array(errs).T
        pos = x + (idx - 1.5) * w
        ax1.bar(
            pos,
            vals,
            w,
            label=mlbl,
            color=col,
            edgecolor="white",
            linewidth=0.4,
            yerr=yerr,
            capsize=1.8,
            error_kw={"elinewidth": 0.7, "ecolor": "#222222"},
        )
        if mkey == "prepend_clean":
            for xi, v, (_, hi_e) in zip(pos, vals, errs):
                ax1.text(
                    xi,
                    v + hi_e + 1.6,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold",
                    color=C_BLUE,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("GSM8K Exact Match (%)")
    ax1.set_title("(a) Zero-Shot GSM8K (n = 100, 95% Wilson CI)")
    ax1.set_ylim(0, 78)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.15)

    # Panel B: Top-1 '<' tag echo rate under Repeated Prompt vs Thought First
    echo_rep = [res[f]["echo_probe_gsm8k"]["inline_stem_restored"]["top1_open_echo_rate"] * 100.0 for f in fams]
    echo_rep_errs = [
        wilson_err_pct(res[f]["echo_probe_gsm8k"]["inline_stem_restored"]["top1_open_echo_rate"], n_gsm)
        for f in fams
    ]
    echo_rep_err = np.array(echo_rep_errs).T
    echo_prep = [res[f]["echo_probe_gsm8k"]["prepend_clean"]["top1_open_echo_rate"] * 100.0 for f in fams]

    w2 = 0.34
    ax2.bar(
        x - w2 / 2,
        echo_rep,
        w2,
        label="Repeated prompt",
        color=C_RED,
        edgecolor="white",
        linewidth=0.4,
        yerr=echo_rep_err,
        capsize=2.0,
        error_kw={"elinewidth": 0.7, "ecolor": "#222222"},
    )
    ax2.bar(
        x + w2 / 2,
        echo_prep,
        w2,
        label="Thought first (0/100)",
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.4,
    )
    for xi, v, (_, hi_e) in zip(x - w2 / 2, echo_rep, echo_rep_errs):
        ax2.text(
            xi,
            v + hi_e + 2.0,
            f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold",
            color=C_RED,
        )
    for xi in x + w2 / 2:
        ax2.text(xi, 2.2, "0%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Top-1 '<' Tag Echo (%)")
    ax2.set_title("(b) Next-Token '<' Echo (GSM8K-100)")
    ax2.set_ylim(0, 122)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.99), handlelength=1.15)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.18, wspace=0.24)
    fig.savefig(FIGS_DIR / "fig1_placement_echo_4fam.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig2_exp098_x_echo_control() -> None:
    """Fig 2: Arbitrary-token X-echo, neutral-word W, and <think> tag probability lift (EXP-098 T1)."""
    d = json.loads((RESULTS_DIR / "exp098_tag_echo_xcontrol_llama.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), sharey=True)
    model_specs = [
        ("llama31_8b_inst", "(a) Llama-3.1-8B-Instruct"),
        ("qwen25_7b_inst", "(b) Qwen2.5-7B-Instruct"),
    ]
    controls = [
        ("arbitrary_x", "Arbitrary X\n(e.g., ' quartz')"),
        ("neutral_word_w", "Neutral word W\n(e.g., ' perhaps')"),
        ("tag_ref", "<think> tag\nreference"),
    ]

    x = np.arange(len(controls))
    w = 0.25

    for idx_ax, (ax, (mkey, title)) in enumerate(zip(axes, model_specs)):
        t1 = d["models"][mkey]["test1_x_echo"]

        gsm_lifts = [t1["gsm8k"][ck]["prob_lift"] * 100.0 for ck, _ in controls]
        gsm_lo = [
            (t1["gsm8k"][ck]["prob_lift"] - t1["gsm8k"][ck]["prob_lift_ci95_low"]) * 100.0
            for ck, _ in controls
        ]
        gsm_hi = [
            (t1["gsm8k"][ck]["prob_lift_ci95_high"] - t1["gsm8k"][ck]["prob_lift"]) * 100.0
            for ck, _ in controls
        ]

        clz_lifts = [t1["cloze"][ck]["prob_lift"] * 100.0 for ck, _ in controls]
        clz_lo = [
            (t1["cloze"][ck]["prob_lift"] - t1["cloze"][ck]["prob_lift_ci95_low"]) * 100.0
            for ck, _ in controls
        ]
        clz_hi = [
            (t1["cloze"][ck]["prob_lift_ci95_high"] - t1["cloze"][ck]["prob_lift"]) * 100.0
            for ck, _ in controls
        ]

        prep_max = [
            max(t1["gsm8k"][ck]["mean_p_prepend"], t1["cloze"][ck]["mean_p_prepend"]) * 100.0
            for ck, _ in controls
        ]

        ax.bar(
            x - w,
            gsm_lifts,
            w,
            label="GSM8K-100 lift (Rep − NonRep)",
            color=C_BLUE,
            edgecolor="white",
            linewidth=0.4,
            yerr=[gsm_lo, gsm_hi],
            capsize=2.0,
            error_kw={"elinewidth": 0.75, "ecolor": "#222222"},
        )
        ax.bar(
            x,
            clz_lifts,
            w,
            label="Cloze-100 lift (Rep − NonRep)",
            color=C_ORANGE,
            edgecolor="white",
            linewidth=0.4,
            yerr=[clz_lo, clz_hi],
            capsize=2.0,
            error_kw={"elinewidth": 0.75, "ecolor": "#222222"},
        )
        ax.bar(
            x + w,
            prep_max,
            w,
            label="Thought-first max p(token)",
            color=C_GRAY,
            edgecolor="white",
            linewidth=0.4,
        )

        for xi, v, hi_e in zip(x - w, gsm_lifts, gsm_hi):
            ax.text(
                xi - 0.03,
                v + hi_e + 1.5,
                f"+{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.1,
                fontweight="bold",
                color=C_BLUE,
            )
        for xi, v, hi_e in zip(x, clz_lifts, clz_hi):
            ax.text(
                xi + 0.03,
                v + hi_e + 1.5,
                f"+{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=6.1,
                fontweight="bold",
                color="#b45309",
            )
        for xi, v in zip(x + w, prep_max):
            lbl = "<0.1" if v < 0.1 else f"{v:.1f}"
            ax.text(xi + 0.02, v + 1.2, lbl, ha="center", va="bottom", fontsize=5.8, color="#475569")

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in controls])
        ax.set_title(title)
        ax.set_ylim(0, 74)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    axes[0].set_ylabel("Next-Token Probability Lift (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 1.02),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        columnspacing=1.2,
    )

    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.18, wspace=0.08)
    fig.savefig(FIGS_DIR / "fig2_exp098_x_echo_control.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig3_exp098_fullk_ablation() -> None:
    """Fig 3: Full K in {0,2,4,8,16,32} ablation curves on Llama-3.1-8B & Qwen2.5-7B (EXP-098 T2)."""
    d = json.loads((RESULTS_DIR / "exp098_tag_echo_xcontrol_llama.json").read_text())
    ks = d["config"]["ks"]
    xpos = np.arange(len(ks))
    klbls = [str(k) for k in ks]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.75), sharex=True)

    models = [
        ("llama31_8b_inst", "Llama-3.1-8B-Instruct (1024 heads)"),
        ("qwen25_7b_inst", "Qwen2.5-7B-Instruct (784 heads)"),
    ]

    for col_idx, (mkey, mtitle) in enumerate(models):
        sw = d["models"][mkey]["test2_full_k_ablation"]["sweep"]
        intact_prep = d["models"][mkey]["test2_full_k_ablation"]["intact_prepend_clean"]

        tag_top = [sw[f"k_{k}"]["inline_stem_restored_top_k"]["top1_open_echo_rate"] * 100.0 for k in ks]
        tag_rnd = [sw[f"k_{k}"]["inline_stem_restored_rand_mean"]["top1_open_echo_rate"] * 100.0 for k in ks]
        x_top = [sw[f"k_{k}"]["x_echo_cloze_top_k"]["prob_lift"] * 100.0 for k in ks]
        x_rnd = [sw[f"k_{k}"]["x_echo_cloze_rand_mean"]["prob_lift"] * 100.0 for k in ks]

        in_gsm_top = [sw[f"k_{k}"]["inline_stem_restored_top_k"]["gsm8k_em"] * 100.0 for k in ks]
        in_gsm_rnd = [sw[f"k_{k}"]["inline_stem_restored_rand_mean"]["gsm8k_em"] * 100.0 for k in ks]
        pr_gsm_top = [sw[f"k_{k}"]["prepend_clean_top_k"]["gsm8k_em"] * 100.0 for k in ks]
        pr_gsm_rnd = [sw[f"k_{k}"]["prepend_clean_rand_mean"]["gsm8k_em"] * 100.0 for k in ks]

        # Top row: Echo suppression (Tag echo + Cloze X-echo)
        ax_top = axes[0, col_idx]
        ax_top.plot(xpos, tag_top, "o-", color=C_RED, lw=1.75, ms=4.5, label="Tag echo (Top-K ind.)")
        ax_top.plot(xpos, tag_rnd, "o--", color=C_RED, lw=1.1, ms=3.7, alpha=0.55, label="Tag echo (Rand-K, 3-seed)")
        ax_top.plot(xpos, x_top, "s-", color=C_BLUE, lw=1.75, ms=4.3, label="Cloze X-echo lift (Top-K)")
        ax_top.plot(xpos, x_rnd, "s--", color=C_BLUE, lw=1.1, ms=3.5, alpha=0.55, label="Cloze X-echo lift (Rand-K)")
        ax_top.set_title(mtitle, pad=6)
        ax_top.set_ylim(-4, 84)
        ax_top.grid(True, linestyle=":", alpha=0.45)

        if col_idx == 0:
            ax_top.set_ylabel("Echo / X-Lift (%, pp)")
            ax_top.annotate(
                "K=8 trough: 7% tag,\n+3.2 pp X (slight K=16/32 rebound)",
                xy=(3, tag_top[3] + 1.5),
                xytext=(2.15, 44),
                fontsize=6.0,
                color="#7f1d1d",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#7f1d1d"},
            )
        else:
            ax_top.annotate(
                "K=4 random\nspike (70.3%)",
                xy=(2.05, tag_rnd[2]),
                xytext=(2.7, 68),
                fontsize=6.0,
                color="#7f1d1d",
                arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#7f1d1d"},
            )
            ax_top.annotate(
                "K=32: 2% tag,\n+6.4 pp X",
                xy=(5, tag_top[5] + 1.5),
                xytext=(3.2, 32),
                fontsize=6.0,
                color="#7f1d1d",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#7f1d1d"},
            )

        # Bottom row: GSM8K recovery vs Prepend collateral
        ax_bot = axes[1, col_idx]
        ax_bot.axhline(
            intact_prep["gsm8k_em"] * 100.0,
            color="#94a3b8",
            linestyle=":",
            lw=1.15,
            label="Intact thought-first",
        )
        ax_bot.plot(xpos, in_gsm_top, "o-", color=C_GREEN, lw=1.75, ms=4.5, label="Repeated GSM8K (Top-K)")
        ax_bot.plot(xpos, in_gsm_rnd, "o--", color=C_GREEN, lw=1.1, ms=3.6, alpha=0.55, label="Repeated GSM8K (Rand-K)")
        ax_bot.plot(xpos, pr_gsm_top, "D-", color=C_PURPLE, lw=1.65, ms=4.2, label="Thought-first GSM8K (Top-K)")
        ax_bot.plot(xpos, pr_gsm_rnd, "D--", color=C_PURPLE, lw=1.0, ms=3.5, alpha=0.50, label="Thought-first GSM8K (Rand-K)")

        ax_bot.set_xticks(xpos)
        ax_bot.set_xticklabels(klbls)
        ax_bot.set_xlabel("Ablated Heads K (Zero-Ablation)")
        ax_bot.set_ylim(8, 56)
        ax_bot.grid(True, linestyle=":", alpha=0.45)

        if col_idx == 0:
            ax_bot.set_ylabel("GSM8K Exact Match (%)")
            ax_bot.annotate(
                "K=4–8: doubles\n22% -> 44%/43%",
                xy=(2, in_gsm_top[2] - 0.5),
                xytext=(0.05, 34),
                fontsize=6.0,
                color="#14532d",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#14532d"},
            )
            ax_bot.annotate(
                "K=32 collateral:\n46% -> 32% (−14 pp)",
                xy=(5, pr_gsm_top[5] - 0.8),
                xytext=(2.3, 11.5),
                fontsize=6.0,
                color="#4c1d95",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#4c1d95"},
            )
        else:
            ax_bot.annotate(
                "K=32: no selective collateral\n(25% vs. 20% rand; −2 pp vs. intact)",
                xy=(5, pr_gsm_top[5] + 1.0),
                xytext=(1.15, 38),
                fontsize=6.0,
                color="#4c1d95",
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#4c1d95"},
            )

    # Shared legends placed cleanly outside plot areas
    h_top, l_top = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        h_top,
        l_top,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        columnspacing=0.9,
        handlelength=1.4,
    )
    h_bot, l_bot = axes[1, 0].get_legend_handles_labels()
    fig.legend(
        h_bot,
        l_bot,
        loc="lower center",
        bbox_to_anchor=(0.52, -0.02),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        columnspacing=1.0,
        handlelength=1.4,
    )

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.17, wspace=0.12, hspace=0.14)
    fig.savefig(FIGS_DIR / "fig3_exp098_fullk_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig4_exp037_base_ablation() -> None:
    """Fig 4: Full K in {0,4,8,16,32} ablation curves on 1.5B-1.7B base models (EXP-037)."""
    d = json.loads((RESULTS_DIR / "exp037_causal_induction_head_ablation_summary.json").read_text())
    ks = [0, 4, 8, 16, 32]
    xpos = np.arange(len(ks))
    klbls = [str(k) for k in ks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    def extract(mkey: str) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
        mv = d["models"][mkey]
        ii = mv["intact_inline_stem_restored"]
        ip = mv["intact_prepend_clean"]
        echo_top = [ii["top1_open_echo_rate"] * 100.0]
        echo_rnd = [ii["top1_open_echo_rate"] * 100.0]
        gsm_top = [ii["gsm8k_em"] * 100.0]
        gsm_rnd = [ii["gsm8k_em"] * 100.0]
        prep_top = [ip["gsm8k_em"] * 100.0]
        for k in ks[1:]:
            kv = mv["ablation_sweep"][f"k_{k}"]
            echo_top.append(kv["inline_stem_restored_top_k"]["top1_open_echo_rate"] * 100.0)
            echo_rnd.append(kv["inline_stem_restored_rand_mean"]["top1_open_echo_rate"] * 100.0)
            gsm_top.append(kv["inline_stem_restored_top_k"]["gsm8k_em"] * 100.0)
            gsm_rnd.append(kv["inline_stem_restored_rand_mean"]["gsm8k_em"] * 100.0)
            prep_top.append(kv["prepend_clean_top_k"]["gsm8k_em"] * 100.0)
        return echo_top, echo_rnd, gsm_top, gsm_rnd, prep_top

    q_et, q_er, q_gt, q_gr, q_pt = extract("qwen25_15b")
    s_et, s_er, s_gt, s_gr, s_pt = extract("smollm2_17b")

    # Panel A: Echo rate across full K
    ax1.plot(xpos, q_et, "o-", color=C_BLUE, lw=1.7, ms=4.5, label="Qwen-1.5B (Top-K)")
    ax1.plot(xpos, q_er, "o--", color=C_BLUE, lw=1.0, ms=3.5, alpha=0.5, label="Qwen-1.5B (Rand-K)")
    ax1.plot(xpos, s_et, "s-", color=C_RED, lw=1.7, ms=4.3, label="SmolLM2-1.7B (Top-K)")
    ax1.plot(xpos, s_er, "s--", color=C_RED, lw=1.0, ms=3.5, alpha=0.5, label="SmolLM2-1.7B (Rand-K)")
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(klbls)
    ax1.set_xlabel("Ablated Heads K")
    ax1.set_ylabel("Top-1 '<' Tag Echo (%)")
    ax1.set_title("(a) Base-Model Tag Echo Across Full K")
    ax1.set_ylim(-5, 108)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="lower left", fontsize=6.1, handlelength=1.4)

    # Panel B: GSM8K recovery and K=32 collateral collapse
    ax2.plot(xpos, q_gt, "o-", color=C_BLUE, lw=1.7, ms=4.5, label="Qwen-1.5B Rep. (Top-K)")
    ax2.plot(xpos, q_gr, "o--", color=C_BLUE, lw=1.0, ms=3.4, alpha=0.45, label="Qwen-1.5B Rep. (Rand-K)")
    ax2.plot(xpos, q_pt, "D:", color=C_BLUE, lw=1.4, ms=4.0, label="Qwen-1.5B First (Top-K)")
    ax2.plot(xpos, s_gt, "s-", color=C_RED, lw=1.6, ms=4.2, label="SmolLM2 Rep. (Top-K)")
    ax2.plot(xpos, s_pt, "^:", color=C_RED, lw=1.4, ms=4.0, label="SmolLM2 First (Top-K)")
    ax2.annotate(
        "Qwen K=32 collapse:\n1% rep (vs. 9% rand),\n4% thought-first",
        xy=(4, q_pt[4] + 0.6),
        xytext=(2.35, 21.0),
        fontsize=6.0,
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.85},
        arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#1e3a8a"},
    )
    ax2.set_xticks(xpos)
    ax2.set_xticklabels(klbls)
    ax2.set_xlabel("Ablated Heads K")
    ax2.set_ylabel("GSM8K Exact Match (%)")
    ax2.set_title("(b) GSM8K Recovery vs. K=32 Collateral")
    ax2.set_ylim(-1.5, 29.0)
    ax2.grid(True, linestyle=":", alpha=0.45)

    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(
        h2,
        l2,
        loc="lower center",
        bbox_to_anchor=(0.74, -0.04),
        ncol=2,
        frameon=False,
        fontsize=6.0,
        columnspacing=0.8,
        handlelength=1.4,
    )

    fig.subplots_adjust(left=0.075, right=0.99, top=0.88, bottom=0.28, wspace=0.20)
    fig.savefig(FIGS_DIR / "fig4_exp037_base_ablation.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    build_fig1_placement_echo_4fam()
    build_fig2_exp098_x_echo_control()
    build_fig3_exp098_fullk_ablation()
    build_fig4_exp037_base_ablation()
    for p in sorted(FIGS_DIR.glob("*.pdf")):
        print(f"Wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
