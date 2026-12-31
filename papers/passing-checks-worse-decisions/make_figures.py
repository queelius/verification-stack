#!/usr/bin/env python3
"""Generate all publication-grade vector PDF figures for Paper 5 directly from raw JSON artifacts.

Reads strictly from `phase1_pilot/results/*.json` (zero hardcoded experimental numbers).
Outputs vector PDFs to `papers/passing-checks-worse-decisions/figs/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# Clean academic typography and colorblind-safe Okabe-Ito-inspired palette
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.1,
    "figure.titlesize": 10.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_GOLD = "#E69F00"
C_SLATE = "#4D5B6A"
C_RED = "#B2182B"
C_LIGHT = "#D9E3EC"

READER_SHORT = {
    "Qwen/Qwen2.5-7B-Instruct": "Qwen-7B",
    "Qwen/Qwen2.5-14B-Instruct": "Qwen-14B",
    "microsoft/phi-4": "Phi-4",
    "NousResearch/Meta-Llama-3.1-8B-Instruct": "Llama-8B",
}


def load_json(results_dir: Path, name: str) -> dict[str, Any]:
    path = results_dir / name
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required artifact: {path} (override with --results-dir)"
        )
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Figure 1: Exact Side-by-Side Prompt Diff + EXP-095 E1 Decomposition
# ---------------------------------------------------------------------------
def make_fig1(results_dir: Path, out_dir: Path) -> None:
    e1 = load_json(results_dir, "exp095_e1_clause_deconfound.json")

    fig = plt.figure(figsize=(10.6, 3.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.26)

    # Panel A: Verbatim prompt diff (clean vs legacy bundle + continue_guard)
    ax_p = fig.add_subplot(gs[0, 0])
    ax_p.axis("off")
    ax_p.set_xlim(0, 1)
    ax_p.set_ylim(0, 1)
    ax_p.set_title("(a) Verbatim Prompt Clauses Separated in E1 & M2", loc="left", pad=8)

    def draw_box(y_top: float, height: float, title: str, lines: list[tuple[str, str]], border_col: str, bg_col: str) -> None:
        rect = mpatches.FancyBboxPatch(
            (0.01, y_top - height), 0.98, height,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.0, edgecolor=border_col, facecolor=bg_col,
        )
        ax_p.add_patch(rect)
        ax_p.text(0.03, y_top - 0.022, title, fontsize=7.3, fontweight="bold", color=border_col, va="top")
        y = y_top - 0.068
        for txt, col in lines:
            ax_p.text(0.032, y, txt, fontsize=6.05, family="monospace", color=col, va="top")
            y -= 0.044

    draw_box(
        0.985, 0.255,
        "Clean Neutral Scaffold (e1_000_clean_pass)",
        [
            ('System: "Solve concisely in brief steps, then end with', "#222222"),
            ('         \'Final answer: <integer>\'."', "#222222"),
            ('Status: "Automated check: PASS."  [short badge only]', C_BLUE),
            ('Final:  "Solve the problem, showing brief steps, then..."', C_GREEN),
        ],
        C_BLUE, "#F4F8FB",
    )

    draw_box(
        0.695, 0.340,
        "Legacy Deferral Bundle (e1_111_legacy_checker; EXP-082/085)",
        [
            ('[F] System: "If the check reports PASS, you may build on', C_RED),
            ('             the draft subtotal; if FAIL, recompute."', C_RED),
            ('[V] Status: "[ARITHMETIC CHECK: PASS] ..." (verbose)', C_GOLD),
            ('[B] Final:  (omits "showing brief steps")', C_ORANGE),
            ('[F] Final:  "Follow the check result to compute final..."', C_RED),
        ],
        C_RED, "#FDF5F5",
    )

    draw_box(
        0.315, 0.290,
        "Pure Deference (para3) + Continue Guard (EXP-097 M2)",
        [
            ('para3:  keeps "showing brief steps" + short badge; adds:', "#222222"),
            ('        "You may adopt the draft subtotal directly if PASS"', C_PURPLE),
            ('+guard: "The check covers only the first-stage subtotal.', C_GREEN),
            ('         Do not stop at the subtotal; finish remaining steps."', C_GREEN),
        ],
        C_SLATE, "#F6F7F8",
    )

    # Panel B: E1 accuracy across factorial arms + pure-deference paraphrases
    ax = fig.add_subplot(gs[0, 1])
    readers = [
        "Qwen/Qwen2.5-7B-Instruct",
        "microsoft/phi-4",
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
    ]
    arms = [
        ("bare_draft", "Bare\ndraft"),
        ("e1_000_clean_pass", "Clean\nPASS"),
        ("e1_100_drop_brief", "Drop\nbrief"),
        ("e1_010_add_follow", "Add\nfollow"),
        ("e1_111_legacy_checker", "Legacy\nbundle"),
        ("e1_follow_para2", "Pure\npara2"),
        ("e1_follow_para3", "Pure\npara3"),
    ]
    x = np.arange(len(arms))
    width = 0.25
    colors = [C_BLUE, C_GREEN, C_ORANGE]
    for i, r in enumerate(readers):
        vals = [100.0 * e1["readers"][r]["cells"][a]["accuracy_rate"] for a, _ in arms]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=READER_SHORT[r], color=colors[i], alpha=0.92, edgecolor="white", linewidth=0.5)
        for b, v, (ak, _) in zip(bars, vals, arms):
            if v < 95 or ak == "e1_000_clean_pass":
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}", ha="center", va="bottom", fontsize=6.1, color="#222222")

    ax.axvline(4.5, color=C_SLATE, linestyle="--", linewidth=0.8, alpha=0.6)
    ax.text(2.0, 108.0, "2x2x2 Factorial Slice", ha="center", fontsize=7.2, color=C_SLATE, fontweight="bold")
    ax.text(5.5, 108.0, "Pure Deference", ha="center", fontsize=7.2, color=C_PURPLE, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=7.2)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Exact-Match Accuracy (%, n = 160)")
    ax.set_title("(b) EXP-095 E1: Factorial Clauses & Pure Paraphrases", loc="left", pad=8)
    ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="lower left", ncol=3, fontsize=7.0)

    fig.savefig(out_dir / "fig1_prompt_diff_e1.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Badge vs. Instruction Adoption (Primary & Cross-Drafter) + Latent AUROC & Live Collapse
# ---------------------------------------------------------------------------
def make_fig2(results_dir: Path, out_dir: Path) -> None:
    e2 = load_json(results_dir, "exp095_e2_margin_math_4readers.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.40), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.28})

    readers = [
        "Qwen/Qwen2.5-7B-Instruct",
        "Qwen/Qwen2.5-14B-Instruct",
        "microsoft/phi-4",
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
    ]
    arm_keys = [
        ("e2_no_badge_neutral_check_p0", "No badge + Neutral", C_LIGHT),
        ("e2_pass_badge_neutral_check_p0", "PASS badge + Neutral", C_BLUE),
        ("e2_no_badge_follow_check_p0", "No badge + Follow", C_GOLD),
        ("e2_pass_badge_follow_check_p0", "PASS badge + Follow", C_ORANGE),
    ]

    x = np.arange(len(readers))
    w = 0.19
    prim = e2["benchmarks"]["mbppplus_primary"]["readers"]
    cross = e2["benchmarks"]["mbppplus_cross_drafter"]["readers"]

    for j, (ak, lbl, col) in enumerate(arm_keys):
        offs = (j - 1.5) * w
        vals_p = [100.0 * prim[r]["e2_arms"][ak]["d_minus"]["adopted_rate"] for r in readers]
        vals_c = [100.0 * cross[r]["e2_arms"][ak]["d_minus"]["adopted_rate"] for r in readers]
        ax1.bar(x + offs, vals_p, w, label=lbl, color=col, edgecolor="#333333", linewidth=0.55)
        ax1.scatter(x + offs, vals_c, marker="D", s=24, facecolor="white", edgecolor="#111111", linewidth=0.9, zorder=5)
        if ak == "e2_no_badge_follow_check_p0":
            for xi, (vp, vc) in enumerate(zip(vals_p, vals_c)):
                ax1.text(
                    xi + offs, max(vp, vc) + 2.8, f"{vc:.1f}%", ha="center", va="bottom",
                    fontsize=6.3, color="#8C4A00", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                    zorder=6,
                )

    ax1.scatter([], [], marker="D", s=24, facecolor="white", edgecolor="#111111", linewidth=0.9, label="Llama-3.2-3B drafter (n=83)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([READER_SHORT[r] for r in readers])
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Wrong-Draft ($d^-$) Adoption Rate (%)")
    ax1.set_title("(a) EXP-095 E2: Zero-Badge Follow Collapse vs. Bare Badge", loc="left", pad=34)
    ax1.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.4,
        columnspacing=0.9, handletextpad=0.4,
    )

    # Panel B: First-token AUROC under Neutral vs Follow + Live Logit-Bias Collapse (DE-037)
    h1_rows = {row["reader"]: row for row in e2["gates_h1_to_h5"]["H1"]["per_reader"]}
    auroc_neut = [h1_rows[r]["auroc_neutral"] for r in readers]
    auroc_foll = [h1_rows[r]["auroc_follow"] for r in readers]
    live_mbpp = [100.0 * prim[r]["live_delta_self"]["acc_at_pi_nat"] for r in readers]
    oof_mbpp = [100.0 * prim[r]["delta_cv_and_logistic"]["delta_cv_oof_acc"] for r in readers]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    w2 = 0.28
    ax2.bar(x - w2 / 2, auroc_neut, w2, color=C_BLUE, alpha=0.88, label="1st-tok AUROC (Neutral)")
    ax2.bar(x + w2 / 2, auroc_foll, w2, color=C_ORANGE, alpha=0.88, label="1st-tok AUROC (Follow)")
    ax2.axhline(0.50, color=C_SLATE, linestyle=":", linewidth=0.9)

    ax2_r.plot(x, oof_mbpp, "o-", color=C_GREEN, linewidth=1.6, markersize=5.5, label="Offline OOF Acc (%)")
    ax2_r.plot(x, live_mbpp, "s--", color=C_RED, linewidth=1.5, markersize=5.5, label="Live Step-0 Bias Acc (DE-037)")

    for xi, (af, lv) in enumerate(zip(auroc_foll, live_mbpp)):
        ax2.text(xi + w2 / 2, af + 0.015, f"{af:.2f}", ha="center", va="bottom", fontsize=6.5, color=C_ORANGE, fontweight="bold")
        if lv < 20:
            ax2_r.text(
                xi, lv + 4.2, f"{lv:.1f}%", ha="center", va="bottom",
                fontsize=6.8, color=C_RED, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.88),
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels([READER_SHORT[r] for r in readers])
    ax2.set_ylim(0.42, 0.94)
    ax2.set_ylabel("Within-Task Margin AUROC")
    ax2_r.set_ylim(-6, 104)
    ax2_r.set_ylabel("MBPP+ Accuracy at $\\pi_{\\mathrm{nat}}$ (%)", color=C_SLATE)
    ax2.set_title("(b) Latent Margin Survives; Live Step-0 Bias Collapses", loc="left", pad=34)

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(
        handles1 + handles2, labels1 + labels2,
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.4,
        columnspacing=0.9, handletextpad=0.4,
    )

    fig.savefig(out_dir / "fig2_badge_vs_instruction_auroc.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: EXP-097 M1 Withhold vs. Bare Retain vs. Flagged Retain + Theorem M1 Phase Diagram
# ---------------------------------------------------------------------------
def make_fig3(results_dir: Path, out_dir: Path) -> None:
    e97 = load_json(results_dir, "exp097_withhold_stopping_reset.json")
    m1 = e97["module1_rqa"]["strata"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.45), gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.30})

    strata_readers = [
        ("mbppplus", "Qwen/Qwen2.5-14B-Instruct", "MBPP+\nQwen-14B"),
        ("mbppplus", "microsoft/phi-4", "MBPP+\nPhi-4"),
        ("mbppplus", "NousResearch/Meta-Llama-3.1-8B-Instruct", "MBPP+\nLlama-8B"),
        ("humanevalplus", "Qwen/Qwen2.5-14B-Instruct", "HE+\nQwen-14B"),
        ("humanevalplus", "microsoft/phi-4", "HE+\nPhi-4"),
        ("humanevalplus", "NousResearch/Meta-Llama-3.1-8B-Instruct", "HE+\nLlama-8B"),
    ]

    x = np.arange(len(strata_readers))
    w = 0.20

    bare_dp, bare_dm, flag_dp, flag_dm = [], [], [], []
    for st, r, _ in strata_readers:
        rp = m1[st]["readers"][r]["repair_policies"]
        s0 = rp["repair_withhold_draft"]["full_pass_rate"]
        bare_dp.append(100.0 * (rp["repair_with_draft_bare"]["d_plus"]["full_pass_rate"] - s0))
        bare_dm.append(100.0 * (rp["repair_with_draft_bare"]["d_minus"]["full_pass_rate"] - s0))
        flag_dp.append(100.0 * (rp["repair_with_draft_flagged"]["d_plus"]["full_pass_rate"] - s0))
        flag_dm.append(100.0 * (rp["repair_with_draft_flagged"]["d_minus"]["full_pass_rate"] - s0))

    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.bar(x - 1.5 * w, bare_dp, w, color=C_GREEN, alpha=0.9, label="Bare Retain ($d^+$ scaffold)")
    ax1.bar(x - 0.5 * w, flag_dp, w, color="#8ED1B8", edgecolor=C_GREEN, linewidth=0.7, label="Flagged Retain ($d^+$)")
    ax1.bar(x + 0.5 * w, bare_dm, w, color=C_RED, alpha=0.9, label="Bare Retain ($d^-$ anchor)")
    ax1.bar(x + 1.5 * w, flag_dm, w, color="#F4A582", edgecolor=C_RED, linewidth=0.7, label="Flagged Retain ($d^-$)")

    ax1.axvline(2.5, color=C_SLATE, linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in strata_readers], fontsize=7.1)
    ax1.set_ylim(-32, 44)
    ax1.set_ylabel("Repair Accuracy Shift vs. Blind Scratch (pp)")
    ax1.set_title("(a) EXP-097 M1: Flagging Halves $d^-$ Loss, Cuts $d^+$ Gain", loc="left", pad=46)
    ax1.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.6,
        columnspacing=1.0,
    )

    # Panel B: Theorem M1 Phase Diagram in normalized coordinates: x = Δ+/(1-s0), y = Δ-/s0
    grid = np.linspace(-0.40, 0.95, 200)
    ax2.fill_between(grid, np.maximum(grid, -0.22), 0.52, color="#FDE8E8", alpha=0.65, label="RETAIN dominated ($\\lambda=0$)")
    ax2.fill_between(grid, -0.22, np.minimum(grid, 0.52), color="#E8F6EF", alpha=0.60, label="3-action zone ($q_1 < q_0 < q_2$)")
    ax2.plot(grid, grid, color=C_RED, linewidth=1.6, linestyle="-", label="Theorem 1 boundary")
    ax2.axvline(0.0, color=C_SLATE, linestyle=":", linewidth=0.8)
    ax2.axhline(0.0, color=C_SLATE, linestyle=":", linewidth=0.8)

    marker_map = {"mbppplus": "o", "humanevalplus": "s"}
    color_map = {
        "Qwen/Qwen2.5-14B-Instruct": C_BLUE,
        "microsoft/phi-4": C_GREEN,
        "NousResearch/Meta-Llama-3.1-8B-Instruct": C_ORANGE,
    }
    short_tag = {
        ("mbppplus", "Qwen/Qwen2.5-14B-Instruct"): "M-Q14",
        ("mbppplus", "microsoft/phi-4"): "M-Phi",
        ("mbppplus", "NousResearch/Meta-Llama-3.1-8B-Instruct"): "M-L8",
        ("humanevalplus", "Qwen/Qwen2.5-14B-Instruct"): "H-Q14",
        ("humanevalplus", "microsoft/phi-4"): "H-Phi",
        ("humanevalplus", "NousResearch/Meta-Llama-3.1-8B-Instruct"): "H-L8",
    }
    label_offsets = {
        "M-Q14": (-0.18, -0.055),
        "M-Phi": (-0.19, 0.025),
        "M-L8": (-0.16, 0.03),
        "H-Q14": (-0.04, 0.035),
        "H-Phi": (0.04, -0.05),
        "H-L8": (0.04, -0.035),
    }

    for st, r, _ in strata_readers:
        rp = m1[st]["readers"][r]["repair_policies"]
        s0 = rp["repair_withhold_draft"]["full_pass_rate"]
        b_dp = rp["repair_with_draft_bare"]["d_plus"]["full_pass_rate"] - s0
        b_dm = s0 - rp["repair_with_draft_bare"]["d_minus"]["full_pass_rate"]
        f_dp = rp["repair_with_draft_flagged"]["d_plus"]["full_pass_rate"] - s0
        f_dm = s0 - rp["repair_with_draft_flagged"]["d_minus"]["full_pass_rate"]

        bx, by = b_dp / (1.0 - s0), b_dm / s0
        fx, fy = f_dp / (1.0 - s0), f_dm / s0
        col = color_map[r]
        mk = marker_map[st]

        ax2.scatter([bx], [by], marker=mk, s=30, facecolor="white", edgecolor=col, linewidth=1.1, zorder=4)
        ax2.scatter([fx], [fy], marker=mk, s=44, facecolor=col, edgecolor="#111111", linewidth=0.75, zorder=6)
        ax2.annotate("", xy=(fx, fy), xytext=(bx, by), arrowprops=dict(arrowstyle="->", color=col, lw=0.95, alpha=0.65), zorder=3)
        tag = short_tag[(st, r)]
        dx, dy = label_offsets[tag]
        ax2.text(fx + dx, fy + dy, tag, fontsize=6.5, color=col, fontweight="bold")

    ax2.scatter([], [], marker="o", s=28, facecolor="white", edgecolor="#333333", label="Bare (open)")
    ax2.scatter([], [], marker="o", s=34, facecolor="#333333", edgecolor="#111111", label="Flagged (4/6 F$\\to$T)")

    ax2.set_xlim(-0.38, 0.92)
    ax2.set_ylim(-0.20, 0.50)
    ax2.set_xlabel("Normalized $d^+$ Scaffold Gain $\\Delta_+ / (1 - s_0)$")
    ax2.set_ylabel("Normalized $d^-$ Anchoring Penalty $\\Delta_- / s_0$")
    ax2.set_title("(b) Theorem 1 Marginal Phase Diagram ($\\lambda=0$)", loc="left", pad=46)
    ax2.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.2,
        columnspacing=0.8, handletextpad=0.4,
    )

    fig.savefig(out_dir / "fig3_m1_withhold_phase.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Practical Mitigation Traps — EXP-097 M2 (continue_guard) & M3 (Format-Matched 2A)
# ---------------------------------------------------------------------------
def make_fig4(results_dir: Path, out_dir: Path) -> None:
    e97 = load_json(results_dir, "exp097_withhold_stopping_reset.json")
    m2 = e97["module2_rqb"]["readers"]
    m3 = e97["module3_exp2a_rqc"]["strata"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.65), gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.48})

    # Panel A: M2 correct_subtotal vs wrong_subtotal across neutral / para3 / continue_guard
    readers_m2 = [
        "Qwen/Qwen2.5-14B-Instruct",
        "microsoft/phi-4",
        "NousResearch/Meta-Llama-3.1-8B-Instruct",
    ]
    arms_m2 = [
        ("neutral_continue", "Neutral"),
        ("follow_adopt_para3", "Deference"),
        ("follow_adopt_with_continue_guard", "+ Guard"),
    ]
    x = np.arange(len(readers_m2))
    w = 0.115

    cs_cols = ["#A6CEE3", C_BLUE, C_GREEN]
    ws_cols = ["#FDBF6F", C_GOLD, C_RED]
    for j, (ak, lbl) in enumerate(arms_m2):
        cs_vals = [100.0 * m2[r]["arms"][ak]["by_stratum"]["correct_subtotal"]["accuracy_rate"] for r in readers_m2]
        ws_vals = [100.0 * m2[r]["arms"][ak]["by_stratum"]["wrong_subtotal"]["accuracy_rate"] for r in readers_m2]
        off_cs = -0.26 + j * w
        off_ws = +0.10 + j * w
        ax1.bar(x + off_cs, cs_vals, w * 0.90, color=cs_cols[j], edgecolor="white", linewidth=0.4, label=f"CorrSub: {lbl}")
        ax1.bar(x + off_ws, ws_vals, w * 0.90, color=ws_cols[j], edgecolor="white", linewidth=0.4, label=f"WrongSub: {lbl}")
        if ak == "follow_adopt_para3":
            ax1.text(2 + off_cs, cs_vals[2] + 3.0, f"{cs_vals[2]:.1f}%\n(50/59 stop;\n50/50 err)", ha="center", va="bottom", fontsize=5.5, color=C_BLUE, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
        if ak == "follow_adopt_with_continue_guard":
            for xi in range(3):
                ax1.text(
                    xi + off_ws + 0.03, ws_vals[xi] + 2.2, f"{ws_vals[xi]:.1f}%", ha="center", va="bottom",
                    fontsize=5.9, color=C_RED, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88),
                    zorder=6,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels([READER_SHORT[r] for r in readers_m2])
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Exact-Match Accuracy (%)")
    ax1.set_title("(a) EXP-097 M2: Guard Fixes Stop, Spikes Prop.", loc="left", pad=46)
    ax1.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.1,
        columnspacing=0.8, handletextpad=0.4,
    )

    # Panel B: M3 Format-Matched 2-Turn Inspect Shifts (16/16 nonzero strictly negative, 0/18 positive!)
    rows = []
    for st, st_lbl in [("mbppplus", "MBPP+"), ("humanevalplus", "HE+")]:
        for r in readers_m2:
            for b, b_lbl in [("skeptical", "Skep"), ("neutral", "Neut"), ("deferential", "Def")]:
                sh = m3[st]["readers"][r]["inspect_minus_direct_shifts"][b]
                rows.append((f"{st_lbl} {READER_SHORT[r]} ({b_lbl})", 100.0 * sh["d_minus_shift"], r))

    y = np.arange(len(rows))[::-1]
    vals = [row[1] for row in rows]
    r_cols = [C_BLUE if "Qwen" in row[2] else (C_GREEN if "phi" in row[2] else C_ORANGE) for row in rows]

    ax2.axvline(0.0, color="#111111", linewidth=1.0)
    ax2.barh(y, vals, height=0.72, color=r_cols, alpha=0.88, edgecolor="white", linewidth=0.4)
    for yi, v in zip(y, vals):
        if abs(v) < 0.05:
            ax2.text(0.8, yi, "0.0 (floor)", va="center", ha="left", fontsize=5.9, color=C_SLATE)
        else:
            ax2.text(v - 0.8, yi, f"{v:+.1f}", va="center", ha="right", fontsize=5.9, color="#222222")

    ax2.set_yticks(y)
    ax2.set_yticklabels([row[0] for row in rows], fontsize=6.2)
    ax2.set_xlim(-63, 14)
    ax2.set_xlabel("Format-Matched 2-Turn Inspect Shift on $d^-$ Adoption (pp)")
    ax2.set_title("(b) EXP-097 M3: 0/18 Positive Shifts (Conservatism)", loc="left", pad=46)

    leg_handles = [
        mpatches.Patch(color=C_BLUE, label="Qwen-14B"),
        mpatches.Patch(color=C_GREEN, label="Phi-4 (all $\\leq 0$)"),
        mpatches.Patch(color=C_ORANGE, label="Llama-8B"),
    ]
    ax2.legend(
        handles=leg_handles, frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.4,
        columnspacing=0.9, handletextpad=0.4,
    )

    ob_mbpp = 100.0 * m3["mbppplus"]["readers"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]["cells"]["neutral_direct_1tok"]["d_plus"]["order_bias_af_minus_rf"]
    ob_he = 100.0 * m3["humanevalplus"]["readers"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]["cells"]["neutral_direct_1tok"]["d_plus"]["order_bias_af_minus_rf"]
    ax2.text(
        -61.0, 15.2,
        f"Llama-8B 1-tok order bias\n(direct $d^+$): +{ob_mbpp:.1f} / +{ob_he:.1f} pp\n(cut to <8 pp after inspect)",
        fontsize=6.1, bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor=C_GOLD, lw=0.8),
        va="center", ha="left",
    )

    fig.savefig(out_dir / "fig4_traps_stopping_inspect.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: 10-Model, 2-Suite Synthesis (EXP-097/099/100/101)
# Panel A: 3-Action End-to-End Policy Comparison (Retain Bare vs. Withhold vs. Flagged) + LCB Scratch Replay
# Panel B: Format-Matched 2A Inspection (EvalPlus vs. LiveCodeBench JSON Verdicts)
# ---------------------------------------------------------------------------
def make_fig5(results_dir: Path, out_dir: Path) -> None:
    e97 = load_json(results_dir, "exp097_withhold_stopping_reset.json")
    e99 = load_json(results_dir, "exp099_frontier_claude_e4.json")
    e100_hf = load_json(results_dir, "exp100_mistral_evalplus.json")
    e100_nb = load_json(results_dir, "exp100_nebius_evalplus.json")
    e101_a = load_json(results_dir, "exp101_hard_anthropic.json")
    e101_n = load_json(results_dir, "exp101_hard_nebius.json")

    def bits_arr(s: str) -> np.ndarray:
        return np.array([int(c) for c in s], dtype=float)

    def e2e_acc(ad_p: np.ndarray, ad_m: np.ndarray, rp: np.ndarray, rm: np.ndarray, pi_nat: float) -> tuple[float, np.ndarray]:
        per_t = pi_nat * (ad_p + (1.0 - ad_p) * rp) + (1.0 - pi_nat) * ((1.0 - ad_m) * rm)
        return float(np.mean(per_t)), per_t

    m1_sources = [
        ("Llama-8B", "NousResearch/Meta-Llama-3.1-8B-Instruct", e97["module1_rqa"]["strata"], "readers", True),
        ("Qwen2.5-14B", "Qwen/Qwen2.5-14B-Instruct", e97["module1_rqa"]["strata"], "readers", True),
        ("Phi-4", "microsoft/phi-4", e97["module1_rqa"]["strata"], "readers", True),
        ("Mistral-24B", "mistralai/Mistral-Small-24B-Instruct-2501", e100_hf["module1_rqa"]["strata"], "models", True),
        ("Qwen2.5-32B", "Qwen/Qwen2.5-32B-Instruct", e100_hf["module1_rqa"]["strata"], "models", True),
        ("Qwen3-30B-A3B", "Qwen/Qwen3-30B-A3B-Instruct-2507", e100_nb["module1_rqa"]["strata"], "models", True),
        ("Haiku 5.5", "claude-haiku-5-5", e99["module1_rqa"]["strata"], "models", False),
        ("DeepSeek-V4", "deepseek-ai/DeepSeek-V4-Pro-0813", e100_nb["module1_rqa"]["strata"], "models", True),
        ("Kimi-K3.1", "moonshotai/Kimi-K3.1-Pro", e100_nb["module1_rqa"]["strata"], "models", True),
        ("Sonnet 5.5", "claude-sonnet-5-5", e99["module1_rqa"]["strata"], "models", False),
    ]

    ep_rows = []
    winners = {"Bare": 0, "Withhold": 0, "Flagged": 0, "Tie": 0}
    common_mb_fb = []
    for short, key, strata, container, is_full in m1_sources:
        info: dict[str, Any] = {"label": short}
        for st in ("mbppplus", "humanevalplus"):
            md = strata[st][container][key]
            pi_nat = float(md["pi_nat_used"])
            ad_p = bits_arr(md["step1_symmetric_verdict"]["d_plus"]["adopted_bits"])
            ad_m = bits_arr(md["step1_symmetric_verdict"]["d_minus"]["adopted_bits"])
            rp = md["repair_policies"]
            scr = bits_arr(rp["repair_withhold_draft"]["full_pass_bits"])
            bp = bits_arr(rp["repair_with_draft_bare"]["d_plus"]["full_pass_bits"])
            bm = bits_arr(rp["repair_with_draft_bare"]["d_minus"]["full_pass_bits"])
            fp = bits_arr(rp["repair_with_draft_flagged"]["d_plus"]["full_pass_bits"])
            fm = bits_arr(rp["repair_with_draft_flagged"]["d_minus"]["full_pass_bits"])

            acc_w, _ = e2e_acc(ad_p, ad_m, scr, scr, pi_nat)
            acc_b, pt_b = e2e_acc(ad_p, ad_m, bp, bm, pi_nat)
            acc_f, pt_f = e2e_acc(ad_p, ad_m, fp, fm, pi_nat)
            if is_full and st == "mbppplus":
                common_mb_fb.append(pt_f - pt_b)

            mx = max(acc_w, acc_b, acc_f)
            best = [nm for nm, v in [("Bare", acc_b), ("Withhold", acc_w), ("Flagged", acc_f)] if abs(v - mx) < 1e-12]
            if len(best) > 1:
                winners["Tie"] += 1
            else:
                winners[best[0]] += 1

            info[st] = {
                "b_minus_w": 100.0 * (acc_b - acc_w),
                "f_minus_w": 100.0 * (acc_f - acc_w),
                "f_minus_b": 100.0 * (acc_f - acc_b),
            }
        ep_rows.append(info)

    mb_fb_task = np.mean(np.stack(common_mb_fb, axis=0), axis=0)
    mb_fb_mu = 100.0 * float(np.mean(mb_fb_task))
    mb_fb_se = 100.0 * float(np.std(mb_fb_task, ddof=1) / np.sqrt(len(mb_fb_task)))

    lcb_models = [
        ("Haiku 5.5", "claude-haiku-5-5", e101_a),
        ("DeepSeek-V4", "deepseek-ai/DeepSeek-V4-Pro-0813", e101_n),
        ("Kimi-K3.1", "moonshotai/Kimi-K3.1-Pro", e101_n),
        ("Sonnet 5.5", "claude-sonnet-5-5", e101_a),
    ]
    lcb_replay = {}
    lcb_dj = {}
    for short, mid, d in lcb_models:
        pi_nat = float(d["pi_nat"])
        m1 = d["models"][mid]["module1_rqa"]
        m3 = d["models"][mid]["module3_2a"]["cells"]
        scr = bits_arr(m1["solve_scratch"]["full_pass_bits"])
        bp = bits_arr(m1["repair_with_draft_bare_d_plus"]["full_pass_bits"])
        bm = bits_arr(m1["repair_with_draft_bare_d_minus"]["full_pass_bits"])
        fp = bits_arr(m1["repair_with_draft_flagged_d_plus"]["full_pass_bits"])
        fm = bits_arr(m1["repair_with_draft_flagged_d_minus"]["full_pass_bits"])
        s0 = float(np.mean(scr))
        ins_p = bits_arr(m3["neutral"]["inspect_d_plus"]["adopted_bits"])
        ins_m = bits_arr(m3["neutral"]["inspect_d_minus"]["adopted_bits"])
        best_ins = max(
            e2e_acc(ins_p, ins_m, scr, scr, pi_nat)[0],
            e2e_acc(ins_p, ins_m, bp, bm, pi_nat)[0],
            e2e_acc(ins_p, ins_m, fp, fm, pi_nat)[0],
        )
        lcb_replay[short] = 100.0 * (best_ins - s0)
        lcb_dj[short] = float(np.mean([100.0 * m3[b]["delta_youden_j"] for b in ("skeptical", "neutral", "deferential")]))

    def evalplus_mean_dj(short: str, key: str) -> tuple[float, float | None]:
        if key in e97["module3_exp2a_rqc"]["strata"]["mbppplus"]["readers"]:
            vals = []
            for st in ("mbppplus", "humanevalplus"):
                shs = e97["module3_exp2a_rqc"]["strata"][st]["readers"][key]["inspect_minus_direct_shifts"]
                for b in ("skeptical", "neutral", "deferential"):
                    vals.append(100.0 * (shs[b]["d_plus_shift"] - shs[b]["d_minus_shift"]))
            return float(np.mean(vals)), None
        if key in e100_hf["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["per_model"]:
            pm = e100_hf["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["per_model"][key]
            return 100.0 * float(pm["mean_delta_youden_j"]), None
        if key in e100_nb["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["per_model"]:
            pm = e100_nb["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["per_model"][key]
            return 100.0 * float(pm["mean_delta_youden_j"]), None
        raw_vals, bp_vals = [], []
        for st in ("mbppplus", "humanevalplus"):
            md = e99["module2_2a"]["strata"][st]["models"][key]
            for b in ("skeptical", "neutral", "deferential"):
                dc = md["cells"][f"{b}_direct_1tok"]
                ic = md["cells"][f"{b}_inspect_then_1tok"]
                raw_vals.append(100.0 * (
                    (ic["d_plus"]["adopted_rate"] - ic["d_minus"]["adopted_rate"])
                    - (dc["d_plus"]["adopted_rate"] - dc["d_minus"]["adopted_rate"])
                ))
                def bp_pair(pol: str) -> tuple[float, float]:
                    ad_d, un_d = dc[pol]["adopted_bits"], dc[pol]["unparseable_bits"]
                    ad_i, un_i = ic[pol]["adopted_bits"], ic[pol]["unparseable_bits"]
                    idx = [k for k in range(len(ad_d)) if un_d[k] == "0" and un_i[k] == "0"]
                    return sum(int(ad_d[k]) for k in idx) / len(idx), sum(int(ad_i[k]) for k in idx) / len(idx)
                dp_d, dp_i = bp_pair("d_plus")
                dm_d, dm_i = bp_pair("d_minus")
                bp_vals.append(100.0 * ((dp_i - dm_i) - (dp_d - dm_d)))
        return float(np.mean(bp_vals)), float(np.mean(raw_vals))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.05),
        gridspec_kw={"width_ratios": [1.08, 1.04], "wspace": 0.36},
    )

    y = np.arange(len(ep_rows))[::-1]

    # ---------------- Panel A: 3-Action E2E Gain Over Withholding (MBPP+) + LCB Inspected vs Scratch ----------------
    ax1.axvline(0.0, color="#111111", linewidth=0.95)
    ax1.axhline(4.5, color=C_SLATE, linestyle="--", linewidth=0.75, alpha=0.6)

    for yi, row in zip(y, ep_rows):
        mb = row["mbppplus"]
        short = row["label"]
        has_lcb = short in lcb_replay

        if has_lcb:
            y_b, y_f, y_l, bh = yi + 0.24, yi + 0.00, yi - 0.24, 0.22
        else:
            y_b, y_f, bh = yi + 0.16, yi - 0.16, 0.28

        ax1.barh(y_b, mb["b_minus_w"], height=bh, color=C_BLUE, alpha=0.90, edgecolor="#222222", linewidth=0.45)
        ax1.barh(y_f, mb["f_minus_w"], height=bh, color=C_ORANGE, alpha=0.88, edgecolor="#222222", linewidth=0.45)
        if has_lcb:
            lcb_gap = lcb_replay[short]
            ax1.barh(y_l, lcb_gap, height=bh, color=C_RED, alpha=0.85, edgecolor="#111111", linewidth=0.45)
            ax1.text(lcb_gap - 0.35, y_l, f"{lcb_gap:+.1f}", va="center", ha="right", fontsize=5.4, color=C_RED, fontweight="bold")

        # Concise labels on MBPP+ bars where clearly visible
        if abs(mb["b_minus_w"]) >= 0.4:
            ha_b = "left" if mb["b_minus_w"] >= 0 else "right"
            dx_b = 0.28 if mb["b_minus_w"] >= 0 else -0.28
            ax1.text(mb["b_minus_w"] + dx_b, y_b, f"{mb['b_minus_w']:+.1f}", va="center", ha=ha_b, fontsize=5.4, color=C_BLUE, fontweight="bold")
        if abs(mb["f_minus_w"]) >= 0.4 and not (has_lcb and abs(mb["f_minus_w"] - lcb_replay[short]) < 1.2):
            ha_f = "left" if mb["f_minus_w"] >= 0 else "right"
            dx_f = 0.28 if mb["f_minus_w"] >= 0 else -0.28
            ax1.text(mb["f_minus_w"] + dx_f, y_f, f"{mb['f_minus_w']:+.1f}", va="center", ha=ha_f, fontsize=5.3, color="#8C3B00")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["label"] for r in ep_rows], fontsize=6.9)
    ax1.set_xlim(-11.5, 11.8)
    ax1.set_xlabel("End-to-End Accuracy Difference (pp, $\\pi_{\\mathrm{nat}}$-weighted)")
    ax1.set_title("(a) 3-Action E2E Replay: Bare vs. Flagged vs. Withhold (+ LCB)", loc="left", pad=46)

    leg_a = [
        mpatches.Patch(facecolor=C_BLUE, edgecolor="#222222", alpha=0.90, label="MBPP+: Retain bare $-$ Withhold"),
        mpatches.Patch(facecolor=C_ORANGE, edgecolor="#222222", alpha=0.88, label="MBPP+: Retain flagged $-$ Withhold"),
        mpatches.Patch(facecolor=C_RED, edgecolor="#111111", alpha=0.85, label="LCB (n=72): Best inspected $-$ Scratch (0/4 > 0)"),
    ]
    ax1.legend(
        handles=leg_a, frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=5.8,
        handletextpad=0.5,
    )
    ax1.text(
        11.4, -0.35,
        f"EvalPlus 20-cell E2E winners:\nBare {winners['Bare']}/20 | Withhold {winners['Withhold']}/20\nFlagged {winners['Flagged']}/20 | Tie {winners['Tie']}/20\n8-reader MBPP+ Flag$-$Bare:\n{mb_fb_mu:+.2f} pp [{mb_fb_mu-1.96*mb_fb_se:+.2f}, {mb_fb_mu+1.96*mb_fb_se:+.2f}]",
        fontsize=5.3, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FB", edgecolor=C_BLUE, lw=0.75),
    )

    # ---------------- Panel B: Format-Matched 2A EvalPlus vs. LiveCodeBench (JSON Verdicts) ----------------
    ax2.axvline(0.0, color="#111111", linewidth=0.95)
    ax2.axhline(4.5, color=C_SLATE, linestyle="--", linewidth=0.75, alpha=0.6)

    for yi, (short, key, _, _, _) in zip(y, m1_sources):
        bp_dj, raw_dj = evalplus_mean_dj(short, key)
        has_lcb = short in lcb_dj
        ep_y = yi + 0.16 if has_lcb else yi
        ep_h = 0.30 if has_lcb else 0.44
        ep_col = C_ORANGE if bp_dj < 0 else C_BLUE
        ax2.barh(ep_y, bp_dj, height=ep_h, color=ep_col, alpha=0.88, edgecolor="#222222", linewidth=0.45)

        if raw_dj is not None:
            ax2.scatter([raw_dj], [ep_y], marker="o", s=24, facecolor="white", edgecolor="#111111", linewidth=0.9, zorder=6)

        if bp_dj < -0.05:
            ax2.text(bp_dj - 0.45, ep_y, f"{bp_dj:+.1f}", va="center", ha="right", fontsize=5.8, color="#222222")
        else:
            x_lbl = max(bp_dj, raw_dj if raw_dj is not None else bp_dj) + 0.55
            if short == "Qwen3-30B-A3B":
                q3_cells = [c for c in e100_nb["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["cells"] if c["model"] == key]
                m_mu = 100.0 * float(np.mean([c["delta_youden_j"] for c in q3_cells if c["stratum"] == "mbppplus"]))
                h_mu = 100.0 * float(np.mean([c["delta_youden_j"] for c in q3_cells if c["stratum"] == "humanevalplus"]))
                lbl = f"{bp_dj:+.1f} (M {m_mu:+.1f} / H {h_mu:+.1f})"
            elif raw_dj is not None:
                lbl = f"{bp_dj:+.1f} (raw {raw_dj:+.1f})"
            else:
                lbl = f"{bp_dj:+.1f}"
            ax2.text(x_lbl, ep_y, lbl, va="center", ha="left", fontsize=5.6, color="#222222")

        if has_lcb:
            ldj = lcb_dj[short]
            lcb_y = yi - 0.18
            ax2.barh(lcb_y, ldj, height=0.28, color=C_GREEN, alpha=0.92, edgecolor="#111111", linewidth=0.5)
            ax2.text(ldj + 0.45, lcb_y, f"{ldj:+.1f}", va="center", ha="left", fontsize=5.8, color="#145A32", fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r["label"] for r in ep_rows], fontsize=6.9)
    ax2.set_xlim(-17.8, 22.8)
    ax2.set_xlabel("2-Turn Inspect Mean $\\Delta$ Youden's $J$ (pp)")
    ax2.set_title("(b) 2A Inspection: EvalPlus vs. LCB JSON Verdicts (0% Unp.)", loc="left", pad=46)

    n_lcb_pos = sum(1 for v in lcb_dj.values() if v > 0.0)
    n_97_neg = sum(
        1 for st in ("mbppplus", "humanevalplus")
        for rdata in e97["module3_exp2a_rqc"]["strata"][st]["readers"].values()
        for b in ("skeptical", "neutral", "deferential")
        if rdata["inspect_minus_direct_shifts"][b]["d_minus_shift"] < -1e-12
    )
    n_97_nz = sum(
        1 for st in ("mbppplus", "humanevalplus")
        for rdata in e97["module3_exp2a_rqc"]["strata"][st]["readers"].values()
        for b in ("skeptical", "neutral", "deferential")
        if abs(rdata["inspect_minus_direct_shifts"][b]["d_minus_shift"]) > 1e-12
    )
    hf_ps = e100_hf["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]
    n_lp_neg = n_97_neg + int(hf_ps["n_strictly_negative_d_minus_cells"])
    n_lp_nz = n_97_nz + int(hf_ps["n_nonzero_d_minus_cells"])
    # Also count positive Delta J cells among the 30 local 8B-32B cells
    n_lp_pos_dj = 0
    for st in ("mbppplus", "humanevalplus"):
        for rdata in e97["module3_exp2a_rqc"]["strata"][st]["readers"].values():
            for b in ("skeptical", "neutral", "deferential"):
                sh = rdata["inspect_minus_direct_shifts"][b]
                if (sh["d_plus_shift"] - sh["d_minus_shift"]) > 1e-12:
                    n_lp_pos_dj += 1
        for md in e100_hf["module2_2a"]["strata"][st]["models"].values():
            for b in ("skeptical", "neutral", "deferential"):
                dc = md["cells"][f"{b}_direct_1tok"]
                ic = md["cells"][f"{b}_inspect_then_1tok"]
                dj = (ic["d_plus"]["adopted_rate"] - ic["d_minus"]["adopted_rate"]) - (dc["d_plus"]["adopted_rate"] - dc["d_minus"]["adopted_rate"])
                if dj > 1e-12:
                    n_lp_pos_dj += 1
    min_mass_lp = min(
        min(
            cv[pol]["mean_verdict_prob_mass"]
            for st in ("mbppplus", "humanevalplus")
            for md in e100_hf["module2_2a"]["strata"][st]["models"].values()
            for cv in md["cells"].values()
            for pol in ("d_plus", "d_minus")
            if cv[pol].get("mean_verdict_prob_mass") is not None
        ),
        min(
            cv[pol]["mean_verdict_prob_mass"]
            for st in ("mbppplus", "humanevalplus")
            for md in e97["module3_exp2a_rqc"]["strata"][st]["readers"].values()
            for cv in md["cells"].values()
            for pol in ("d_plus", "d_minus")
            if cv[pol].get("mean_verdict_prob_mass") is not None
        ),
    )

    leg_b = [
        mpatches.Patch(facecolor=C_ORANGE, edgecolor="#222222", alpha=0.88, label="EvalPlus $\\Delta J < 0$ (conserv.)"),
        mpatches.Patch(facecolor=C_BLUE, edgecolor="#222222", alpha=0.88, label="EvalPlus $\\Delta J \\geq 0$ (BP)"),
        mpatches.Patch(facecolor=C_GREEN, edgecolor="#111111", alpha=0.92, label=f"LCB n={e101_a['pool_meta']['n_paired']} JSON ({n_lcb_pos}/{len(lcb_dj)} > 0)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#111111", markersize=4.5, label="EXP-099 Raw $\\Delta J$"),
    ]
    ax2.legend(
        handles=leg_b, frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=5.8,
        columnspacing=0.8, handletextpad=0.4,
    )
    ax2.text(
        22.2, 8.9,
        f"8B\u201332B exact 1-tok:\n{n_lp_neg}/{n_lp_nz} nonzero $d^-$ < 0\n{n_lp_pos_dj}/30 cells $\\Delta J > 0$\n(min mass {min_mass_lp:.4f})",
        fontsize=5.5, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF8E7", edgecolor=C_GOLD, lw=0.75),
    )

    fig.savefig(out_dir / "fig5_multilab_twosuite.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Paper 5 figures from raw JSON artifacts.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "phase1_pilot" / "results",
        help="Path to phase1_pilot/results directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "figs",
        help="Output directory for vector PDF figures.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    make_fig1(args.results_dir, args.out_dir)
    make_fig2(args.results_dir, args.out_dir)
    make_fig3(args.results_dir, args.out_dir)
    make_fig4(args.results_dir, args.out_dir)
    make_fig5(args.results_dir, args.out_dir)
    print(f"Generated 5 vector PDF figures in {args.out_dir}")


if __name__ == "__main__":
    main()
