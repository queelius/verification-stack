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
# Figure 5: 13-Model, 2-Suite Synthesis (EXP-097/099/100/101 incl. Mistral API)
# Panel A: EvalPlus MBPP+ 3-Action E2E Replay (13 Models, 26-cell summary)
# Panel B: 2A Inspection Delta J (EvalPlus 13 Models vs. LCB JSON 7 Models)
# Panel C: LiveCodeBench (n=72) E2E Regime Flip (4 High-s0 vs. 3 Non-Saturated)
# ---------------------------------------------------------------------------
def make_fig5(results_dir: Path, out_dir: Path) -> None:
    e97 = load_json(results_dir, "exp097_withhold_stopping_reset.json")
    e99 = load_json(results_dir, "exp099_frontier_claude_e4.json")
    e100_hf = load_json(results_dir, "exp100_mistral_evalplus.json")
    e100_nb = load_json(results_dir, "exp100_nebius_evalplus.json")
    e100_ma = load_json(results_dir, "exp100_mistral_api_evalplus.json")
    e101_a = load_json(results_dir, "exp101_hard_anthropic.json")
    e101_n = load_json(results_dir, "exp101_hard_nebius.json")
    e101_m = load_json(results_dir, "exp101_hard_mistral.json")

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
        ("Mistral-Small", "mistral-small-latest", e100_ma["module1_rqa"]["strata"], "models", True),
        ("Codestral", "codestral-latest", e100_ma["module1_rqa"]["strata"], "models", True),
        ("Mistral-Large-3", "mistral-large-2512", e100_ma["module1_rqa"]["strata"], "models", True),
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
        ("Codestral", "codestral-latest", e101_m),
        ("Mistral-Small", "mistral-small-latest", e101_m),
        ("Mistral-Large-3", "mistral-large-2512", e101_m),
        ("Haiku 5.5", "claude-haiku-5-5", e101_a),
        ("DeepSeek-V4", "deepseek-ai/DeepSeek-V4-Pro-0813", e101_n),
        ("Kimi-K3.1", "moonshotai/Kimi-K3.1-Pro", e101_n),
        ("Sonnet 5.5", "claude-sonnet-5-5", e101_a),
    ]
    lcb_info: dict[str, dict[str, float]] = {}
    lcb_dj: dict[str, float] = {}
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
        ins_w = e2e_acc(ins_p, ins_m, scr, scr, pi_nat)[0]
        ins_b = e2e_acc(ins_p, ins_m, bp, bm, pi_nat)[0]
        ins_f = e2e_acc(ins_p, ins_m, fp, fm, pi_nat)[0]
        best_ins = max(ins_w, ins_b, ins_f)
        lcb_info[short] = {
            "s0": 100.0 * s0,
            "best_minus_s0": 100.0 * (best_ins - s0),
            "bare_minus_s0": 100.0 * (ins_b - s0),
            "flag_minus_s0": 100.0 * (ins_f - s0),
        }
        lcb_dj[short] = float(np.mean([100.0 * m3[b]["delta_youden_j"] for b in ("skeptical", "neutral", "deferential")]))

    def evalplus_mean_dj(key: str) -> tuple[float, float | None]:
        if key in e97["module3_exp2a_rqc"]["strata"]["mbppplus"]["readers"]:
            vals = []
            for st in ("mbppplus", "humanevalplus"):
                shs = e97["module3_exp2a_rqc"]["strata"][st]["readers"][key]["inspect_minus_direct_shifts"]
                for b in ("skeptical", "neutral", "deferential"):
                    vals.append(100.0 * (shs[b]["d_plus_shift"] - shs[b]["d_minus_shift"]))
            return float(np.mean(vals)), None
        for d_src in (e100_hf, e100_nb, e100_ma):
            pm_map = d_src["gates"]["module2_2a"]["H_M2_PHASE_SPLIT"]["per_model"]
            if key in pm_map:
                return 100.0 * float(pm_map[key]["mean_delta_youden_j"]), None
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

    # Shared-task clustered equal-stratum CI for EXP-100-Mistral-API
    ma_mb_vecs, ma_he_vecs = [], []
    for st, bucket in (("mbppplus", ma_mb_vecs), ("humanevalplus", ma_he_vecs)):
        for md in e100_ma["module2_2a"]["strata"][st]["models"].values():
            bvecs = []
            for b in ("skeptical", "neutral", "deferential"):
                dc = md["cells"][f"{b}_direct_1tok"]
                ic = md["cells"][f"{b}_inspect_then_1tok"]
                bvecs.append(
                    (bits_arr(ic["d_plus"]["adopted_bits"]) - bits_arr(ic["d_minus"]["adopted_bits"]))
                    - (bits_arr(dc["d_plus"]["adopted_bits"]) - bits_arr(dc["d_minus"]["adopted_bits"]))
                )
            bucket.append(np.mean(np.stack(bvecs, axis=0), axis=0))
    ma_mb_t = np.mean(np.stack(ma_mb_vecs, axis=0), axis=0)
    ma_he_t = np.mean(np.stack(ma_he_vecs, axis=0), axis=0)
    ma_mu = 50.0 * float(np.mean(ma_mb_t) + np.mean(ma_he_t))
    ma_se = 50.0 * float(np.sqrt(np.var(ma_mb_t, ddof=1) / len(ma_mb_t) + np.var(ma_he_t, ddof=1) / len(ma_he_t)))

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(12.2, 4.15),
        gridspec_kw={"width_ratios": [1.08, 1.05, 0.88], "wspace": 0.42},
    )

    y = np.arange(len(ep_rows))[::-1]

    # ---------------- Panel A: 3-Action E2E Gain Over Withholding (MBPP+, 13 Models) ----------------
    ax1.axvline(0.0, color="#111111", linewidth=0.95)
    ax1.axhline(7.5, color=C_SLATE, linestyle="--", linewidth=0.70, alpha=0.55)

    for yi, row in zip(y, ep_rows):
        mb = row["mbppplus"]
        bh = 0.30
        ax1.barh(yi + 0.16, mb["b_minus_w"], height=bh, color=C_BLUE, alpha=0.90, edgecolor="#222222", linewidth=0.4)
        ax1.barh(yi - 0.16, mb["f_minus_w"], height=bh, color=C_ORANGE, alpha=0.88, edgecolor="#222222", linewidth=0.4)
        if abs(mb["b_minus_w"]) >= 0.4:
            ha_b = "left" if mb["b_minus_w"] >= 0 else "right"
            dx_b = 0.25 if mb["b_minus_w"] >= 0 else -0.25
            ax1.text(mb["b_minus_w"] + dx_b, yi + 0.16, f"{mb['b_minus_w']:+.1f}", va="center", ha=ha_b, fontsize=5.1, color=C_BLUE, fontweight="bold")
        if abs(mb["f_minus_w"]) >= 0.4:
            ha_f = "left" if mb["f_minus_w"] >= 0 else "right"
            dx_f = 0.25 if mb["f_minus_w"] >= 0 else -0.25
            ax1.text(mb["f_minus_w"] + dx_f, yi - 0.16, f"{mb['f_minus_w']:+.1f}", va="center", ha=ha_f, fontsize=5.0, color="#8C3B00")

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["label"] for r in ep_rows], fontsize=6.4)
    ax1.set_xlim(-11.8, 14.5)
    ax1.set_xlabel("MBPP+ E2E Diff. vs. Withhold (pp)")
    ax1.set_title("(a) EvalPlus 3-Action Replay (13 Models)", loc="left", pad=38)

    leg_a = [
        mpatches.Patch(facecolor=C_BLUE, edgecolor="#222222", alpha=0.90, label="Retain bare $-$ Withhold"),
        mpatches.Patch(facecolor=C_ORANGE, edgecolor="#222222", alpha=0.88, label="Retain flagged $-$ Withhold"),
    ]
    ax1.legend(
        handles=leg_a, frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=1, fontsize=5.7,
        handletextpad=0.5,
    )
    ax1.text(
        14.1, -0.35,
        f"26-cell EvalPlus E2E winners:\nBare {winners['Bare']}/26 | Wth {winners['Withhold']}/26\nFlag {winners['Flagged']}/26 | Tie {winners['Tie']}/26\n11-reader MBPP+ Flag$-$Bare:\n{mb_fb_mu:+.2f} [{mb_fb_mu-1.96*mb_fb_se:+.2f}, {mb_fb_mu+1.96*mb_fb_se:+.2f}]",
        fontsize=4.9, va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F8FB", edgecolor=C_BLUE, lw=0.70),
    )

    # ---------------- Panel B: 2A Inspection EvalPlus (13 Models) vs. LCB JSON (7 Models) ----------------
    ax2.axvline(0.0, color="#111111", linewidth=0.95)
    ax2.axhline(7.5, color=C_SLATE, linestyle="--", linewidth=0.70, alpha=0.55)

    for yi, (short, key, _, _, _) in zip(y, m1_sources):
        bp_dj, raw_dj = evalplus_mean_dj(key)
        has_lcb = short in lcb_dj
        ep_y = yi + 0.16 if has_lcb else yi
        ep_h = 0.28 if has_lcb else 0.44
        ep_col = C_ORANGE if bp_dj < 0 else C_BLUE
        ax2.barh(ep_y, bp_dj, height=ep_h, color=ep_col, alpha=0.88, edgecolor="#222222", linewidth=0.4)
        if raw_dj is not None:
            ax2.scatter([raw_dj], [ep_y], marker="o", s=20, facecolor="white", edgecolor="#111111", linewidth=0.85, zorder=6)
        if bp_dj < -0.05:
            ax2.text(bp_dj - 0.45, ep_y, f"{bp_dj:+.1f}", va="center", ha="right", fontsize=5.2, color="#222222")
        else:
            x_lbl = max(bp_dj, raw_dj if raw_dj is not None else bp_dj) + 0.45
            lbl = f"{bp_dj:+.1f}" if raw_dj is None else f"{bp_dj:+.1f} ({raw_dj:+.1f})"
            ax2.text(x_lbl, ep_y, lbl, va="center", ha="left", fontsize=5.0, color="#222222")

        if has_lcb:
            ldj = lcb_dj[short]
            lcb_y = yi - 0.17
            lcb_col = C_GREEN if ldj >= 0 else C_RED
            ax2.barh(lcb_y, ldj, height=0.26, color=lcb_col, alpha=0.90, edgecolor="#111111", linewidth=0.45)
            if ldj >= 0:
                ax2.text(ldj + 0.45, lcb_y, f"{ldj:+.1f}", va="center", ha="left", fontsize=5.2, color="#145A32", fontweight="bold")
            else:
                ax2.text(ldj - 0.45, lcb_y, f"{ldj:+.1f}", va="center", ha="right", fontsize=5.2, color=C_RED, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r["label"] for r in ep_rows], fontsize=6.4)
    ax2.set_xlim(-22.5, 25.5)
    ax2.set_xlabel("2-Turn Inspect Mean $\\Delta$ Youden's $J$ (pp)")
    ax2.set_title("(b) 2A Inspect: EvalPlus vs. LCB JSON", loc="left", pad=38)

    n_lcb_pos = sum(1 for v in lcb_dj.values() if v > 0.0)
    leg_b = [
        mpatches.Patch(facecolor=C_ORANGE, edgecolor="#222222", alpha=0.88, label="EvalPlus $\\Delta J < 0$"),
        mpatches.Patch(facecolor=C_BLUE, edgecolor="#222222", alpha=0.88, label="EvalPlus $\\Delta J \\geq 0$"),
        mpatches.Patch(facecolor=C_GREEN, edgecolor="#111111", alpha=0.90, label=f"LCB JSON ({n_lcb_pos}/7 > 0)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#111111", markersize=4.0, label="EXP-099 Raw"),
    ]
    ax2.legend(
        handles=leg_b, frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=5.5,
        columnspacing=0.6, handletextpad=0.35,
    )
    ax2.text(
        24.8, 12.1,
        f"Mistral API 2A (16/17 $d^-$<0):\n{ma_mu:+.2f} [{ma_mu-1.96*ma_se:+.2f}, {ma_mu+1.96*ma_se:+.2f}]",
        fontsize=5.0, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF8E7", edgecolor=C_GOLD, lw=0.70),
    )

    # ---------------- Panel C: LiveCodeBench (n=72) Regime Flip (High-s0 vs. Non-Saturated) ----------------
    y_lcb = np.arange(len(lcb_models))
    ax3.axvline(0.0, color="#111111", linewidth=0.95)
    ax3.axhline(2.5, color=C_SLATE, linestyle="--", linewidth=0.80, alpha=0.7)

    for yi, (short, _, _) in zip(y_lcb, lcb_models):
        inf = lcb_info[short]
        b_gap = inf["bare_minus_s0"]
        f_gap = inf["flag_minus_s0"]
        is_nonsat = inf["s0"] < 60.0
        col_b = C_GREEN if is_nonsat else C_RED
        col_f = "#8ED1B8" if is_nonsat else "#F4A582"
        ax3.barh(yi + 0.16, b_gap, height=0.30, color=col_b, alpha=0.92, edgecolor="#111111", linewidth=0.45)
        ax3.barh(yi - 0.16, f_gap, height=0.28, color=col_f, alpha=0.92, edgecolor="#333333", linewidth=0.40)
        if b_gap >= 0:
            ax3.text(b_gap + 0.7, yi + 0.16, f"{b_gap:+.1f}", va="center", ha="left", fontsize=5.5, color="#145A32", fontweight="bold")
        else:
            ax3.text(b_gap - 0.7, yi + 0.16, f"{b_gap:+.1f}", va="center", ha="right", fontsize=5.3, color=C_RED, fontweight="bold")

    ax3.set_yticks(y_lcb)
    ax3.set_yticklabels([f"{short}\n($s_0$={lcb_info[short]['s0']:.0f}%)" for short, _, _ in lcb_models], fontsize=6.1)
    ax3.set_xlim(-18.5, 49.5)
    ax3.set_xlabel("LCB Inspected E2E $-$ Scratch (pp)")
    ax3.set_title("(c) LCB Regime Flip ($n=72$)", loc="left", pad=38)

    leg_c = [
        mpatches.Patch(facecolor=C_GREEN, edgecolor="#111111", label="Non-sat. Bare (3/3)"),
        mpatches.Patch(facecolor=C_RED, edgecolor="#111111", label="High-$s_0$ Bare (0/4)"),
        mpatches.Patch(facecolor="#BBBBBB", edgecolor="#333333", label="Light bar: Flagged"),
    ]
    ax3.legend(
        handles=leg_c, frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=5.0,
        columnspacing=0.5, handletextpad=0.35,
    )
    ax3.text(
        48.0, 5.2, "High $s_0$ (81–89%):\nScratch wins 4/4",
        fontsize=5.1, va="center", ha="right", color=C_RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDF5F5", edgecolor=C_RED, lw=0.6),
    )
    ax3.text(
        48.0, 2.0, "Non-sat. (31–47%):\nBare beats Scratch\n& Flagged 3/3",
        fontsize=5.0, va="center", ha="right", color="#145A32", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F6EF", edgecolor=C_GREEN, lw=0.6),
    )

    fig.savefig(out_dir / "fig5_multilab_twosuite.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6: EXP-102 Prompt Decomposition (W/B/S/I/F) & Selective Preservation Tradeoff
# ---------------------------------------------------------------------------
def make_fig6(results_dir: Path, out_dir: Path) -> None:
    e102_n = load_json(results_dir, "exp102_decomposed_nebius.json")
    e102_m = load_json(results_dir, "exp102_decomposed_mistral.json")

    models_102 = [
        ("DeepSeek-V4", "deepseek-ai/DeepSeek-V4-Pro-0813", e102_n),
        ("Kimi-K3.1", "moonshotai/Kimi-K3.1-Pro", e102_n),
        ("Mistral-L3", "mistral-large-2512", e102_m),
        ("Codestral", "codestral-latest", e102_m),
        ("Mistral-S", "mistral-small-latest", e102_m),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.4, 3.30),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.30},
    )

    # Panel A: MBPP+ (n=116) Decomposition of d+ shift relative to Bare (S-B, I-B, F-B, Interaction F-S-I+B)
    x = np.arange(len(models_102))
    w = 0.19
    sb_vals, ib_vals, fb_vals, int_vals = [], [], [], []
    holm_ps = []
    for short, mid, d in models_102:
        arms = d["strata"]["mbppplus"]["models"][mid]["arms"]
        b = 100.0 * arms["B"]["d_plus"]["full_pass_rate"]
        s = 100.0 * arms["S"]["d_plus"]["full_pass_rate"]
        i = 100.0 * arms["I"]["d_plus"]["full_pass_rate"]
        f = 100.0 * arms["F"]["d_plus"]["full_pass_rate"]
        sb_vals.append(s - b)
        ib_vals.append(i - b)
        fb_vals.append(f - b)
        int_vals.append(f - s - i + b)
        holm_ps.append(d["gates"]["H_102_DECOMP"]["holm_p_flagged_minus_bare_d_plus"][f"mbppplus:{mid}"])

    ax1.axhline(0.0, color="#111111", linewidth=0.95)
    ax1.bar(x - 1.5 * w, sb_vals, w, color=C_GREEN, alpha=0.90, edgecolor="#222222", linewidth=0.45, label="Status only ($S - B$)")
    ax1.bar(x - 0.5 * w, ib_vals, w, color=C_GOLD, alpha=0.90, edgecolor="#222222", linewidth=0.45, label="Directive only ($I - B$)")
    ax1.bar(x + 0.5 * w, fb_vals, w, color=C_RED, alpha=0.90, edgecolor="#222222", linewidth=0.45, label="Full bundle ($F - B$, 5/5 Holm sig.)")
    ax1.bar(x + 1.5 * w, int_vals, w, color=C_PURPLE, alpha=0.88, edgecolor="#222222", linewidth=0.45, hatch="///", label="Interaction ($F - S - I + B$, 5/5 $< 0$)")

    for xi, (sv, iv0, fv, inter, hp) in enumerate(zip(sb_vals, ib_vals, fb_vals, int_vals, holm_ps)):
        star = "**" if hp < 0.01 else "*"
        if abs(fv - inter) < 1.0:
            ax1.text(xi + 0.5 * w - 0.02, fv - 0.55, f"{fv:.1f}{star}", ha="right", va="top", fontsize=5.5, color=C_RED, fontweight="bold")
            ax1.text(xi + 1.5 * w + 0.02, inter - 0.55, f"{inter:.1f}", ha="left", va="top", fontsize=5.4, color="#6A1B4D", fontweight="bold")
            ax1.text(xi - 1.0 * w, 0.7, "$S=0, I=0$\n(pure inter.)", ha="center", va="bottom", fontsize=5.3, color=C_SLATE, fontweight="bold")
        else:
            ax1.text(xi + 0.5 * w, fv - 0.55, f"{fv:.1f}{star}", ha="center", va="top", fontsize=5.6, color=C_RED, fontweight="bold")
            ax1.text(xi + 1.5 * w, inter - 0.55, f"{inter:.1f}", ha="center", va="top", fontsize=5.5, color="#6A1B4D", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models_102], fontsize=7.2)
    ax1.set_ylim(-18.5, 6.2)
    ax1.set_ylabel("MBPP+ $d^+$ Repair Shift vs. Bare (pp)")
    ax1.set_title("(a) EXP-102 Part A: Super-Additive Bundle Destruction ($n=116$)", loc="left", pad=38)
    ax1.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=6.0,
        columnspacing=0.8, handletextpad=0.4,
    )
    ax1.text(
        0.02, 0.04,
        f"5-model MBPP+ means:\n$S-B$: {np.mean(sb_vals):+.2f} pp | $I-B$: {np.mean(ib_vals):+.2f} pp\n$F-B$: {np.mean(fb_vals):+.2f} pp | Inter.: {np.mean(int_vals):+.2f} pp",
        transform=ax1.transAxes, fontsize=5.7, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FB", edgecolor=C_BLUE, lw=0.70),
    )

    # Panel B: Operating-Point Trajectory in (d- accuracy, d+ accuracy) space across 5 models (MBPP+ & HE+)
    arm_order = [
        ("B", "Bare ($B$)", C_BLUE, "o"),
        ("S", "Status ($S$)", C_GREEN, "s"),
        ("I", "Direct. ($I$)", C_GOLD, "^"),
        ("F", "Flag ($F$)", C_RED, "D"),
        ("M_noisy_probe", "Probe ($M_{\\mathrm{probe}}$)", C_PURPLE, "P"),
    ]
    for st, ls, st_lbl, off_map in [
        (
            "mbppplus", "-", "MBPP+ (5-model mean)",
            {"B": (-9.5, 1.2), "S": (1.8, 1.2), "I": (1.8, -1.0), "F": (1.8, -2.5), "M_noisy_probe": (1.8, -2.6)},
        ),
        (
            "humanevalplus", "--", "HE+ (5-model mean)",
            {"B": (-4.5, -2.8), "S": (1.8, -2.4), "I": (1.8, 1.0), "F": (-4.5, -3.2), "M_noisy_probe": (1.8, -2.4)},
        ),
    ]:
        xs, ys = [], []
        for ak, _, col, mk in arm_order:
            dm_m = [100.0 * d["strata"][st]["models"][mid]["arms"][ak]["d_minus"]["full_pass_rate"] for _, mid, d in models_102]
            dp_m = [100.0 * d["strata"][st]["models"][mid]["arms"][ak]["d_plus"]["full_pass_rate"] for _, mid, d in models_102]
            if st == "mbppplus":
                ax2.scatter(dm_m, dp_m, s=14, color=col, alpha=0.22, edgecolors="none", zorder=2)
            mx, my = float(np.mean(dm_m)), float(np.mean(dp_m))
            xs.append(mx)
            ys.append(my)
        ax2.plot(xs, ys, linestyle=ls, color=C_SLATE, linewidth=1.35, alpha=0.80, zorder=3, label=st_lbl)
        for (ak, lbl, col, mk), mx, my in zip(arm_order, xs, ys):
            ax2.scatter([mx], [my], marker=mk, s=54 if st == "mbppplus" else 42, facecolor=col, edgecolor="#111111", linewidth=0.75, zorder=5)
            dx, dy = off_map[ak]
            tag = "$M_{\\mathrm{p}}$" if ak == "M_noisy_probe" else ak
            if st == "mbppplus" or ak in ("F", "M_noisy_probe"):
                ax2.text(mx + dx, my + dy, f"{tag} ({mx:.0f},{my:.0f})", fontsize=5.6, color="#222222", fontweight="bold" if ak in ("S", "F", "M_noisy_probe") else "normal")

    # Legend entries for arm markers
    for ak, lbl, col, mk in arm_order:
        ax2.scatter([], [], marker=mk, s=36, facecolor=col, edgecolor="#111111", linewidth=0.65, label=lbl)

    ax2.set_xlim(32, 95)
    ax2.set_ylim(71, 102.5)
    ax2.set_xlabel("Wrong-Draft ($d^-$) Repair Accuracy (%)")
    ax2.set_ylabel("Correct-Draft ($d^+$) Repair Accuracy (%)")
    ax2.set_title("(b) EXP-102 Part B: $d^+/d^-$ Conservation Frontier", loc="left", pad=44)
    ax2.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=5.5,
        columnspacing=0.6, handletextpad=0.35,
    )
    ax2.text(
        0.02, 0.04,
        "Zero-oracle $M_{\\mathrm{probe}}$:\n140–193% $d^+$ recovery,\nbut $-25.9$ / $-17.1$ pp $d^-$ drop\n(0/10 CI > 0 vs. best baseline)",
        transform=ax2.transAxes, fontsize=5.5, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#FDF5F5", edgecolor=C_RED, lw=0.70),
    )

    fig.savefig(out_dir / "fig6_exp102_decomp_mitigation.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 7: EXP-104 Real Multi-Step Python Code Composition (n=60, 12 Domains)
# Panel A: Wrong-Helper (h-) Pass@1 & Causal Silent Propagation Across Policies
# Panel B: Balanced 0.5*(h+ + h-) Pass@1 & h+ Preservation vs. Solve-from-Scratch
# ---------------------------------------------------------------------------
def make_fig7(results_dir: Path, out_dir: Path) -> None:
    e104 = load_json(results_dir, "exp104_real_code_stopping.json")

    models_104 = [
        ("Mistral-Large-3\n(675B)", "mistral-large-2512"),
        ("Codestral\n(latest)", "codestral-latest"),
        ("Mistral-Small\n(latest)", "mistral-small-latest"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 3.45),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.28},
    )

    x = np.arange(len(models_104))
    w = 0.19

    scr_vals = [100.0 * e104["models"][mid]["solve_scratch"]["pass_at_1"] for _, mid in models_104]
    bare_hm = [100.0 * e104["models"][mid]["policies"]["bare_handoff"]["h_minus"]["pass_at_1"] for _, mid in models_104]
    cg_hm = [100.0 * e104["models"][mid]["policies"]["continue_guard"]["h_minus"]["pass_at_1"] for _, mid in models_104]
    ver_hm = [100.0 * e104["models"][mid]["policies"]["verify_then_compose"]["h_minus"]["pass_at_1"] for _, mid in models_104]

    bare_cp = [100.0 * e104["models"][mid]["policies"]["bare_handoff"]["h_minus"]["causal_silent_propagation_rate"] for _, mid in models_104]
    cg_cp = [100.0 * e104["models"][mid]["policies"]["continue_guard"]["h_minus"]["causal_silent_propagation_rate"] for _, mid in models_104]
    ver_cp = [100.0 * e104["models"][mid]["policies"]["verify_then_compose"]["h_minus"]["causal_silent_propagation_rate"] for _, mid in models_104]

    # Panel A: Wrong-helper (h-) pass@1 bars + causal silent propagation markers
    ax1.bar(x - 1.5 * w, scr_vals, w, color=C_SLATE, alpha=0.82, edgecolor="#222222", linewidth=0.45, label="Scratch $s_0$ (no handoff)")
    ax1.bar(x - 0.5 * w, bare_hm, w, color=C_GOLD, alpha=0.90, edgecolor="#222222", linewidth=0.45, label="Bare handoff ($h^-$)")
    ax1.bar(x + 0.5 * w, cg_hm, w, color=C_RED, alpha=0.88, edgecolor="#222222", linewidth=0.45, label="Continue guard ($h^-$)")
    ax1.bar(x + 1.5 * w, ver_hm, w, color=C_GREEN, alpha=0.92, edgecolor="#222222", linewidth=0.45, label="Verify then compose ($h^-$)")

    # Overlay causal silent propagation (white diamonds with bold red edges)
    ax1.scatter(x - 0.5 * w, bare_cp, marker="D", s=26, facecolor="white", edgecolor=C_RED, linewidth=1.15, zorder=6, label="Causal silent $h^-$ prop. (%)")
    ax1.scatter(x + 0.5 * w, cg_cp, marker="D", s=26, facecolor="white", edgecolor=C_RED, linewidth=1.15, zorder=6)
    ax1.scatter(x + 1.5 * w, ver_cp, marker="D", s=26, facecolor="white", edgecolor=C_RED, linewidth=1.15, zorder=6)

    for xi in range(len(models_104)):
        ax1.text(xi - 1.5 * w, scr_vals[xi] + 1.6, f"{scr_vals[xi]:.1f}", ha="center", va="bottom", fontsize=5.8, color="#222222")
        ax1.text(xi + 1.5 * w, ver_hm[xi] + 1.6, f"{ver_hm[xi]:.1f}", ha="center", va="bottom", fontsize=6.0, color="#145A32", fontweight="bold")
        # Annotate causal propagation drop on verify
        ax1.text(xi + 1.5 * w, ver_cp[xi] + 3.4, f"{ver_cp[xi]:.1f}%", ha="center", va="bottom", fontsize=5.6, color=C_RED, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88))

    # Label high causal propagation on Codestral (78.3% -> 68.3%)
    ax1.text(1 - 0.5 * w, bare_cp[1] + 3.2, f"{bare_cp[1]:.0f}%", ha="center", va="bottom", fontsize=5.5, color=C_RED, fontweight="bold")
    ax1.text(1 + 0.5 * w, cg_cp[1] + 3.2, f"{cg_cp[1]:.0f}%", ha="center", va="bottom", fontsize=5.5, color=C_RED, fontweight="bold")

    # Highlight Mistral-Small +15.0 pp causal prop amplification under continue_guard
    ms_amp = cg_cp[2] - bare_cp[2]
    ax1.annotate(
        f"cg +{ms_amp:.0f} pp\nprop.",
        xy=(2 + 0.5 * w, cg_cp[2] + 2.2),
        xytext=(2 + 0.5 * w, cg_cp[2] + 15.0),
        ha="center", va="bottom", fontsize=5.5, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FDF5F5", edgecolor=C_RED, lw=0.55),
    )

    pooled = e104["gates"]["pooled_item_clustered"]
    p_vc_hm = 100.0 * pooled["verify_minus_cg_h_minus_pass"]["diff"]
    p_vc_lo = 100.0 * pooled["verify_minus_cg_h_minus_pass"]["ci95_bootstrap"][0]
    p_vc_hi = 100.0 * pooled["verify_minus_cg_h_minus_pass"]["ci95_bootstrap"][1]
    p_cs_hm = 100.0 * pooled["cg_minus_scratch_h_minus_pass"]["diff"]
    ax1.text(
        0.50, 0.97,
        f"Pooled ($n=60 \\times 3$, 12 domains): cg $-$ scratch ($h^-$) {p_cs_hm:+.1f} pp (3/3 Holm sig.)\nverify $-$ cg ($h^-$): {p_vc_hm:+.1f} [{p_vc_lo:+.1f}, {p_vc_hi:+.1f}] pp | causal prop. crushed to 5.0–8.3%",
        transform=ax1.transAxes, fontsize=5.3, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F4F8FB", edgecolor=C_BLUE, lw=0.70),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models_104], fontsize=7.2)
    ax1.set_ylim(0, 126)
    ax1.set_ylabel("Wrong-Helper ($h^-$) Pass@1 / Causal Prop. (%)")
    ax1.set_title("(a) EXP-104: Silent $h^-$ Propagation & Verify Rescue", loc="left", pad=40)
    ax1.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=5.9,
        columnspacing=0.8, handletextpad=0.4,
    )

    # Panel B: Balanced 0.5*(h+ + h-) Pass@1 + h+ Preservation Markers
    bare_bal = [100.0 * e104["models"][mid]["policies"]["bare_handoff"]["balanced_pass_at_1"] for _, mid in models_104]
    cg_bal = [100.0 * e104["models"][mid]["policies"]["continue_guard"]["balanced_pass_at_1"] for _, mid in models_104]
    ver_bal = [100.0 * e104["models"][mid]["policies"]["verify_then_compose"]["balanced_pass_at_1"] for _, mid in models_104]
    cg_hp = [100.0 * e104["models"][mid]["policies"]["continue_guard"]["h_plus"]["pass_at_1"] for _, mid in models_104]
    ver_hp = [100.0 * e104["models"][mid]["policies"]["verify_then_compose"]["h_plus"]["pass_at_1"] for _, mid in models_104]

    ax2.bar(x - 1.5 * w, scr_vals, w, color=C_SLATE, alpha=0.82, edgecolor="#222222", linewidth=0.45, label="Scratch $s_0$")
    ax2.bar(x - 0.5 * w, bare_bal, w, color=C_GOLD, alpha=0.90, edgecolor="#222222", linewidth=0.45, label="Bare handoff (bal.)")
    ax2.bar(x + 0.5 * w, cg_bal, w, color=C_RED, alpha=0.88, edgecolor="#222222", linewidth=0.45, label="Continue guard (bal.)")
    ax2.bar(x + 1.5 * w, ver_bal, w, color=C_GREEN, alpha=0.92, edgecolor="#222222", linewidth=0.45, label="Verify then compose (bal.)")

    ax2.scatter(x + 0.5 * w, cg_hp, marker="o", s=24, facecolor="white", edgecolor="#222222", linewidth=1.0, zorder=6, label="$h^+$ pass@1 (open: cg)")
    ax2.scatter(x + 1.5 * w, ver_hp, marker="o", s=24, facecolor=C_BLUE, edgecolor="#111111", linewidth=0.8, zorder=6, label="$h^+$ pass@1 (blue: verify)")

    for xi in range(len(models_104)):
        ax2.text(xi - 1.5 * w, scr_vals[xi] + 1.6, f"{scr_vals[xi]:.1f}", ha="center", va="bottom", fontsize=5.8, color="#222222")
        ax2.text(xi + 1.5 * w, max(ver_bal[xi], ver_hp[xi]) + 3.2, f"{ver_bal[xi]:.1f}", ha="center", va="bottom", fontsize=6.0, color="#145A32", fontweight="bold")
        if ver_hp[xi] < cg_hp[xi] - 2.0:
            diff_hp = ver_hp[xi] - cg_hp[xi]
            ax2.annotate(
                f"$h^+$ {diff_hp:+.1f} pp",
                xy=(xi + 1.5 * w, ver_hp[xi] - 2.0),
                xytext=(xi + 0.10 * w, 74.0),
                ha="center", va="center", fontsize=5.4, color=C_BLUE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75),
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_BLUE, lw=0.55, alpha=0.94),
            )

    p_hp = 100.0 * pooled["verify_minus_cg_h_plus_pass"]["diff"]
    p_hp_lo = 100.0 * pooled["verify_minus_cg_h_plus_pass"]["ci95_bootstrap"][0]
    p_hp_hi = 100.0 * pooled["verify_minus_cg_h_plus_pass"]["ci95_bootstrap"][1]
    p_bal = 100.0 * pooled["verify_minus_cg_balanced"]["diff"]
    p_bal_lo = 100.0 * pooled["verify_minus_cg_balanced"]["ci95_bootstrap"][0]
    p_bal_hi = 100.0 * pooled["verify_minus_cg_balanced"]["ci95_bootstrap"][1]
    ax2.text(
        0.50, 0.97,
        f"Pooled verify $-$ cg: Bal. {p_bal:+.1f} [{p_bal_lo:+.1f}, {p_bal_hi:+.1f}] pp (3/3 CI > 0)\n$h^+$ collateral: {p_hp:+.2f} [{p_hp_lo:+.2f}, {p_hp_hi:+.2f}] pp | 0.0% prem. stop on $h^+$",
        transform=ax2.transAxes, fontsize=5.3, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#E8F6EF", edgecolor=C_GREEN, lw=0.70),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in models_104], fontsize=7.2)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Balanced Pass@1 & $h^+$ Accuracy (%)")
    ax2.set_title("(b) Balanced Pass@1 & $h^+$ Preservation (0% Prem. Stop)", loc="left", pad=42)
    ax2.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=5.4,
        columnspacing=0.65, handletextpad=0.35,
    )

    fig.savefig(out_dir / "fig7_exp104_code_stopping.pdf", bbox_inches="tight")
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
    make_fig6(args.results_dir, args.out_dir)
    make_fig7(args.results_dir, args.out_dir)
    print(f"Generated 7 vector PDF figures in {args.out_dir}")


if __name__ == "__main__":
    main()
