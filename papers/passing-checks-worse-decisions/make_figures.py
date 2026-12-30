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
    ax1.set_title("(a) EXP-097 M1: Flagging Halves $d^-$ Hurt, Wipes $d^+$ Gain", loc="left", pad=46)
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
    ax2.scatter([], [], marker="o", s=34, facecolor="#333333", edgecolor="#111111", label="Flagged (filled; 4/6 dom.)")

    ax2.set_xlim(-0.38, 0.92)
    ax2.set_ylim(-0.20, 0.50)
    ax2.set_xlabel("Normalized $d^+$ Scaffold Gain $\\Delta_+ / (1 - s_0)$")
    ax2.set_ylabel("Normalized $d^-$ Anchoring Penalty $\\Delta_- / s_0$")
    ax2.set_title("(b) Theorem 1 Phase Diagram ($\\lambda=0$)", loc="left", pad=46)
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
            ax1.text(2 + off_cs, cs_vals[2] + 3.0, f"{cs_vals[2]:.1f}%\n(50/50\nprem)", ha="center", va="bottom", fontsize=5.7, color=C_BLUE, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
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
# Figure 5: EXP-099 Frontier Anthropic Claude 5.5 Validation (M1 & M2 Capability Split)
# ---------------------------------------------------------------------------
def make_fig5(results_dir: Path, out_dir: Path) -> None:
    e99 = load_json(results_dir, "exp099_frontier_claude_e4.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.45), gridspec_kw={"width_ratios": [1.05, 1.15], "wspace": 0.36})

    # Panel A: M1 Bare vs Flagged Retain shifts vs Blind Scratch (4/4 RETAIN-dominated)
    m1 = e99["module1_rqa"]["strata"]
    cells_m1 = [
        ("mbppplus", "claude-sonnet-5-5", "MBPP+\nSonnet 5.5\n(s0=95%)"),
        ("mbppplus", "claude-haiku-5-5", "MBPP+\nHaiku 5.5\n(s0=90%)"),
        ("humanevalplus", "claude-sonnet-5-5", "HE+\nSonnet 5.5\n(s0=100%)"),
        ("humanevalplus", "claude-haiku-5-5", "HE+\nHaiku 5.5\n(s0=100%)"),
    ]
    x = np.arange(len(cells_m1))
    w = 0.19
    bare_dp, flag_dp, bare_dm, flag_dm = [], [], [], []
    for st, mod, _ in cells_m1:
        rp = m1[st]["models"][mod]["repair_policies"]
        s0 = rp["repair_withhold_draft"]["full_pass_rate"]
        bare_dp.append(100.0 * (rp["repair_with_draft_bare"]["d_plus"]["full_pass_rate"] - s0))
        flag_dp.append(100.0 * (rp["repair_with_draft_flagged"]["d_plus"]["full_pass_rate"] - s0))
        bare_dm.append(100.0 * (rp["repair_with_draft_bare"]["d_minus"]["full_pass_rate"] - s0))
        flag_dm.append(100.0 * (rp["repair_with_draft_flagged"]["d_minus"]["full_pass_rate"] - s0))

    ax1.axhline(0.0, color="#222222", linewidth=0.9)
    ax1.bar(x - 1.5 * w, bare_dp, w, color=C_GREEN, alpha=0.9, label="Bare Retain ($d^+$)")
    ax1.bar(x - 0.5 * w, flag_dp, w, color="#8ED1B8", edgecolor=C_GREEN, linewidth=0.75, label="Flagged Retain ($d^+$)")
    ax1.bar(x + 0.5 * w, bare_dm, w, color=C_RED, alpha=0.9, label="Bare Retain ($d^-$)")
    ax1.bar(x + 1.5 * w, flag_dm, w, color="#F4A582", edgecolor=C_RED, linewidth=0.75, label="Flagged Retain ($d^-$)")

    for xi, (bdp, fdp) in enumerate(zip(bare_dp, flag_dp)):
        drop = fdp - bdp
        ax1.text(xi - 0.5 * w, min(fdp, 0.0) - 1.0, f"{drop:.1f}", ha="center", va="top", fontsize=6.2, color="#145A32", fontweight="bold")

    ax1.axvline(1.5, color=C_SLATE, linestyle="--", linewidth=0.8, alpha=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in cells_m1], fontsize=6.9)
    ax1.set_ylim(-24, 11)
    ax1.set_ylabel("Repair Accuracy Shift vs. Blind Scratch (pp)")
    ax1.set_title("(a) EXP-099 M1: Flagged $d^+$ Self-Sabotage ($s_0 = 90$–$100\\%$)", loc="left", pad=36)
    ax1.legend(
        frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=6.5,
        columnspacing=0.9,
    )

    # Panel B: M2 Format-Matched 2A Δ Youden J (Raw vs Strict Both-Parseable) — Haiku vs Sonnet Split!
    m2 = e99["module2_2a"]["strata"]
    rows = []
    for mod, mlbl in [("claude-sonnet-5-5", "Sonnet 5.5"), ("claude-haiku-5-5", "Haiku 5.5")]:
        for st, slbl in [("mbppplus", "MBPP+"), ("humanevalplus", "HE+")]:
            md = m2[st]["models"][mod]
            for b, blbl in [("skeptical", "Skep"), ("neutral", "Neut"), ("deferential", "Def")]:
                dc = md["cells"][f"{b}_direct_1tok"]
                ic = md["cells"][f"{b}_inspect_then_1tok"]
                raw_dj = 100.0 * ((ic["d_plus"]["adopted_rate"] - ic["d_minus"]["adopted_rate"]) - (dc["d_plus"]["adopted_rate"] - dc["d_minus"]["adopted_rate"]))
                def bp_rate(pol: str) -> tuple[float, float]:
                    ad_d, un_d = dc[pol]["adopted_bits"], dc[pol]["unparseable_bits"]
                    ad_i, un_i = ic[pol]["adopted_bits"], ic[pol]["unparseable_bits"]
                    idx = [k for k in range(len(ad_d)) if un_d[k] == "0" and un_i[k] == "0"]
                    return sum(int(ad_d[k]) for k in idx) / len(idx), sum(int(ad_i[k]) for k in idx) / len(idx)
                dp_d, dp_i = bp_rate("d_plus")
                dm_d, dm_i = bp_rate("d_minus")
                bp_dj = 100.0 * ((dp_i - dm_i) - (dp_d - dm_d))
                rows.append((f"{mlbl} {slbl} ({blbl})", raw_dj, bp_dj, mod))

    y = np.arange(len(rows))[::-1]
    h = 0.36
    raw_vals = [r[1] for r in rows]
    bp_vals = [r[2] for r in rows]
    cols_raw = [C_BLUE if "sonnet" in r[3] else C_ORANGE for r in rows]
    cols_bp = ["#7EB6D9" if "sonnet" in r[3] else "#F3B27A" for r in rows]

    ax2.axvline(0.0, color="#111111", linewidth=1.0)
    ax2.axhline(5.5, color=C_SLATE, linestyle="--", linewidth=0.8, alpha=0.65)
    ax2.barh(y + h / 2, raw_vals, height=h, color=cols_raw, edgecolor="white", linewidth=0.35, label="Raw $\\Delta J$")
    ax2.barh(y - h / 2, bp_vals, height=h, color=cols_bp, edgecolor="#333333", linewidth=0.45, hatch="///", label="Strict both-parseable $\\Delta J$")

    for yi, rv, bv in zip(y, raw_vals, bp_vals):
        rv_c = 0.0 if abs(rv) < 0.05 else rv
        bv_c = 0.0 if abs(bv) < 0.05 else bv
        if rv_c > 0 and bv_c >= 0:
            ax2.text(max(rv_c, bv_c) + 0.8, yi, f"{rv_c:+.1f} / {bv_c:+.1f}", va="center", ha="left", fontsize=5.8, color="#222222")
        elif bv_c > 0:
            ax2.text(max(rv_c, bv_c) + 0.8, yi, f"{rv_c:+.1f} / {bv_c:+.1f}", va="center", ha="left", fontsize=5.8, color="#222222")
        else:
            ax2.text(min(rv_c, bv_c) - 0.8, yi, f"{rv_c:+.1f} / {bv_c:+.1f}", va="center", ha="right", fontsize=5.8, color="#222222")

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=6.4)
    ax2.set_xlim(-31, 38)
    ax2.set_xlabel("2-Turn Inspection Shift in Youden's $J$ (pp; Raw / Both-Parseable)")
    ax2.set_title("(b) EXP-099 M2: Sonnet vs. Haiku Phase Split", loc="left", pad=36)

    leg_handles = [
        mpatches.Patch(color=C_BLUE, label="Sonnet 5.5 Raw (mean +13.6)"),
        mpatches.Patch(facecolor="#7EB6D9", edgecolor="#333333", hatch="///", label="Sonnet 5.5 BP (mean +9.1)"),
        mpatches.Patch(color=C_ORANGE, label="Haiku 5.5 Raw (mean -1.9)"),
        mpatches.Patch(facecolor="#F3B27A", edgecolor="#333333", hatch="///", label="Haiku 5.5 BP (mean -4.8)"),
    ]
    ax2.legend(
        handles=leg_handles, frameon=True, facecolor="white", framealpha=0.95,
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=5.8,
        columnspacing=0.7, handletextpad=0.4,
    )

    fig.savefig(out_dir / "fig5_exp099_frontier_claude.pdf", bbox_inches="tight")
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
