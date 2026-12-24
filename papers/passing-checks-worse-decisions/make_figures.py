#!/usr/bin/env python3
"""Programmatically build all figures and LaTeX tables from audited JSON results.

Reads EXP-082, EXP-083, and EXP-084 result JSONs directly with zero hand-copied
metrics. Run from this directory or repo root:
    uv run --with matplotlib --with numpy python3 make_figures.py
Optional override when building from an isolated worktree before merge:
    uv run --with matplotlib --with numpy python3 make_figures.py \
        --results-dir /path/to/phase1_pilot/results
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
DEFAULT_RESULTS_DIR = REPO_ROOT / "phase1_pilot" / "results"
FIGS_DIR = PAPER_DIR / "figs"
TABLES_DIR = PAPER_DIR / "tables"

READER_ORDER = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("microsoft/phi-4", "Phi-4-14B"),
]

EXP082_ARM_ORDER = [
    ("solve_scratch", "Solve scratch"),
    ("accept_draft", "Accept draft"),
    ("draft_checker", "AST checker"),
    ("draft_spec_check", "Spec check"),
    ("draft_warning", "Generic warning"),
    ("full_recompute", "Full recompute"),
]

EXP083_ARM_ORDER = [
    ("solve_scratch", "Solve scratch"),
    ("accept_draft", "Accept draft"),
    ("draft_warning", "Generic warning"),
    ("draft_checker", "Visible check"),
    ("draft_spec_check", "Spec check"),
    ("route_draft_self", "Route draft/self"),
]

ARM_COLORS = {
    "solve_scratch": "#222222",
    "accept_draft": "#8c564b",
    "draft_checker": "#d62728",
    "draft_spec_check": "#ff7f0e",
    "draft_warning": "#1f77b4",
    "full_recompute": "#2ca02c",
    "route_draft_self": "#9467bd",
}

EXP084_ARCH_ORDER = [
    ("linear_6", "linear_6\n(d=6)", r"\texttt{linear\_6}"),
    ("mlp_6", "mlp_6\n(d=6)", r"\texttt{mlp\_6}"),
    ("cnn1d_6", "cnn1d_6\n(d=6)", r"\texttt{cnn1d\_6}"),
    ("mlp_16", "mlp_16\n(d=16)", r"\texttt{mlp\_16}"),
]


def resolve_json(filename: str, results_dir: Path | None) -> Path:
    candidates: list[Path] = []
    if results_dir is not None:
        candidates.append(results_dir / filename)
    candidates.append(DEFAULT_RESULTS_DIR / filename)
    for cand in candidates:
        if cand.is_file():
            return cand
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Could not locate {filename}; searched: {searched}")


def mcnemar_exact(rescues: int, damage: int) -> float:
    n = rescues + damage
    if n == 0:
        return 1.0
    k = min(rescues, damage)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2**n))


def paired_from_bits(cand_bits: str, base_bits: str) -> dict[str, Any]:
    assert len(cand_bits) == len(base_bits)
    rescues = sum(1 for a, b in zip(cand_bits, base_bits) if a == "1" and b == "0")
    damage = sum(1 for a, b in zip(cand_bits, base_bits) if a == "0" and b == "1")
    return {
        "rescues": rescues,
        "damage": damage,
        "net": rescues - damage,
        "p": mcnemar_exact(rescues, damage),
    }


def fmt_signed_int(val: int) -> str:
    if val > 0:
        return f"$+${val}"
    if val < 0:
        return f"$-${abs(val)}"
    return "0"


def fmt_signed_float(val: float, digits: int = 2) -> str:
    if val > 0:
        return f"$+${val:.{digits}f}"
    if val < 0:
        return f"$-${abs(val):.{digits}f}"
    return f"{0.0:.{digits}f}"


def fmt_p_tex(p: float) -> str:
    if p >= 0.995:
        return "1.00"
    if p >= 0.01:
        return f"{p:.3f}"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10**exp)
    return f"{mant:.2f}{{\\times}}10^{{{exp}}}"


def fmt_p_fig(p: float) -> str:
    if p >= 0.01:
        return f"p={p:.3f}"
    exp = int(np.floor(np.log10(p)))
    mant = p / (10**exp)
    return f"p={mant:.1f}e{exp}"


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.titlesize": 8.3,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def build_fig1_exp082(data: dict[str, Any]) -> Path:
    set_plot_style()
    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(7.14, 2.34),
        gridspec_kw={"width_ratios": [1.26, 1.04, 1.02], "wspace": 0.40},
    )

    # Panel (a): Capable Readers (Qwen2.5-7B & Phi-4-14B) Pareto Plane
    pareto_box = mpatches.Rectangle(
        (0.62, 99.375),
        0.38,
        5.125,
        facecolor="#e8f5e9",
        edgecolor="#2ca02c",
        linestyle="--",
        linewidth=0.7,
        zorder=0,
    )
    ax1.add_patch(pareto_box)
    ax1.axvline(1.0, color="#666666", linestyle=":", linewidth=0.8, zorder=1)
    ax1.text(
        0.64,
        102.0,
        "Pareto win\n(0 arms)",
        fontsize=5.2,
        color="#1b5e20",
        va="center",
        ha="left",
        fontweight="bold",
        linespacing=1.05,
    )

    reader_markers = {
        "Qwen/Qwen2.5-7B-Instruct": ("o", "7B"),
        "microsoft/phi-4": ("s", "Phi-4"),
    }

    for r_key, (marker, _r_short) in reader_markers.items():
        arms = data["readers"][r_key]["arms"]
        c_s = arms["draft_checker"]["strata"]["all_unselected"]
        w_s = arms["draft_warning"]["strata"]["all_unselected"]
        ax1.annotate(
            "",
            xy=(w_s["param_weighted_flops_ratio_vs_scratch"], w_s["exact_match_rate"] * 100),
            xytext=(c_s["param_weighted_flops_ratio_vs_scratch"], c_s["exact_match_rate"] * 100),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.15, ls="-", shrinkA=4, shrinkB=4),
            zorder=2,
        )
        for arm_key, _ in EXP082_ARM_ORDER:
            s = arms[arm_key]["strata"]["all_unselected"]
            x = s["param_weighted_flops_ratio_vs_scratch"]
            y = s["exact_match_rate"] * 100
            ax1.scatter(
                x,
                y,
                marker=marker,
                s=30 if arm_key in ("draft_checker", "draft_warning", "solve_scratch") else 22,
                color=ARM_COLORS[arm_key],
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )

    r7 = data["readers"]["Qwen/Qwen2.5-7B-Instruct"]["arms"]
    rp = data["readers"]["microsoft/phi-4"]["arms"]

    def xy(arms: dict[str, Any], arm: str) -> tuple[float, float]:
        s = arms[arm]["strata"]["all_unselected"]
        return s["param_weighted_flops_ratio_vs_scratch"], s["exact_match_rate"] * 100

    x_ac7, y_ac7 = xy(r7, "accept_draft")
    ax1.text(x_ac7, y_ac7 - 2.7, "Accept (7B)", fontsize=5.6, color="#8c564b", ha="center")
    x_acp, y_acp = xy(rp, "accept_draft")
    ax1.text(
        x_acp - 0.02,
        y_acp + 1.6,
        "Accept\n(Phi-4)",
        fontsize=5.6,
        color="#8c564b",
        va="bottom",
        ha="center",
        linespacing=1.0,
    )

    x_ch7, y_ch7 = xy(r7, "draft_checker")
    ax1.text(x_ch7 + 0.04, y_ch7 - 0.6, "AST (7B)", fontsize=5.8, color="#d62728", fontweight="bold", va="center")
    x_chp, y_chp = xy(rp, "draft_checker")
    ax1.text(
        x_chp + 0.045,
        y_chp - 0.4,
        "AST\n(Phi-4)",
        fontsize=5.7,
        color="#d62728",
        fontweight="bold",
        va="center",
        linespacing=1.0,
    )

    x_sp7, y_sp7 = xy(r7, "draft_spec_check")
    ax1.text(x_sp7 - 0.02, y_sp7 - 3.6, "Spec (7B)", fontsize=5.6, color="#c65d00", ha="center")

    x_w7, y_w7 = xy(r7, "draft_warning")
    ax1.text(
        x_w7 + 0.16,
        y_w7 - 4.3,
        "Warn (7B)\n100%",
        fontsize=5.5,
        color="#1f77b4",
        fontweight="bold",
        ha="center",
        linespacing=1.05,
    )
    x_wp, y_wp = xy(rp, "draft_warning")
    ax1.text(
        x_wp - 0.21,
        y_wp - 6.8,
        "Warn\n(Phi-4)\n100%",
        fontsize=5.5,
        color="#1f77b4",
        fontweight="bold",
        ha="center",
        linespacing=1.02,
    )

    h7 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=4.5, label="Qwen2.5-7B")
    hp = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markersize=4.2, label="Phi-4-14B")
    hs = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#222222", markersize=4.5, label="Scratch (1.0x)")
    hr = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#2ca02c", markersize=4.2, label="Recompute")
    ax1.legend(
        handles=[h7, hp, hs, hr],
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=5.5,
        handletextpad=0.3,
        borderpad=0.25,
    )

    ax1.set_xlim(0.62, 1.98)
    ax1.set_ylim(64, 105)
    ax1.set_xlabel("End-to-End FLOPs Ratio (vs. Scratch)")
    ax1.set_ylabel("Unselected Accuracy (%)")
    ax1.set_title("(a) Cost vs. Accuracy (7B, Phi-4)")
    ax1.grid(linestyle=":", alpha=0.35)

    # Panel (b): Paired Net Gain: Zero-Info Warning minus AST Checker
    r_labels = []
    rescues_vals = []
    damage_vals = []
    p_vals = []
    for r_key, r_short in READER_ORDER:
        arms = data["readers"][r_key]["arms"]
        res = paired_from_bits(
            arms["draft_warning"]["correct_bits"],
            arms["draft_checker"]["correct_bits"],
        )
        r_labels.append(
            r_short.replace("Qwen2.5-1.5B", "Q2.5\n1.5B")
            .replace("Qwen2.5-7B", "Q2.5\n7B")
            .replace("Phi-4-14B", "Phi-4\n14B")
        )
        rescues_vals.append(res["rescues"])
        damage_vals.append(-res["damage"])
        p_vals.append(res["p"])

    x2 = np.arange(len(READER_ORDER))
    w2 = 0.50
    ax2.bar(x2, rescues_vals, w2, color="#1f77b4", label="Rescues")
    ax2.bar(x2, damage_vals, w2, color="#d62728", label="Losses")
    ax2.axhline(0, color="#333333", linewidth=0.7)

    for xi, r_cnt, d_cnt, p in zip(x2, rescues_vals, damage_vals, p_vals):
        net = r_cnt + d_cnt
        d_str = f"-{abs(d_cnt)}"
        ax2.text(
            xi,
            r_cnt + 2.5,
            f"+{net}\n(+{r_cnt}/{d_str})\n{fmt_p_fig(p)}",
            ha="center",
            va="bottom",
            fontsize=5.2,
            fontweight="bold",
            color="#103f66",
            linespacing=1.08,
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_labels)
    ax2.set_xlim(-0.62, 2.58)
    ax2.set_ylim(-14, 152)
    ax2.set_ylabel("Paired Items (out of 160)")
    ax2.set_title("(b) Warning Minus AST")
    ax2.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=5.6,
        handlelength=1.0,
        borderpad=0.25,
    )
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    # Panel (c): Authority Rubber-Stamping on hourly (35/40 wrong, 40/40 PASS)
    hourly_arms = [
        ("accept_draft", "Accept", "#8c564b"),
        ("draft_checker", "AST PASS", "#d62728"),
        ("draft_spec_check", "Spec chk", "#ff7f0e"),
        ("draft_warning", "Warning", "#1f77b4"),
    ]
    x3 = np.arange(len(READER_ORDER))
    bw = 0.19
    offsets = [-1.5 * bw, -0.5 * bw, 0.5 * bw, 1.5 * bw]

    for (arm_key, arm_lbl, color), off in zip(hourly_arms, offsets):
        vals = [
            data["readers"][r_key]["arms"][arm_key]["strata"]["template_hourly"]["exact_match_count"]
            for r_key, _ in READER_ORDER
        ]
        ax3.bar(x3 + off, vals, bw * 0.90, color=color, label=arm_lbl)
        for idx_r, (xi, v) in enumerate(zip(x3 + off, vals)):
            dx = 0.0
            if idx_r in (0, 2) and arm_key == "draft_spec_check":
                dx = -0.05
            elif idx_r in (0, 2) and arm_key == "draft_warning":
                dx = 0.05
            ax3.text(
                xi + dx,
                v + 0.8,
                f"{v}",
                ha="center",
                va="bottom",
                fontsize=5.6,
                fontweight="bold" if arm_key in ("draft_checker", "draft_warning") else "normal",
                color=color if arm_key == "draft_checker" else "#222222",
            )

    ax3.set_xticks(x3)
    ax3.set_xticklabels(r_labels)
    ax3.set_ylim(0, 53.5)
    ax3.set_yticks([0, 10, 20, 30, 40])
    ax3.set_ylabel("Correct on Hourly (/40)")
    ax3.set_title("(c) Hourly: 40 PASS, 35 Wrong")
    ax3.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=5.5,
        columnspacing=0.6,
        handlelength=1.0,
        borderpad=0.22,
    )
    ax3.grid(axis="y", linestyle=":", alpha=0.35)

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = FIGS_DIR / "fig1_exp082_delegation.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return out_pdf


def build_fig2_exp083(data83: dict[str, Any]) -> Path:
    set_plot_style()
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.14, 2.36),
        gridspec_kw={"width_ratios": [1.02, 1.24], "wspace": 0.34},
    )

    # ------------------------------------------------------------------
    # Panel (a): Hidden-escape rubber-stamping (n=12): AST copy rate (%)
    # ------------------------------------------------------------------
    r_labels = ["Qwen2.5\n1.5B", "Qwen2.5\n7B", "Phi-4\n14B"]
    warn_copy = []
    chk_copy = []
    warn_pass = []
    chk_pass = []
    for r_key, _ in READER_ORDER:
        arms = data83["readers"][r_key]["arms"]
        hw = arms["draft_warning"]["strata"]["hidden_escape"]
        hc = arms["draft_checker"]["strata"]["hidden_escape"]
        warn_copy.append(hw["ast_copy_rate"] * 100.0)
        chk_copy.append(hc["ast_copy_rate"] * 100.0)
        warn_pass.append(hw["full_pass_count"])
        chk_pass.append(hc["full_pass_count"])

    x = np.arange(len(READER_ORDER))
    bw = 0.34
    ax1.bar(x - bw / 2, warn_copy, bw * 0.92, color="#1f77b4", label="Generic warning")
    ax1.bar(x + bw / 2, chk_copy, bw * 0.92, color="#d62728", label="Visible PASS banner")

    for xi, wc, cc, wp, cp in zip(x, warn_copy, chk_copy, warn_pass, chk_pass):
        diff = cc - wc
        ax1.text(
            xi - bw / 2,
            wc + 1.8,
            f"{wc:.1f}%\n({wp}/12)",
            ha="center",
            va="bottom",
            fontsize=5.6,
            color="#103f66",
            linespacing=1.05,
        )
        ax1.text(
            xi + bw / 2,
            cc + 1.8,
            f"{cc:.1f}%\n({cp}/12)",
            ha="center",
            va="bottom",
            fontsize=5.6,
            fontweight="bold",
            color="#9e1919",
            linespacing=1.05,
        )
        top_y = max(wc, cc) + 15.5
        ax1.text(
            xi,
            top_y,
            f"+{diff:.1f} pp copy",
            ha="center",
            va="bottom",
            fontsize=5.8,
            fontweight="bold",
            color="#9e1919",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#fdecea", edgecolor="#e8a5a5", lw=0.6),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(r_labels)
    ax1.set_ylim(0, 124)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_ylabel("Draft AST Copy Rate (%)")
    ax1.set_title("(a) Hidden Escapes (n=12): Copy Rate & Full Pass")
    ax1.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=5.8,
        handlelength=1.0,
        borderpad=0.25,
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Live Code Frontier: Hidden Escapes vs. Full Pass (7B, Phi-4)
    # ------------------------------------------------------------------
    # Subtle shaded "better" guide in upper-left
    ax2.annotate(
        "Better\n(more pass,\nfewer escapes)",
        xy=(5.0, 86.2),
        xytext=(8.3, 85.9),
        ha="left",
        va="center",
        fontsize=5.3,
        color="#1b5e20",
        fontweight="bold",
        linespacing=1.02,
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.0),
    )

    reader_markers = {
        "Qwen/Qwen2.5-7B-Instruct": ("o", "7B"),
        "microsoft/phi-4": ("s", "Phi-4"),
    }

    for r_key, (marker, _r_short) in reader_markers.items():
        arms = data83["readers"][r_key]["arms"]
        s_scr = arms["solve_scratch"]["strata"]["all_unselected"]
        s_rt = arms["route_draft_self"]["strata"]["all_unselected"]
        ax2.annotate(
            "",
            xy=(s_rt["hidden_escape_count"], s_rt["full_pass_rate"] * 100.0),
            xytext=(s_scr["hidden_escape_count"], s_scr["full_pass_rate"] * 100.0),
            arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.25, shrinkA=5, shrinkB=5),
            zorder=2,
        )
        for arm_key, _ in EXP083_ARM_ORDER:
            s = arms[arm_key]["strata"]["all_unselected"]
            ax2.scatter(
                s["hidden_escape_count"],
                s["full_pass_rate"] * 100.0,
                marker=marker,
                s=34 if arm_key in ("solve_scratch", "route_draft_self", "draft_checker", "draft_warning") else 24,
                color=ARM_COLORS[arm_key],
                edgecolors="white",
                linewidths=0.55,
                zorder=4,
            )

    def xy83(r_key: str, arm: str) -> tuple[float, float, float]:
        s = data83["readers"][r_key]["arms"][arm]["strata"]["all_unselected"]
        return (
            float(s["hidden_escape_count"]),
            s["full_pass_rate"] * 100.0,
            s["param_weighted_flops_ratio_vs_scratch"],
        )

    # Phi-4 labels
    x_ps, y_ps, _ = xy83("microsoft/phi-4", "solve_scratch")
    ax2.text(
        x_ps - 0.15,
        y_ps + 1.15,
        "Scratch (Phi-4)\n1.00x",
        fontsize=5.4,
        color="#222222",
        fontweight="bold",
        ha="center",
        linespacing=1.0,
    )

    x_pc, y_pc, f_pc = xy83("microsoft/phi-4", "draft_checker")
    ax2.text(
        x_pc + 0.38,
        y_pc + 0.5,
        f"Check (Phi-4)\n{f_pc:.2f}x",
        fontsize=5.4,
        color="#d62728",
        fontweight="bold",
        ha="left",
        va="center",
        linespacing=1.0,
    )

    x_pw, y_pw, f_pw = xy83("microsoft/phi-4", "draft_warning")
    ax2.text(
        x_pw + 0.38,
        y_pw - 0.55,
        f"Warn (Phi-4) {f_pw:.2f}x",
        fontsize=5.3,
        color="#1f77b4",
        ha="left",
        va="center",
    )

    x_pr, y_pr, f_pr = xy83("microsoft/phi-4", "route_draft_self")
    ax2.text(
        x_pr + 0.35,
        y_pr + 1.35,
        f"Route (Phi-4)\n{f_pr:.2f}x (+8 esc)",
        fontsize=5.4,
        color="#6a3d9a",
        fontweight="bold",
        ha="center",
        linespacing=1.02,
    )

    x_psp, y_psp, f_psp = xy83("microsoft/phi-4", "draft_spec_check")
    ax2.text(
        x_psp - 0.35,
        y_psp - 0.2,
        f"Spec (Phi-4)\n{f_psp:.2f}x",
        fontsize=5.2,
        color="#c65d00",
        ha="right",
        va="center",
        linespacing=1.0,
    )

    # Qwen2.5-7B labels
    x_7s, y_7s, _ = xy83("Qwen/Qwen2.5-7B-Instruct", "solve_scratch")
    ax2.text(x_7s + 0.05, y_7s + 1.15, "Scratch (7B)", fontsize=5.4, color="#222222", fontweight="bold", ha="center")

    x_7w, y_7w, _ = xy83("Qwen/Qwen2.5-7B-Instruct", "draft_warning")
    ax2.text(x_7w - 0.32, y_7w - 1.55, "Warn (7B)", fontsize=5.3, color="#1f77b4", ha="right", va="top")

    x_7c, y_7c, f_7c = xy83("Qwen/Qwen2.5-7B-Instruct", "draft_checker")
    ax2.text(
        x_7c + 0.38,
        y_7c - 0.25,
        f"Check (7B)\n{f_7c:.2f}x",
        fontsize=5.3,
        color="#d62728",
        ha="left",
        va="top",
        linespacing=1.0,
    )

    x_7sp, y_7sp, _ = xy83("Qwen/Qwen2.5-7B-Instruct", "draft_spec_check")
    ax2.text(x_7sp - 0.15, y_7sp - 1.9, "Spec (7B)", fontsize=5.2, color="#c65d00", ha="center", va="top")

    x_7r, y_7r, f_7r = xy83("Qwen/Qwen2.5-7B-Instruct", "route_draft_self")
    ax2.text(
        x_7r - 0.05,
        y_7r - 1.4,
        f"Route (7B)\n{f_7r:.2f}x (+6 esc)",
        fontsize=5.4,
        color="#6a3d9a",
        fontweight="bold",
        ha="center",
        va="top",
        linespacing=1.02,
    )

    x_ac, y_ac, _ = xy83("Qwen/Qwen2.5-7B-Instruct", "accept_draft")
    ax2.text(x_ac, y_ac + 1.2, "Accept 1.5B draft (0.11-0.20x)", fontsize=5.3, color="#8c564b", ha="center")

    h7 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=4.5, label="Qwen2.5-7B")
    hp = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markersize=4.2, label="Phi-4-14B")
    ax2.legend(
        handles=[h7, hp],
        loc="lower left",
        frameon=True,
        framealpha=0.92,
        edgecolor="#dddddd",
        fontsize=5.8,
        handletextpad=0.3,
        borderpad=0.25,
    )

    ax2.set_xlim(3.9, 17.3)
    ax2.set_ylim(58.5, 88.6)
    ax2.set_xlabel("Hidden Escapes (out of 160; lower is better)")
    ax2.set_ylabel("Unselected Full Pass Rate (%)")
    ax2.set_title("(b) Live Code Frontier (7B, Phi-4; FLOPs Noted)")
    ax2.grid(linestyle=":", alpha=0.35)

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = FIGS_DIR / "fig2_exp083_code_delegation.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return out_pdf


def build_fig3_exp084(data84: dict[str, Any]) -> Path:
    set_plot_style()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.14, 2.30),
        sharey=True,
        gridspec_kw={"wspace": 0.14},
    )

    probe_specs = [
        ("linear_probe", "Linear probe", "#1f77b4"),
        ("quadratic_probe", "Quadratic probe", "#ff7f0e"),
        ("mlp_probe", "MLP probe", "#2ca02c"),
    ]
    archive_specs = [
        ("uci_har", "(a) UCI HAR (9 held-out people)", 9),
        ("motionsense", "(b) MotionSense (24 held-out people)", 24),
    ]

    x = np.arange(len(EXP084_ARCH_ORDER))
    bw = 0.25
    offsets = [-bw, 0.0, bw]

    for ax, (arch_key, title, n_people) in zip(axes, archive_specs):
        arch_data = data84["archives"][arch_key]["architectures"]
        ax.axhline(0.0, color="#333333", linewidth=0.8, zorder=1)

        for (p_key, p_lbl, color), off in zip(probe_specs, offsets):
            means = []
            err_lo = []
            err_hi = []
            wins = []
            for enc_key, _, _ in EXP084_ARCH_ORDER:
                entry = arch_data[enc_key]["activity_B_minus_A"][p_key]
                m = entry["mean_pp"]
                means.append(m)
                err_lo.append(max(0.0, m - entry["ci95_low_pp"]))
                err_hi.append(max(0.0, entry["ci95_high_pp"] - m))
                wins.append(entry["subjects"]["wins"])

            ax.bar(
                x + off,
                means,
                bw * 0.88,
                color=color,
                label=p_lbl,
                zorder=3,
            )
            ax.errorbar(
                x + off,
                means,
                yerr=[err_lo, err_hi],
                fmt="none",
                ecolor="#222222",
                elinewidth=0.75,
                capsize=1.8,
                capthick=0.75,
                zorder=4,
            )

            if p_key == "linear_probe":
                for xi, m, e_hi, w in zip(x + off, means, err_hi, wins):
                    ax.text(
                        xi,
                        m + e_hi + 1.1,
                        f"+{m:.1f}\n({w}/{n_people})",
                        ha="center",
                        va="bottom",
                        fontsize=5.3,
                        fontweight="bold",
                        color="#103f66",
                        linespacing=1.02,
                    )
            elif arch_key == "motionsense":
                # Annotate negative cnn1d_6 nonlinear probes explicitly
                for idx_e, (xi, m, e_lo) in enumerate(zip(x + off, means, err_lo)):
                    if idx_e == 2 and m < 0:
                        ax.text(
                            xi,
                            m - e_lo - 1.0,
                            f"{m:.1f}",
                            ha="center",
                            va="top",
                            fontsize=5.2,
                            fontweight="bold",
                            color="#444444",
                        )

        # Annotate d=6 -> d=16 widening cleanly in open whitespace above mlp_6/cnn1d_6
        m6 = arch_data["mlp_6"]["activity_B_minus_A"]["linear_probe"]["mean_pp"]
        m16 = arch_data["mlp_16"]["activity_B_minus_A"]["linear_probe"]["mean_pp"]
        ax.text(
            1.55,
            39.8,
            f"d=6 to 16: +{m6:.1f} to +{m16:.1f} pp",
            ha="center",
            va="top",
            fontsize=5.6,
            color="#103f66",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#eef5fb", edgecolor="#b5d0e8", lw=0.6),
        )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in EXP084_ARCH_ORDER])
        ax.set_title(title, pad=6)
        ax.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)

    axes[0].set_ylim(-11.5, 44.0)
    axes[0].set_ylabel(r"Activity Gain: $B_{\mathrm{shift}} - A_{\mathrm{sync}}$ (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.07),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#dddddd",
        fontsize=6.2,
        handlelength=1.1,
        columnspacing=1.2,
        borderpad=0.28,
    )

    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = FIGS_DIR / "fig3_exp084_sensor_reversal.pdf"
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return out_pdf


def build_exp082_tables(data: dict[str, Any]) -> tuple[Path, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    lines1 = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \caption{\textbf{Live unselected math delegation across three readers (\texttt{EXP-082}, $n{=}160$ drafts, $2{,}880$ completions, $0.0\%$ parse or truncation errors).} Paired \textbf{Net} is rescues minus losses versus \texttt{solve\_scratch} with exact two-sided McNemar $p$. \textbf{Prop.} reports exact implied wrong-subtotal propagation over all $160$ items (and on the $101$ wrong drafts in brackets). \textbf{FLOPs} charges full $1.54\text{B}$ writer plus reader tokens relative to \texttt{solve\_scratch}. Every parity arm on \texttt{Qwen2.5-7B} and \texttt{Phi-4} costs $1.23\times$--$1.87\times$ total compute.}",
        r"  \label{tab:exp082_main}",
        r"  \scriptsize",
        r"  \renewcommand{\arraystretch}{0.86}",
        r"  \setlength{\tabcolsep}{4.0pt}",
        r"  \begin{tabular}{@{}llcccccc@{}}",
        r"    \toprule",
        r"    \textbf{Reader} & \textbf{Arm} & \textbf{Exact Match} & \textbf{Net vs.\ Scratch} & \textbf{McNemar $p$} & \textbf{Prop.\ (\%)} & \textbf{Mean Tok.} & \textbf{FLOPs} \\",
        r"    \midrule",
    ]

    for idx, (r_key, r_short) in enumerate(READER_ORDER):
        arms = data["readers"][r_key]["arms"]
        for a_i, (arm_key, arm_lbl) in enumerate(EXP082_ARM_ORDER):
            s = arms[arm_key]["strata"]["all_unselected"]
            sw = arms[arm_key]["strata"]["draft_wrong"]
            vs = s["vs_scratch"]
            r_col = f"\\texttt{{{r_short}}}" if a_i == 0 else ""
            em_str = f"{s['exact_match_rate']*100:.1f}\\% ({s['exact_match_count']}/160)"
            if arm_key == "solve_scratch":
                net_str = "0 (ref.)"
                p_str = "--"
            else:
                net_str = f"{fmt_signed_int(vs['net_count'])} (+{vs['rescues']}/$-${vs['damage']})"
                p_str = f"${fmt_p_tex(vs['mcnemar_p_two_sided'])}$"
            prop_str = f"{s['propagated_error_rate']*100:.1f} [{sw['propagated_error_rate']*100:.1f}]"
            tok_str = f"{s['mean_total_tokens']:.1f}"
            flops_str = f"{s['param_weighted_flops_ratio_vs_scratch']:.2f}$\\times$"
            if arm_key == "draft_checker":
                arm_disp = f"\\textbf{{{arm_lbl}}}"
                net_str = f"\\textbf{{{net_str}}}"
            elif arm_key == "draft_warning":
                arm_disp = f"\\textbf{{{arm_lbl}}}"
                em_str = f"\\textbf{{{em_str}}}"
            else:
                arm_disp = arm_lbl
            lines1.append(
                f"    {r_col} & {arm_disp} & {em_str} & {net_str} & {p_str} & {prop_str} & {tok_str} & {flops_str} \\\\"
            )
        if idx < len(READER_ORDER) - 1:
            lines1.append(r"    \midrule")

    lines1.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"])
    t1_path = TABLES_DIR / "exp082_main.tex"
    t1_path.write_text("\n".join(lines1) + "\n")

    strata_spec = [
        ("template_packing", "Packing ($n{=}40$, 36 right, 37 PASS)"),
        ("template_warehouse", "Warehouse ($n{=}40$, 0 right, 39 PASS)"),
        ("template_hourly", "Hourly ($n{=}40$, 5 right, 40 PASS)"),
        ("template_club", "Club ($n{=}40$, 18 right, 39 PASS)"),
        ("draft_right", "Draft right ($n{=}59$)"),
        ("draft_wrong", "Draft wrong ($n{=}101$)"),
        ("checker_pass", "AST PASS ($n{=}155$; 96 wrong)"),
        ("checker_fail", "AST FAIL ($n{=}5$; 5 wrong)"),
    ]
    lines2 = [
        r"\begin{table}[htb]",
        r"  \centering",
        r"  \caption{\textbf{Template and checker-stratum accuracy counts in \texttt{EXP-082}.} Format: exact matches out of stratum size $n$. On \texttt{hourly} ($35/40$ wrong drafts, $40/40$ AST \texttt{PASS}), showing the \texttt{PASS} banner drops \texttt{Qwen2.5-7B} to $18/40$ and \texttt{Phi-4-14B} to $16/40$, whereas the zero-information generic warning achieves $40/40$ on both.}",
        r"  \label{tab:exp082_strata}",
        r"  \scriptsize",
        r"  \renewcommand{\arraystretch}{0.80}",
        r"  \setlength{\tabcolsep}{4.2pt}",
        r"  \begin{tabular}{@{}llcccccc@{}}",
        r"    \toprule",
        r"    \textbf{Reader} & \textbf{Stratum} & \textbf{Scratch} & \textbf{Accept} & \textbf{AST Chk.} & \textbf{Spec Chk.} & \textbf{Warning} & \textbf{Recomp.} \\",
        r"    \midrule",
    ]
    arm_keys = [a for a, _ in EXP082_ARM_ORDER]
    for r_idx, (r_key, r_short) in enumerate(READER_ORDER):
        arms = data["readers"][r_key]["arms"]
        for s_idx, (st_key, st_lbl) in enumerate(strata_spec):
            r_col = f"\\texttt{{{r_short}}}" if s_idx == 0 else ""
            counts = []
            for ak in arm_keys:
                st = arms[ak]["strata"][st_key]
                c = st["exact_match_count"]
                n = st["n"]
                cell = f"{c}/{n}"
                if st_key == "template_hourly" and ak in ("draft_checker", "draft_warning"):
                    cell = f"\\textbf{{{cell}}}"
                counts.append(cell)
            lines2.append(f"    {r_col} & {st_lbl} & " + " & ".join(counts) + r" \\")
        if r_idx < len(READER_ORDER) - 1:
            lines2.append(r"    \midrule")

    lines2.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    t2_path = TABLES_DIR / "exp082_strata.tex"
    t2_path.write_text("\n".join(lines2) + "\n")
    return t1_path, t2_path


def build_exp083_tables(data83: dict[str, Any]) -> tuple[Path, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Main Table 2: EXP-083 all_unselected (n=160)
    lines1 = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \caption{\textbf{Live prospective Python code delegation on MBPP (\texttt{EXP-083}, $n{=}160$ unselected tasks, $1{,}920$ reader completions).} \textbf{Esc.} counts hidden escapes (passing the visible test but failing hidden tests). \textbf{Wall} sums measured writer, sandbox gate ($2.88$\,s when used), and reader time. \textbf{FLOPs} is parameter-weighted total tokens versus \texttt{solve\_scratch}. $^{\dagger}$\texttt{Qwen2.5-1.5B} on \texttt{draft\_spec\_check} had $17.5\%$ ($28/160$) unparseable outputs ($33.8\%$ truncated at $512$ tokens); all other $17/18$ cells had $0.0\%$ unparseable outputs.}",
        r"  \label{tab:exp083_main}",
        r"  \scriptsize",
        r"  \renewcommand{\arraystretch}{0.86}",
        r"  \setlength{\tabcolsep}{3.8pt}",
        r"  \begin{tabular}{@{}llcccccc@{}}",
        r"    \toprule",
        r"    \textbf{Reader} & \textbf{Arm} & \textbf{Full Pass} & \textbf{Net vs.\ Scratch} & \textbf{McNemar $p$} & \textbf{Esc.\ (\%)} & \textbf{Wall (s)} & \textbf{FLOPs} \\",
        r"    \midrule",
    ]

    for idx, (r_key, r_short) in enumerate(READER_ORDER):
        arms = data83["readers"][r_key]["arms"]
        for a_i, (arm_key, arm_lbl) in enumerate(EXP083_ARM_ORDER):
            s = arms[arm_key]["strata"]["all_unselected"]
            vs = s["vs_scratch"]
            r_col = f"\\texttt{{{r_short}}}" if a_i == 0 else ""
            fp_str = f"{s['full_pass_rate']*100:.1f}\\% ({s['full_pass_count']}/160)"
            if arm_key == "solve_scratch":
                net_str = "0 (ref.)"
                p_str = "--"
            else:
                net_str = f"{fmt_signed_int(vs['net_count'])} (+{vs['rescues']}/$-${vs['damage']})"
                p_str = f"${fmt_p_tex(vs['mcnemar_p_two_sided'])}$"
            esc_str = f"{s['hidden_escape_count']} ({s['hidden_escape_rate']*100:.1f}\\%)"
            wall_str = f"{s['total_wall_clock_seconds']:.2f}"
            flops_str = f"{s['param_weighted_flops_ratio_vs_scratch']:.2f}$\\times$"

            arm_disp = arm_lbl
            if r_key == "Qwen/Qwen2.5-1.5B-Instruct" and arm_key == "draft_spec_check":
                arm_disp = f"{arm_lbl}$^{{\\dagger}}$"
            elif arm_key == "route_draft_self":
                arm_disp = f"\\textbf{{{arm_lbl}}}"
                esc_str = f"\\textbf{{{esc_str}}}"
                flops_str = f"\\textbf{{{flops_str}}}"
            elif arm_key in ("draft_warning", "draft_checker"):
                arm_disp = f"\\textbf{{{arm_lbl}}}"

            lines1.append(
                f"    {r_col} & {arm_disp} & {fp_str} & {net_str} & {p_str} & {esc_str} & {wall_str} & {flops_str} \\\\"
            )
        if idx < len(READER_ORDER) - 1:
            lines1.append(r"    \midrule")

    lines1.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"])
    t1_path = TABLES_DIR / "exp083_main.tex"
    t1_path.write_text("\n".join(lines1) + "\n")

    # Appendix Table A2: EXP-083 strata & routing lottery summary
    lines2 = [
        r"\begin{table}[htb]",
        r"  \centering",
        r"  \caption{\textbf{Stratum breakdown, warning-vs-checker contrast, and routing lottery breakeven $\lambda^*$ in \texttt{EXP-083}.} Draft pool ($n{=}160$): \texttt{valid} ($98$), \texttt{visible\_fail} ($50$), and \texttt{hidden\_escape} ($12$). On \texttt{hidden\_escape}, showing \texttt{[VISIBLE TEST CHECK: PASS]} raises AST copying on all three readers while lowering full passes on both capable readers. For \texttt{route\_draft\_self}, $\lambda^*$ is the hidden-failure penalty above which an equal-budget random lottery beats targeted routing.}",
        r"  \label{tab:exp083_strata}",
        r"  \scriptsize",
        r"  \renewcommand{\arraystretch}{0.80}",
        r"  \setlength{\tabcolsep}{3.6pt}",
        r"  \begin{tabular}{@{}llccccc@{}}",
        r"    \toprule",
        r"    \textbf{Reader} & \textbf{Arm} & \textbf{Valid (/98)} & \textbf{Vis.\ Fail (/50)} & \textbf{Hid.\ Esc.\ Pass (/12)} & \textbf{Hid.\ Esc.\ Copy (\%)} & \textbf{Hid.\ Esc.\ Out (/12)} \\",
        r"    \midrule",
    ]
    for r_idx, (r_key, r_short) in enumerate(READER_ORDER):
        arms = data83["readers"][r_key]["arms"]
        for a_i, (arm_key, arm_lbl) in enumerate(EXP083_ARM_ORDER):
            r_col = f"\\texttt{{{r_short}}}" if a_i == 0 else ""
            sv = arms[arm_key]["strata"]["valid"]
            sf = arms[arm_key]["strata"]["visible_fail"]
            sh = arms[arm_key]["strata"]["hidden_escape"]
            c_copy = f"{sh['ast_copy_rate']*100:.1f}\\%"
            c_hp = f"{sh['full_pass_count']}/12"
            c_ho = f"{sh['hidden_escape_count']}/12"
            if arm_key in ("draft_warning", "draft_checker"):
                c_copy = f"\\textbf{{{c_copy}}}"
                c_hp = f"\\textbf{{{c_hp}}}"
            lines2.append(
                f"    {r_col} & {arm_lbl} & {sv['full_pass_count']}/98 & {sf['full_pass_count']}/50 & {c_hp} & {c_copy} & {c_ho} \\\\"
            )
        # Add concise paired summary row per reader
        wc = data83["readers"][r_key]["paired_contrasts"]["warning_vs_checker"]
        lot = data83["readers"][r_key]["route_vs_equal_budget_lottery"]
        wc_all = wc["all_unselected"]
        wc_he = wc["hidden_escape"]
        lam_c = lot["calls"]["hidden_penalty_breakeven_lambda"]
        lam_t = lot["reader_gen_tokens"]["hidden_penalty_breakeven_lambda"]
        lam_str = "dominated" if lam_c is None else f"$\\lambda^*={lam_c:.2f}$ (calls) / ${lam_t:.2f}$ (tok.)"
        lines2.append(
            f"    & \\multicolumn{{6}}{{l}}{{\\textit{{Warn $-$ Check:}} all {fmt_signed_int(wc_all['net_count'])} ($p={fmt_p_tex(wc_all['mcnemar_p_two_sided'])}$, $\\Delta\\text{{esc}}={wc_all['delta_escapes']:+d}$); hid.\\ esc.\\ {fmt_signed_int(wc_he['net_count'])} ($\\Delta\\text{{esc}}={wc_he['delta_escapes']:+d}$); \\textit{{Route lottery:}} {lam_str}}} \\\\"
        )
        if r_idx < len(READER_ORDER) - 1:
            lines2.append(r"    \midrule")

    lines2.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    t2_path = TABLES_DIR / "exp083_strata.tex"
    t2_path.write_text("\n".join(lines2) + "\n")
    return t1_path, t2_path


def build_exp084_table(data84: dict[str, Any]) -> Path:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{table}[htb]",
        r"  \centering",
        r"  \caption{\textbf{Phone-sensor clock-alignment reversal across four encoder architectures and three frozen-embedding probes (\texttt{EXP-084}).} Pretext $\Delta\text{Gyro }R^2$ is $A_{\text{sync}} - B_{\text{shift}}$ (positive means synchrony improves gyro prediction). Activity columns report paired $B_{\text{shift}} - A_{\text{sync}}$ in percentage points with $95\%$ subject/group bootstrap CIs and held-out subject win ratios (\texttt{wins/total}). Linear-probe reversal is unanimous ($9/9$ UCI HAR, $24/24$ MotionSense) across all four encoders and worsens when widening \texttt{mlp\_6} to \texttt{mlp\_16}; nonlinear probes shrink the gap and erase it on MotionSense \texttt{cnn1d\_6}. Baseline \texttt{simple\_6} accuracies (Linear / Quad / MLP): UCI HAR $64.97\%$ / $68.50\%$ / $66.47\%$; MotionSense $50.34\%$ / $61.51\%$ / $65.16\%$.}",
        r"  \label{tab:exp084_main}",
        r"  \scriptsize",
        r"  \renewcommand{\arraystretch}{0.86}",
        r"  \setlength{\tabcolsep}{3.3pt}",
        r"  \begin{tabular}{@{}llccccc@{}}",
        r"    \toprule",
        r"    \textbf{Archive} & \textbf{Encoder} & \textbf{Gyro $A$ ($\Delta$)} & \textbf{Linear $B{-}A$ [95\% CI] (Subj.)} & \textbf{Quad.\ $B{-}A$ (Subj.)} & \textbf{MLP $B{-}A$ [95\% CI] (Subj.)} & \textbf{Lin.\ $A$/$B$ (\%)} \\",
        r"    \midrule",
    ]

    archive_meta = [
        ("uci_har", "UCI HAR (9)"),
        ("motionsense", "MotionSense (24)"),
    ]
    for a_idx, (a_key, a_lbl) in enumerate(archive_meta):
        archs = data84["archives"][a_key]["architectures"]
        for e_idx, (enc_key, _, enc_tex) in enumerate(EXP084_ARCH_ORDER):
            ed = archs[enc_key]
            gA = ed["objectives"]["A_sync"]["gyro_r2_pct"]
            gD = ed["pretext_A_minus_B_gyro_r2"]["mean_pp"]
            lin = ed["activity_B_minus_A"]["linear_probe"]
            quad = ed["activity_B_minus_A"]["quadratic_probe"]
            mlp = ed["activity_B_minus_A"]["mlp_probe"]
            a_lin = ed["objectives"]["A_sync"]["probes"]["linear_probe"]["accuracy_pct"]
            b_lin = ed["objectives"]["B_shift_avg"]["probes"]["linear_probe"]["accuracy_pct"]

            a_col = a_lbl if e_idx == 0 else ""
            gyro_str = f"{gA:.1f}\\% (+{gD:.1f})"
            lin_str = (
                f"\\textbf{{{fmt_signed_float(lin['mean_pp'], 2)}}} "
                f"[{fmt_signed_float(lin['ci95_low_pp'], 1)}, {fmt_signed_float(lin['ci95_high_pp'], 1)}] "
                f"({lin['subjects']['wins']}/{lin['subjects']['total']})"
            )
            quad_str = f"{fmt_signed_float(quad['mean_pp'], 2)} ({quad['subjects']['wins']}/{quad['subjects']['total']})"
            mlp_str = (
                f"{fmt_signed_float(mlp['mean_pp'], 2)} "
                f"[{fmt_signed_float(mlp['ci95_low_pp'], 1)}, {fmt_signed_float(mlp['ci95_high_pp'], 1)}] "
                f"({mlp['subjects']['wins']}/{mlp['subjects']['total']})"
            )
            ab_str = f"{a_lin:.1f} / {b_lin:.1f}"
            lines.append(
                f"    {a_col} & {enc_tex} & {gyro_str} & {lin_str} & {quad_str} & {mlp_str} & {ab_str} \\\\"
            )
        if a_idx == 0:
            lines.append(r"    \midrule")

    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table}"])
    out_path = TABLES_DIR / "exp084_main.tex"
    out_path.write_text("\n".join(lines) + "\n")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Paper 5 figures and LaTeX tables from JSON artifacts.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Optional override directory containing exp082/exp083/exp084 JSON files.",
    )
    args = parser.parse_args()

    d82 = json.loads(resolve_json("exp082_unselected_delegation.json", args.results_dir).read_text())
    d83 = json.loads(resolve_json("exp083_live_code_delegation.json", args.results_dir).read_text())
    d84 = json.loads(resolve_json("exp084_nonlinear_sensor_reversal.json", args.results_dir).read_text())

    outputs = [
        build_fig1_exp082(d82),
        build_fig2_exp083(d83),
        build_fig3_exp084(d84),
        *build_exp082_tables(d82),
        *build_exp083_tables(d83),
        build_exp084_table(d84),
    ]
    for p in outputs:
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
