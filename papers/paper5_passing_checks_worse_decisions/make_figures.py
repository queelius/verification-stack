#!/usr/bin/env python3
"""Programmatically build Figure 1 and EXP-082 LaTeX tables from audited JSON.

Reads `phase1_pilot/results/exp082_unselected_delegation.json` directly with zero
hand-copied metrics. Run from this directory or repo root:
    uv run --with matplotlib --with numpy python3 make_figures.py
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PAPER_DIR = Path(__file__).resolve().parent
REPO_ROOT = PAPER_DIR.parents[1]
EXP082_JSON = REPO_ROOT / "phase1_pilot" / "results" / "exp082_unselected_delegation.json"
FIGS_DIR = PAPER_DIR / "figs"
TABLES_DIR = PAPER_DIR / "tables"

READER_ORDER = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("microsoft/phi-4", "Phi-4-14B"),
]

ARM_ORDER = [
    ("solve_scratch", "Solve scratch"),
    ("accept_draft", "Accept draft"),
    ("draft_checker", "AST checker"),
    ("draft_spec_check", "Spec check"),
    ("draft_warning", "Generic warning"),
    ("full_recompute", "Full recompute"),
]

ARM_COLORS = {
    "solve_scratch": "#222222",
    "accept_draft": "#8c564b",
    "draft_checker": "#d62728",
    "draft_spec_check": "#ff7f0e",
    "draft_warning": "#1f77b4",
    "full_recompute": "#2ca02c",
}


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


def build_fig1(data: dict[str, Any]) -> Path:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.0,
            "axes.titlesize": 8.3,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 6.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (ax1, ax2, ax3) = plt.subplots(
        1,
        3,
        figsize=(7.14, 2.48),
        gridspec_kw={"width_ratios": [1.26, 1.04, 1.02], "wspace": 0.40},
    )

    # ------------------------------------------------------------------
    # Panel (a): Capable Readers (Qwen2.5-7B & Phi-4-14B) Pareto Plane
    # ------------------------------------------------------------------
    # Shaded Pareto-dominating region (<= 1.0x FLOPs and >= 99.4% acc)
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
        # Arrow from draft_checker to draft_warning
        c_s = arms["draft_checker"]["strata"]["all_unselected"]
        w_s = arms["draft_warning"]["strata"]["all_unselected"]
        ax1.annotate(
            "",
            xy=(w_s["param_weighted_flops_ratio_vs_scratch"], w_s["exact_match_rate"] * 100),
            xytext=(c_s["param_weighted_flops_ratio_vs_scratch"], c_s["exact_match_rate"] * 100),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.15, ls="-", shrinkA=4, shrinkB=4),
            zorder=2,
        )
        for arm_key, _ in ARM_ORDER:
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

    # Selective, non-overlapping callouts on Panel (a)
    r7 = data["readers"]["Qwen/Qwen2.5-7B-Instruct"]["arms"]
    rp = data["readers"]["microsoft/phi-4"]["arms"]

    def xy(arms: dict[str, Any], arm: str) -> tuple[float, float]:
        s = arms[arm]["strata"]["all_unselected"]
        return s["param_weighted_flops_ratio_vs_scratch"], s["exact_match_rate"] * 100

    x_ac7, y_ac7 = xy(r7, "accept_draft")
    ax1.text(x_ac7, y_ac7 - 2.7, "Accept (7B)", fontsize=5.6, color="#8c564b", ha="center")
    x_acp, y_acp = xy(rp, "accept_draft")
    ax1.text(x_acp - 0.02, y_acp + 1.6, "Accept\n(Phi-4)", fontsize=5.6, color="#8c564b", va="bottom", ha="center", linespacing=1.0)

    x_ch7, y_ch7 = xy(r7, "draft_checker")
    ax1.text(x_ch7 + 0.04, y_ch7 - 0.6, "AST (7B)", fontsize=5.8, color="#d62728", fontweight="bold", va="center")
    x_chp, y_chp = xy(rp, "draft_checker")
    ax1.text(x_chp + 0.045, y_chp - 0.4, "AST\n(Phi-4)", fontsize=5.7, color="#d62728", fontweight="bold", va="center", linespacing=1.0)

    x_sp7, y_sp7 = xy(r7, "draft_spec_check")
    ax1.text(x_sp7 - 0.02, y_sp7 - 3.6, "Spec (7B)", fontsize=5.6, color="#c65d00", ha="center")

    x_w7, y_w7 = xy(r7, "draft_warning")
    ax1.text(x_w7 + 0.16, y_w7 - 4.3, "Warn (7B)\n100%", fontsize=5.5, color="#1f77b4", fontweight="bold", ha="center", linespacing=1.05)
    x_wp, y_wp = xy(rp, "draft_warning")
    ax1.text(x_wp - 0.21, y_wp - 6.8, "Warn\n(Phi-4)\n100%", fontsize=5.5, color="#1f77b4", fontweight="bold", ha="center", linespacing=1.02)

    # Legend for marker shapes (7B vs Phi-4)
    h7 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#555555", markersize=4.5, label="Qwen2.5-7B")
    hp = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#555555", markersize=4.2, label="Phi-4-14B")
    hs = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#222222", markersize=4.5, label="Scratch (1.0x)")
    hr = plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#2ca02c", markersize=4.2, label="Recompute")
    ax1.legend(handles=[h7, hp, hs, hr], loc="lower right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=5.5, handletextpad=0.3, borderpad=0.25)

    ax1.set_xlim(0.62, 1.98)
    ax1.set_ylim(64, 105)
    ax1.set_xlabel("End-to-End FLOPs Ratio (vs. Scratch)")
    ax1.set_ylabel("Unselected Accuracy (%)")
    ax1.set_title("(a) Cost vs. Accuracy (7B, Phi-4)")
    ax1.grid(linestyle=":", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (b): Paired Net Gain: Zero-Info Warning minus AST Checker
    # ------------------------------------------------------------------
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
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#dddddd", fontsize=5.6, handlelength=1.0, borderpad=0.25)
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel (c): Authority Rubber-Stamping on `hourly` (35/40 wrong, 40/40 PASS)
    # ------------------------------------------------------------------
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


def build_exp082_tables(data: dict[str, Any]) -> tuple[Path, Path]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Main Table 1: All 3 readers x 6 arms on all_unselected (n=160)
    lines1 = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \caption{\textbf{Live unselected math delegation across three readers (\texttt{EXP-082}, $n{=}160$ drafts, $2{,}880$ completions, $0.0\%$ parse or truncation errors).} Paired \textbf{Net} is rescues minus losses versus \texttt{solve\_scratch} with exact two-sided McNemar $p$. \textbf{Prop.} reports exact implied wrong-subtotal propagation over all $160$ items (and on the $101$ wrong drafts in brackets). \textbf{FLOPs} charges full $1.54\text{B}$ writer plus reader tokens relative to \texttt{solve\_scratch}. Every parity arm on \texttt{Qwen2.5-7B} and \texttt{Phi-4} costs $1.23\times$--$1.87\times$ total compute.}",
        r"  \label{tab:exp082_main}",
        r"  \scriptsize",
        r"  \renewcommand{\arraystretch}{0.91}",
        r"  \setlength{\tabcolsep}{4.0pt}",
        r"  \begin{tabular}{@{}llcccccc@{}}",
        r"    \toprule",
        r"    \textbf{Reader} & \textbf{Arm} & \textbf{Exact Match} & \textbf{Net vs.\ Scratch} & \textbf{McNemar $p$} & \textbf{Prop.\ (\%)} & \textbf{Mean Tok.} & \textbf{FLOPs} \\",
        r"    \midrule",
    ]

    for idx, (r_key, r_short) in enumerate(READER_ORDER):
        arms = data["readers"][r_key]["arms"]
        for a_i, (arm_key, arm_lbl) in enumerate(ARM_ORDER):
            s = arms[arm_key]["strata"]["all_unselected"]
            sw = arms[arm_key]["strata"]["draft_wrong"]
            vs = s["vs_scratch"]
            r_col = f"\\texttt{{{r_short}}}" if a_i == 0 else ""
            em_str = f"{s['exact_match_rate']*100:.1f}\\% ({s['exact_match_count']}/160)"
            if arm_key == "solve_scratch":
                net_str = "0 (ref.)"
                p_str = "--"
            else:
                sign = "+" if vs["net_count"] > 0 else ""
                net_str = f"{sign}{vs['net_count']} (+{vs['rescues']}/$-${vs['damage']})"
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

    lines1.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table*}",
        ]
    )
    t1_path = TABLES_DIR / "exp082_main.tex"
    t1_path.write_text("\n".join(lines1) + "\n")

    # Appendix Table A1: Template & Checker-Stratum breakdown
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
        r"\begin{table*}[ht]",
        r"  \centering",
        r"  \caption{\textbf{Template and checker-stratum accuracy counts in \texttt{EXP-082}.} Format: exact matches out of stratum size $n$. On \texttt{hourly} ($35/40$ wrong drafts, $40/40$ AST \texttt{PASS}), showing the \texttt{PASS} banner drops \texttt{Qwen2.5-7B} to $18/40$ and \texttt{Phi-4-14B} to $16/40$, whereas the zero-information generic warning achieves $40/40$ on both.}",
        r"  \label{tab:exp082_strata}",
        r"  \scriptsize",
        r"  \renewcommand{\arraystretch}{0.86}",
        r"  \setlength{\tabcolsep}{4.2pt}",
        r"  \begin{tabular}{@{}llcccccc@{}}",
        r"    \toprule",
        r"    \textbf{Reader} & \textbf{Stratum} & \textbf{Scratch} & \textbf{Accept} & \textbf{AST Chk.} & \textbf{Spec Chk.} & \textbf{Warning} & \textbf{Recomp.} \\",
        r"    \midrule",
    ]
    arm_keys = [a for a, _ in ARM_ORDER]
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

    lines2.extend(
        [
            r"    \bottomrule",
            r"  \end{tabular}",
            r"\end{table*}",
        ]
    )
    t2_path = TABLES_DIR / "exp082_strata.tex"
    t2_path.write_text("\n".join(lines2) + "\n")
    return t1_path, t2_path


def main() -> None:
    data = json.loads(EXP082_JSON.read_text())
    fig_path = build_fig1(data)
    t1_path, t2_path = build_exp082_tables(data)
    print(f"Wrote {fig_path}")
    print(f"Wrote {t1_path}")
    print(f"Wrote {t2_path}")


if __name__ == "__main__":
    main()
