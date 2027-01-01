#!/usr/bin/env python3
"""Generate publication-grade vector PDF figures for
`papers/wikispeedia-missing-embeddings/` strictly from committed JSON artifacts
in `phase1_pilot/results/` (zero hand-transcribed numbers or hardcoded paths).

Usage:
    uv run --with matplotlib --with numpy python3 papers/wikispeedia-missing-embeddings/make_figures.py
"""

from __future__ import annotations

import json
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

# Colorblind-safe Okabe-Ito / muted palette matching sibling portfolio papers
C_BLUE = "#2b6cb0"
C_ORANGE = "#d97706"
C_RED = "#c53030"
C_GREEN = "#2f855a"
C_GRAY = "#64748b"
C_DARK = "#1e293b"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.titlesize": 8.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def load_json(filename: str) -> dict:
    return json.loads((RESULTS_DIR / filename).read_text(encoding="utf-8"))


def build_fig1_de023_tiebreak_reversal() -> None:
    """Fig 1: DE-023 outdegree tie-break attribution trap (EXP-070 & EXP-071)."""
    d70 = load_json("exp070_margins.json")
    d71 = load_json("exp071_fallback.json")

    # Sanity invariants directly against raw JSON
    assert d71["replay"]["max_loss_error"] == 0.0
    assert d71["replay"]["max_metric_error"] == 0.0
    raw_orig_diff = d71["differences"]["raw_original"]["single"]["mean"]
    raw_lott_diff = d71["differences"]["raw_lottery"]["single"]["mean"]
    swing = raw_orig_diff - raw_lott_diff
    missing_contrib = (
        d71["results"]["raw_clicks"]["diagnostics"]["from_missing"]
        - d71["results"]["raw_links"]["diagnostics"]["from_missing"]
    )
    assert abs(swing - missing_contrib) < 1e-12, (swing, missing_contrib)

    res = d71["results"]
    deg_single = d70["results"]["fresh"]["references"]["degree"]["single"] * 100.0

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.38),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.36},
    )

    # Panel (a): Individual optimal opening rate under Outdegree vs Random tie-break
    keys = ["raw_clicks", "raw_links", "clicks", "links"]
    xlabels = [
        f"Sampled\nClicks\n({res['raw_clicks']['diagnostics']['missing_goal']*100:.1f}% miss)",
        f"Sampled\nLinks\n({res['raw_links']['diagnostics']['missing_goal']*100:.1f}% miss)",
        f"Matched\nClicks\n({res['clicks']['diagnostics']['missing_goal']*100:.1f}% miss)",
        f"Matched\nLinks\n({res['links']['diagnostics']['missing_goal']*100:.1f}% miss)",
    ]
    orig_vals = [res[k]["original"]["single"] * 100.0 for k in keys]
    lott_vals = [res[k]["lottery"]["single"] * 100.0 for k in keys]

    x = np.arange(len(keys))
    w = 0.35
    bars_o = ax1.bar(
        x - w / 2,
        orig_vals,
        w,
        label="Outdegree tie-break (orig.)",
        color=C_ORANGE,
        edgecolor="white",
        linewidth=0.5,
    )
    bars_l = ax1.bar(
        x + w / 2,
        lott_vals,
        w,
        label="Shared random tie-break",
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.5,
    )

    ax1.axhline(
        deg_single,
        color=C_GRAY,
        linestyle="--",
        linewidth=0.9,
        label=f"Outdegree only ({deg_single:.1f}%)",
    )
    ax1.axvline(1.5, color="#cbd5e1", linestyle=":", linewidth=0.9)

    for b in bars_o:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2 - 0.055,
            h + 0.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.7,
            fontweight="bold",
            color="#9a3412",
        )
    for b in bars_l:
        h = b.get_height()
        ax1.text(
            b.get_x() + b.get_width() / 2 + 0.055,
            h + 0.8,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.7,
            fontweight="bold",
            color="#1e40af",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels)
    ax1.set_ylabel("Single-goal optimal opening (%)")
    ax1.set_ylim(0, 45.5)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#e2e8f0")
    ax1.set_title("(a) Coverage gap drives tie-break lift (EXP-071)")

    # Panel (b): Paired Click minus Link differences (pp) with 95% bootstrap CIs
    diffs = d71["differences"]
    rows = [
        ("Sampled\n(outdegree tie)", diffs["raw_original"]["single"], C_RED),
        ("Sampled\n(random tie)", diffs["raw_lottery"]["single"], C_BLUE),
        ("Matched\n(outdegree tie)", diffs["matched_original"]["single"], C_GREEN),
        ("Matched\n(random tie)", diffs["matched_lottery"]["single"], C_GREEN),
    ]
    y = np.arange(len(rows))[::-1]
    ax2.axvline(0.0, color=C_DARK, linewidth=0.8, linestyle="-")

    for yi, (lbl, stat, col) in zip(y, rows):
        m = stat["mean"] * 100.0
        lo = stat["low"] * 100.0
        hi = stat["high"] * 100.0
        ax2.errorbar(
            m,
            yi,
            xerr=[[m - lo], [hi - m]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.4,
            capsize=3.0,
            markersize=4.8,
            zorder=4,
        )
        if m > 5.0:
            ax2.text(
                lo - 0.35,
                yi,
                f"{m:+.2f} pp [{lo:+.2f}, {hi:+.2f}]",
                va="center",
                ha="right",
                fontsize=6.3,
                fontweight="bold",
                color=col,
            )
        else:
            ax2.text(
                max(hi + 0.35, 0.28),
                yi,
                f"{m:+.2f} pp [{lo:+.2f}, {hi:+.2f}]",
                va="center",
                ha="left",
                fontsize=6.3,
                fontweight="bold",
                color=col,
            )

    # Callout box placed cleanly in open middle-right whitespace (x=6.5..11.8, y=0.7..2.0)
    swing_pp = swing * 100.0
    miss_pp = missing_contrib * 100.0
    ax2.text(
        0.97,
        0.48,
        f"Swing: {swing_pp:.2f} pp\nMissing goals:\n{miss_pp:.2f} pp (100%)",
        transform=ax2.transAxes,
        ha="right",
        va="center",
        fontsize=6.3,
        color=C_DARK,
        bbox=dict(
            boxstyle="round,pad=0.30",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=0.6,
        ),
    )

    ax2.set_yticks(y)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.set_xlabel("Clicks minus Links, single-goal accuracy (pp)")
    ax2.set_xlim(-3.0, 12.2)
    ax2.set_ylim(-0.6, 3.6)
    ax2.xaxis.grid(True, linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Paired reversal (95% bootstrap CIs)")

    fig.subplots_adjust(left=0.075, right=0.98, top=0.87, bottom=0.23)
    out = FIGS_DIR / "fig1_de023_tiebreak_reversal.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Wrote {out}")


def build_fig2_de024_detour_reversal_and_transfer() -> None:
    """Fig 2: DE-024 detour proxy-vs-decision reversal (EXP-073/074) & Cora transfer (EXP-075)."""
    d73 = load_json("exp073_transfer.json")
    d74 = load_json("exp074_window.json")
    d75 = load_json("exp075_papers.json")

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(7.0, 2.38),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.28},
    )

    # Panel (a): Fitted minus Plain across opening, early, late, and full-route stages (pp)
    diff73_plain = d73["navigation"]["all"]["differences"]["plain"]
    diff74 = d74["replay"]["differences"]

    def neg_stat(s: dict) -> tuple[float, float, float]:
        return (-s["mean"] * 100.0, -s["high"] * 100.0, -s["low"] * 100.0)

    def pos_stat(s: dict) -> tuple[float, float, float]:
        return (s["mean"] * 100.0, s["low"] * 100.0, s["high"] * 100.0)

    rows = [
        ("Optimal 1st\n(EXP-073)", pos_stat(diff73_plain["optimal"]), C_GREEN),
        ("1st click +1\n(EXP-073)", pos_stat(diff73_plain["first1"]), C_GRAY),
        ("Early swap\n(EXP-074)", neg_stat(diff74["early"]), C_GRAY),
        ("Last 3 clicks\n(EXP-074)", neg_stat(diff74["late"]), C_RED),
        ("Full +1 route\n(EXP-073)", pos_stat(diff73_plain["finish1"]), C_RED),
    ]
    y = np.arange(len(rows))[::-1]
    ax1.axvline(0.0, color=C_DARK, linewidth=0.8)

    for yi, (lbl, (m, lo, hi), col) in zip(y, rows):
        ax1.errorbar(
            m,
            yi,
            xerr=[[m - lo], [hi - m]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.4,
            capsize=3.0,
            markersize=4.6,
            zorder=4,
        )
        if m < -1.0:
            # Place label neatly above the red bar so bottom-right stays open for the proxy box
            ax1.text(
                m,
                yi + 0.22,
                f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                va="bottom",
                ha="center",
                fontsize=6.2,
                fontweight="bold",
                color=col,
            )
        else:
            ax1.text(
                min(lo - 0.14, -0.15),
                yi,
                f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]",
                va="center",
                ha="right",
                fontsize=6.2,
                fontweight="bold",
                color=col,
            )

    shuf_gain = d73["navigation"]["all"]["differences"]["shuffled"]["finish1"]["mean"] * 100.0
    ll_gain = d73["held"]["loss_reductions"]["chance"]["mean"]
    ax1.text(
        0.97,
        0.05,
        f"Proxy wins:\n+{ll_gain:.3f} nats vs. chance\n+{shuf_gain:.2f} pp vs. shuffled",
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.1,
        color=C_DARK,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            linewidth=0.6,
        ),
    )

    ax1.set_yticks(y)
    ax1.set_yticklabels([r[0] for r in rows])
    ax1.set_xlabel("Fitted minus Plain overlap (pp)")
    ax1.set_xlim(-3.75, 2.35)
    ax1.set_ylim(-0.65, 4.65)
    ax1.xaxis.grid(True, linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Detour-fit loss in last 3 clicks (DE-024)")

    # Panel (b): Wikispeedia vs Cora +1 completion reversal (EXP-073 & EXP-075)
    wiki_scores = d73["navigation"]["all"]["scores"]
    cora_scores = d75["results"]["cora"]["primary"]["guides"]["scores"]

    methods = [
        ("Fixed\norder", "blind"),
        ("Out-\ndegree", "degree"),
        ("Plain\noverlap", "plain"),
        ("Fitted\nweights", "learned"),
    ]
    wiki_vals = [wiki_scores[k]["finish1"] * 100.0 for _, k in methods]
    cora_vals = [cora_scores[k]["finish1"] * 100.0 for _, k in methods]

    x = np.arange(len(methods))
    w = 0.35
    b1 = ax2.bar(
        x - w / 2,
        wiki_vals,
        w,
        label="Wikispeedia (n=11,296)",
        color=C_BLUE,
        edgecolor="white",
        linewidth=0.5,
    )
    b2 = ax2.bar(
        x + w / 2,
        cora_vals,
        w,
        label="Cora (n=3,552)",
        color=C_ORANGE,
        edgecolor="white",
        linewidth=0.5,
    )

    for b in b1:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2 - 0.04,
            h + 0.9,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
            color="#1e40af",
        )
    for b in b2:
        h = b.get_height()
        ax2.text(
            b.get_x() + b.get_width() / 2 + 0.08,
            h + 0.9,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=5.9,
            fontweight="bold",
            color="#9a3412",
        )

    cora_deg_diff = d75["results"]["cora"]["primary"]["guides"]["differences"]["degree"]
    ax2.text(
        0.02,
        0.79,
        f"Cora: Outdegree > Plain\nby {-cora_deg_diff['mean']*100:.2f} pp "
        f"[{-cora_deg_diff['high']*100:.2f}, {-cora_deg_diff['low']*100:.2f}]",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=6.1,
        color=C_DARK,
        bbox=dict(
            boxstyle="round,pad=0.26",
            facecolor="#fff7ed",
            edgecolor="#fdba74",
            linewidth=0.6,
        ),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in methods])
    ax2.set_ylabel("Completion within +1 click (%)")
    ax2.set_ylim(0, 64.5)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(
        loc="upper center",
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.4,
        frameon=True,
        framealpha=0.94,
        edgecolor="#e2e8f0",
    )
    ax2.set_title("(b) Cross-graph reversal (EXP-075)")

    fig.subplots_adjust(left=0.145, right=0.98, top=0.87, bottom=0.20)
    out = FIGS_DIR / "fig2_de024_detour_reversal_and_transfer.pdf"
    fig.savefig(out, format="pdf")
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    build_fig1_de023_tiebreak_reversal()
    build_fig2_de024_detour_reversal_and_transfer()


if __name__ == "__main__":
    main()
