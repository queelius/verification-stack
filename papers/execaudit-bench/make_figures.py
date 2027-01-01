#!/usr/bin/env python3
"""Programmatic publication-grade figure generator for the ExecAudit-Bench paper.

Reads strictly from:
  - benchmarks/execaudit_v2/results/multimodel_baseline_n30.json
  - benchmarks/execaudit_v2/cases/*/case_meta.json
  - benchmarks/execaudit_v2/cases/*/prompt_bundle/{pipeline.py,study_brief.md}

Generates three vector PDF figures in papers/execaudit-bench/figs/:
  1. fig1_architecture_and_composition.pdf
  2. fig2_modality_curve.pdf
  3. fig3_stratum_fpr_and_taxonomy.pdf

Run via:
  uv run --with numpy --with matplotlib python papers/execaudit-bench/make_figures.py
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_JSON = REPO_ROOT / "benchmarks" / "execaudit_v2" / "results" / "multimodel_baseline_n30.json"
CASES_DIR = REPO_ROOT / "benchmarks" / "execaudit_v2" / "cases"
FIGS_DIR = Path(__file__).resolve().parent / "figs"

# Okabe-Ito inspired publication palette (colorblind-safe)
C_NAVY = "#1B3B6F"
C_ORANGE = "#D55E00"
C_SKY = "#0072B2"
C_GOLD = "#E69F00"
C_PURPLE = "#7B3F8C"
C_GREEN = "#009E73"
C_GRAY = "#5C6773"
C_BORDER = "#CBD5E1"

TAX_ORDER: list[str] = [
    "data_split_leakage",
    "train_eval_parity",
    "baseline_metric_confound",
    "tokenization_boundary",
    "statistical_null_trap",
    "state_bleed_attribution",
]

STRATA_LABELS: dict[str, str] = {
    "control_minimal_corrected": "Minimal-\nCorrected\n(n=6)",
    "control_suspicious_valid": "Suspicious-\nValid\n(n=5)",
    "control_independent_natural": "Indep.\nNatural\n(n=4)",
}
STRATA_ORDER: list[str] = list(STRATA_LABELS.keys())

SHORT_MODEL: dict[str, str] = {
    "ast-heuristic-v1": "AST Linter",
    "codestral-latest": "Codestral",
    "mistral-large-2512": "Mistral-L-2512",
    "mistral-small-latest": "Mistral-Small",
    "mistral-5-0-flash": "Mistral-5-Flash",
    "mistral-large-4-0": "Mistral-L-4.0",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 300,
        }
    )


def load_case_metadata() -> dict[str, dict[str, Any]]:
    metas: dict[str, dict[str, Any]] = {}
    for cdir in sorted(CASES_DIR.iterdir()):
        meta_path = cdir / "case_meta.json"
        if not cdir.is_dir() or not meta_path.is_file():
            continue
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        m["pipe_lines"] = len((cdir / "prompt_bundle" / "pipeline.py").read_text(encoding="utf-8").splitlines())
        m["brief_words"] = len((cdir / "prompt_bundle" / "study_brief.md").read_text(encoding="utf-8").split())
        metas[m["case_id"]] = m
    assert len(metas) == 30, f"Expected 30 cases, got {len(metas)}"
    return metas


def load_all_runs(baseline: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    runs_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    runs_map[("M_lint", "ast-heuristic-v1")] = baseline["components"]["static_linter"]["runs"]
    for cell_key, run_list in baseline["components"]["mistral_api_m0_m1"]["runs"].items():
        model, mod = cell_key.split("::")
        runs_map[(mod, model)] = run_list
    for model, mdata in baseline["components"]["vibe_m2_upgraded"].items():
        runs_map[("M2", model)] = mdata["runs"]["M2"]
    assert len(runs_map) == 9
    assert sum(len(v) for v in runs_map.values()) == 270
    return runs_map


def draw_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    w: float,
    h: float,
    title: str,
    body: str,
    facecolor: str,
    edgecolor: str,
    title_color: str = "#0F172A",
    title_fs: float = 7.4,
    body_fs: float = 6.5,
) -> None:
    box = FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.05,
    )
    ax.add_patch(box)
    cx = xy[0] + w / 2.0
    ax.text(cx, xy[1] + h - 0.045, title, ha="center", va="top", fontsize=title_fs, fontweight="bold", color=title_color)
    ax.text(cx, xy[1] + h - 0.145, body, ha="center", va="top", fontsize=body_fs, color="#1E293B", linespacing=1.3)


def draw_arrow(ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = "#334155") -> None:
    arr = FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=4.8,head_width=2.8", color=color, linewidth=1.05)
    ax.add_patch(arr)


def make_fig1(metas: dict[str, dict[str, Any]]) -> None:
    """Fig 1: Clean 2-row layout: (a) Full-width hidden-twin grader flow; (b) Corpus composition."""
    fig = plt.figure(figsize=(7.6, 4.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.05], hspace=0.28)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    # Panel (a): Full-width horizontal 2-tier architecture diagram (plenty of breathing room!)
    ax_a.set_xlim(-0.015, 1.015)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.axis("off")
    ax_a.set_title("(a) Blinded Evaluation and Isolated Hidden-Twin Counterfactual Grader", loc="left", pad=4)

    # Top row: 3 boxes
    draw_box(
        ax_a,
        (0.01, 0.56),
        0.29,
        0.40,
        "1. Blinded Prompt Bundle",
        "study_brief.md + observed_result.json\n+ pipeline.py (staged as audit_<hash>)\nAST + text spoiler gate: 0 violations",
        facecolor="#EEF4FB",
        edgecolor=C_SKY,
        title_color=C_NAVY,
        title_fs=7.2,
        body_fs=6.0,
    )
    draw_box(
        ax_a,
        (0.355, 0.56),
        0.29,
        0.40,
        "2. Nested Auditor Modalities",
        "M_lint: static AST rules (9 checks)\nM0: prose + metrics only (no code)\nM1: static code | M2: sandbox exec",
        facecolor="#FFF8EE",
        edgecolor=C_GOLD,
        title_color="#9A5B00",
        title_fs=7.2,
        body_fs=6.0,
    )
    draw_box(
        ax_a,
        (0.70, 0.56),
        0.29,
        0.40,
        "3. Typed Submission Contract",
        "decision in {FLAW, VALID, ABSTAIN}\nconfidence, 1 primary_flaw_class\nshift sign + run_check(path, dir)",
        facecolor="#F3EEF8",
        edgecolor=C_PURPLE,
        title_color="#532563",
        title_fs=7.2,
        body_fs=6.0,
    )
    draw_arrow(ax_a, (0.312, 0.76), (0.343, 0.76))
    draw_arrow(ax_a, (0.657, 0.76), (0.688, 0.76))

    # Bottom row: 2 wide boxes
    draw_box(
        ax_a,
        (0.01, 0.03),
        0.635,
        0.40,
        "4. Isolated /dev/shm python -I Hidden-Twin Sandbox",
        "Flawed (4 twins): flawed (F), perturbed_flawed (F), repaired (T), alt_valid (T)\n"
        "Valid (2+1 twins): valid (T), perturbed_valid (T), + CI broken twin (F)\n"
        "Each twin copied as generic pipeline.py; 5s timeout; no meta/.git",
        facecolor="#EDF9F4",
        edgecolor=C_GREEN,
        title_color="#00664B",
        title_fs=7.2,
        body_fs=6.1,
    )
    draw_box(
        ax_a,
        (0.70, 0.03),
        0.29,
        0.40,
        "5. Anti-Gaming Endpoints",
        "Youden's J, MCC, Brier, DiagDisc\nComposite Audit@1 (all checks)\nTrivial = 0.000  |  Oracle = 1.000",
        facecolor="#FDF2F0",
        edgecolor=C_ORANGE,
        title_color="#9A3B00",
    )
    # Connector from Box 3 down to Box 4, then Box 4 -> Box 5
    ax_a.plot([0.845, 0.845], [0.548, 0.495], color="#334155", linewidth=1.05)
    ax_a.plot([0.845, 0.327], [0.495, 0.495], color="#334155", linewidth=1.05)
    draw_arrow(ax_a, (0.327, 0.495), (0.327, 0.443))
    draw_arrow(ax_a, (0.657, 0.23), (0.688, 0.23))

    # Panel (b): Side-by-side split bars or clean 2-subpanel composition (Taxonomy vs Controls)
    ax_b.axis("off")
    sub_gs = gs[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.45)
    ax_b1 = fig.add_subplot(sub_gs[0])
    ax_b2 = fig.add_subplot(sub_gs[1])

    flawed = [m for m in metas.values() if m["ground_truth_decision"] == "MATERIAL_FLAW"]
    valid = [m for m in metas.values() if m["ground_truth_decision"] == "VALID"]
    tax_counts = Counter(m["flaw_class"] for m in flawed)
    stratum_counts = Counter(m["stratum"] for m in valid)
    repo_count = len({m["upstream_repo"] for m in flawed})
    f_loc = np.mean([m["pipe_lines"] for m in flawed])
    v_loc = np.mean([m["pipe_lines"] for m in valid])

    tax_names = [
        "T1 Data/Split Leakage",
        "T2 Train-Eval Parity",
        "T3 Metric/Verifier Conf.",
        "T4 Tokenization Boundary",
        "T5 Statistical Null Trap",
        "T6 State Bleed/Attrib.",
    ]
    y1 = np.arange(len(TAX_ORDER))[::-1]
    c1 = [tax_counts[t] for t in TAX_ORDER]
    b1 = ax_b1.barh(y1, c1, height=0.64, color=C_ORANGE, edgecolor="#1E293B", linewidth=0.5, alpha=0.9)
    ax_b1.set_yticks(y1)
    ax_b1.set_yticklabels(tax_names, fontsize=7.4)
    ax_b1.set_xlim(0, 4.1)
    ax_b1.set_xticks([0, 1, 2, 3, 4])
    ax_b1.set_xlabel("External Flawed Cases")
    ax_b1.set_title(f"(b) Flawed Cases (n={len(flawed)}, {repo_count} Repos, {f_loc:.0f} LOC)", loc="left", pad=4, fontsize=8.8)
    ax_b1.grid(axis="x", linestyle=":", alpha=0.45)
    for bar, cnt in zip(b1, c1):
        ax_b1.text(bar.get_width() + 0.10, bar.get_y() + bar.get_height() / 2.0, str(cnt), va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E293B")

    st_names = [
        "Minimal-Corrected\n(counterfactual mirror)",
        "Suspicious-Valid\n(neutralized red herring)",
        "Independent Natural\n(audited experiment)",
    ]
    y2 = np.arange(len(STRATA_ORDER))[::-1]
    c2 = [stratum_counts[s] for s in STRATA_ORDER]
    b2 = ax_b2.barh(y2, c2, height=0.52, color=C_SKY, edgecolor="#1E293B", linewidth=0.5, alpha=0.9)
    ax_b2.set_yticks(y2)
    ax_b2.set_yticklabels(st_names, fontsize=7.4)
    ax_b2.set_xlim(0, 7.3)
    ax_b2.set_xticks([0, 2, 4, 6])
    ax_b2.set_xlabel("Clean Control Cases")
    ax_b2.set_title(f"(c) Hard Valid Controls (n={len(valid)}, 3 Strata, {v_loc:.0f} LOC)", loc="left", pad=4, fontsize=8.8)
    ax_b2.grid(axis="x", linestyle=":", alpha=0.45)
    for bar, cnt in zip(b2, c2):
        ax_b2.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2.0, str(cnt), va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E293B")

    out = FIGS_DIR / "fig1_architecture_and_composition.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2(baseline: dict[str, Any]) -> None:
    """Fig 2: (a) Modality Progression Bars; (b) TPR vs FPR Operating Plane."""
    rows = baseline["matrix_rows"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.6, 3.25), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a)
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.20, 8.55])
    w = 0.25
    j_vals = [r["benchmark_metrics"]["youden_j"] for r in rows]
    d_vals = [r["benchmark_metrics"]["diagnostic_discrimination_rate"] for r in rows]
    a_vals = [r["benchmark_metrics"]["mean_audit_at_1"] for r in rows]
    xlabels = [f"{r['modality']}\n{SHORT_MODEL[r['model']]}" for r in rows]

    ax_a.bar(x - w, j_vals, width=w, label="Youden's J", color=C_SKY, edgecolor="#1E293B", linewidth=0.45, zorder=3)
    ax_a.bar(x, d_vals, width=w, label="Diag. Disc.", color=C_GREEN, edgecolor="#1E293B", linewidth=0.45, zorder=3)
    ax_a.bar(x + w, a_vals, width=w, label="Audit@1", color=C_ORANGE, edgecolor="#1E293B", linewidth=0.45, zorder=3)

    for div in (0.5, 3.5, 6.5):
        ax_a.axvline(div, color="#94A3B8", linestyle="--", linewidth=0.75, zorder=2)

    ax_a.axvspan(3.5, 6.5, color="#FEE2E2", alpha=0.45, zorder=1)
    ax_a.axvspan(6.5, 9.25, color="#D1FAE5", alpha=0.45, zorder=1)

    ax_a.set_xticks(x)
    ax_a.set_xticklabels(xlabels, rotation=32, ha="right", fontsize=6.9)
    ax_a.set_ylim(0.0, 1.22)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Score (0 to 1)")
    ax_a.set_title("(a) Modality Progression (270 Graded Audits)", loc="left", pad=6)
    ax_a.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    # Place regime annotations cleanly below legend / above bars
    ax_a.text(5.0, 0.68, "M1 static dip\n(FPR 0.47-0.80)", ha="center", va="center", fontsize=6.6, color="#991B1B", fontweight="bold")
    ax_a.text(7.88, 1.14, "M2 exec leap", ha="center", va="center", fontsize=6.8, color="#065F46", fontweight="bold")

    # Clean non-overlapping value labels on M2 bars (ample horizontal gap between M2 groups)
    for idx in (7, 8):
        ax_a.text(
            x[idx] - w + 0.08,
            j_vals[idx] + 0.02,
            f"{j_vals[idx]:.2f}",
            ha="right",
            va="bottom",
            fontsize=5.5,
            color=C_NAVY,
            fontweight="bold",
            zorder=6,
        )
        ax_a.text(
            x[idx],
            d_vals[idx] + 0.02,
            f"{d_vals[idx]:.2f}",
            ha="center",
            va="bottom",
            fontsize=5.7,
            color="#00664B",
            fontweight="bold",
            zorder=6,
        )
        ax_a.text(
            x[idx] + w - 0.08,
            a_vals[idx] + 0.02,
            f"{a_vals[idx]:.2f}",
            ha="left",
            va="bottom",
            fontsize=5.5,
            color="#9A3B00",
            fontweight="bold",
            zorder=6,
        )
    ax_a.set_xlim(-0.6, 9.25)

    # Legend cleanly in open top-left region (above M_lint & M0, where max y is 0.47!)
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor=C_BORDER,
        ncol=1,
        fontsize=6.9,
        handlelength=1.4,
    )

    # Panel (b): TPR vs FPR operating plane
    fpr_grid = np.linspace(0, 1, 100)
    for j_iso in (0.0, 0.4, 0.8):
        mask = (fpr_grid + j_iso) <= 1.001
        ax_b.plot(fpr_grid[mask], fpr_grid[mask] + j_iso, linestyle=":", color="#94A3B8", linewidth=0.85, zorder=1)
    ax_b.text(0.62, 0.54, "J=0.0", fontsize=6.5, color="#64748B", rotation=40)
    ax_b.text(0.02, 0.45, "J=0.4", fontsize=6.5, color="#64748B", rotation=40)
    ax_b.text(0.01, 0.85, "J=0.8", fontsize=6.5, color="#64748B", rotation=40)

    mod_style = {
        "M_lint": (C_GRAY, "s", "M_lint (AST)"),
        "M0": (C_GOLD, "^", "M0 (prose)"),
        "M1": (C_ORANGE, "D", "M1 (static)"),
        "M2": (C_GREEN, "o", "M2 (exec)"),
    }
    plotted_mods: set[str] = set()
    offsets: dict[tuple[str, str], tuple[float, float]] = {
        ("M_lint", "ast-heuristic-v1"): (0.0, 0.0),
        ("M0", "codestral-latest"): (0.0, 0.0),
        ("M0", "mistral-large-2512"): (0.0, 0.0),
        ("M0", "mistral-small-latest"): (0.0, 0.0),
        ("M1", "codestral-latest"): (0.0, 0.0),
        ("M1", "mistral-large-2512"): (-0.016, -0.012),
        ("M1", "mistral-small-latest"): (0.016, 0.012),
        ("M2", "mistral-5-0-flash"): (-0.015, -0.010),
        ("M2", "mistral-large-4-0"): (0.015, 0.010),
    }

    for r in rows:
        mod = r["modality"]
        model = r["model"]
        col, mkr, lbl = mod_style[mod]
        dx, dy = offsets[(mod, model)]
        fpr = r["benchmark_metrics"]["fpr"] + dx
        tpr = r["benchmark_metrics"]["tpr"] + dy
        ax_b.scatter(
            fpr,
            tpr,
            s=52 if mod == "M2" else 42,
            color=col,
            marker=mkr,
            edgecolor="#0F172A",
            linewidth=0.6,
            label=lbl if mod not in plotted_mods else None,
            zorder=4,
        )
        plotted_mods.add(mod)

    ax_b.scatter(0.0, 1.0, s=72, marker="*", color=C_NAVY, edgecolor="#0F172A", linewidth=0.5, label="Oracle", zorder=5)
    ax_b.scatter([0.0, 1.0], [0.0, 1.0], s=36, marker="x", color="#475569", linewidth=1.2, label="Trivial", zorder=4)

    # Zero-overlap callouts
    ax_b.annotate(
        "M2 agents\n(FPR=.13, TPR=1.0)",
        xy=(0.133, 0.96),
        xytext=(0.02, 0.69),
        fontsize=6.5,
        fontweight="bold",
        color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=0.8),
    )
    ax_b.annotate(
        "M1 large/small\n(FPR=.80)",
        xy=(0.79, 0.97),
        xytext=(0.58, 0.72),
        fontsize=6.5,
        color="#9A3B00",
        arrowprops=dict(arrowstyle="->", color="#9A3B00", lw=0.8),
    )
    ax_b.annotate(
        "M_lint",
        xy=(0.28, 0.32),
        xytext=(0.36, 0.24),
        fontsize=6.5,
        color="#334155",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.7),
    )
    ax_b.annotate(
        "M0 codestral",
        xy=(0.15, 0.467),
        xytext=(0.24, 0.45),
        fontsize=6.4,
        color="#9A5B00",
        arrowprops=dict(arrowstyle="->", color="#9A5B00", lw=0.65),
    )

    ax_b.set_xlim(-0.07, 1.07)
    ax_b.set_ylim(-0.06, 1.09)
    ax_b.set_xlabel("False-Positive Rate (FPR, n=15 controls)")
    ax_b.set_ylabel("True-Positive Rate (TPR, n=15 flaws)")
    ax_b.set_title("(b) Sensitivity vs. Over-Flagging Plane", loc="left", pad=6)
    ax_b.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor=C_BORDER,
        fontsize=6.5,
        ncol=2,
        columnspacing=0.6,
        handletextpad=0.25,
    )

    fig.tight_layout(w_pad=1.5)
    out = FIGS_DIR / "fig2_modality_curve.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3(baseline: dict[str, Any], metas: dict[str, dict[str, Any]], runs_map: dict[tuple[str, str], list[dict[str, Any]]]) -> None:
    """Fig 3: (a) Per-stratum FPR heatmap; (b) Per-taxonomy DiagDisc & (Audit@1) heatmap."""
    rows = baseline["matrix_rows"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.0, 3.55), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # Panel (a)
    fpr_mat = np.zeros((len(rows), len(STRATA_ORDER)), dtype=float)
    fp_txt: list[list[str]] = []
    ylabels: list[str] = []
    for i, r in enumerate(rows):
        ylabels.append(f"{r['modality']}: {SHORT_MODEL[r['model']]}")
        runs = runs_map[(r["modality"], r["model"])]
        row_txt = []
        for j, st in enumerate(STRATA_ORDER):
            sr = [x for x in runs if x["stratum"] == st]
            fps = sum(1 for x in sr if x["grade"]["false_positive"])
            rate = fps / len(sr)
            fpr_mat[i, j] = rate
            row_txt.append(f"{fps}/{len(sr)}\n({100*rate:.0f}%)")
        fp_txt.append(row_txt)

    im_a = ax_a.imshow(fpr_mat, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax_a.set_xticks(np.arange(len(STRATA_ORDER)))
    ax_a.set_xticklabels([STRATA_LABELS[s] for s in STRATA_ORDER], fontsize=7.0)
    ax_a.set_yticks(np.arange(len(rows)))
    ax_a.set_yticklabels(ylabels, fontsize=7.1)
    ax_a.set_title("(a) FPR by Clean Control Stratum", loc="left", pad=6)

    for i in range(len(rows)):
        for j in range(len(STRATA_ORDER)):
            val = fpr_mat[i, j]
            txt_col = "white" if val >= 0.62 else "#0F172A"
            ax_a.text(j, i, fp_txt[i][j], ha="center", va="center", fontsize=6.3, color=txt_col, fontweight="bold" if val >= 0.66 else "normal")

    for sep in (0.5, 3.5, 6.5):
        ax_a.axhline(sep, color="white", linewidth=1.8)

    # Panel (b)
    code_keys = [
        ("M_lint", "ast-heuristic-v1"),
        ("M1", "codestral-latest"),
        ("M1", "mistral-large-2512"),
        ("M1", "mistral-small-latest"),
        ("M2", "mistral-5-0-flash"),
        ("M2", "mistral-large-4-0"),
    ]
    disc_mat = np.zeros((len(code_keys), len(TAX_ORDER)), dtype=float)
    cell_txt: list[list[str]] = []
    y_code: list[str] = []
    for i, key in enumerate(code_keys):
        y_code.append(f"{key[0]}: {SHORT_MODEL[key[1]]}")
        runs = runs_map[key]
        row_t = []
        for j, tx in enumerate(TAX_ORDER):
            tr = [x for x in runs if metas[x["case_id"]]["flaw_class"] == tx]
            dd = sum(1 for x in tr if x["grade"]["diagnostic_discriminates"])
            a1 = sum(1 for x in tr if x["grade"]["audit_at_1"] == 1.0)
            disc_mat[i, j] = dd / len(tr)
            row_t.append(f"{dd}/{len(tr)}\n({a1})")
        cell_txt.append(row_t)

    im_b = ax_b.imshow(disc_mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax_b.set_xticks(np.arange(len(TAX_ORDER)))
    ax_b.set_xticklabels([f"T{k+1}\n(n={sum(1 for m in metas.values() if m['flaw_class']==tx)})" for k, tx in enumerate(TAX_ORDER)], fontsize=7.2)
    ax_b.set_yticks(np.arange(len(code_keys)))
    ax_b.set_yticklabels(y_code, fontsize=7.1)
    ax_b.set_title("(b) Flawed Twin Disc. & (Audit@1) by Class", loc="left", pad=6)

    for i in range(len(code_keys)):
        for j in range(len(TAX_ORDER)):
            val = disc_mat[i, j]
            txt_col = "white" if val >= 0.65 else "#0F172A"
            ax_b.text(j, i, cell_txt[i][j], ha="center", va="center", fontsize=6.6, color=txt_col, fontweight="bold" if val >= 0.99 else "normal")

    for sep in (0.5, 3.5):
        ax_b.axhline(sep, color="white", linewidth=1.8)

    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.044, pad=0.03)
    cbar_a.set_label("FPR (lower better)", fontsize=7.0)
    cbar_a.ax.tick_params(labelsize=6.6)

    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.036, pad=0.03)
    cbar_b.set_label("Diag. Disc. Rate", fontsize=7.0)
    cbar_b.ax.tick_params(labelsize=6.6)

    fig.tight_layout(w_pad=1.8)
    out = FIGS_DIR / "fig3_stratum_fpr_and_taxonomy.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    setup_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    metas = load_case_metadata()
    runs_map = load_all_runs(baseline)
    make_fig1(metas)
    make_fig2(baseline)
    make_fig3(baseline, metas, runs_map)


if __name__ == "__main__":
    main()
