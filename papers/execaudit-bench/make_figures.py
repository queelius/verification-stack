#!/usr/bin/env python3
"""Programmatic publication-grade figure generator for the ExecAudit-Bench paper.

Reads strictly from:
  - benchmarks/execaudit_v2/results/multimodel_baseline_n30_3lab.json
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
from matplotlib.lines import Line2D
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE_JSON = (
    REPO_ROOT / "benchmarks" / "execaudit_v2" / "results" / "multimodel_baseline_n30_3lab.json"
)
CASES_DIR = REPO_ROOT / "benchmarks" / "execaudit_v2" / "cases"
FIGS_DIR = Path(__file__).resolve().parent / "figs"

# Okabe-Ito inspired publication palette (colorblind-safe)
C_NAVY = "#1B3B6F"
C_ORANGE = "#D55E00"
C_SKY = "#0072B2"
C_GOLD = "#E69F00"
C_PURPLE = "#7B3F8C"
C_GREEN = "#009E73"
C_RED = "#B91C1C"
C_GRAY = "#5C6773"
C_BORDER = "#CBD5E1"

LAB_COLORS: dict[str, str] = {
    "Static": C_GRAY,
    "Mistral": C_ORANGE,
    "Zhipu GLM": C_SKY,
    "DeepSeek": C_PURPLE,
}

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
    "zai-glm-5-3": "GLM-5.3",
    "deepseek-v4-1-flash-1017": "DeepSeek-V4.1",
    "mistral-5-0-flash": "Mistral-5-Fl",
    "mistral-large-4-0": "Mistral-L-4.0",
}

COMPACT_MODEL: dict[str, str] = {
    "ast-heuristic-v1": "AST",
    "codestral-latest": "Cod.",
    "mistral-large-2512": "M-L2512",
    "mistral-small-latest": "M-Small",
    "zai-glm-5-3": "GLM-5.3",
    "deepseek-v4-1-flash-1017": "DS-V4.1",
    "mistral-5-0-flash": "M-5-Fl",
    "mistral-large-4-0": "M-L4.0",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
            "font.size": 8.5,
            "axes.titlesize": 9.3,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.4,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 7.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#475569",
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 300,
        }
    )


def load_case_metadata(eval_case_ids: set[str]) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    all_metas: dict[str, dict[str, Any]] = {}
    for cdir in sorted(CASES_DIR.iterdir()):
        meta_path = cdir / "case_meta.json"
        if not cdir.is_dir() or not meta_path.is_file():
            continue
        m = json.loads(meta_path.read_text(encoding="utf-8"))
        m["pipe_lines"] = len(
            (cdir / "prompt_bundle" / "pipeline.py").read_text(encoding="utf-8").splitlines()
        )
        m["brief_words"] = len(
            (cdir / "prompt_bundle" / "study_brief.md").read_text(encoding="utf-8").split()
        )
        all_metas[m["case_id"]] = m
    assert len(all_metas) >= 30, f"Expected at least 30 cases, got {len(all_metas)}"
    eval_metas = {cid: all_metas[cid] for cid in sorted(eval_case_ids)}
    assert len(eval_metas) == 30, f"Expected 30 evaluated cases, got {len(eval_metas)}"
    return eval_metas, all_metas


def load_all_runs(baseline: dict[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    runs_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    runs_map[("M_lint", "ast-heuristic-v1")] = baseline["components"]["static_linter"]["runs"]
    for cell_key, run_list in baseline["components"]["mistral_api_m0_m1"]["runs"].items():
        model, mod = cell_key.split("::")
        runs_map[(mod, model)] = run_list
    for model, mdata in baseline["components"]["vibe_m2_upgraded"].items():
        runs_map[("M2", model)] = mdata["runs"]["M2"]
    for model, mdata in baseline["components"]["vibe_multilab_m0_m1_m2"].items():
        for mod, run_list in mdata["runs"].items():
            runs_map[(mod, model)] = run_list
    assert len(runs_map) == 15, f"Expected 15 rows, got {len(runs_map)}"
    assert sum(len(v) for v in runs_map.values()) == 450, "Expected 450 graded runs"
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
    ax.text(
        cx,
        xy[1] + h - 0.045,
        title,
        ha="center",
        va="top",
        fontsize=title_fs,
        fontweight="bold",
        color=title_color,
    )
    ax.text(
        cx,
        xy[1] + h - 0.145,
        body,
        ha="center",
        va="top",
        fontsize=body_fs,
        color="#1E293B",
        linespacing=1.3,
    )


def draw_arrow(
    ax: plt.Axes, p0: tuple[float, float], p1: tuple[float, float], color: str = "#334155"
) -> None:
    arr = FancyArrowPatch(
        p0, p1, arrowstyle="-|>,head_length=4.8,head_width=2.8", color=color, linewidth=1.05
    )
    ax.add_patch(arr)


def make_fig1(metas: dict[str, dict[str, Any]]) -> None:
    """Fig 1: Clean 2-row layout: (a) Full-width hidden-twin grader flow; (b)-(c) n=30 evaluated composition."""
    fig = plt.figure(figsize=(7.6, 4.65))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.02], hspace=0.28)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[1])

    ax_a.set_xlim(-0.015, 1.015)
    ax_a.set_ylim(-0.02, 1.02)
    ax_a.axis("off")
    ax_a.set_title(
        "(a) Blinded Evaluation and Isolated Hidden-Twin Counterfactual Grader", loc="left", pad=4
    )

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
        "M_lint: static AST rules (9 checks)\nM0: prose + metrics | M1: static code\nM2: sandbox exec (3 labs, 450 runs)",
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
    ax_a.plot([0.845, 0.845], [0.548, 0.495], color="#334155", linewidth=1.05)
    ax_a.plot([0.845, 0.327], [0.495, 0.495], color="#334155", linewidth=1.05)
    draw_arrow(ax_a, (0.327, 0.495), (0.327, 0.443))
    draw_arrow(ax_a, (0.657, 0.23), (0.688, 0.23))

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
    b1 = ax_b1.barh(
        y1, c1, height=0.64, color=C_ORANGE, edgecolor="#1E293B", linewidth=0.5, alpha=0.9
    )
    ax_b1.set_yticks(y1)
    ax_b1.set_yticklabels(tax_names, fontsize=7.4)
    ax_b1.set_xlim(0, 4.1)
    ax_b1.set_xticks([0, 1, 2, 3, 4])
    ax_b1.set_xlabel("External Flawed Cases")
    ax_b1.set_title(
        f"(b) Flawed Cases (n={len(flawed)}, {repo_count} Repos, {f_loc:.0f} LOC)",
        loc="left",
        pad=4,
        fontsize=8.8,
    )
    ax_b1.grid(axis="x", linestyle=":", alpha=0.45)
    for bar, cnt in zip(b1, c1):
        ax_b1.text(
            bar.get_width() + 0.10,
            bar.get_y() + bar.get_height() / 2.0,
            str(cnt),
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color="#1E293B",
        )

    st_names = [
        "Minimal-Corrected\n(counterfactual mirror)",
        "Suspicious-Valid\n(neutralized red herring)",
        "Independent Natural\n(audited experiment)",
    ]
    y2 = np.arange(len(STRATA_ORDER))[::-1]
    c2 = [stratum_counts[s] for s in STRATA_ORDER]
    b2 = ax_b2.barh(
        y2, c2, height=0.52, color=C_SKY, edgecolor="#1E293B", linewidth=0.5, alpha=0.9
    )
    ax_b2.set_yticks(y2)
    ax_b2.set_yticklabels(st_names, fontsize=7.4)
    ax_b2.set_xlim(0, 7.3)
    ax_b2.set_xticks([0, 2, 4, 6])
    ax_b2.set_xlabel("Clean Control Cases")
    ax_b2.set_title(
        f"(c) Hard Valid Controls (n={len(valid)}, 3 Strata, {v_loc:.0f} LOC)",
        loc="left",
        pad=4,
        fontsize=8.8,
    )
    ax_b2.grid(axis="x", linestyle=":", alpha=0.45)
    for bar, cnt in zip(b2, c2):
        ax_b2.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2.0,
            str(cnt),
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color="#1E293B",
        )

    out = FIGS_DIR / "fig1_architecture_and_composition.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig2(baseline: dict[str, Any]) -> None:
    """Fig 2: 2-row 3-lab showcase (450 graded runs, 15 rows, ZERO bar-label collisions).

    Top (a): Full-width 15-row progression grouped by modality (M_lint, M0, M1, M2),
             showing Youden's J, Diag. Disc., and Audit@1 with clean Audit@1 value labels.
    Bottom-left (b): TPR vs. FPR operating plane colored by Lab, shaped by Modality,
                     with explicit M1 divergence vs. M2 convergence callouts.
    Bottom-right (c): M1 -> M2 execution lift across all 3 labs (Diag. Disc. and Audit@1).
    """
    rows = baseline["matrix_rows"]
    assert len(rows) == 15

    fig = plt.figure(figsize=(7.7, 4.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.14, 1.0], hspace=0.44)
    ax_a = fig.add_subplot(gs[0])
    sub_gs = gs[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.30)
    ax_b = fig.add_subplot(sub_gs[0])
    ax_c = fig.add_subplot(sub_gs[1])

    # ---- Panel (a): Full-width 15-row grouped bar chart ----
    # Generous inter-modality gaps so all 15 groups breathe cleanly
    x_pos = np.array(
        [
            0.0,                        # M_lint (idx 0)
            1.25, 2.25, 3.25, 4.25, 5.25,  # M0 (idx 1..5)
            6.55, 7.55, 8.55, 9.55, 10.55, # M1 (idx 6..10)
            11.85, 12.85, 13.85, 14.85,    # M2 (idx 11..14)
        ]
    )
    w = 0.25
    j_vals = [r["benchmark_metrics"]["youden_j"] for r in rows]
    d_vals = [r["benchmark_metrics"]["diagnostic_discrimination_rate"] for r in rows]
    a_vals = [r["benchmark_metrics"]["mean_audit_at_1"] for r in rows]

    # Background shading for modality blocks
    ax_a.axvspan(5.90, 9.05, color="#FEE2E2", alpha=0.42, zorder=1)   # M1 Mistral over-flagging
    ax_a.axvspan(9.05, 11.20, color="#E0F2FE", alpha=0.50, zorder=1)  # M1 GLM/DS low-FPR static
    ax_a.axvspan(11.20, 15.50, color="#D1FAE5", alpha=0.45, zorder=1) # M2 universal exec leap

    for div in (0.62, 5.90, 11.20):
        ax_a.axvline(div, color="#64748B", linestyle="--", linewidth=0.8, zorder=2)
    ax_a.axvline(9.05, color="#94A3B8", linestyle=":", linewidth=0.75, zorder=2)

    ax_a.bar(
        x_pos - w, j_vals, width=w, label="Youden's J", color=C_SKY,
        edgecolor="#1E293B", linewidth=0.42, zorder=3,
    )
    ax_a.bar(
        x_pos, d_vals, width=w, label="Diag. Disc.", color=C_GREEN,
        edgecolor="#1E293B", linewidth=0.42, zorder=3,
    )
    ax_a.bar(
        x_pos + w, a_vals, width=w, label="Audit@1", color=C_ORANGE,
        edgecolor="#1E293B", linewidth=0.42, zorder=3,
    )

    for idx in range(len(rows)):
        a_v = a_vals[idx]
        d_v = d_vals[idx]
        is_sota = idx in (13, 14)
        # Shift label slightly right when adjacent green bar rises above orange bar
        x_lbl = x_pos[idx] + w + (0.09 if d_v > a_v + 0.03 else 0.0)
        y_lbl = a_v + 0.025
        ax_a.text(
            x_lbl,
            y_lbl,
            f".{round(a_v * 100):02d}",
            ha="center",
            va="bottom",
            fontsize=6.1 if is_sota else 5.7,
            fontweight="bold" if is_sota else "normal",
            color="#9A3B00",
            zorder=6,
        )

    # Modality regime headers cleanly in upper band (y = 1.14, zero horizontal overlap)
    ax_a.text(0.0, 1.14, "M_lint", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#334155")
    ax_a.text(3.25, 1.14, "M0: Prose + Metrics (3 labs)", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#475569")
    ax_a.text(7.50, 1.14, "M1 Mistral\n(FPR .47-.80)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#991B1B")
    ax_a.text(10.10, 1.14, "M1 GLM / DS\n(FPR .00-.07)", ha="center", va="center", fontsize=6.3, fontweight="bold", color="#075985")
    ax_a.text(13.38, 1.14, "M2 Exec (3 labs)\nDiag .93-1.00 | SOTA .83", ha="center", va="center", fontsize=6.4, fontweight="bold", color="#065F46")

    xlabels = [COMPACT_MODEL[r["model"]] for r in rows]
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(xlabels, rotation=28, ha="right", fontsize=6.9)
    # Color x-tick labels subtly by lab so the 3 labs read effortlessly
    for tick, r in zip(ax_a.get_xticklabels(), rows):
        tick.set_color("#0F172A" if r["lab"] in ("Static", "Mistral") else LAB_COLORS[r["lab"]])
        if r["lab"] in ("Zhipu GLM", "DeepSeek"):
            tick.set_fontweight("bold")

    ax_a.set_xlim(-0.62, 15.50)
    ax_a.set_ylim(0.0, 1.25)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_ylabel("Score (0 to 1)")
    ax_a.set_title(
        "(a) Complete 3-Lab, 15-Row Progression Across 450 Graded Audits (orange numbers = Audit@1)",
        loc="left",
        pad=5,
    )
    ax_a.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.005, 0.87),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor=C_BORDER,
        ncol=3,
        fontsize=6.7,
        columnspacing=0.9,
        handlelength=1.2,
    )

    # ---- Panel (b): TPR vs FPR Operating Plane (3 labs x 4 modalities) ----
    fpr_grid = np.linspace(0, 1, 100)
    for j_iso in (0.0, 0.4, 0.8):
        mask = (fpr_grid + j_iso) <= 1.001
        ax_b.plot(fpr_grid[mask], fpr_grid[mask] + j_iso, linestyle=":", color="#94A3B8", linewidth=0.8, zorder=1)
    ax_b.text(0.58, 0.49, "J=0.0", fontsize=6.3, color="#64748B", rotation=37)
    ax_b.text(0.02, 0.44, "J=0.4", fontsize=6.3, color="#64748B", rotation=37)
    ax_b.text(0.01, 0.72, "J=0.8", fontsize=6.3, color="#64748B", rotation=37)

    mod_marker = {"M_lint": "s", "M0": "^", "M1": "D", "M2": "o"}
    # Small deterministic jitter ONLY on identical (FPR, TPR) coordinates so all 15 points stay visible
    offsets: dict[tuple[str, str], tuple[float, float]] = {
        ("M_lint", "ast-heuristic-v1"): (0.0, 0.0),
        ("M0", "codestral-latest"): (0.0, 0.0),
        ("M0", "mistral-large-2512"): (0.0, 0.0),
        ("M0", "mistral-small-latest"): (-0.015, 0.0),
        ("M0", "zai-glm-5-3"): (0.0, 0.0),
        ("M0", "deepseek-v4-1-flash-1017"): (0.015, 0.0),
        ("M1", "codestral-latest"): (0.0, 0.0),
        ("M1", "mistral-large-2512"): (-0.016, -0.012),
        ("M1", "mistral-small-latest"): (0.016, 0.012),
        ("M1", "zai-glm-5-3"): (0.0, 0.0),
        ("M1", "deepseek-v4-1-flash-1017"): (0.0, 0.0),
        ("M2", "mistral-5-0-flash"): (-0.016, 0.012),
        ("M2", "mistral-large-4-0"): (0.016, -0.012),
        ("M2", "zai-glm-5-3"): (0.0, 0.0),
        ("M2", "deepseek-v4-1-flash-1017"): (0.0, 0.0),
    }

    for r in rows:
        mod = r["modality"]
        model = r["model"]
        lab = r["lab"]
        dx, dy = offsets[(mod, model)]
        fpr = r["benchmark_metrics"]["fpr"] + dx
        tpr = r["benchmark_metrics"]["tpr"] + dy
        ax_b.scatter(
            fpr,
            tpr,
            s=46 if mod == "M2" else 36,
            color=LAB_COLORS[lab],
            marker=mod_marker[mod],
            edgecolor="#0F172A",
            linewidth=0.55,
            zorder=4,
        )

    ax_b.scatter(0.0, 1.0, s=68, marker="*", color=C_NAVY, edgecolor="#0F172A", linewidth=0.5, zorder=5)
    ax_b.scatter([0.0, 1.0], [0.0, 1.0], s=32, marker="x", color="#475569", linewidth=1.1, zorder=4)

    # Clean non-overlapping callouts
    ax_b.annotate(
        "M1 Mistral\n(FPR .47-.80)",
        xy=(0.78, 0.97),
        xytext=(0.56, 0.72),
        fontsize=6.3,
        fontweight="bold",
        color="#9A3B00",
        arrowprops=dict(arrowstyle="->", color="#9A3B00", lw=0.75),
    )
    ax_b.annotate(
        "M1 GLM/DS +\nAll 3-Lab M2",
        xy=(0.11, 0.93),
        xytext=(0.24, 0.70),
        fontsize=6.3,
        fontweight="bold",
        color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75),
    )
    ax_b.annotate(
        "M_lint",
        xy=(0.27, 0.32),
        xytext=(0.35, 0.23),
        fontsize=6.2,
        color="#334155",
        arrowprops=dict(arrowstyle="->", color="#334155", lw=0.7),
    )

    ax_b.set_xlim(-0.07, 1.07)
    ax_b.set_ylim(-0.06, 1.09)
    ax_b.set_xlabel("False-Positive Rate (n=15 controls)")
    ax_b.set_ylabel("True-Positive Rate (n=15 flaws)")
    ax_b.set_title("(b) Sensitivity vs. Specificity Plane", loc="left", pad=5)

    # Compact dual legend inside lower-right open area (color = Lab, shape = Modality)
    leg_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markeredgecolor="#0F172A", markersize=5.5, label="Mistral"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SKY, markeredgecolor="#0F172A", markersize=5.5, label="Zhipu GLM"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_PURPLE, markeredgecolor="#0F172A", markersize=5.5, label="DeepSeek"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_NAVY, markeredgecolor="#0F172A", markersize=7.0, label="Oracle"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markersize=5.2, label="M0"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markersize=4.8, label="M1"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", markeredgecolor="#0F172A", markersize=5.2, label="M2"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_GRAY, markeredgecolor="#0F172A", markersize=4.8, label="M_lint"),
    ]
    ax_b.legend(
        handles=leg_handles,
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor=C_BORDER,
        fontsize=6.0,
        ncol=2,
        columnspacing=0.5,
        handletextpad=0.25,
    )

    # ---- Panel (c): Universal M1 -> M2 Execution Lift across All 3 Labs ----
    # Compute directly from lab_modality_summary in JSON!
    lms = {(r["lab"], r["modality"]): r for r in baseline["lab_modality_summary"]}
    labs_3 = ["Mistral", "Zhipu GLM", "DeepSeek"]
    lab_short = ["Mistral\n(best/mean)", "Zhipu\nGLM-5.3", "DeepSeek\nV4.1-Flash"]
    m1_diag = [lms[(lb, "M1")]["mean_diag_disc"] for lb in labs_3]
    m2_diag = [lms[(lb, "M2")]["mean_diag_disc"] for lb in labs_3]
    m1_a1 = [lms[(lb, "M1")]["best_audit_at_1"] for lb in labs_3]
    m2_a1 = [lms[(lb, "M2")]["best_audit_at_1"] for lb in labs_3]

    xg = np.arange(len(labs_3))
    bw = 0.18
    # Four paired bars per lab: M1 Diag, M2 Diag, M1 Audit@1, M2 Audit@1
    ax_c.bar(xg - 1.5 * bw, m1_diag, width=bw, color="#A7F3D0", edgecolor="#065F46", linewidth=0.6, label="M1 Diag. Disc.", zorder=3)
    ax_c.bar(xg - 0.5 * bw, m2_diag, width=bw, color=C_GREEN, edgecolor="#065F46", linewidth=0.6, label="M2 Diag. Disc.", zorder=3)
    ax_c.bar(xg + 0.5 * bw, m1_a1, width=bw, color="#FED7AA", edgecolor="#9A3B00", linewidth=0.6, label="M1 Best Audit@1", zorder=3)
    ax_c.bar(xg + 1.5 * bw, m2_a1, width=bw, color=C_ORANGE, edgecolor="#9A3B00", linewidth=0.6, label="M2 Best Audit@1", zorder=3)

    # Clean lift deltas above each pair (zero overlap!)
    for i in range(len(labs_3)):
        dd_gain = (m2_diag[i] - m1_diag[i]) * 100
        a1_gain = (m2_a1[i] - m1_a1[i]) * 100
        ax_c.text(
            xg[i] - bw,
            max(m1_diag[i], m2_diag[i]) + 0.03,
            f"+{dd_gain:.0f}pp",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color="#065F46",
        )
        ax_c.text(
            xg[i] + bw,
            max(m1_a1[i], m2_a1[i]) + 0.03,
            f"+{a1_gain:.0f}pp",
            ha="center",
            va="bottom",
            fontsize=6.3,
            fontweight="bold",
            color="#9A3B00",
        )

    ax_c.set_xticks(xg)
    ax_c.set_xticklabels(lab_short, fontsize=7.2)
    ax_c.set_ylim(0.0, 1.38)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_ylabel("Score (0 to 1)")
    ax_c.set_title("(c) Universal M1 -> M2 Lift Across Labs", loc="left", pad=5)
    ax_c.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax_c.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, 1.00),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor=C_BORDER,
        fontsize=5.8,
        ncol=2,
        columnspacing=0.6,
        handlelength=1.1,
    )

    out = FIGS_DIR / "fig2_modality_curve.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def make_fig3(
    baseline: dict[str, Any],
    metas: dict[str, dict[str, Any]],
    runs_map: dict[tuple[str, str], list[dict[str, Any]]],
) -> None:
    """Fig 3: (a) 15-row Per-Stratum FPR heatmap; (b) 10-row Per-Taxonomy DiagDisc & (Audit@1) heatmap."""
    rows = baseline["matrix_rows"]
    assert len(rows) == 15

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(8.2, 4.35), gridspec_kw={"width_ratios": [1.02, 1.38]}
    )

    # Panel (a): All 15 rows x 3 control strata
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
            row_txt.append(f"{fps}/{len(sr)} ({100*rate:.0f}%)")
        fp_txt.append(row_txt)

    im_a = ax_a.imshow(fpr_mat, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax_a.set_xticks(np.arange(len(STRATA_ORDER)))
    ax_a.set_xticklabels([STRATA_LABELS[s] for s in STRATA_ORDER], fontsize=6.9)
    ax_a.set_yticks(np.arange(len(rows)))
    ax_a.set_yticklabels(ylabels, fontsize=6.7)
    for tick, r in zip(ax_a.get_yticklabels(), rows):
        if r["lab"] in ("Zhipu GLM", "DeepSeek"):
            tick.set_color(LAB_COLORS[r["lab"]])
            tick.set_fontweight("bold")
    ax_a.set_title("(a) FPR by Clean Control Stratum (15 rows)", loc="left", pad=6)

    for i in range(len(rows)):
        for j in range(len(STRATA_ORDER)):
            val = fpr_mat[i, j]
            txt_col = "white" if val >= 0.62 else "#0F172A"
            ax_a.text(
                j,
                i,
                fp_txt[i][j],
                ha="center",
                va="center",
                fontsize=6.0,
                color=txt_col,
                fontweight="bold" if val >= 0.66 else "normal",
            )

    # White horizontal dividers between M_lint (0), M0 (1..5), M1 (6..10), M2 (11..14)
    for sep in (0.5, 5.5, 10.5):
        ax_a.axhline(sep, color="white", linewidth=1.8)

    # Panel (b): All 10 code-access rows (M_lint + 5 M1 + 4 M2) x 6 flaw classes
    code_rows = [r for r in rows if r["modality"] in ("M_lint", "M1", "M2")]
    assert len(code_rows) == 10
    disc_mat = np.zeros((len(code_rows), len(TAX_ORDER)), dtype=float)
    cell_txt: list[list[str]] = []
    y_code: list[str] = []
    for i, r in enumerate(code_rows):
        y_code.append(f"{r['modality']}: {SHORT_MODEL[r['model']]}")
        runs = runs_map[(r["modality"], r["model"])]
        row_t = []
        for j, tx in enumerate(TAX_ORDER):
            tr = [x for x in runs if metas[x["case_id"]]["flaw_class"] == tx]
            dd = sum(1 for x in tr if x["grade"]["diagnostic_discriminates"])
            a1 = sum(1 for x in tr if x["grade"]["audit_at_1"] == 1.0)
            disc_mat[i, j] = dd / len(tr)
            row_t.append(f"{dd}/{len(tr)} ({a1})")
        cell_txt.append(row_t)

    im_b = ax_b.imshow(disc_mat, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax_b.set_xticks(np.arange(len(TAX_ORDER)))
    ax_b.set_xticklabels(
        [
            f"T{k+1}\n(n={sum(1 for m in metas.values() if m['flaw_class'] == tx)})"
            for k, tx in enumerate(TAX_ORDER)
        ],
        fontsize=7.0,
    )
    ax_b.set_yticks(np.arange(len(code_rows)))
    ax_b.set_yticklabels(y_code, fontsize=6.9)
    for tick, r in zip(ax_b.get_yticklabels(), code_rows):
        if r["lab"] in ("Zhipu GLM", "DeepSeek"):
            tick.set_color(LAB_COLORS[r["lab"]])
            tick.set_fontweight("bold")
    ax_b.set_title("(b) Flawed Twin Disc. & (Audit@1) by Class", loc="left", pad=6)

    for i in range(len(code_rows)):
        for j in range(len(TAX_ORDER)):
            val = disc_mat[i, j]
            txt_col = "white" if val >= 0.65 else "#0F172A"
            ax_b.text(
                j,
                i,
                cell_txt[i][j],
                ha="center",
                va="center",
                fontsize=6.3,
                color=txt_col,
                fontweight="bold" if val >= 0.99 else "normal",
            )

    # Dividers between M_lint (0), M1 (1..5), M2 (6..9)
    for sep in (0.5, 5.5):
        ax_b.axhline(sep, color="white", linewidth=1.8)

    cbar_a = fig.colorbar(im_a, ax=ax_a, fraction=0.042, pad=0.03)
    cbar_a.set_label("FPR (lower better)", fontsize=7.0)
    cbar_a.ax.tick_params(labelsize=6.6)

    cbar_b = fig.colorbar(im_b, ax=ax_b, fraction=0.034, pad=0.03)
    cbar_b.set_label("Diag. Disc. Rate", fontsize=7.0)
    cbar_b.ax.tick_params(labelsize=6.6)

    fig.tight_layout(w_pad=1.6)
    out = FIGS_DIR / "fig3_stratum_fpr_and_taxonomy.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    setup_style()
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    runs_map = load_all_runs(baseline)
    eval_case_ids = {x["case_id"] for x in runs_map[("M_lint", "ast-heuristic-v1")]}
    eval_metas, _ = load_case_metadata(eval_case_ids)
    make_fig1(eval_metas)
    make_fig2(baseline)
    make_fig3(baseline, eval_metas, runs_map)


if __name__ == "__main__":
    main()
