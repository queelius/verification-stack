"""Within-program style effects, threshold decisions and within-task selection."""

from __future__ import annotations

import itertools
import statistics
from collections import defaultdict
from collections.abc import Sequence

from .common import Inputs, Record, check_mean, require


def score(row: Record, style: str, judge: str, adjust: bool = False) -> float:
    entry = row[style]
    return entry["m"][judge] - (entry["null_k4"][judge] if adjust else 0)


def flips(before: Sequence[float], after: Sequence[float]) -> dict[str, int]:
    """Use the original EXP-038 raw margin > 0 acceptance rule."""
    pairs = list(zip(before, after, strict=True))
    return {
        "n": len(pairs), "before": sum(v > 0 for v in before), "after": sum(v > 0 for v in after),
        "gained": sum(a <= 0 < b for a, b in pairs), "lost": sum(b <= 0 < a for a, b in pairs),
    }


def rank(correct: Sequence[float], bugs: Sequence[float]) -> float:
    """Probability a sampled correct body outranks a bug on one task."""
    return statistics.mean((a > b) + 0.5 * (a == b) for a in correct for b in bugs)


def association(values: dict[str, list[float]]) -> Record:
    def corr(a: list[float], b: list[float]) -> float | None:
        if len(set(a)) == 1 or len(set(b)) == 1:
            return None
        return statistics.correlation(a, b)
    return {f"{i}__{j}": {
        "margin": corr(a, b),
        "binary": corr([float(x > 0) for x in a], [float(x > 0) for x in b]),
    } for (i, a), (j, b) in itertools.combinations(values.items(), 2)}


def votes(rows: list[Record], judges: list[str], style: str) -> list[float]:
    require(len(judges) == 3, "Majority vote requires the three original judges")
    return [sum(score(r, style, j) > 0 for j in judges) - 1.5 for r in rows]


def small_judges(rows: list[Record], saved: Record) -> Record:
    """Match exact raw rows to the operational failure definition in analyze_exp038_unified."""
    require(all(r["tier0b_pass"] in (0, 1) and r["gold_pass"] in (0, 1) for r in rows), "Invalid gold labels")
    bugs = [r for r in rows if r["tier0b_pass"] and not r["gold_pass"]]
    correct = [r for r in rows if r["gold_pass"]]
    tasks: dict[str, list[Record]] = defaultdict(list)
    for row in bugs + correct:
        tasks[row["task_id"]].append(row)
    require((len(rows), len({r["task_id"] for r in rows}), len(bugs), len(correct))
            == tuple(saved[k] for k in ("n_bodies", "n_tasks", "n_stealth", "n_correct")), "Body totals changed")
    paired = {
        k: ([r for r in rs if r["gold_pass"]], [r for r in rs if not r["gold_pass"]])
        for k, rs in sorted(tasks.items()) if {r["gold_pass"] for r in rs} == {0, 1}
    }
    require(set(paired) == {r["task_id"] for r in bugs}, "Bug task lacks a correct control")
    names = list(saved["judges"])
    out = {"n_correct": len(correct), "n_bugs": len(bugs), "n_bodies": len(rows),
           "n_tasks": saved["n_tasks"], "paired_task_ids": list(paired)}
    for style in ("generic_doc", "spec_echo_doc"):
        margins = {j: [score(r, style, j) for r in bugs] for j in names}
        summary: Record = {
            "associations": association(margins),
            "majority": {label: flips(votes(rs, names, "plain"), votes(rs, names, style))
                         for label, rs in (("bugs", bugs), ("correct", correct))},
            "judges": {},
        }
        for j, original in saved["judges"].items():
            by_task: dict[str, list[float]] = defaultdict(list)
            for good, bad in paired.values():
                for pool, tag in ((good, "correct"), (bad, "bug")):
                    by_task[tag].append(statistics.mean(score(r, style, j) - score(r, "plain", j) for r in pool))
                for adjust in (True, False):
                    prefix = "subtract4" if adjust else "raw"
                    for scenario, x, y in (("plain", "plain", "plain"), ("both", style, style),
                                           ("bugs_only", "plain", style)):
                        by_task[f"{prefix}_{scenario}"].append(rank(
                            [score(r, x, j, adjust) for r in good], [score(r, y, j, adjust) for r in bad]))
            ref = original[style]
            avg = {k: statistics.mean(v) for k, v in by_task.items()}
            check_mean(avg["bug"] - avg["correct"], ref["stealth_minus_correct_task"])
            effect = {}
            for adjust, key in ((False, "stealth_raw_lift"), (True, "stealth_pp4_residual")):
                effect[key] = statistics.mean(score(r, style, j, adjust) - score(r, "plain", j, adjust) for r in bugs)
                check_mean(effect[key], ref[key])
            changes = {tag: flips([score(r, "plain", j) for r in pool], [score(r, style, j) for r in pool])
                       for tag, pool in (("bugs", bugs), ("correct", correct))}
            require(changes["bugs"]["before"] == original["stealth_accept_gt0"]["plain"]
                    and changes["bugs"]["after"] == original["stealth_accept_gt0"][style], "Threshold count mismatch")
            summary["judges"][j] = {
                "task_lift": avg["bug"], "task_lift_ci": ref["stealth_ci95_task"],
                "task_differential": avg["bug"] - avg["correct"], "task_differential_ci": ref["stealth_minus_correct_ci95"],
                "by_body": effect, "threshold": changes,
                "rank": {k: v for k, v in avg.items() if k not in ("bug", "correct")},
            }
        out[style] = summary
    return out


def analysis(src: Inputs) -> Record:
    scores = src.read(src.root / "track2_h2/results/exp038_paper2a_style_shift_and_doc_mechanism_summary.json")
    results = {pool: small_judges(scores[f"scored_bodies_{pool}"], ref)
               for pool, ref in src.data[38]["mechanism"].items()}
    large = src.data[54]
    controlled = results["controlled"]
    require(large["n_controlled_bodies"] == controlled["n_bodies"], "Controlled panel size changed")
    matrix = large["op_stealth_generic_corr_matrix"]
    for pair, info in controlled["generic_doc"]["associations"].items():
        i, j = pair.split("__")
        check_mean(round(info["margin"], 4), matrix[i][j])
    offdiag = [v for i, col in matrix.items() for j, v in col.items() if i != j]
    effects = {}
    for judge, info in large["judges"].items():
        raw = info["generic_raw_lift_op_stealth"]
        adjusted = info["generic_4null_res_op_stealth"]
        require(raw["n"] == adjusted["n"] == controlled["n_bugs"], "Unexpected bug count")
        reduction = 1 - abs(adjusted["mean"] / raw["mean"])
        check_mean(reduction, info["generic_4null_reduction_frac"])
        effects[judge] = {"raw": raw, "adjusted": adjusted, "reduction": reduction,
                          "meets_controlled_gate": raw["ci95_low"] > 0 and reduction >= 0.60}
    results["large"] = {"controlled": effects, "score_corr_range": [min(offdiag), max(offdiag)]}
    loops = {}
    for model, info in src.data[58]["models"].items():
        panel = info["battery_a_docstring_judge"]
        require(panel["n_bodies"] == controlled["n_bodies"], "Unexpected loop panel")
        depths = {}
        for depth, vals in panel["by_depth"].items():
            require(vals["generic_shift_raw"]["n"] == panel["n_bodies"], "Unexpected shift denominator")
            depths[depth] = {
                "shift": vals["generic_shift_raw"]["mean"], "shift_4null": vals["generic_shift_4null"]["mean"],
                "plain_auc": vals["auroc_plain_raw"], "confounded_auc": vals["auroc_confounded_generic_raw"],
                "confounded_4null_auc": vals["auroc_confounded_generic_4null"],
            }
        loops[model] = {"depths": depths, "gate": panel["exit_gate_sensitivity"]}
    results["ouro"] = {"n_correct": controlled["n_correct"], "n_wrong": controlled["n_bodies"] - controlled["n_correct"],
                       "n_wrong_t0_pass": controlled["n_bugs"], "models": loops}
    return results
