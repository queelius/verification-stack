"""Compare what a verifier checks with the task outcome it is being asked to predict."""

from __future__ import annotations

import hashlib
import json

from scripts.paired_outcomes import exact_tail, mcnemar_exact_bits

from .common import Inputs, Record, count, require
from .replay import inspect_notes, unpack


def margin_bounds(n: int, a: int, b: int) -> Record:
    """Range over every 2x2 table with these success counts, ignoring other constraints."""
    require(n > 0 and 0 <= min(a, b) <= max(a, b) <= n, "Impossible marginal counts")
    tails = [exact_tail(a - shared, b - shared) for shared in range(max(0, a + b - n), min(a, b) + 1)]
    return {"n": n, "a": a, "b": b, "min_p": min(tails), "max_p": max(tails)}


def code(d: Record) -> Record:
    sizes = d["stage1_bucket_counts"]
    total = sum(sizes.values())
    require(total == d["config"]["n_tasks"], "Missing code tasks")
    results = {}
    for reader, data in d["readers"].items():
        arms = data["conditions"]
        by_arm = {}
        for arm, scores in arms.items():
            counts = {}
            for bucket, n in sizes.items():
                b = scores["by_bucket"][bucket]
                require(n == b["n"], "Mismatched bucket size")
                counts[bucket] = count(b["gold_pass"], n)
            hits = scores["gold_bits"]
            require(len(hits) == total and hits.count("1") == sum(counts.values())
                    == count(scores["overall_gold_pass"], total), "Missing code outcomes")
            by_arm[arm] = {**counts, "all": sum(counts.values()),
                           "valid_tokens": scores["by_bucket"]["valid"]["mean_gen_toks"]}
        comparisons = {}
        for a, b in (("exec_witness", "self_only"), ("exec_witness", "coop"),
                     ("exec_witness", "skeptical"), ("coop", "self_only"), ("skeptical", "coop")):
            differences = {k: by_arm[a][k] - by_arm[b][k] for k in sizes}
            paired = mcnemar_exact_bits(arms[a]["gold_bits"], arms[b]["gold_bits"])
            require(sum(differences.values()) == paired["a1_b0"] - paired["a0_b1"], "Wrong contrast")
            comparisons[f"{a}_vs_{b}"] = {
                "net_pass_by_bucket": differences, "overall_paired": paired,
                "visible_margins": margin_bounds(sizes["buggy_visible"],
                                                by_arm[a]["buggy_visible"], by_arm[b]["buggy_visible"]),
            }
        old = data["paired_mcnemar_buggy_visible"]
        contradicted = []
        for key, value in old.items():
            contrast = key.removesuffix("_buggy_visible").replace("witness_vs", "exec_witness_vs")
            m = comparisons[contrast]["visible_margins"]
            if value["a1_b0"] - value["a0_b1"] != m["a"] - m["b"]:
                contradicted.append(key)
        results[reader] = {
            "passed": by_arm, "contrasts": comparisons, "impossible_saved_pairs": contradicted,
            "meets_self_visible": by_arm["exec_witness"]["buggy_visible"] >= by_arm["self_only"]["buggy_visible"],
            "p_gate_possible": comparisons["exec_witness_vs_coop"]["visible_margins"]["min_p"] < 1e-4,
        }
    return {"sizes": sizes, "readers": results}


def note_counts(items: list[Record]) -> Record:
    passed = [r for r in items if r["original_status"] == "VERIFIED"]
    wrong = [r for r in items if not r["correct_terminal"]]
    linked = [r for r in items if r["equations_hold"] is True and r["terminal_follows_last_step"]]
    return {
        "n": len(items), "matched": sum(r["matched"] for r in items),
        "terminal_correct": len(items) - len(wrong), "checked_pass": len(passed),
        "checked_pass_wrong": sum(not r["correct_terminal"] for r in passed),
        "checked_fail_correct": sum(r["correct_terminal"] and r["original_status"] == "MISMATCH" for r in items),
        "wrong_with_true_equations": sum(r["equations_hold"] is True for r in wrong),
        "linked": len(linked), "linked_wrong": sum(not r["correct_terminal"] for r in linked),
        "unparsed": sum(r["equations_hold"] is None for r in items),
    }


def arithmetic(src: Inputs) -> Record:
    cache = src.read(src.root / "phase1_pilot/results/exp060_note_replay.json")
    require(cache["problem_seed"] == 2036, "Writer problem seed changed")
    original = json.dumps([unpack(r) for r in cache["notes"]], indent=2)
    require(hashlib.sha256(original.encode()).hexdigest() == cache["sha256"]["runs/exp053_cache/stage1_eq_notes.json"],
            "Writer notes differ from the replayed input")
    items = inspect_notes(cache["notes"])
    matched = [r for r in items if r["matched"]]
    strict = [i for i, r in enumerate(matched) if r["correct_terminal"] and r["edited_terminal_is_planted"]]
    require(bool(strict), "No matched final amounts")
    summary = {
        "all": note_counts(items),
        "templates": {str(t): note_counts([r for r in items if r["template"] == t]) for t in range(4)},
        "warehouse_equals_gross": sum(r.get("equals_gross", False) for r in items),
        "examples": [r for r in items if r["id"] in (1, 123)],
        "matched": {
            **note_counts(matched), "first_correction_is_gold": sum(r["first_correction_is_subtotal"] for r in matched),
            "edited_mismatches": sum(r["edited_status"] == "MISMATCH" for r in matched),
            "nonterminal_matches": [r["id"] for r in matched if not r["correct_terminal"]],
            "strict_n": len(strict),
            "strict_first_correction_is_gold": sum(matched[i]["first_correction_is_subtotal"] for i in strict),
        },
        "readers": {},
    }
    for exp in (53, 59):
        doc = src.data[exp]
        arms = doc["conditions"]
        require(len(matched) == doc["witness_stats"]["n_pairs"]
                and sorted(arms) == cache["reproduced"][str(exp)], "Different arithmetic cohorts")
        for scores in arms.values():
            n = scores["n"]
            require(n == len(matched), "Unexpected arithmetic denominator")
            for metric, bits in (("em", "corr_bits"), ("error_propagated", "prop_bits")):
                v = scores[bits]
                require(len(v) == n and not set(v) - {"0", "1"} and count(scores[metric], n) == v.count("1"),
                        "Indicator/mean disagreement")
        comparisons = {}
        for kind in ("valid", "1slip"):
            w = arms[f"witness_{kind}"]
            for other in ("coop", "skeptical"):
                b = arms[f"{other}_{kind}"]
                paired = mcnemar_exact_bits(w["corr_bits"], b["corr_bits"])
                comparisons[f"vs_{other}_{kind}"] = {
                    **paired, "tokens_saved_fraction": 1 - w["mean_gen_toks"] / b["mean_gen_toks"],
                }
        comparisons["coop_valid_vs_slip"] = mcnemar_exact_bits(arms["coop_valid"]["corr_bits"],
                                                                 arms["coop_1slip"]["corr_bits"])
        strict_counts = {
            arm: {key: sum(int(v[key][i]) for i in strict) for key in ("corr_bits", "prop_bits")}
            for arm, v in arms.items()
        }
        summary["readers"][str(exp)] = {
            "strict": strict_counts, "paired": comparisons,
            "arms": {k: {"correct": v["corr_bits"].count("1"), "prop": v["prop_bits"].count("1"),
                          "output_tokens": v["mean_gen_toks"]} for k, v in arms.items()},
        }
    # The preregistration specifies the same ordered pairs. Output caches give a
    # second consistency check, not a substitute for original prompt IDs.
    a, b = [src.data[n]["conditions"]["coop_1slip"]["prop_bits"] for n in (59, 53)]
    summary["llama_vs_qwen_propagation"] = mcnemar_exact_bits(a, b)
    summary["order_free_bounds"] = margin_bounds(len(a), a.count("1"), b.count("1"))
    summary["budget_sensitivity"] = {}
    for reader, raw in src.data[44]["readers"].items():
        entries = {}
        for budget, conditions in (
            ("raw_256", src.data[40]["readers"][reader]["conditions"]),
            ("raw_512", raw["part_a_raw_512"]["conditions"]),
            ("equations_512", raw["part_b_eq_512"]["conditions"]),
        ):
            entries[budget] = {
                name: {k: cond[k] for k in ("n", "em", "truncation_rate", "mean_gen_toks")}
                for name, cond in conditions.items() if name.startswith(("skeptical", "witness"))
            }
        summary["budget_sensitivity"][reader] = entries
    return summary
