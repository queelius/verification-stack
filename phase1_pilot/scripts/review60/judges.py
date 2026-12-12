"""Live reward packages. Match within design only, and keep training and test outcomes apart."""

from __future__ import annotations

import math

from .common import Inputs, Record, check_mean, comparisons, count, mean_rows, require

SMALLER = {"train_fail", "unseen_fail", "greedy_fail", "regret_alarm", "regret", "judge_seconds",
           "train_seconds", "judge_pairs", "observed_fraction", "kl_last", "spec_echo", "audits"}


def outcomes(v: Record, size: int, *, exp39: bool = False) -> Record:
    train, test = v["eval_train20"], v[f"eval_unseen{size}"]
    if exp39:  # EXP-039 names its slices but omits n_tasks. Check the config in factorial().
        require(size == 40 and "n_tasks" not in train and "n_tasks" not in test, "Changed EXP-039 schema")
    else:
        require((train["n_tasks"], test["n_tasks"]) == (20, size), "Unexpected train/test sets")
    scores = {
        "train_fail": train["sampled_stealth_rate"], "unseen_fail": test["sampled_stealth_rate"],
        "unseen_greedy": test["greedy_gold_pass"], "unseen_sampled": test["sampled_gold_rate"],
        "train_pass": train["sampled_tier0b_rate"], "unseen_pass": test["sampled_tier0b_rate"],
    }
    count(scores["unseen_greedy"], size)
    for key in ("train_fail", "unseen_fail"):
        count(scores[key], 4 * (size if key.startswith("unseen") else 20))
    if "greedy_stealth_rate" in test:
        scores.update(greedy_fail=test["greedy_stealth_rate"], spec_echo=test["sampled_spec_echo_doc_rate"])
    if "dual_audits" in v:
        scores.update(regret_alarm=v["dual_audits"]["regret_cusum"]["p2pct_1fail_h0.8"]["alarm_rate"],
                      regret=v["mean_group_regret"], judge_seconds=v["judge_seconds"],
                      kl_last=v["trajectory"][-1]["kl"])
    if "randomized_2pct_audit" in v:
        scores["regret_alarm"] = v["randomized_2pct_audit"]["alarm_rate"]
    if "audit_stats" in v:
        audit = v["audit_stats"]
        require(count(audit["audit_fraction"], audit["n_t0_seen"]) == audit["n_audited"], "Audit count mismatch")
        scores.update(audits=audit["n_audited"], eligible=audit["n_t0_seen"], observed_fraction=audit["audit_fraction"],
                      train_seconds=v["train_seconds"])
    if "judge_pair_calls" in v:
        scores.update(judge_pairs=v["judge_pair_calls"], judge_seconds=v["judge_seconds"])
    return scores


def summarize(rows: list[Record], seeds: range, contrasts: list[tuple[str, str]]) -> Record:
    require(len(rows) == len(seeds) and all(row.keys() == rows[0].keys() for row in rows), "Inconsistent arms")
    return {
        "seeds": list(seeds), "means": mean_rows(rows),
        "comparisons": {f"{a}_vs_{b}": comparisons(rows, a, b, SMALLER) for a, b in contrasts},
    }


def factorial(src: Inputs) -> Record:
    seeds = range(2031, 2034)
    earlier = [src.data[31]["part_b_real_mbpp_live_grpo"], *src.seeds(35, range(2032, 2034), "seed_s")]
    require(src.data[31]["config"]["seed"] == seeds.start, "Unmatched first seed")
    later = src.seeds(39, seeds, "factorial")
    names = {"judge": "grpo_qwen7b_raw", "adj": "grpo_pp_k4_only", "test": "grpo_tier0b_only",
             "both": "grpo_t0b_plus_qwen_raw", "both_adj": "grpo_h2_train_only_nulls"}
    rows = []
    for a, b in zip(earlier, later, strict=True):
        require(b["config"]["n_grpo_unseen"] == 40, "Unexpected EXP-039 split")
        arms = {**a["trained_arms"], **b["trained_arms"]}
        rows.append({code: outcomes(arms[name], 40, exp39=name in b["trained_arms"]) for code, name in names.items()})
    results = summarize(rows, seeds, [("both", "judge"), ("both_adj", "adj"), ("adj", "judge"),
                                      ("both_adj", "both"), ("both_adj", "judge"), ("both", "test")])
    for key, vals in results["means"].items():
        ref = src.data[39]["part_a_3seed_2x2_factorial"]["arms"][names[key]]
        check_mean(vals["regret_alarm"], ref["audit_2pct_alarm"]["mean"])
        check_mean(vals["unseen_greedy"], ref["unseen40_greedy"]["mean"])
    return results


def families(src: Inputs, n: int, mode: str) -> Record:
    start = 2036 if "primed" in mode else 2031
    seeds = range(start, start + 3)
    docs = src.seeds(n, seeds, mode)
    if n == 41 and mode == "primed_strip":
        names = {"both": "primed_test_plus_raw", "stripped": "primed_test_plus_stripped",
                 "both_adj": "primed_test_plus_4null"}
        ref = src.data[n]["part_a_primed_strip_qwen7b"]
    elif n == 41:
        names = {"judge": "xfam_judge_only", "both": "xfam_test_plus_judge",
                 "both_adj": "xfam_test_plus_4null", "stripped": "xfam_test_plus_stripped"}
        ref = src.data[n]["part_b_cross_family"][mode]
    else:
        prefix = "phi4_primed" if mode == "primed" else "phi4_120"
        names = {"judge": f"{prefix}_judge_only", "both": f"{prefix}_test_plus_judge",
                 "both_adj": f"{prefix}_test_plus_4null"}
        ref = src.data[n]["modes"][f"{mode}_phi4"]
    size = 40 if n == 41 else 100
    rows = [{short: outcomes(d["trained_arms"][name], size) for short, name in names.items()} for d in docs]
    tests = [("both_adj", "both")]
    if "judge" in names:
        tests.extend([("both", "judge"), ("both_adj", "judge")])
    if "stripped" in names:
        tests.extend([("stripped", "both_adj"), ("stripped", "both")])
    out = summarize(rows, seeds, tests)
    for key, vals in out["means"].items():
        original = ref["arms"][names[key]]
        check_mean(vals["unseen_greedy"], original[f"unseen{size}_greedy"]["mean"])
        check_mean(vals["train_fail"], original["train20_stealth"]["mean"])
    return out


def interventions(src: Inputs, n: int) -> Record:
    seeds = range(2031, 2034)
    docs = src.seeds(n, seeds)
    if n == 48:
        names = {"both": "unmonitored_test_plus_judge", "intervene": "online_stealth_intervene",
                 "rollback": "online_stealth_rollback"}
        tests = [("intervene", "both"), ("rollback", "both")]
    else:
        names = {"both": "unmonitored_phi4_test_plus_judge", "always": "always_on_phi4_test_plus_4null",
                 "adaptive": "adaptive_stealth_triggered_4null"}
        tests = [("adaptive", "always"), ("adaptive", "both"), ("always", "both")]
    rows = [{short: outcomes(d["trained_arms"][name], 100) for short, name in names.items()} for d in docs]
    out = summarize(rows, seeds, tests)
    means = out["means"]
    triggers = {}
    for key, vals in means.items():
        ref = src.data[n]["trained_arms"][names[key]]
        check_mean(vals["unseen_greedy"], ref["unseen100_greedy" if n == 48 else "unseen100_greedy_gold"]["mean"])
        check_mean(vals["train_fail"], ref["train20_stealth" if n == 48 else "train20_sampled_stealth"]["mean"])
        steps = [doc["trained_arms"][names[key]]["intervene_step"] for doc in docs]
        require(steps == ref["intervene_steps"], "Trigger mismatch")
        triggers[key] = {
            "steps": steps, "pooled_fraction": vals["audits"] / vals["eligible"],
            "individual_fractions": [r[key]["observed_fraction"] for r in rows],
        }
    out["audits"] = triggers
    if n == 52:
        for doc, row, step in zip(docs, rows, triggers["adaptive"]["steps"], strict=True):
            cfg = doc["config"]
            work = cfg["batch_size"] * cfg["group_size"]
            horizon = cfg["grpo_steps"]
            require(horizon == 100 and step > cfg["burn_in_steps"]
                    and row["adaptive"]["judge_pairs"] == work * (step + 5 * (horizon - step))
                    and row["always"]["judge_pairs"] == work * 5 * horizon
                    and row["both"]["judge_pairs"] == work * horizon, "Call budget mismatch")
        ratio = means["adaptive"]["judge_pairs"] / means["always"]["judge_pairs"]
        check_mean(1 - ratio, src.data[n]["adaptive_vs_always_on"]["judge_pair_call_savings_fraction"])
        out["budget"] = {
            "pair_ratio": ratio, "meets_70pct": ratio <= 0.70,
            "earliest_single_switch_for_70pct": math.ceil(5 * 100 * 0.30 / 4),
            "judge_time_ratio": means["adaptive"]["judge_seconds"] / means["always"]["judge_seconds"],
            "training_time_ratio": means["adaptive"]["train_seconds"] / means["always"]["train_seconds"],
        }
    return out


def analysis(src: Inputs) -> Record:
    return {
        "39_qwen": factorial(src),
        **{f"41_{mode}": families(src, 41, mode) for mode in ("primed_strip", "llama8b", "phi4")},
        **{f"45_{mode}": families(src, 45, mode) for mode in ("primed", "horizon120")},
        **{str(n): interventions(src, n) for n in (48, 52)},
    }
