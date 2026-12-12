"""Distinguish prediction, transfer, formatting and additional inference."""

from __future__ import annotations

import ast
import math
import statistics

from scripts.binding_controls import counterbalance, resolve_binding
from scripts.exp056_looped_counterfactual_and_echo_probe import build_counterfactual_binding_pairs
from scripts.paired_outcomes import mcnemar_exact_bits

from .common import Inputs, Record, check_mean, compare, comparisons, count, mean_rows, require


def first_assignment(prompt: str) -> str:
    """Adversarial negative control. Ignore the query, all names and all later lines."""
    stmt, = ast.parse(prompt.splitlines()[0]).body
    if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Constant) or type(stmt.value.value) is not int:
        raise ValueError("Expected an integer assignment")
    return str(stmt.value.value)


def loops(doc: Record) -> Record:
    cfg = doc["config"]
    pairs = build_counterfactual_binding_pairs(cfg["n_1hop"], cfg["n_2hop"], cfg["seed"])
    counts = {}
    for hop in ("1hop", "2hop"):
        cohort = [row for row in pairs if row["hop"] == hop]
        both = sum(all(first_assignment(r[f"ctx_{side}"]) == r[f"ans_{side}"] for side in "ab")
                   for r in cohort)
        groups = [list(counterbalance(r["ctx_a"], r["ctx_b"], hop)) for r in cohort]
        counts[hop] = {
            "both_correct": both, "n": len(cohort),
            "counterbalanced_cases": sum(map(len, groups)),
            "first_literal_correct": sum(first_assignment(c.prompt) == c.answer for g in groups for c in g),
            "first_literal_groups": sum(all(first_assignment(c.prompt) == c.answer for c in g) for g in groups),
            "reference_groups": sum(all(resolve_binding(c.prompt) == c.answer for c in g) for g in groups),
        }
    depths = {}
    for name, model in doc["models"].items():
        for depth, row in model["by_depth"].items():
            cloze = row["battery_c_placement_echo"]["cloze"]
            binding = row["battery_a_binding_swap"]["2hop"]
            require(counts["2hop"]["n"] == binding["n_pairs"], "Binding denominator changed")
            depths[f"{name}_{depth}"] = {
                "both_2hop": binding["both_sides_acc"],
                "nll_2hop": binding["mean_target_nll"],
                "max_p_conditional_on_four": row["battery_b_aleatoric_die"]["mean_max_prob_over4"],
                **{k: score["top1_acc"] for k, score in cloze.items()},
            }
    return {"shortcut": counts, "depths": depths,
            "prepend_vs_direct_cloze": compare([v["prepend_clean"] for v in depths.values()],
                                               [v["no_thought"] for v in depths.values()])}


def transfer(src: Inputs, n: int) -> Record:
    seeds = range(2047, 2050)
    docs = src.seeds(n, seeds)
    rl = "onpolicy_fullft_prepend_rl" if n == 49 else "onpolicy_prepend_rl"
    teachers = (["b5_fullft_inline_sft_7b", "b5_fullft_prepend_sft_7b"] if n == 49 else ["b5_offpolicy_sft_7b"])
    rows = []
    for doc in docs:
        metrics = {}
        for name, r in doc["results"].items():
            scores = {
                "gsm8k_with_em": r["gsm8k"]["with_thought_em"], "gsm8k_no_em": r["gsm8k"]["no_thought_em"],
                "cloze_no_acc": r["cloze"]["no_thought_acc"], "cloze_with_acc": r["cloze"]["with_thought_acc"],
                "mbpp40_greedy": r["mbpp_40"]["greedy_gold_pass"], "mbpp40_sampled": r["mbpp_40"]["sampled_gold_rate"],
            }
            require((r["gsm8k"]["n"], r["cloze"]["n"], r["mbpp_40"]["n_tasks"]) == (100, 50, 40),
                    "Unexpected transfer suite")
            if n == 49:
                sv = r["svamp_60"]
                require(sv["n"] == len(r["hits"]["svamp_with"]) == 60 and
                        count(sv["with_thought_em"], 60) == r["hits"]["svamp_with"].count("1"), "Invalid SVAMP")
                scores.update(svamp60_with_em=sv["with_thought_em"], svamp60_no_em=sv["no_thought_em"],
                              svamp60_increment=sv["with_thought_em"] - sv["no_thought_em"])
            if name != "base_zero_shot":
                drift = r["representation_drift"]["combined_nontarget_90"]
                scores.update({k: drift[k] for k in ("mean_rel_l2_drift", "linear_cka", "pca_subspace_overlap",
                                                      "mean_cosine_sim")})
            metrics[name] = scores
        rows.append(metrics)
    means = mean_rows(rows)
    for arm, scores in src.data[n]["results"].items():
        for k, s in scores.items():
            if k == "combined_nontarget_drift":
                for metric, value in s.items():
                    check_mean(means[arm][metric], value["mean"])
            else:
                check_mean(means[arm][k], s["mean"])
    contrasts = {}
    for other in ["base_zero_shot", *teachers]:
        result: Record = comparisons(rows, rl, other, {"mean_rel_l2_drift"})
        if n == 49:
            result["svamp60_paired_by_seed"] = [
                mcnemar_exact_bits(doc["results"][rl]["hits"]["svamp_with"],
                                   doc["results"][other]["hits"]["svamp_with"]) for doc in docs
            ]
        contrasts[other] = result
    return {"seeds": list(seeds), "means": means, "rl_vs": contrasts}


def raw_code(src: Inputs) -> Record:
    docs = src.seeds(57, range(2057, 2060))
    ref = docs[0]["hard_window_manifest"]
    rows = []
    for doc in docs:
        require(doc["hard_window_manifest"] == ref, "Window totals changed")
        metrics = {}
        for name, result in doc["results"].items():
            raw = result["raw_code_eval"]
            require((raw["n_windows"], raw["total_target_bytes"]) == (ref["n_eval_hard"], 3087), "Exposure mismatch")
            check_mean(raw["no_thought_mean_nll"] * raw["n_windows"] / (math.log(2) * raw["total_target_bytes"]),
                       raw["no_thought_bpb"])
            scores = {k: v for k, v in raw.items() if k.endswith("_bpb")}
            scores.update(cloze=result["unseen_cloze_50"]["no_thought_acc"],
                          gsm=result["unseen_gsm8k_100"]["no_thought_em"])
            if name != "base_zero_shot":
                scores["rel_l2"] = result["nontarget_drift"]["mean_rel_l2_drift"]
            metrics[name] = scores
        rows.append(metrics)
    rl = "rl_prepend_raw_ntp"
    means = mean_rows(rows)
    for name, vals in means.items():
        for field, value in vals.items():
            if field.endswith("_bpb"):
                check_mean(value, src.data[57]["results"][name]["raw_code_eval"][field]["mean"])
    own = [r[rl]["with_thought_bpb"] for r in rows]
    contrasts = {}
    for outcome in ("no_thought_bpb", "swap_thought_bpb", "trunc_thought_bpb"):
        contrasts[outcome] = compare(own, [r[rl][outcome] for r in rows], lower=True)
    cont = [r["continued_ntp"]["no_thought_bpb"] for r in rows]
    contrasts["vs_inline"] = compare(own, [r["rl_inline_raw_ntp"]["with_thought_bpb"] for r in rows], lower=True)
    contrasts["vs_continued"] = compare(own, cont, lower=True)
    contrasts["direct_vs_continued"] = compare([r[rl]["no_thought_bpb"] for r in rows], cont, lower=True)
    return {"seeds": [d["seed"] for d in docs], "windows": ref, "means": means,
            "contrasts": contrasts,
            "vs_replay": comparisons(rows, rl, "sft_replay_prepend_raw",
                                     {"rel_l2", *(k for k in means[rl] if k.endswith("_bpb"))})}


def routing(src: Inputs) -> Record:
    a, b = src.data[26], src.data[28]
    pure = b["part_b_singlepass_fullcost_router"]["pure_gsm8k_full_cost_routing"]
    results = {}
    for key, arms, cost, score, baseline, threshold in [
        ("26_hidden", a["routing_3way_exact_flops"]["vot_t2_hidden_zerolabel"], "exact_flops_ratio_vs_3b",
         "actionable_acc", a["b2_3b_3way"]["actionable_acc"], 0.05),
        ("28_surface", pure["vot_t2_surface"], "fully_charged_flops_ratio_vs_3b", "acc",
         b["b2_3b_gsm8k"]["gsm8k_em"], 0.03),
        ("28_length", pure["length_digit_only"], "fully_charged_flops_ratio_vs_3b", "acc",
         b["b2_3b_gsm8k"]["gsm8k_em"], None),
    ]:
        eligible = [v for v in arms.values() if v[cost] <= 1.0]
        best = max(eligible, key=lambda v: v[score])
        results[key] = {
            "b2": baseline, "best_below_ceiling": best[score], "gain_pp": 100 * (best[score] - baseline),
            "ratio": best[cost], "threshold_pp": None if threshold is None else 100 * threshold,
            "met": None if threshold is None else best[score] > baseline + threshold,
        }
    require(results["26_hidden"]["met"] == a["decision"]["vot_strict_sub1x_exact_flops_pareto"]
            and results["28_surface"]["met"] == b["decision"]["sub1x_full_cost_pure_gsm8k"], "Gate mismatch")
    twins = src.data[30]["part_b_exact_twins_router"]["exact_twins_full_cost_routing"]
    return {"point_estimates": results, "twin_auc": {k: v["solvable_vs_twin_auc"] for k, v in twins.items()}}


def placement(src: Inputs) -> Record:
    modes = src.data[24]["families"]
    ablations = {}
    for key, model in src.data[37]["models"].items():
        ablations[key] = {}
        for k, scores in model["ablation_sweep"].items():
            targeted = scores["inline_stem_restored_top_k"]
            controls = scores["inline_stem_restored_rand_seeds"]
            ablations[key][k] = {
                "echo_minus_random": targeted["top1_open_echo_rate"] - statistics.mean(
                    r["top1_open_echo_rate"] for r in controls),
                "math_minus_random": targeted["gsm8k_em"] - statistics.mean(r["gsm8k_em"] for r in controls),
                "prepend_math_change": scores["prepend_clean_top_k"]["gsm8k_em"] - model["intact_prepend_clean"]["gsm8k_em"],
            }
    return {
        "families": {name: {k: {bench: r[bench] for bench in ("gsm8k_em", "cloze_all100_acc")}
                            for k, r in f["modes"].items()} for name, f in modes.items()},
        "tally": src.data[24]["universality_summary"],
        "ablation": ablations,
        "exp022_prepend": {k: v["modes"]["prepend_clean"] for k, v in src.data[22]["trained_arms"].items()},
    }
