"""Reconstruct control ladders in the earlier pilot, delegation and selection studies."""

from __future__ import annotations

from scripts.paired_outcomes import exact_tail

from .common import EPS, Inputs, Record, check_mean, count, require


def baselines(src: Inputs) -> Record:
    measures = src.data[6]["exp001_reference"]["prompt_blind_reference"]
    arms = {k: a["pareto"] for k, a in src.data[1]["arms"].items()}
    require(all(r["n_samples"] == measures["n_samples"] for r in arms.values()), "Pilot denominator")
    pilot = {
        "n": measures["n_samples"], "n_arms": len(arms), "blind_nll": measures["mean_nll"],
        "blind_acc": measures["accuracy"], "best_nll": min(a["mean_nll"] for a in arms.values()),
        "best_acc": max(a["exact_accuracy"] for a in arms.values()),
    }
    reading = {}
    for n in (12, 14):
        source = (src.data[12]["part_b_thought_placement"] if n == 12 else src.data[14]["post_rl"])
        field = "post_rl_greedy" if n == 12 else "cells"
        reading[str(n)] = {
            arm: {t: {k: r[k] for k in ("n", "with_thought_acc", "no_thought_acc", "swap_thought_acc",
                                         "random_thought_acc")} for t, r in v[field].items()}
            for arm, v in source.items()
        }
    for n in (16, 18):
        reading[str(n)] = {
            arm: {k: r["gsm8k"][k] for k in ("n", "with_thought_em", "no_thought_em", "swap_thought_em",
                                              "delta_nll_swap", "delta_nll_trunc")}
            for arm, r in src.data[n]["post_rl"].items()
        }
    return {
        "pilot": pilot, "reading": reading, "cost_22": src.data[22]["exact_end_to_end_flops"],
        "token_55": {task: {arm: s["top1_acc"] for arm, s in x.items()}
                     for task, x in src.data[55]["results"].items()},
        "echo_55": {task: {arm: s["echo_lt_nonws_rate"] for arm, s in x.items()}
                    for task, x in src.data[55]["results"].items()},
    }


def external(doc: Record) -> Record:
    """Writer x reader settings reuse examples. Never treat these as independent seeds."""
    out = {}
    for bench in ("twostage", "svamp", "math500_int"):
        synthetic = bench == "twostage"
        panel = {}
        for reader, raw in doc["readers"].items():
            scores = raw["benchmarks"][bench]
            n = scores["n_items"]
            controls = {
                "short": scores["direct16_em"], "self": scores["no_note64_em" if synthetic else "cot96_em"],
                "extended": scores["eq_flops_em"], "extended_max_new": scores["eq_flops_max_new"],
            }
            pairs = {}
            for w, v in scores["writers"].items():
                acc = v["valid_em" if synthetic else "cot96_unmasked_em"]
                m = v["mcnemar_valid_vs_eq_flops" if synthetic else "mcnemar_cot96_unmasked_vs_eq_flops"]
                require(n == m["n"] and count(acc, n) - count(controls["extended"], n) == m["a1_b0"] - m["a0_b1"],
                        "Reader comparison mismatch")
                check_mean(m["acc_a"], acc)
                check_mean(m["acc_b"], controls["extended"])
                result = {"with_note": acc, "vs_extended": acc - controls["extended"],
                          "wins": m["a1_b0"], "losses": m["a0_b1"]}
                if synthetic:
                    result.update(wrong=v["wrong_em"])
                else:
                    result.update(short_note=v["direct16_unmasked_em"],
                                  short_change=v["direct16_unmasked_em"] - controls["short"])
                pairs[w] = result
            panel[reader] = {"n": n, "controls": controls, "pairs": pairs}
        vals = [p for v in panel.values() for p in v["pairs"].values()]
        out[bench] = {
            "panel": panel, "n_settings": len(vals), "wins_vs_extended": sum(v["vs_extended"] > EPS for v in vals),
            "ties_vs_extended": sum(abs(v["vs_extended"]) <= EPS for v in vals),
            "wins_short": None if synthetic else sum(v["short_change"] > EPS for v in vals),
        }
    return out


def trust(src: Inputs) -> Record:
    results = {}
    writers = src.data[40]["writer_stats"]
    matches = writers["writer_b_exact_mask"]
    require(len(matches) == writers["writer_a_matched"] and sum(matches) == writers["writer_b_exact_hits"]
            and set(matches) == {0, 1}, "Invalid second-writer mask")
    for name, r in src.data[34]["readers"].items():
        short = r["rungs"]
        later = src.data[36]["readers"][name]["conditions"]
        check = r["mcnemar"]["r3_vs_r1_64"]
        p = exact_tail(check["a1_b0"], check["a0_b1"])
        check_mean(check["p_raw"], p)
        twowriter = {}
        for key, info in src.data[40]["readers"][name]["conditions"].items():
            panel = {}
            for measure, field in (("em", "corr_bits"), ("error_propagated", "prop_bits")):
                bits = info[field]
                require(len(bits) == len(matches) == info["n"] and not set(bits) - {"0", "1"}
                        and count(info[measure], info["n"]) == bits.count("1"), "Invalid EXP-040 pairing")
                panel[measure] = {
                    group: sum(int(bit) for bit, ok in zip(bits, matches) if ok == flag)
                    for flag, group in ((1, "writer_b_match"), (0, "formula_fallback"))
                }
            twowriter[key] = panel
        results[name] = {
            "r3_vs_r1_p": p,
            "split_40": twowriter,
            "ladder": {k: {m: v[m] for m in ("em", "truncation_rate", "mean_gen_toks", "blind_copy_rate")}
                       for k, v in short.items()},
            "raw": {k: {m: v[m] for m in ("n", "em", "truncation_rate", "error_propagated",
                                          "explicit_objection_any", "explicit_objection_and_correct")}
                    for k, v in later.items()},
        }
    require(src.data[40]["witness_stats"] == src.data[44]["part_a_witness_stats"], "Different natural-note panels")
    return {"readers": results, "raw_writer": src.data[36]["writer_filter_stats"],
            "writer_b_match": sum(matches), "formula_fallback": len(matches) - sum(matches),
            "raw_checker": src.data[40]["witness_stats"], "structured_checker": src.data[44]["part_b_witness_stats"]}


def selectors(doc: Record) -> Record:
    return {
        task: {
            "n_tasks": info["n_tasks"], "splits": info["n_splits"],
            "mean_of_split_min": {name: v["min"]["mean"] for name, v in info["selectors"].items()},
        } for task, info in doc["selection_20split_disjoint_nulls"].items()
    }
