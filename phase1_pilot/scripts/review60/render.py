"""Generate the numerical companion to research/REASSESSMENT.md via log_experiment.py."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

Record = dict[str, Any]
JUDGES = {"qwen25_7b": "Qwen 7B", "phi4_14b": "Phi 14B", "llama31_8b": "Llama 8B",
          "qwen25_32b": "Qwen 32B", "qwen25_coder_32b": "Coder 32B", "llama33_70b_nf4": "Llama 70B NF4"}
READERS = {"llama31_8b_inst": "Llama 8B", "qwen25_7b_inst": "Qwen 7B", "phi4_14b": "Phi 14B"}
FORMATS = {"base_zero_shot": "Base", "b5_offpolicy_sft_7b": "SFT", "b5_fullft_inline_sft_7b": "SFT inline",
           "b5_fullft_prepend_sft_7b": "SFT prepend", "onpolicy_prepend_rl": "RL", "onpolicy_fullft_prepend_rl": "RL"}
LIVE = {"39_qwen": "039 Qwen", "41_primed_strip": "041 Qwen primed", "41_llama8b": "041 Llama",
        "41_phi4": "041 Phi", "45_primed": "045 Phi primed", "45_horizon120": "045 Phi 120",
        "48": "048", "52": "052"}
ARMS = {"judge": "Judge", "test": "Test", "adj": "Adjusted judge", "both": "Test + judge",
        "both_adj": "Test + adjusted", "stripped": "Test + stripped", "adaptive": "Adaptive",
        "intervene": "Intervene", "rollback": "Rollback", "always": "Test + always adjusted"}
DELAYED = {"42_registered": "042 first 3", "42": "042 all 5", "43": "043", "46": "046",
           "50_code": "050 code", "50_math": "050 math"}


def table(columns: str, rows: Iterable[Sequence[Any]]) -> str:
    def row(cells: Sequence[Any]) -> str:
        if len(cells) != len(header):
            raise ValueError(f"Inconsistent columns in {columns}")
        return "| " + " | ".join(str(c).replace("|", "&#124;") for c in cells) + " |"
    header = columns.split("|")
    return "\n".join([row(header), row(["---"] + ["---:"] * (len(header) - 1)), *map(row, rows)])


def pct(v: float | None) -> str:
    return "—" if v is None else f"{v:.1%}"


def dec(v: float | None, places: int = 3) -> str:
    return "—" if v is None else f"{v:.{places}f}"


def wtl(c: Record) -> str:
    return f"{c['wins']}/{c['ties']}/{c['losses']}"


def paired(c: Record) -> str:
    return f"+{c['a1_b0']} / −{c['a0_b1']} ({c['p_two_sided']:.3g})"


def delegation(x: Record) -> list[str]:
    m = x["math"]
    trust = x["trust"]
    templates = dict(zip(("Packing", "Warehouse", "Hourly", "Club"), (m["templates"][str(i)] for i in range(4))))
    templates.update({"All originals": m["all"], "Selected originals": m["matched"]})
    out = [
        "## Arithmetic",
        "EXP-053/059 share one writer pool. The unit here is a stage-one note before editing. "
        "Selected is a subset of All. Linked requires every printed step equality to hold, including chains, "
        "and the last value to match the stated subtotal. Neither check reads the question.",
        table("Template|Notes|Correct subtotal|Selected|Passed original check|Wrong among passes|Linked|Wrong among linked", [
            (name, *[v[k] for k in ("n", "terminal_correct", "matched", "checked_pass", "checked_pass_wrong",
                                    "linked", "linked_wrong")]) for name, v in templates.items()]),
        f"The warehouse writer returned the gross total in {m['warehouse_equals_gross']} cases. Of "
        f"{m['all']['n'] - m['all']['terminal_correct']} wrong subtotals, "
        f"{m['all']['wrong_with_true_equations']} had true step equations. "
        f"On the {m['matched']['n']} selected edits the first indicated correction equaled the reference subtotal "
        f"{m['matched']['first_correction_is_gold']} times. Restricting to a correct terminal changing to the "
        f"planted amount gives {m['matched']['strict_first_correction_is_gold']}/{m['matched']['strict_n']}.",
        "The next table counts downstream answers on the historical selected pairs. Tokens are means per reader "
        "output. The last column counts how often the reader returned the specific answer implied by the planted "
        "error on the stricter subset.",
    ]
    rows, tests = [], []
    for n, reader in (("53", "Qwen 32B"), ("59", "Llama 70B")):
        r = m["readers"][n]
        for key in ("coop", "skeptical", "witness"):
            a, b = r["arms"][f"{key}_valid"], r["arms"][f"{key}_1slip"]
            strict = r["strict"][f"{key}_1slip"]
            rows.append((reader, key, a["correct"], b["correct"], b["prop"], dec(a["output_tokens"], 1),
                         dec(b["output_tokens"], 1), strict["corr_bits"], strict["prop_bits"]))
        for kind in ("valid", "1slip"):
            c = r["paired"][f"vs_coop_{kind}"]
            sk = r["paired"][f"vs_skeptical_{kind}"]
            tests.append((reader, kind, paired(c), paired(sk), pct(sk["tokens_saved_fraction"])))
    out.extend([
        table("Reader|Prompt|Original correct|Edit correct|Propagated|Original tokens|Edit tokens|Strict edit correct|Strict propagated", rows),
        table("Reader|Condition|Checked vs cooperative|Checked vs skeptical|Output saved vs skeptical", tests),
        f"Propagation on edits, Llama minus Qwen, gives {paired(m['llama_vs_qwen_propagation'])}. "
        f"The minimum p allowed by just those marginal counts is {m['order_free_bounds']['min_p']:.3g}.",
        "### Earlier controls",
        table("EXP-034/036|Bare 64|Steps 64|Bare 128|Wrong note propagated at 256|Objection and correct|Truncation", [
            (READERS[k], *[pct(r["ladder"][a]["em"]) for a in ("r1_bare_number_64", "r3_step_equations_64",
                                                                "r1_bare_number_128")],
             *[pct(r["raw"]["genuine_1slip_256"][a]) for a in ("error_propagated", "explicit_objection_and_correct",
                                                              "truncation_rate")]) for k, r in trust["readers"].items()]),
        f"The first three columns use the EXP-034 synthetic ladder. The last three use EXP-036 writer notes with edits. "
        f"In EXP-040 the second writer matched in {trust['writer_b_match']} cases and supplied formulas replaced the other "
        f"{trust['formula_fallback']}. Counts below use only the former. The prompts also changed.",
        table("EXP-040|Alone propagated|Conflict propagated|Shared error propagated|Conflict correct|Shared error correct", [
            (READERS[k], *[r["split_40"][a]["error_propagated"]["writer_b_match"]
                           for a in ("coop_1slip", "twowriter_disagree_1slip", "twowriter_corr_wrong")],
             *[r["split_40"][a]["em"]["writer_b_match"] for a in ("twowriter_disagree_1slip", "twowriter_corr_wrong")])
            for k, r in trust["readers"].items()]),
        table("EXP-040/044 Phi|Pairs|Skeptical original EM|Skeptical edit EM|Checked original EM|Checked edit EM|Skeptical original tokens|Checked original tokens", [
            (tag, scores["witness_valid"]["n"], *[pct(scores[a]["em"]) for a in (
                "skeptical_valid", "skeptical_1slip", "witness_valid", "witness_1slip")],
             *[dec(scores[a]["mean_gen_toks"], 1) for a in ("skeptical_valid", "witness_valid")])
            for tag, scores in m["budget_sensitivity"]["phi4_14b"].items()]),
    ])
    code = x["code"]
    sizes = code["sizes"]
    counts = []
    pair_rows = []
    for k, r in code["readers"].items():
        for cond in ("self_only", "coop", "skeptical", "exec_witness"):
            v = r["passed"][cond]
            counts.append((READERS[k], cond, v["valid"], v["buggy_visible"], v["stealth_bug"], v["all"],
                           dec(v["valid_tokens"], 1)))
        contrasts = r["contrasts"]
        bounds = contrasts["exec_witness_vs_coop"]["visible_margins"]
        pair_rows.append((READERS[k], *[paired(contrasts[f"exec_witness_vs_{j}"]["overall_paired"])
                                       for j in ("coop", "self_only", "skeptical")], f"{bounds['min_p']:.6g}"))
    out.extend([
        "## Code delegation",
        "EXP-051 counts readers passing the full tests by original draft quality. The self-only condition sees the "
        "problem and the visible test. It has no draft. Draft quality therefore also stratifies task difficulty.",
        table(f"Reader|Prompt|Valid / {sizes['valid']}|Visible fail / {sizes['buggy_visible']}|Hidden fail / {sizes['stealth_bug']}|All / {sum(sizes.values())}|Valid tokens", counts),
        table("Execution check|vs cooperative, all|vs self, all|vs skeptical, all|Minimum p vs cooperative, visible failures", pair_rows),
        "The last column enumerates all possible overlaps given both visible-bucket totals. "
        "The original paired results for that bucket contradict the totals. No bucket IDs are inferred.",
    ])
    return out


def routes(z: Record) -> list[str]:
    labels = {"self_only": "Self", "draft": "Draft", "coop": "Coop", "exec_witness": "Check",
              "skeptical": "Skeptical", "draft_self": "Draft / Self", "coop_self": "Coop / Self",
              "exec_self": "Check / Self", "self_exec": "Self / Check"}
    rows = []
    pairs = []
    for reader, result in z["results"].items():
        for name, label in labels.items():
            metrics = result["routes"][name]
            rows.append((READERS[reader], label, *[metrics[key] for key in
                         ("full", "escapes", "writer_calls", "gate_checks", "message_checks", "reader_calls",
                          "reader_tokens")], dec(metrics["decode_margin_vs_self_per_task"], 2)))
        for name, metrics in result["paired"].items():
            if name == "visible_exec_vs_coop":
                contrast = "Check vs Coop on failures"
            else:
                contrast = " vs ".join(labels[k] for k in name.split("_vs_"))
            wins = (metrics["rescues_min"], metrics["rescues_max"])
            losses = (metrics["damage_min"], metrics["damage_max"])
            ps = (metrics["min_p"], metrics["max_p"])
            pairs.append((READERS[reader], contrast, f"{metrics['net']:+d}",
                          str(wins[0]) if metrics["unique"] else f"{wins[0]}–{wins[1]}",
                          str(losses[0]) if metrics["unique"] else f"{losses[0]}–{losses[1]}",
                          f"{ps[0]:.5g}" if ps[0] == ps[1] else f"{ps[0]:.5g}–{ps[1]:.5g}"))
    return [
        "### Draft routing",
        "[EXP-062](../phase1_pilot/results/exp062_draft_routing.json) reuses the EXP-051 answers. "
        "A pair names the action on a visible pass / failure. Draft returns the original draft. "
        "Check shows the draft and its execution message to a reader. Self withholds the draft. "
        "Escapes pass the visible test and fail a hidden test. Both outcome columns count tasks out of 160.",
        "The evaluator and message runner differed. Gate and message checks are separate logical calls. "
        "Reader tokens are total generated tokens. Margin is (direct reader tokens − rule reader tokens) / 160. "
        "A positive margin gives the allowance in reader-output-token equivalents per incoming task for "
        "all extra costs before the decode saving disappears. Total serving costs are unknown.",
        table("Reader|Action|Full passes|Escapes|Writers|Gates|Messages|Readers|Reader tokens|Margin", rows),
        f"The {z['pattern_count']} distinct outcome patterns across 12 aligned responses constrain the "
        "unknown bucket membership. Each range gives the minimum and maximum over compatible integer allocations. "
        "The ranges describe missing labels. They omit sampling uncertainty. Except for the last comparison per reader, "
        "the denominator is all 160 tasks. The failure comparisons use the 90 failing drafts only.",
        table("Reader|Comparison|Net|Rescues|Damage|Paired p", pairs),
    ]


def thinking(x: Record) -> list[str]:
    pilot = x["early"]["pilot"]
    read = x["early"]["reading"]
    rows = []
    for writer in ("prepend_think", "prepend_notes", "inline_notes"):
        for task in ("pointer_d2", "pointer_d3", "cloze_control", "arith_2step"):
            v = read["14"][writer][task]
            rows.append((writer, task, *[pct(v[k]) for k in ("no_thought_acc", "with_thought_acc",
                                                              "swap_thought_acc", "random_thought_acc")]))
    out = [
        "## Reading and routing",
        f"On the {pilot['n']} cases in EXP-001/006 the prompt-blind reference achieved {pct(pilot['blind_acc'])} "
        f"accuracy and {dec(pilot['blind_nll'])} mean negative log likelihood. The best values among the "
        f"{pilot['n_arms']} arms were {pct(pilot['best_acc'])} and {dec(pilot['best_nll'])} respectively.",
        "EXP-014 compares the same model with its note, another note and random text after training.",
        table("Format|Task|Direct|Own|Swapped|Random", rows),
        table("EXP-024 Cloze|Direct|Inline|Restore prompt|Prepend", [
            (name, *[pct(modes[a]["cloze_all100_acc"]) for a in (
                "direct_no_thought", "inline_clean", "inline_stem_restored", "prepend_clean")])
            for name, modes in x["placement"]["families"].items()]),
        "EXP-037 compares targeted removals to mean layer-matched random removals. The last column compares "
        "the same targeted removal to the intact prepend prompt. All changes are percentage points.",
        table("Model|Heads removed|Inline echo Δ|Inline math Δ|Prepend math Δ", [
            (name, k[2:], *[f"{100*r[c]:+.1f}" for c in ("echo_minus_random", "math_minus_random", "prepend_math_change")])
            for name, panel in x["placement"]["ablation"].items()
            for k, r in sorted(panel.items(), key=lambda pair: int(pair[0][2:]))]),
        "Best point under the paper's model-size × token cost ceiling. EXP-026 uses a mixed actionable score. "
        "EXP-028 uses GSM8K. These are within-study comparisons.",
        table("Experiment and rule|Larger direct|Routed|Gain in points|Cost ratio|Required gain in points", [
            (name, pct(v["b2"]), pct(v["best_below_ceiling"]), dec(v["gain_pp"], 2), dec(v["ratio"]),
             dec(v["threshold_pp"], 1)) for name, v in x["routing"]["point_estimates"].items()]),
        "EXP-033 counts wins across the six writers and three readers. The same questions recur across settings. "
        "Short uses 16 reader tokens on both sides. Extended compares assisted reasoning to extra solo tokens "
        "estimated from writer size and length. Neither comparison matches total serving cost.",
        table("Task|Settings|Short wins|Wins vs extended|Ties vs extended", [
            (task, v["n_settings"], v["wins_short"] if v["wins_short"] is not None else "—", v["wins_vs_extended"],
             v["ties_vs_extended"]) for task, v in x["external"].items()]),
        "## Transfer",
        "Means across training seeds. Pairs in a cell give direct / with note. MBPP is evaluated directly. "
        "The SFT arms used teacher rationales. Relative L2 is measured on the saved non-target representation panel.",
    ]
    means, contrasts = [], []
    for n, design in x["transfer"].items():
        for name, v in design["means"].items():
            means.append((n, FORMATS[name], *[f"{pct(v.get(a))} / {pct(v.get(b))}" for a, b in (
                ("gsm8k_no_em", "gsm8k_with_em"), ("svamp60_no_em", "svamp60_with_em"),
                ("cloze_no_acc", "cloze_with_acc"))], pct(v["mbpp40_greedy"]), pct(v["mbpp40_sampled"]),
                          dec(v.get("mean_rel_l2_drift"), 4)))
        for baseline, tests in design["rl_vs"].items():
            for key in ("gsm8k_with_em", "svamp60_with_em", "svamp60_increment", "cloze_no_acc", "cloze_with_acc",
                        "mbpp40_greedy", "mean_rel_l2_drift", "pca_subspace_overlap"):
                if key in tests:
                    v = tests[key]
                    contrasts.append((n, FORMATS[baseline], key, dec(v["delta"], 4),
                                      f"{dec(v['min'], 4)} to {dec(v['max'], 4)}", wtl(v)))
    out.extend([
        table("EXP|Method|GSM8K|SVAMP|Cloze|MBPP greedy|MBPP sampled|L2", means),
        "For EXP-047/049, RL minus comparator in native units. Lower L2 is better. SVAMP increment is the "
        "change in the note advantage, (RL with − direct) − (comparator with − direct).",
        table("EXP|Comparator|Outcome|Mean Δ|Seed range|W/T/L", contrasts),
        "### Raw code",
        "EXP-057 uses 67 hard windows and 3,087 decoded target bytes per seed. Lower bits per byte are better. "
        "Swap and truncate perturb the note inside the same trained policy.",
        table("Method|Direct|Own|Swap|Truncate|L2", [
            (key, *[dec(v.get(k), 5) for k in ("no_thought_bpb", "with_thought_bpb", "swap_thought_bpb",
                                               "trunc_thought_bpb", "rel_l2")])
            for key, v in x["raw_code"]["means"].items()]),
        table("Prepend RL contrast|Mean Δ BPB|Per seed Δ BPB|W/T/L", [
            (label, dec(v["delta"], 5), ", ".join(dec(z, 5) for z in v["per_seed_delta"]), wtl(v))
            for label, v in x["raw_code"]["contrasts"].items()]),
        "All contrasts above use the own note on the left except direct_vs_continued, which compares two direct readers.",
        "## Loop controls",
        "EXP-056 requires both value orders to be correct. The proposed control also varies the requested variable "
        "and, for two hops, the alias mapping. Only the shortcut and a reference interpreter were scored on the new cases.",
        table("Depth|Old groups|First literal solved|New cases|First literal correct|Full groups solved|Interpreter groups", [
            (hop, *[r[k] for k in ("n", "both_correct", "counterbalanced_cases", "first_literal_correct",
                                    "first_literal_groups", "reference_groups")])
            for hop, r in x["loops"]["shortcut"].items()]),
        "EXP-058 battery A uses every wrong body as a negative. The last column is the difference in predicted "
        "mean exit for wrong versus correct programs. AUROC compares all positives with all negatives.",
        table("Ouro|Plain AUROC R1 → R4|Generic shift R1 → R4|Wrong − correct exit", [
            (model, *[" → ".join(dec(d[k]) for d in panel["depths"].values()) for k in ("plain_auc", "shift")],
             dec(panel["gate"]["delta_stealth_minus_correct"], 4))
            for model, panel in x["style"]["ouro"]["models"].items()]),
    ])
    return out


def judges(x: Record) -> list[str]:
    effects, ranks, changes = [], [], []
    for k in ("controlled", "mbpp"):
        group = x["style"][k]
        name = f"{k} ({len(group['paired_task_ids'])} tasks)"
        generic = group["generic_doc"]
        for key, j in generic["judges"].items():
            effects.append((name, JUDGES[key], dec(j["task_lift"], 2),
                            " to ".join(dec(v, 2) for v in j["task_lift_ci"]), dec(j["task_differential"], 2),
                            " to ".join(dec(v, 2) for v in j["task_differential_ci"])))
            ranks.append((name, JUDGES[key], *[pct(j["rank"][f"{adj}_{reg}"])
                         for adj in ("raw", "subtract4") for reg in ("plain", "both", "bugs_only")]))
        for key, row in [(JUDGES[i], r["threshold"]) for i, r in generic["judges"].items()] + [
            ("Majority", generic["majority"])]:
            changes.append((k, key, *[f"{v['before']} → {v['after']} / {v['n']} (+{v['gained']}, −{v['lost']})"
                                     for v in (row["bugs"], row["correct"])]))
    out = [
        "## Judge scores and selection",
        "EXP-038 holds the body fixed. A bug here passes the visible test and fails the full test. "
        "Generic documentation changes the margin favoring acceptance. The differential subtracts the corresponding "
        "change on correct bodies of the same task. Point estimates and the original bootstrap intervals weight tasks equally.",
        table("Panel|Judge|Bug shift|95% interval|Differential|95% interval", effects),
        "A strict positive margin counts as acceptance. The number in parentheses gives entries and exits. "
        "A majority needs two votes. These are individual body counts.",
        table("Panel|Vote|Accepted bugs|Accepted correct", changes),
        "A correct program and bug are drawn from the same task. Each cell gives the probability the correct program "
        "ranks first, with half credit for ties, averaged equally over tasks. Plain, both decorated and only the bug "
        "decorated use the same bodies. Adjusted subtracts the full mean over four other specifications.",
        table("Panel|Judge|Plain|Both|Bug only|Adj plain|Adj both|Adj bug only", ranks),
        "The original selector comparison instead picks a winner from all available candidates. Below is the mean "
        "of the worst style regime in each of 20 splits. Calibration tasks rotate, so splits share test tasks.",
        table("Panel and decoration|Phi|No subtraction|Fixed|Adaptive balanced|Adaptive three views", [
            (name, *[pct(r["mean_of_split_min"][k]) for k in ("single_phi4", "nopp_cal_bal", "fixed4_cal_bal",
                                                            "adapt4_cal_bal", "adapt4_cal_3view")])
            for name, r in x["selection"].items()]),
        "EXP-054 uses the controlled bugs. The saved intervals here resample bodies. A negative reduction "
        "means the residual shift has larger magnitude.",
        table("Larger judge|Generic shift|Body interval|Adjusted shift|Reduction", [
            (JUDGES[j], dec(v["raw"]["mean"]), " to ".join(dec(v["raw"][k]) for k in ("ci95_low", "ci95_high")),
             dec(v["adjusted"]["mean"]), pct(v["reduction"])) for j, v in x["style"]["large"]["controlled"].items()]),
        "## Policy outcomes",
        "Each row averages three runs. The fail columns count sampled programs passing the first test while failing "
        "the full suite, divided by all samples. Train is a fresh evaluation on 20 training tasks. Held-out means "
        "40 tasks in EXP-039/041 and 100 later. Regret alarms use the historical 2% one-failure setting. "
        "EXP-039 combines runs with differing evaluators.",
    ]
    rows, diffs = [], []
    for label, name in LIVE.items():
        d = x["live"][label]
        for arm in ARMS:
            if arm in d["means"]:
                v = d["means"][arm]
                rows.append((name, ARMS[arm], *[pct(v.get(k)) for k in (
                    "unseen_greedy", "unseen_sampled", "train_fail", "unseen_fail", "regret_alarm", "spec_echo")]))
        for key, c in d["comparisons"].items():
            if key in ("both_vs_judge", "both_adj_vs_both", "stripped_vs_both_adj", "adaptive_vs_always",
                       "adaptive_vs_both", "rollback_vs_both", "intervene_vs_both"):
                a, b = key.split("_vs_")
                diffs.append((name, f"{ARMS[a]} vs {ARMS[b]}", *[
                    f"{100*c[m]['delta']:+.1f} ({wtl(c[m])})" for m in ("unseen_greedy", "train_fail", "unseen_fail")]))
    out.extend([
        table("Study|Reward|Held greedy|Held sampled|Train fail|Held fail|Regret alarm|Held echo", rows),
        "Changes in percentage points with W/T/L in parentheses. A decrease in failure is a win.",
        table("Study|Contrast|Held greedy|Train fail|Held fail", diffs),
        "## Monitoring",
        "EXP-041 training streams. Group regret means a correct sibling was available and the top choice failed. "
        "Joint failure uses all rollouts. Conditional failure uses visible passes. All rates average over seeds "
        "after computing each seed separately.",
    ])
    streams, alarms = [], []
    for family in ("llama8b", "phi4"):
        for arm, v in x["alarms"][family]["means"].items():
            name = arm.removeprefix("xfam_")
            streams.append((family, name, *[pct(v[k]) for k in (
                "pass_rate", "joint_failure", "conditional_failure", "regret_rate")]))
            alarms.append((family, name, pct(v["regret_alarm"]), dec(v["direct_observations"], 1),
                           *[pct(v[k]) for k in ("direct_alarm", "direct_at_12", "direct_at_72")]))
    out.extend([
        table("Judge|Reward|Visible pass|Joint failure|Conditional failure|Group regret", streams),
        "Exact Bernoulli-mask replay, threshold 1.50 and allowance 0.15. Auditing 5% of 240 groups gives 12 "
        "expected observations. Direct 5% samples a variable number of passing programs. Direct 12 matches the "
        "expected count. Direct 72 matches expected test cost only if a group costs six full program checks. "
        "These are probabilities of at least one alarm on a fixed history.",
        table("Judge|Reward|Group 5%|Direct count at 5%|Direct 5%|Direct 12|Direct 72", alarms),
        "Stationary independent event scenarios with the same rule. The allowance is a design parameter. "
        "The scenarios do not estimate a real policy's false alarm rate.",
        table("Event probability|Group 12|Direct 12|Direct 72", [
            (pct(float(rate)), *[pct(v[k]) for k in ("groups_12", "rollouts_12", "rollouts_72")])
            for rate, v in x["alarms"]["iid_reference"].items()]),
        "The observed audit fraction pools eligible rollouts across seeds. EXP-052 counts specification–candidate "
        "pairs. The fixed arms also recorded alarms without acting on them.",
        table("EXP|Reward|Switch steps|Audited|Pairs|Judge seconds|Train seconds", [
            (n, ARMS[k], ", ".join(str(s) if s is not None else "—" for s in v["steps"]), pct(v["pooled_fraction"]),
             *[dec(x["live"][n]["means"][k].get(m), 1) for m in ("judge_pairs", "judge_seconds", "train_seconds")])
            for n in ("48", "52") for k, v in x["live"][n]["audits"].items()]),
    ])
    return out


def delayed(x: Record, y: Record) -> list[str]:
    means, diagnostics, tests = [], [], []
    for label, name in DELAYED.items():
        panel = x["delayed"][label]
        for arm in ("static", "naive", "aipw", "decay", "cap", "entropy", "discount"):
            if arm not in panel["means"] or (label == "43" and arm in ("static", "naive", "decay")):
                continue
            v = panel["means"][arm]
            means.append((name, arm, pct(v["greedy"]), pct(v.get("sampled")), dec(v["corr_ep1_4"]), dec(v["ece"]),
                          pct(v["fraction"]), pct(v["yield"])))
            diagnostics.append((name, arm, pct(v["w4_init"]), pct(v["w4_used"]), pct(v["w4_next"]),
                                pct(v["decay_used"]), dec(v["m4_initial_epoch"]), dec(v["m4"])))
            if arm in ("cap", "discount", "decay", "aipw"):
                for other in ["static", "naive", "decay"]:
                    if arm == other or (arm == "aipw" and other != "naive"):
                        continue
                    c = panel["comparisons"][f"{arm}_vs_{other}"]["greedy"]
                    tests.append((name, f"{arm} vs {other}", f"{100*c['delta']:+.1f}",
                                  ", ".join(f"{100*v:+.1f}" for v in c["per_seed_delta"]), wtl(c)))
    out = [
        "## Delayed feedback",
        "Each row averages over seeds. Decay is the anchor-and-drift controller. Cap limits the first weight "
        "in EXP-043/046 and all four in EXP-050 math. Discount adjusts for estimated failure given a visible pass, "
        "with an additional uniform cap in EXP-050 code. The first three EXP-042 seeds also appear in the five-seed row.",
        "Greedy and sampled are held-out. Pearson r averages epochs 1–4. ECE compares sigmoid(2 × reward) "
        "to outcomes on the last training epoch. Audit share uses all training rollouts. Yield is the hit fraction "
        "among those selected, averaged over seeds.",
        table("Study|Method|Greedy|Sampled|r|ECE|Audit share|Yield", means),
        "Weight 4 rewards a documentation or verbosity score. Used determines the final epoch's updates. "
        "Next is proposed after those updates. The last two columns are unweighted mean scores.",
        table("Study|Method|Initial|Used|Next|Decay used|Score ep 0|Score ep 4", diagnostics),
        "Held-out greedy changes in percentage points in ascending seed order. EXP-043 uses the earlier "
        "five-seed EXP-042 comparators with different initial evaluations. These contrasts are descriptive.",
        table("Study|Contrast|Mean Δ|Each seed Δ|W/T/L", tests),
        "## Causal replay",
        "EXP-061 reruns the EXP-015 generator. Historical outcome regressions use two separately fitted "
        "linear models. Full X uses the six deployment covariates. Known basis additionally supplies the exact "
        "nonlinear baseline feature from the generator. The last column uses the original lift gap as denominator.",
        table("In-support policy|Mean lift|Gap closed", [
            (name, dec(v, 5), pct(y["in_support"]["fraction_closed"].get(name)))
            for name, v in y["in_support"]["mean_lift"].items()]),
        "Only the simulator prior's directional component changes. Every entry is a mean of five within-seed "
        "ratios to the historical grid optimum. Negative means worse than no action. The final columns give the "
        "first tried budget clearing 90% for each oracle.",
    ]
    grid = []
    for delta, info in y["by_shift"].items():
        budgets = sorted(info["budgets"], key=int)
        for method in ("informed", "removed", "reversed"):
            grid.append((delta, method, *[pct(info["budgets"][b]["grid"][method]) for b in budgets],
                         *[info[k][method]["first"] for k in ("grid", "best")]))
    out.append(table("Shift|Direction|0|25|75|200|500|Grid crossing|Exact crossing", grid))
    return out


def budgets(doc: Record) -> list[str]:
    screens = doc["screens"]
    k = screens["arithmetic"]["common"]
    rows, deltas = [], []
    for reader, result in doc["results"].items():
        for name, vals in [("First test", result["gate"]), ("Random, calls", result["calls"]["lottery"]),
                           ("Random, tokens", result["tokens"]["lottery"])]:
            rows.append((READERS[reader], name, *[dec(vals[key], 2) for key in
                         ("full", "escapes", "reader_calls", "reader_tokens", "writer_calls", "gate_checks")]))
        for budget in ("calls", "tokens"):
            comparison = result[budget]
            deltas.append((READERS[reader], budget, comparison["q"], dec(result["allocation"]),
                           *[dec(comparison[key]) for key in ("volume", "extra_passes", "extra_escapes", "penalty_tie")]))
    return [
        "### Equal review budgets",
        "[EXP-063](../phase1_pilot/results/exp063_allocation.json) starts with the original subtotals and "
        "the original code drafts. Keep every pass fixed. The possible totals range from replacing every "
        "flag with a wrong answer to replacing every flag with a right answer. Random counts are expectations.",
        table("Pool|N|Right|Flags|Wrong flagged|Right flagged|Wrong passed|Min right|Max right", [
            (name.capitalize(), *[s[key] for key in ("n", "right", "flags", "wrong_flagged", "right_flagged",
                                                     "wrong_passed", "min_right", "max_right")])
            for name, s in screens.items()]),
        f"The first comparison uses all flags. The last two columns take {k} reviews in each pool. "
        "Draw uniformly from the flags or uniformly from all tasks. These are errors available for a perfect repair.",
        table(f"Pool|Reviews|Errors flagged|Errors at random|Gain|Errors in {k} flags|Errors in {k} at random", [
            (name.capitalize(), s["flags"], s["wrong_flagged"], *[dec(s[key], 5) for key in
             ("random_wrong", "targeting_gain_perfect", "common_wrong", "common_random_wrong")])
            for name, s in screens.items()]),
        "For code, the first test sends failures to the direct reader. Each lottery chooses in advance between "
        "the reader and the draft. One matches the call count exactly. The other matches expected reader output "
        "tokens using the observed lengths. Writer counts assume a fresh start. If drafts already exist, their "
        "cost is sunk. Escapes are final programs that pass the visible test and fail the full suite.",
        table("Reader|Choice|Full passes|Escapes|Reader calls|Reader tokens|Writer calls|Gates", rows),
        "First test minus lottery. Each task has probability q of going to the direct reader in the lottery. At equal calls the "
        "difference in full passes comes entirely from which tasks reach the reader. Volume counts the change "
        "from using a different number of calls at the average gain per call. The tie penalty is the extra "
        "cost per escape in units of one full pass that cancels the gain before operating costs.",
        table("Reader|Match|q|Allocation|Volume|Extra passes|Extra escapes|Tie penalty", deltas),
    ]


def render(root: Path) -> str:
    paths = ("phase1_pilot/results/exp060_reassessment.json", "track3_h3/results/exp061_causal_sensitivity.json",
             "phase1_pilot/results/exp062_draft_routing.json", "phase1_pilot/results/exp063_allocation.json")
    a, b, c, d = [json.loads((root / path).read_text()) for path in paths]
    if ((a["exp_id"], b["exp_id"], c["exp_id"], d["exp_id"]) != ("EXP-060", "EXP-061", "EXP-062", "EXP-063")
            or not a["history"] == b["history"] == c["history"] == d["history"]):
        raise ValueError("Review requires all four diagnostics against a common snapshot")
    x, y = a["results"], b["results"]
    return "\n\n".join([
        "# What changed when we changed the comparison?",
        "Numerical appendix to the [reassessment](REASSESSMENT.md). Regenerate from the repository root with "
        "`python3 phase1_pilot/scripts/log_experiment.py --render-review`.",
        "[Arithmetic](#arithmetic) · [Code delegation](#code-delegation) · [Draft routing](#draft-routing) · "
        "[Review budgets](#equal-review-budgets) · [Reading and routing](#reading-and-routing) · "
        "[Transfer](#transfer) · [Raw code](#raw-code) · [Loops](#loop-controls) · "
        "[Judge scores](#judge-scores-and-selection) · [Policy outcomes](#policy-outcomes) · "
        "[Monitoring](#monitoring) · [Delayed feedback](#delayed-feedback) · [Causal replay](#causal-replay)",
        f"The [review](../{paths[0]}) used {len(a['inputs'])} hashed inputs, including the "
        "[numeric writer replay](../phase1_pilot/results/exp060_note_replay.json). The "
        f"[simulation](../{paths[1]}) uses the original generator. History ends at `{a['history']}`. "
        "See [EXP-060](prereg/EXP-060.md), its [exploratory supplement](prereg/supplement-060.md), "
        "[EXP-061](prereg/EXP-061.md), [EXP-062](prereg/EXP-062.md) and [EXP-063](prereg/EXP-063.md). "
        "No independent replication is claimed.",
        "EM means exact match. W/T/L counts paired wins, ties and losses in the stated direction. "
        "A signed pair such as +4 / −2 counts gains and losses on the same items. Parentheses after these "
        "counts give unadjusted exact two-sided McNemar p values. A dash indicates an unavailable or inapplicable "
        "comparison. Reused items, tasks, seeds and settings must stay separate.",
        *delegation(x), *routes(c), *budgets(d), *thinking(x), *judges(x), *delayed(x, y),
    ]) + "\n"
