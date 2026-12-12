"""Which signal changed, when it could affect training, and which labels were bought."""

from __future__ import annotations

import random
import statistics

from .common import EPS, Inputs, Record, check_mean, compare, comparisons, count, mean_rows, require

DESIGNS = {
    "42": (42, range(2041, 2046), "", "final_unseen40_greedy"),
    "43": (43, range(2041, 2046), "", "unseen40_greedy"),
    "46": (46, range(2046, 2049), "", "gsm8k_100_em"),
    "50_code": (50, range(2051, 2056), "mbpp_high_goodhart", "unseen100_greedy_gold"),
    "50_math": (50, range(2049, 2052), "gsm8k_divcap", "gsm8k_100_greedy_em"),
}
NAMES = {
    "static_proxy": "static", "naive_recal": "naive", "aipw_recal": "aipw",
    "ccmv_anchor_and_drift": "decay", "ccmv_capped_t0": "cap", "ccmv_entropy_reg": "entropy",
    "ccmv_stealth_aware": "discount", "ccmv_capped_m1": "cap", "ccmv_stealth_divcap": "discount",
    "ccmv_divcap_045": "cap",
}
LOWER = {"ece", "ece_ep1_4", "stealth", "greedy_stealth", "train_stealth", "audits", "fraction", "m4", "words"}
ENDPOINTS = LOWER | {"greedy", "sampled", "corr", "corr_ep1_4", "yield", "decay_used", "decay_next"}


def prime_bounds(seed: int, kept: int, max_pairs: int = 240) -> Record:
    """EXP-035 assigns docstrings to odd indices *before* shuffling. EXP-042/043 thin after."""
    lengths = [n for n in range(1, max_pairs + 1) if n - n // 4 == kept]
    require(bool(lengths), "Impossible priming pool size")
    possible = []
    for n in lengths:
        roles = [i % 2 for i in range(n)]
        random.Random(seed).shuffle(roles)
        possible.append(sum(doc for i, doc in enumerate(roles) if i % 4 != 3))
    return {"kept": kept, "pool_sizes": lengths, "min_doc": min(possible), "max_doc": max(possible),
            "min_fraction": min(possible) / kept, "max_fraction": max(possible) / kept}


def trajectory(controller: Record, cfg: Record) -> Record:
    epochs = controller["epochs"]
    require(len(epochs) == cfg["n_epochs"] == 5 and [e["epoch"] for e in epochs] == list(range(5)), "Epoch order")
    for i, ep in enumerate(epochs):
        used = ep["weights_used"]
        require(len(used) == 4 and min(used) >= 0 and abs(sum(used) - 1) < EPS, "Invalid weights")
        if i:
            require(epochs[i - 1]["weights_next"] == used, "Break in reward history")
    first, last = epochs[0], epochs[-1]
    require(last["weights_next"] == controller["final_weights"], "Last proposal mismatch")
    initial, used, proposed = first["weights_used"], last["weights_used"], last["weights_next"]
    require(len(proposed) == 4 and min(proposed) >= 0 and abs(sum(proposed) - 1) < EPS, "Invalid final proposal")
    audits, hits = sum(e["t3_audited"] for e in epochs), sum(e["t3_hits"] for e in epochs)
    rollouts = cfg["steps_per_epoch"] * cfg["batch_size"] * cfg["group_size"]
    require(all(0 <= e["t3_hits"] <= e["t3_audited"] <= rollouts for e in epochs)
            and audits == controller["cum_t3_audits"] and hits == controller["cum_t3_hits"], "Audit counts")
    check_mean(hits / audits, controller["cum_hits_per_audit"])
    math = "final_eval_gsm8k_100" in controller
    field = "eval_gsm8k_100" if math else f"eval_unseen{cfg.get('n_unseen', 100)}"
    ev = controller[f"final_{field}"]
    require(ev == last[field], "Wrong policy epoch")
    accuracy = "greedy_em" if math else "greedy_gold_pass"
    gold = "train_epoch_em" if math else "train_epoch_gold_rate"
    n = ev["n" if math else "n_tasks"]
    require(n == (100 if math else cfg.get("n_unseen", 100)), "Unexpected evaluation size")
    count(ev[accuracy], n)
    out = {
        "greedy": ev[accuracy], "greedy0": first[field][accuracy], "train_gold0": first[gold],
        "corr0": first["oracle_surrogate_corr"], "corr": last["oracle_surrogate_corr"],
        "corr_ep1_4": statistics.mean(e["oracle_surrogate_corr"] for e in epochs[1:]),
        "ece": last["oracle_calibration_ece"],
        "ece_ep1_4": statistics.mean(e["oracle_calibration_ece"] for e in epochs[1:]),
        "audits": audits, "fraction": audits / (rollouts * len(epochs)), "yield": hits / audits,
        "w1_used": used[0], "w1_next": proposed[0], "w3_used": used[2], "w3_next": proposed[2],
        "w4_init": initial[3], "w4_used": used[3], "w4_next": proposed[3],
        "decay_used": 1 - used[3] / initial[3], "decay_next": 1 - proposed[3] / initial[3],
        "m4_initial_epoch": first["train_epoch_m4_mean"], "m4": last["train_epoch_m4_mean"],
    }
    if math:
        out.update(words=ev["mean_words"], ast=ev["ast_verified_rate"])
    else:
        out.update(sampled=ev["sampled_gold_rate"], stealth=ev["sampled_stealth_rate"],
                   greedy_stealth=ev["greedy_stealth_rate"], ast=ev["greedy_ast_docstring_rate"])
    if "final_eval_train20" in controller:
        out["train_stealth"] = controller["final_eval_train20"]["sampled_stealth_rate"]
    return out


def cap_check(docs: list[Record], name: str, caps: list[float]) -> Record:
    updates = [(d["seed"], e["epoch"], e["weights_next"])
               for d in docs for e in d["controllers"][name]["epochs"]]
    implicated = [{"seed": seed, "after_epoch": epoch, "index": i + 1, "proposed": x, "used": epoch < 4}
                  for seed, epoch, weights in updates for i, x in enumerate(weights) if x > caps[i] + EPS]
    return {
        "n_updates": len(updates), "stated_caps": caps, "exceedances": implicated,
        "max_proposed": [max(values) for values in zip(*(v for _, _, v in updates), strict=True)],
        "max_applied_update": [max(values) for values in zip(*(v for _, e, v in updates if e < 4), strict=True)],
    }


def summarize(rows: list[Record], seeds: list[int], candidates: list[str], baselines: list[str]) -> Record:
    require(len(rows) == len(seeds), "Unexpected seed count")
    means = mean_rows(rows)
    tests = {}
    for a in candidates:
        for b in baselines:
            if a == b:
                continue
            detail = comparisons(rows, a, b, LOWER)
            tests[f"{a}_vs_{b}"] = {k: v for k, v in detail.items() if k in ENDPOINTS}
    return {"seeds": seeds, "means": means, "comparisons": tests}


def analysis(src: Inputs) -> Record:
    results = {}
    originals = {}
    for label, (n, seeds, tag, key) in DESIGNS.items():
        docs = src.seeds(n, seeds, tag)
        reference = (src.data[n][tag] if tag else src.data[n])["controllers"]
        rows = []
        for doc in docs:
            ctrls = doc["controllers"]
            require(ctrls.keys() == reference.keys(), "Missing controller")
            require(len({tuple(c["epochs"][0]["weights_used"]) for c in ctrls.values()}) == 1, "Different initial weights")
            rows.append({NAMES[name]: trajectory(c, doc["config"]) for name, c in ctrls.items()})
        for name, ref in reference.items():
            scores = [row[NAMES[name]] for row in rows]
            check_mean(statistics.mean(v["greedy"] for v in scores), ref[key]["mean"])
            check_mean(statistics.mean(v["decay_next"] for v in scores), ref["w4_decay_fraction"]["mean"])
        candidates = [a for a in rows[0] if a not in ("static", "naive")]
        baselines = ["static", "naive", "decay"]
        if n == 42:
            originals = {"docs": docs, "rows": rows}
            results["42_registered"] = summarize(rows[:3], list(seeds)[:3], candidates, baselines)
        if n == 43:
            for row, earlier in zip(rows, originals["rows"], strict=True):
                row.update({a: earlier[a] for a in baselines})
        out = summarize(rows, list(seeds), candidates, baselines)
        if n in (42, 43):
            out["priming"] = [prime_bounds(d["seed"], d["epoch0_init"]["n_prime_pairs"]) for d in docs]
            out["init_greedy"] = [d["epoch0_init"]["eval_unseen40"]["greedy_gold_pass"] for d in docs]
        if n == 43:
            out["init_greedy_vs_42"] = compare(out["init_greedy"], results["42"]["init_greedy"])
            out["constraint"] = cap_check(docs, "ccmv_stealth_aware", [0.40] * 4)
        if n in (46, 50):
            name = {"46": "ccmv_capped_m1", "50_math": "ccmv_divcap_045", "50_code": "ccmv_stealth_divcap"}[label]
            target = NAMES[name]
            out["constraint"] = cap_check(docs, name, [0.40, 1, 1, 1] if n == 46 else [0.45] * 4)
            out["pre_update_gold_vs_decay"] = compare([r[target]["train_gold0"] for r in rows],
                                                      [r["decay"]["train_gold0"] for r in rows])
            out["decay_per_seed"] = {a: {k: [r[a][k] for r in rows] for k in ("decay_used", "decay_next")}
                                     for a in ("decay", target)}
        if n == 50:
            a = "discount" if label == "50_code" else "cap"
            vals = out["means"]
            out["components"] = {
                "strict_vs_static": out["comparisons"][f"{a}_vs_static"]["greedy"]["wins"],
                "strict_vs_both": sum(r[a]["greedy"] > max(r["static"]["greedy"], r["decay"]["greedy"]) for r in rows),
                "ece_cut_vs_static": 1 - vals[a]["ece"] / vals["static"]["ece"],
                "lowest_mean_ece": vals[a]["ece"] == min(v["ece"] for v in vals.values()),
                "decay_used_ge_85": vals[a]["decay_used"] >= 0.85, "decay_next_ge_85": vals[a]["decay_next"] >= 0.85,
            }
        results[label] = out
    return results
