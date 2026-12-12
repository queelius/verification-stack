"""Recompute registered contrasts from the stored arm totals without the estimators."""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load(number: int) -> dict:
    file, = RESULTS.glob(f"exp{number:03d}_*.json")
    return json.loads(file.read_text())


def test_lookup_and_ordinary_budgets_are_nested() -> None:
    x = load(65)
    for arm in x["results"].values():
        for label, record in arm.items():
            if label == "switch" or not record["n"]:
                continue
            counts = record["totals"]
            assert 0 <= counts["finish0"] <= counts["optimal"] <= record["n"]
            assert counts["lookup_finish0"] <= counts["optimal"]
            for k in range(3):
                assert counts[f"finish{k}"] <= counts[f"lookup_finish{k}"] <= record["n"]
                for prefix in ("", "lookup_"):
                    name = f"{prefix}finish{k}"
                    assert record[name] == pytest.approx(counts[name] / record["n"])
                    if k:
                        assert counts[name] >= counts[f"{prefix}finish{k-1}"]
    for label in ("degree", "page", "permuted"):
        refs = [v["all"] for k, v in x["results"].items() if k == label or
                (label == "permuted" and k.startswith("shuffle_"))]
        for key, diff in x["differences"][label].items():
            expected = x["results"]["paired"]["all"][key] - mean(r[key] for r in refs)
            if key.endswith("_loss"):
                expected *= -1
            assert diff["mean"] == pytest.approx(expected)


def test_rescues_against_remaining_opportunities_and_limits() -> None:
    x = load(66)
    for guide in x["results"].values():
        for panel in guide.values():
            if not panel["n"]:
                continue
            for r in panel["rules"].values():
                assert 0 <= r["mean_probes"] <= 2
                assert panel["ordinary"] <= r["finishes"] <= panel["exhaustive"]
                assert r["finishes"] - panel["ordinary"] == pytest.approx(r["rescued"])
                if r["share"] is not None:
                    assert r["share"] * (panel["exhaustive"] - panel["ordinary"]) == pytest.approx(r["rescued"])
            assert panel["rules"]["uniform"]["rate"] >= panel["ordinary"] / panel["n"]
    degree = x["results"]["degree"]["all"]["rules"]
    paired = x["results"]["paired"]["all"]["rules"]
    assert x["decision"]["h66b"] == (
        degree["paired"]["rate"] - mean(v["rate"] for k, v in degree.items() if k.startswith("shuffle")) >= .02)
    assert x["decision"]["h66c"] == (
        degree["text"]["rate"] > degree["degree"]["rate"] and
        degree["masked"]["rate"] - degree["degree"]["rate"] >= .05 and
        degree["masked"]["rate"] >= (degree["text"]["rate"] + degree["degree"]["rate"]) / 2)
    assert x["decision"]["h66d"] == (
        degree["paired"]["rate"] - max(paired["paired"]["rate"], degree["degree"]["rate"]) >= .02)


def test_ablation_counts_and_interactions() -> None:
    x = load(67)
    for name, group in x["results"].items():
        a = group["models"]
        for model in a.values():
            for measure in ("finish", "optimal", "lookup"):
                expected = a["page"][measure] + model[measure + "_gains"] - model[measure + "_losses"]
                assert expected == model[measure]
        assert a["page"]["lookup"] == a["witness"]["lookup"]
        assert a["other"]["lookup"] == a["remote"]["lookup"] == a["full"]["lookup"]
        if name == "all":
            f, w, o, p = [a[k]["finish"] for k in ("full", "witness", "other", "page")]
            assert (f - w - o + p) / group["n"] == pytest.approx(x["differences"]["interaction"]["mean"])
            assert (w - p) / (f - p) == pytest.approx(x["decision"]["retained"])


def test_opposed_goals_and_disjoint_outcomes() -> None:
    x = load(68)
    for group, buckets in x["coverage"].items():
        assert 0 <= buckets["disjoint_pairs"] <= buckets["matched_pairs"]
        assert x["results"][group]["n"] == buckets["disjoint_starts"] <= buckets["matched_starts"]
        for model in x["results"][group]["models"].values():
            assert model["both"] <= model["changed"]
            # If we only got one correct on every unsolved pair, this is the upper bound.
            assert model["single"] <= (1 + model["both"]) / 2
            assert .5 * model["tied"] <= model["match"] <= 1. - .5 * model["tied"]
    models = x["results"]["far"]["models"]
    for name, stats in x["differences"].items():
        left, tail = name.split("_vs_")
        right, metric = tail.rsplit("_", 1)
        assert stats["mean"] == pytest.approx(models[left][metric] - models[right][metric])


def test_seed_level_learner_contrasts_and_verdicts() -> None:
    x = load(69)
    seeds = list(range(691, 696))
    train = x["training"]
    assert len(train) == 25
    for key, model in train.items():
        assert model["observations"] == 119_808
        assert len(model["loss"]) == 10
        assert all(loss > 0 for loss in model["loss"])
    for seed in seeds:
        for source, other in (("clicks", "local_shuffle"), ("clicks", "click_shuffle"), ("links", "link_shuffle")):
            for field in ("sources", "contexts"):
                assert train[f"{seed}_{source}"][field] == train[f"{seed}_{other}"][field]
    for group, scores in x["results"].items():
        for read in ("cosine", "logit"):
            for name, vector in scores[read].items():
                for key in ("single", "both", "match", "changed", "tied"):
                    values = [train[f"{s}_{name}"]["scores"][group + "_" + read][key] for s in seeds]
                    assert mean(values) == pytest.approx(vector[key])
    for read, contrasts in x["differences"].items():
        for label, fields in contrasts.items():
            a, b = label.split("_vs_")
            for key in ("single", "both", "match"):
                ds = []
                for seed in seeds:
                    left = train[f"{seed}_{a}"]["scores"]["far_" + read][key]
                    if b in ("jaccard", "paired"):
                        right = x["results"]["far"]["references"]["links" if b == "jaccard" else b][key]
                    else:
                        right = train[f"{seed}_{b}"]["scores"]["far_" + read][key]
                    ds.append(left - right)
                assert fields[key]["by_seed"] == pytest.approx(ds)
                assert fields[key]["positive_seeds"] == sum(v > 0 for v in ds)
                assert fields[key]["mean"] == pytest.approx(mean(ds))
    for key, label, required in (
        ("h69a", "clicks_vs_local_shuffle", (.02, .01)), ("h69b", "clicks_vs_paired", (.02, .02)),
        ("h69c", "links_vs_link_shuffle", (.05, .02)), ("h69d", "links_vs_clicks", (.05, .02)),
    ):
        diffs = x["differences"]["cosine"][label]
        by_seed = (diffs[metric]["by_seed"] for metric in ("match", "single"))
        assert x["decision"][key] == all(mean(ds) >= threshold and sum(v > 0 for v in ds) >= 4
                                         for ds, threshold in zip(by_seed, required, strict=True))


def test_exact_frequency_matching_and_small_sample_reversal() -> None:
    x = load(70)
    old = load(69)
    n = x["matching"]["m"]
    assert x["matching"]["cost"] == -2 * n
    assert x["results"]["replay"]["digest"] == old["results"]["far"]["digest"]
    for key, values in x["results"]["replay"]["references"].items():
        if not key.startswith("matched_"):
            assert values == old["results"]["far"]["references"][key]
    for model in x["training"].values():
        assert model["observations"] == n
    for seed in range(701, 706):
        for source in ("links", "clicks", "shuffle"):
            r = x["training"][f"{seed}_{source}"]
            for field in ("sources", "contexts"):
                assert r[field] == x["matching"][field]
            if source != "shuffle":
                assert r["distinct_pairs"] == n
    for read in ("cosine", "logit"):
        for k in ("match", "single", "both"):
            checks = {"matched": [], "raw": [], "change": [], "half_minus_matched": [],
                      "links_vs_shuffle": [], "clicks_vs_shuffle": []}
            for seed in range(701, 706):
                data = {name: x["training"][f"{seed}_{name}"]["scores"]["fresh_" + read][k]
                        for name in ("raw_clicks", "raw_links", "links", "clicks", "shuffle")}
                raw = data["raw_links"] - data["raw_clicks"]
                matched = data["links"] - data["clicks"]
                checks["matched"].append(matched)
                checks["raw"].append(raw)
                checks["change"].append(matched - raw)
                checks["half_minus_matched"].append(raw / 2 - matched)
                for name in ("links", "clicks"):
                    checks[name + "_vs_shuffle"].append(data[name] - data["shuffle"])
            for key, values in checks.items():
                z = x["differences"][read][key][k]
                assert values == pytest.approx(z["by_seed"])
                assert mean(values) == pytest.approx(z["mean"])


def test_replayed_policies_and_fallback_accounting() -> None:
    old = load(70)["results"]["fresh"]
    x = load(71)
    assert x["panels"]["fresh"] == {"n": old["n"], "digest": old["digest"]}
    assert x["replay"] == {"max_loss_error": 0., "max_metric_error": 0., "models": 25}
    fits, policies, d = x["fits"], x["results"], x["differences"]
    for r in fits.values():
        best = r["curve"].index(max(r["curve"]))
        assert x["grid"][best] == r["selected"]
        for metric in ("match", "tied"):
            assert r["original"][metric] == r["lottery"][metric] == r["adjusted"][metric]
        assert r["diagnostics"]["max_drift"] < 1e-10
        for key in ("original", "lottery", "adjusted"):
            a = r[key]
            assert 0 <= a["both"] <= a["single"] <= 1.
            assert a["both"] <= a["changed"]
    for key, a in policies.items():
        ref = old["references"]["links"] if key == "overlap" else old["cosine"][key]
        assert a["original"] == pytest.approx(ref)
        diag = a["diagnostics"]
        assert a["original"]["single"] - a["lottery"]["single"] == pytest.approx(
            diag["from_missing"] + diag["from_present"])
        if key != "overlap":
            assert diag["top_tie"] == diag["missing_goal"]
        for metric in ("match", "single", "both"):
            value = a["adjusted"][metric]
            assert d[key + "_adjustment"][metric]["mean"] == pytest.approx(value - ref[metric])
            assert d[key + "_vs_degree"][metric]["mean"] == pytest.approx(
                value - old["references"]["degree"][metric])
    for pair, prefix in (("matched", ""), ("raw", "raw_")):
        for rule in ("original", "lottery"):
            for metric in ("match", "single", "both"):
                difference = policies[prefix + "clicks"][rule][metric] - policies[prefix + "links"][rule][metric]
                assert d[pair + "_" + rule][metric]["mean"] == pytest.approx(difference)
    gain = d["raw_original"]["single"]["mean"]
    assert d["reduction"] == pytest.approx(gain - d["raw_lottery"]["single"]["mean"])
    assert d["missing_part"] == pytest.approx(d["reduction"])
    assert x["decision"]["h71a"] == (gain > 0 and d["reduction"] >= gain / 2)
    assert x["decision"]["h71b"] == (d["reduction"] > 0 and d["missing_part"] >= .8 * d["reduction"])
    for key, test, low, high in (("links", "h71c", .01, .01), ("overlap", "h71d", .02, .04)):
        assert x["decision"][test] == (d[key + "_adjustment"]["single"]["mean"] >= low
                                       and d[key + "_vs_degree"]["single"]["mean"] >= high)


def test_actual_pair_weights_progress_and_entropy() -> None:
    x = load(72)
    groups = x["results"]
    for subset in groups["all"]:
        for field in ("pairs", "mass"):
            assert groups["all"][subset][field] == pytest.approx(
                groups["three"][subset][field] + groups["far"][subset][field])
        for data in groups.values():
            z = data[subset]
            assert z["share"] == pytest.approx(z["starts"] / data["all"]["starts"])
            if not z["starts"]:
                continue
            s = z["scores"]
            assert s["gain"]["mean"] == pytest.approx(s["actual"]["mean"] - s["exchanged"]["mean"])
            p = s["masked"]["mean"]
            assert s["masked_vs_links"]["mean"] == pytest.approx(p - s["links"]["mean"])
            assert z["bits"] == pytest.approx(1. + sum(y * math.log2(y) for y in (p, 1 - p) if y))
            if subset.endswith("detour"):
                assert s["actual"]["mean"] == s["exchanged"]["mean"] == 0.
    for test, z in (("h72a", groups["far"]["all"]), ("h72b", groups["far"]["detour"]),
                    ("h72c", groups["all"]["unfinished_detour"]), ("h72d", groups["far"]["distinct"])):
        diff = test == "h72d"
        row = z["scores"]["masked_vs_links" if diff else "masked"]
        met = row["mean"] >= (.02 if diff else .55) and row["low"] > (0. if diff else .5)
        assert x["decision"][test] == ("insufficient" if z["starts"] < 100 else "met" if met else "missed")


def test_detour_learning_against_control_scores_and_transfer_criteria() -> None:
    x = load(73)
    panel = load(72)["results"]["all"]["unfinished_detour"]
    assert x["audited"] == 12 and x["index"]["mask_error"] <= 1e-10
    assert all(z["residual"] <= 1e-7 for z in x["fits"].values())
    for k in ("starts", "pairs"):
        assert panel[k] == x["training"][k] + x["held"][k]
    assert x["sample"]["eligible_odd_missions"] - x["sample"]["missions_excluded"] == x["navigation"]["all"]["n"]
    keys = [k for k in x["weights"] if k.startswith("shuffle_")]
    assert len(keys) == 24
    for z in (x["training"], x["held"]):
        s = z["scores"]
        assert mean(s[k]["match"] for k in keys) == pytest.approx(.5)
        for key in keys:
            if not key.endswith("reverse"):
                assert s[key]["match"] + s[key + "_reverse"]["match"] == pytest.approx(1.)
        assert z["loss_reductions"]["chance"]["mean"] == pytest.approx(math.log(2) - s["learned"]["loss"])
    for panel in x["navigation"].values():
        if not panel["n"]:
            continue
        s = panel["scores"]
        for values in s.values():
            assert 0 <= values["finish0"] <= values["finish1"] <= 1.
            assert 0 <= values["first0"] <= values["first1"] <= 1.
            assert max(values["finish0"], values["first0"]) <= values["optimal"]
        assert s["plain"]["first1"] == s["plain"]["finish1"]
        for name, metrics in panel["differences"].items():
            for field, diff in metrics.items():
                assert diff["mean"] == pytest.approx(s["learned"][field] - s[name][field])
                assert s["shuffled"][field] == pytest.approx(mean(s[k][field] for k in keys))
                if name != "shuffled":
                    assert (diff["positive"] - diff["negative"]) / panel["n"] == pytest.approx(diff["mean"])
    assert min(x["training"]["starts"], x["held"]["starts"]) >= 100
    assert x["navigation"]["all"]["n"] >= 500 and x["navigation"]["all"]["goals"] >= 100
    d = x["navigation"]["all"]["differences"]
    for criterion, comparisons in (
        ("h73a", [(x["held"]["loss_reductions"]["chance"], .02)]),
        ("h73b", [(d["shuffled"]["finish1"], .03)]),
        ("h73c", [(d["plain"]["finish1"], .01), (d["degree"]["finish1"], .01)]),
        ("h73d", [(d["degree"]["optimal"], .02), (d["degree"]["first1"], .005)]),
    ):
        met = all(z["mean"] >= threshold and z["low"] > 0. for z, threshold in comparisons)
        assert x["decision"][criterion] == ("met" if met else "missed")


def test_window_substitution_and_equal_probe_accounts() -> None:
    x = load(74)
    earlier = load(73)["navigation"]["all"]
    assert x["replay"]["n"] == earlier["n"]
    for k, arm, field in (("pp", "plain", "finish1"), ("ff", "learned", "finish1"),
                          ("one", "learned", "first1")):
        actual = x["replay"]["totals"][k]
        assert actual / earlier["n"] == pytest.approx(earlier["scores"][arm][field])
    c = x["coverage"]
    assert c["articles"] == c["seen"] + c["skipped"] + x["new"]["goals"]
    assert x["new"]["n"] == 24 * x["new"]["goals"]
    for group in ("new", "replay"):
        a = x[group]
        if not a["n"]:
            continue
        d, z = a["differences"], a["totals"]
        n = a["n"]
        assert sum(a["distance"].values()) == n
        assert (z["pp"] - z["ff"]) / n == pytest.approx(d["total"]["mean"])
        assert d["early"]["mean"] + d["late"]["mean"] == pytest.approx(d["total"]["mean"])
        assert (z["pp"] + z["pf"] - z["fp"] - z["ff"]) / (2*n) == pytest.approx(d["early"]["mean"])
        for guide in ("p", "f"):
            check = z[guide + "_checked"]
            for mode in ("suggested", "second"):
                name = guide + "_" + mode
                assert z[name] == z[guide * 2] + z[name + "_rescue"]
                assert z[name + "_rescue"] <= z[name + "_hit"] <= check
                assert z[guide * 2] <= z[name] <= z[guide + "_exhaustive"] <= n
            contrast = d[guide + "_vs_second"]
            delta = z[guide + "_suggested"] - z[guide + "_second"]
            assert contrast["mean"] == pytest.approx(delta / n)
            assert contrast["positive"] - contrast["negative"] == delta
            assert contrast["positive"] + contrast["negative"] <= check - z[guide + "_same"]


def test_frozen_citation_replay_and_achievable_gains() -> None:
    x = load(75)
    assert len(x["inputs"]) == 3
    assert x["inputs"]["phase1_pilot/results/exp073_transfer.json"] == load(74)["inputs"][
        "phase1_pilot/results/exp073_transfer.json"]
    for i, key in enumerate(("cora", "citeseer")):
        r = x["results"][key]
        c = r["coverage"]
        assert c["papers"] == c["none"] + c["sparse"] + c["full"]
        assert c["full"] == r["primary"]["goals"]
        assert r["primary"]["n"] == 24 * c["full"]
        assert r["inclusive"]["goals"] == c["full"] + c["sparse"]
        assert r["primary"]["n"] + c["sparse"] <= r["inclusive"]["n"] <= r["primary"]["n"] + 23 * c["sparse"]
        for label in ("primary", "inclusive"):
            p = r[label]
            n = p["n"]
            assert sum(p["distance"].values()) == n
            assert p["guides"]["opening_options"] >= n * 2
            a, z = p["guides"]["scores"], p["totals"]
            for k, prefix in (("plain", "p"), ("learned", "f")):
                assert a[k]["finish1"] == pytest.approx(z[prefix * 2] / n)
                assert a[k]["top_tie"] + 1e-12 >= p["guides"]["no_overlap"] / n
                difference = z[prefix + "_suggested_rescue"] - z[prefix + "_second_rescue"]
                assert abs(difference) <= z[prefix + "_checked"] - z[prefix + "_same"]
                assert difference / n == pytest.approx(p["differences"][prefix + "_vs_second"]["mean"])
            for comparator, row in p["guides"]["differences"].items():
                assert row["mean"] == pytest.approx(a["plain"]["finish1"] - a[comparator]["finish1"])
            assert p["differences"]["total"]["mean"] == pytest.approx(
                p["guides"]["differences"]["learned"]["mean"])
        assert len(r["primary"]["alternate"]) == 4
        for k in ("h75a", "h75b", "h75c", "h75d"):
            assert r["decision"][k] == x["decision"][k][i]
    p = x["results"]["cora"]["primary"]
    assert (p["totals"]["p_checked"] - p["totals"]["p_same"]) / p["n"] < .005
