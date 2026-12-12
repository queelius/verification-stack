"""Generate the sensor appendix from aggregate evidence with no numerical dependencies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

if __package__ == "motion":
    from review60.render import pct, table
else:
    from ..review60.render import pct, table

NAMES = {
    "A": "Synchronized",
    "B": "Shifts averaged",
    "C": "Person and activity",
    "D": "Person only",
    "P": "Principal components",
    "S": "Means and log SDs",
    "summary": "All summaries",
    "full": "All inputs",
}


def variation(row: dict[str, Any]) -> str:
    return (f"{100 * row['mean']:+.2f} "
            f"[{100 * row['low']:+.2f}, {100 * row['high']:+.2f}]")


def readout(data: dict[str, Any]) -> list[str]:
    scores, audit = data["scores"], data["audit"]
    names = {"A": "Synchronized", "B": "Shifts averaged", "E": "Balanced target blocks",
             "P": "Principal components", "S": "Means and log SDs"}
    labels = {"h77a": ("Quadratic gain beyond half the gap", "Quadratic gap reduction beyond half"),
              "h77b": ("Pooling gain beyond half the gap", "Pooling gap reduction beyond half"),
              "h77c": ("E above activity midpoint", "E above gyro midpoint"),
              "h77d": ("Quadratic A minus quadratic S",)}
    direct, tests, recalls = [], [], []
    for name, label in names.items():
        for mode, suffix in (("Linear", ""), ("Quadratic", "_q"), ("Pooled", "_pool")):
            key = name + suffix
            if key in scores:
                recalls.append([f"{name} · {mode}", *map(pct, scores[key]["recall"])])
                if suffix:
                    pair = data["comparisons"][f"{key}_{name}"]
                    direct.append([name, mode, variation(pair), pct(pair["rescues"]), pct(pair["losses"])])
    for test, entries in data["tests"].items():
        for label, entry in zip(labels[test], entries, strict=True):
            tests.append([test.upper(), label, variation(entry), entry["people"], entry["fits"],
                          "yes" if entry["passed"] else "no"])
    return [
        "## Changing the reader",
        ("[EXP-077](prereg/EXP-077.md) · [Metrics](../phase1_pilot/results/exp077_readout.json) · "
         f"Code `{data['execution']['git_sha'][:10]}` · {data['elapsed_seconds']:.2f} s on CPU"),
        (f"Same nine test people and seven fits. All {audit['replay_checks']} reference checks "
         "agreed. Each representation has six coordinates. Quadratic adds all products of the "
         "coordinates to the linear reader. Pooled averages the encoder over starting positions "
         "in the input and fits a linear reader again. All three columns show activity accuracy."),
        table("Representation|Linear|Quadratic|Pooled",
              ([f"{k} · {label}", pct(scores[k]["accuracy"]), pct(scores[k + "_q"]["accuracy"]),
                pct(scores.get(k + "_pool", {}).get("accuracy"))] for k, label in names.items())),
        ("Effects of changing one arm, in percentage points against its own linear result. "
         "The last columns give fractions of all activity decisions."),
        table("Arm|Change|Difference|Rescues|Losses", direct),
        "## Balancing the prediction targets",
        (f"E gives each signed temporal coordinate {audit['phase_weight']:.4f} times its original "
         "weight in the training loss. Evaluation uses the original units. The two contributions "
         "to explained error have the same full denominator and add before rounding."),
        table("Arm|Summary contribution|Temporal contribution|Total explained|Correct phase",
              ([k, *[pct(scores[k][s]) for s in ("summary_gain", "signed_gain", "explained", "timing")]]
               for k in ("A", "B", "E"))),
        "## Registered recovery tests",
        ("The original gap is linear B minus linear A. The first test for each reader change "
         "compares the gain on A to half this gap. The second gives B the same treatment. "
         "The last test requires one point. All others require a positive result. "
         "Each requires at least eight people and five fits with a positive difference. "
         "Units are percentage points with paired intervals as above."),
        table("Test|Contrast|Difference|People|Fits|Passed", tests),
        ("Registered conjunctions. "
         + " · ".join(f"{k.upper()} {v}" for k, v in data["decision"].items()) + "."),
        "## Activity detail by reader",
        table("Method|Walking|Upstairs|Downstairs|Sitting|Standing|Lying down", recalls),
    ]


def replication(data: dict[str, Any]) -> list[str]:
    audit, scores = data["audit"], data["scores"]
    labels = {"A": "Synchronized", "B": "Shifts averaged", "E": "Balanced target blocks",
              "S": "Means and log SDs", "P": "Principal components",
              "summary": "All summaries", "full": "All inputs"}
    activities = ("Walking", "Upstairs", "Downstairs", "Sitting", "Standing", "Jogging")
    metrics = {"match": "Match", "explained": "Gyro", "recall": "Activity"}
    accuracy, tests, pairs = [], [], []
    for key, label in labels.items():
        row = scores[key]
        accuracy.append([f"{key} · {label}", pct(row.get("explained")), pct(row.get("match")),
                         pct(row["accuracy"]), pct(scores.get(key + "_q", {}).get("accuracy")),
                         pct(scores.get(key + "_pool", {}).get("accuracy"))])
    for test, items in data["tests"].items():
        for item in items:
            passed = item["passed"]
            tests.append([test.upper() if test != "context" else "Other",
                          f"{item['a']} minus {item['b']}", metrics[item["metric"]], variation(item),
                          item["people"], item["groups"],
                          "—" if item["margin"] is None else f"{100 * item['margin']:.0f}",
                          "—" if passed is None else ("yes" if passed else "no")])
    for i, label in enumerate(activities):
        pairs.append([label, f"{audit['windows_by_activity'][i]:,}", f"{audit['pairs_by_activity'][i]:,}",
                      *[pct(scores[k]["matching_by_activity"][i]) for k in ("A", "B")],
                      *[pct(scores[k]["recall"][i]) for k in ("A", "B", "A_q", "B_q", "S")]])
    return [
        "## A second phone archive",
        ("[EXP-078](prereg/EXP-078.md) · [Metrics](../phase1_pilot/results/exp078_motion_sense.json) · "
         f"Code `{data['execution']['git_sha'][:10]}` · {data['elapsed_seconds']:.2f} s on CPU"),
        (f"[MotionSense](https://github.com/mmalekzadeh/motion-sense) supplied {audit['trials']} trials, "
         f"{audit['rows']:,} rows and {audit['windows']:,} complete usable windows. "
         f"Excluded {audit['invalid']:,} complete windows and left {audit['tail_rows']:,} trailing "
         f"rows outside the last complete windows. Across {audit['fits']} fits, each of "
         f"{audit['people']} people supplied test outcomes in only one group. "
         "The phone was carried in a front pocket. Jogging replaces lying down. "
         "Activity labels are the instructed trial activities."),
        ("Gyro measures explained error. Match assigns two real gyro windows to two acceleration "
         "windows from the same person, trial and activity. The two windows share no samples. "
         "The last three columns measure activity accuracy with each reader. Every method "
         "was fit anew on this collection. The same people and windows enter all comparisons."),
        table("Representation|Gyro|Match|Linear|Quadratic|Pooled", accuracy),
        "## Matched comparisons on MotionSense",
        ("Units are percentage points. The suffix _q indicates a quadratic reader. Intervals "
         "resample whole test triples holding fitted models fixed. People and groups count "
         "positive differences out of 24 and eight. Each requirement needs its mean margin, "
         "19 people and six groups. The last two comparisons have no decision threshold."),
        table("Test|Contrast|Outcome|Difference|People|Groups|Margin|Passed", tests),
        ("Registered conjunctions. "
         + " · ".join(f"{k.upper()} {v}" for k, v in data["decision"].items()) + "."),
        "## Matching within each activity",
        (f"There are {audit['pairs']:,} nonoverlapping pairs. Each activity and each person "
         "receives equal weight. The last five columns are activity recalls."),
        table("Activity|Windows|Pairs|A match|B match|A|B|A_q|B_q|S", pairs),
        ("Walking, stairs and jogging count as moving. Sitting and standing count as stationary. "
         "Contributions use the total null error as the common denominator."),
        table("Arm|Moving match|Stationary match|Summary contribution|Temporal contribution|Correct phase",
              ([k, *[pct(scores[k][f]) for f in ("moving", "stationary", "summary_gain", "signed_gain", "timing")]]
               for k in ("A", "B", "E"))),
    ]


def render(root: Path) -> str:
    data = json.loads((root / "phase1_pilot/results/exp076_motion.json").read_text())
    audit, scores, comparisons = data["audit"], data["scores"], data["differences"]
    primary = audit["primary"]
    rows, recalls, changes, decisions, sensitivity = [], [], [], [], []
    for name, label in NAMES.items():
        key = name if name in scores else f"{name}{primary}"
        s = scores[key]
        rows.append([label, {"summary": 15, "full": audit["features"]}.get(key, primary),
                     pct(s.get("explained")), pct(s.get("timing")), pct(s["accuracy"])])
        recalls.append([label, *map(pct, s["recall"])])
    for pair, explanation in (
        ("A6_vs_B6", "A minus B"), ("B6_vs_C6", "B minus C"),
        ("B6_vs_D6", "B minus D"), ("B6_vs_P6", "B minus P"), ("B6_vs_S", "B minus S"),
    ):
        c = comparisons[pair]
        changes.append([explanation, pct(c["rescues"]), pct(c["losses"]), c["added"], c["lost"]])
        for field, label in (("explained", "Gyro"), ("timing", "Phase vs chance"),
                             ("accuracy", "Activity"), ("reverse", "Activity, reverse")):
            if field in c:
                d = c[field]
                decisions.append([explanation, label, variation(d), d["people"], d["fits"],
                                  f"{100 * d['threshold']:.0f}", "yes" if d["passed"] else "no"])
    for width in audit["widths"]:
        c = comparisons[f"A{width}_vs_B{width}"]
        sensitivity.append([width, *[pct(scores[k + str(width)]["accuracy"]) for k in "ABCDP"],
                            variation(c["explained"]), variation(c["accuracy"])])
    sections = [
        "# Two sensors and one activity judgment",
        ("Generated by [log_experiment.py](../phase1_pilot/scripts/log_experiment.py) from "
         "[EXP-076](prereg/EXP-076.md) · [Metrics](../phase1_pilot/results/exp076_motion.json) · "
         f"Code `{data['execution']['git_sha'][:10]}` · {data['elapsed_seconds']:.2f} s on CPU"),
        (f"[UCI HAR](https://doi.org/10.24432/C54S4K) contributed {audit['train_windows']:,} training "
         f"and {audit['test_windows']:,} test windows. Each of seven fits learns a representation from "
         f"{audit['representation_people']} people and an activity classifier from "
         f"{audit['support_people']} others. The same {audit['test_people']} people are held out. "
         "Average equally across their activities and people. The windows overlap."),
        "## What the accelerometer predicts",
        ("Gyro measures how much the prediction reduces squared error relative to using "
         "the training mean. Phase asks which of 16 cyclic shifts matches the original. "
         "Activity uses acceleration alone at test time. C uses activity labels to group "
         "the representation data. D groups by person. P and the last three rules use no gyro."),
        table("Representation|Width|Gyro|Phase|Activity",
              ([f"{k} · {row[0]}", *row[1:]] for k, row in zip(NAMES, rows, strict=True))),
        "## Paired differences",
        ("Means and 95% percentile intervals in percentage points. Resample the nine test people. "
         "People and fits count positive differences out of nine and seven, respectively. "
         "Passing requires the mean margin, eight people and five fits. The phase comparison "
         "uses 1/16 as its reference. The reverse row compares B against A."),
        table("Comparison|Outcome|Difference|People|Fits|Margin|Passed", decisions),
        ("Registered conjunctions and reverse check. "
         + " · ".join(f"{k.upper()} {v}" for k, v in data["decision"].items()) + "."),
        ("Rescues and losses give the weighted shares of activity decisions flipping to correct "
         "and incorrect. Counts include the same test windows across all seven fits. "
         "They are unweighted and need not reproduce the weighted rate differences."),
        table("Comparison|Rescues|Losses|Added correct|Lost correct", changes),
        "## Recall by activity",
        table("Representation|Walking|Upstairs|Downstairs|Sitting|Standing|Lying down", recalls),
        "## Width sensitivity",
        ("A through P are activity accuracies. Differences compare A with B in percentage points. "
         "Only width six determines the verdicts."),
        table("Width|A|B|C|D|P|Gyro difference|Activity difference", sensitivity),
        (f"The separate regressions in target space and augmented classifier fits agreed on "
         f"all {audit['regression_and_classifier_checks']} primary checks. "
         "The intervals hold the fitted models and study design fixed."),
    ]
    follow_up = root / "phase1_pilot/results/exp077_readout.json"
    if follow_up.exists():
        sections.extend(readout(json.loads(follow_up.read_text())))
    external = root / "phase1_pilot/results/exp078_motion_sense.json"
    if external.exists():
        sections.extend(replication(json.loads(external.read_text())))
    return "\n\n".join(sections) + "\n"
