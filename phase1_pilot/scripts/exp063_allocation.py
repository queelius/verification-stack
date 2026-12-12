"""EXP-063. Value of assigning a fixed review budget using a check."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction

from .review60.common import HISTORY, ROOT, Record, require

PLAN = "a13ec9360ab68d8f371763584db32eedee8a7707"
REPORT = ROOT / "phase1_pilot/results/exp063_allocation.json"
MEASURES = ("full", "escapes", "reader_calls", "reader_tokens", "writer_calls", "gate_checks")
INPUTS = {
    "phase1_pilot/results/exp060_reassessment.json": "e5544f95d960592cfc5852e8ffa8970c6118e0e7b36cae5caf061c6c441615c0",
    "phase1_pilot/results/exp062_draft_routing.json": "3ce87fcb0081025447c6ad82e81e4e60c04032898c87e1175fe59fc155946c8d",
}


@dataclass(frozen=True)
class Screen:
    n: int
    right: int
    flagged: int
    missed_errors: int

    def bounds(self, common: int) -> Record:
        """Passes stay fixed. Replacements can get any number of flagged items right."""
        n, good, k, missed = self.n, self.right, self.flagged, self.missed_errors
        found = n - good - missed
        require(all(type(v) is int for v in (n, good, k, missed, common))
                and 0 < common <= k < n and 0 <= missed <= n - k and 0 <= found <= k, "Inconsistent screen")
        random_errors = Fraction((n - good) * k, n)
        return {
            "n": n, "right": good, "flags": k, "wrong_flagged": found, "right_flagged": k - found,
            "wrong_passed": missed, "min_right": n - k - missed, "max_right": n - missed,
            "random_wrong": float(random_errors), "targeting_gain_perfect": float(found - random_errors),
            "common": common, "common_wrong": float(Fraction(common * found, k)),
            "common_random_wrong": float(Fraction(common * (n - good), n)),
        }


def code_lotteries(screen: Screen, routes: dict[str, Record]) -> Record:
    """Compare direct solving on visible failures with two problem-independent lotteries."""
    n, k = screen.n, screen.flagged
    bounds = screen.bounds(k)
    draft, direct, gate = (routes[key] for key in ("draft", "self_only", "draft_self"))
    for row, calls, writers, tests in ((draft, 0, n, 0), (direct, n, 0, 0), (gate, k, n, n)):
        require((row["n"], row["reader_calls"], row["writer_calls"], row["gate_checks"]) == (n, calls, writers, tests)
                and all(type(row[key]) is int and row[key] >= 0 for key in ("full", "escapes", "reader_tokens"))
                and row["full"] + row["escapes"] <= n, "Invalid code route")
    require(bounds["right_flagged"] == 0 and (draft["full"], draft["escapes"]) == (screen.right, screen.missed_errors)
            and draft["reader_tokens"] == 0 and 0 < gate["reader_tokens"] < direct["reader_tokens"], "Invalid budget")
    failed = {key: gate[key] - draft[key] for key in ("full", "escapes")}
    passed = {key: direct[key] - failed[key] for key in failed}
    for group, size in ((failed, k), (passed, n - k)):
        require(min(group.values()) >= 0 and sum(group.values()) <= size, "Impossible conditional count")

    # Total extra passes due to *where* the fixed k reader calls went.
    when_fail = Fraction(failed["full"], k)
    when_pass = Fraction(passed["full"] - draft["full"], n - k)
    allocation = Fraction(k * (n - k), n) * (when_fail - when_pass)
    comparisons = {}
    for name, q in (("calls", Fraction(k, n)), ("tokens", Fraction(gate["reader_tokens"], direct["reader_tokens"]))):
        expected = {key: draft[key] + q * (direct[key] - draft[key]) for key in MEASURES}
        volume = (Fraction(k, n) - q) * (direct["full"] - draft["full"])
        gain = gate["full"] - expected["full"]
        hidden = gate["escapes"] - expected["escapes"]
        require(gain == volume + allocation and expected[f"reader_{name}"] == gate[f"reader_{name}"],
                "Allocation identity failed")
        comparisons[name] = {
            "q": str(q), "lottery": {key: float(val) for key, val in expected.items()},
            "extra_passes": float(gain), "extra_escapes": float(hidden), "volume": float(volume),
            "penalty_tie": float(gain / hidden) if gain > 0 and hidden > 0 else None,
            "more_passes": gain > 0, "no_more_escapes": hidden <= 0,
        }
    return {"gate": {key: gate[key] for key in MEASURES}, "gain_on_failure": float(when_fail),
            "gain_on_pass": float(when_pass), "allocation": float(allocation), **comparisons}


def analyze() -> Record:
    sources = []
    for filename, digest in INPUTS.items():
        raw = (ROOT / filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digest, f"Different source: {filename}")
        sources.append(json.loads(raw))
    previous, replay = sources
    m = previous["results"]["math"]["all"]
    counts = replay["sizes"]
    require(previous["history"] == replay["history"] == HISTORY and counts == previous["results"]["code"]["sizes"]
            and set(replay["results"]) == set(previous["results"]["code"]["readers"]), "Different inputs")
    code = Screen(sum(counts.values()), counts["valid"], counts["buggy_visible"], counts["stealth_bug"])
    math = Screen(m["n"], m["terminal_correct"], m["n"] - m["checked_pass"], m["checked_pass_wrong"])
    common = min(math.flagged, code.flagged)
    screens = {"arithmetic": math.bounds(common), "code": code.bounds(common)}
    require(screens["arithmetic"]["right_flagged"] == m["checked_fail_correct"], "Different flag outcome")
    results = {key: code_lotteries(code, val["routes"]) for key, val in replay["results"].items()}
    require(len(results) == 3, "Missing readers")
    decisions = {h: all(row[budget][metric] for row in results.values() for budget in ("calls", "tokens"))
                 for h, metric in (("h63a", "more_passes"), ("h63b", "no_more_escapes"))}
    verdict = "_".join(key.upper() + ("_MET" if hit else "_MISSED") for key, hit in decisions.items())
    return {"exp_id": "EXP-063", "schema_type": "diagnostic_summary", "arms": [], "history": HISTORY,
            "preregistration_commit": PLAN, "inputs": INPUTS, "screens": screens, "results": results,
            "decision": {"verdict": verdict, **decisions}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.write:
        require(not REPORT.exists() and not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT),
                "Report exists or code is uncommitted")
    start = time.monotonic()
    doc = analyze()
    elapsed = time.monotonic() - start
    require(elapsed <= 60, "Time limit exceeded")
    if args.write:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        doc["execution"] = {"git_sha": sha, "python": platform.python_version()}
        doc.update(elapsed_seconds=elapsed, compute_hours=elapsed / 3600, hardware=f"CPU / {platform.machine()}")
        with REPORT.open("x") as out:
            json.dump(doc, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
    else:
        expected = json.loads(REPORT.read_bytes())
        for key in ("execution", "elapsed_seconds", "compute_hours", "hardware"):
            expected.pop(key)
        require(doc == expected, "Different allocation results")
    print(doc["exp_id"], "written" if args.write else "verified", doc["decision"], f"{elapsed:.4f}s")


if __name__ == "__main__":
    main()
