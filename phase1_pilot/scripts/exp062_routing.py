"""EXP-062: replay draft routes without assigning unrecorded bucket labels to tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from .paired_outcomes import exact_tail
from .review60.common import HISTORY, ROOT, count, require

PILOT = ROOT / "phase1_pilot"
SOURCE = PILOT / "results/exp051_code_execution_witness_summary.json"
REPORT = PILOT / "results/exp062_draft_routing.json"
DIGEST = "f7d472f2213c5b4866ab58af7624acf00c85a788ada526b524eff7bfdf7d6cf6"
PREREG = "1018f029bf89439941381386f23daf432d576908"
READERS = ("llama31_8b_inst", "phi4_14b", "qwen25_7b_inst")
BUCKETS = ("valid", "stealth_bug", "buggy_visible")
PROMPTS = ("self_only", "coop", "skeptical", "exec_witness")
Ints = NDArray[np.int64]
Record = dict[str, Any]


class Route(NamedTuple):
    passed: str
    failed: str

    def choice(self, bucket: str) -> str:
        return self.failed if bucket == "buggy_visible" else self.passed


ROUTES = {action: Route(action, action) for action in (*PROMPTS, "draft")}
ROUTES.update({
    "draft_self": Route("draft", "self_only"),
    "coop_self": Route("coop", "self_only"),
    "exec_self": Route("exec_witness", "self_only"),
    "self_exec": Route("self_only", "exec_witness"),
})


@dataclass(frozen=True)
class Counts:
    full: int
    visible: int
    tokens: int
    calls: int


def read_counts(result: Record, n: int, limit: int) -> Counts:
    require(result["n"] == n, "Bucket size changed")
    passed, visible = (count(result[key], n) for key in ("gold_pass", "t0_pass"))
    require(passed <= visible, "Full pass without a visible pass")
    tokens = result["mean_gen_toks"] * n
    require(0 <= tokens <= n * limit and abs(tokens - round(tokens)) < 1e-7, "Invalid output tokens")
    return Counts(passed, visible, round(tokens), n)


def totals(sizes: dict[str, int], counts: dict[tuple[str, str], Counts], route: Route) -> Record:
    n = sum(sizes.values())
    cells = [counts[b, route.choice(b)] for b in BUCKETS]
    direct_tokens = sum(counts[b, "self_only"].tokens for b in BUCKETS)
    output = sum(c.tokens for c in cells)
    return {
        "n": n, "full": sum(c.full for c in cells), "escapes": sum(c.visible - c.full for c in cells),
        "reader_calls": sum(c.calls for c in cells), "reader_tokens": output,
        "writer_calls": 0 if route == ROUTES["self_only"] else n,
        "gate_checks": n if route.failed != route.passed else 0,
        "message_checks": sum(v for k, v in sizes.items() if route.choice(k) == "exec_witness"),
        "decode_margin_vs_self_per_task": (direct_tokens - output) / n,
    }


@dataclass(frozen=True)
class Allocation:
    """One integer variable per (bucket, observed outcome pattern)."""

    patterns: Ints
    matrix: Ints
    targets: Ints

    @classmethod
    def build(cls, outcomes: list[str], sizes: list[int], margins: Ints) -> Allocation:
        n = sum(sizes)
        require(bool(outcomes) and all(len(s) == n and set(s) <= {"0", "1"} for s in outcomes),
                "Missing or nonbinary outcomes")
        require(len(sizes) == 3 and all(type(k) is int and k > 0 for k in sizes)
                and margins.shape == (len(sizes), len(outcomes)), "Invalid bucket dimensions")
        freq = Counter(zip(*outcomes, strict=True))
        patterns = np.array(sorted(freq), dtype=np.int64)
        mult = np.array([freq[k] for k in sorted(freq)], dtype=np.int64)
        require(np.array_equal(mult @ patterns, margins.sum(axis=0)), "Outcome totals disagree")
        # Each column of patterns is one reader/prompt. Enforce the size and all
        # conditional pass counts in each bucket plus the total of each pattern.
        block = np.vstack((np.ones(len(freq), dtype=np.int64), patterns.T))
        matrix = np.vstack((np.kron(np.eye(3, dtype=np.int64), block),
                            np.tile(np.eye(len(freq), dtype=np.int64), (1, 3))))
        targets = np.concatenate((np.column_stack((sizes, margins)).ravel(), mult))
        return cls(patterns, matrix, targets)

    def indicator(self, reader: int, action: str, bucket: str) -> Ints:
        if action == "draft":
            return np.full(len(self.patterns), int(bucket == "valid"), dtype=np.int64)
        return self.patterns[:, reader * len(PROMPTS) + PROMPTS.index(action)]

    def extrema(self, objective: Ints, deadline: float) -> tuple[int, int]:
        from scipy.optimize import LinearConstraint, milp

        endpoints = []
        for sign in (1, -1):
            remaining = deadline - time.monotonic()
            require(remaining > 0, "CPU time budget exceeded")
            optimum = milp(sign * objective, integrality=1,
                           constraints=LinearConstraint(self.matrix, self.targets, self.targets),
                           options={"mip_rel_gap": 0.0, "time_limit": remaining})
            require(optimum.success and optimum.mip_gap == 0.0, f"Uncertified optimum: {optimum.message}")
            x = np.rint(optimum.x).astype(np.int64)
            require(np.allclose(x, optimum.x, atol=1e-6, rtol=0) and np.all(x >= 0)
                    and np.array_equal(self.matrix @ x, self.targets)
                    and abs(float(optimum.fun) - sign * int(objective @ x)) < 1e-6, "Infeasible integer witness")
            endpoints.append(int(objective @ x))
        return endpoints[0], endpoints[1]

    def paired(self, reader: int, a: Route, b: Route, net: int, deadline: float) -> Record:
        wins = np.concatenate([
            self.indicator(reader, a.choice(k), k) * (1 - self.indicator(reader, b.choice(k), k))
            for k in BUCKETS
        ])
        lower, upper = self.extrema(wins, deadline)
        require(0 <= lower <= upper and net <= lower, "Impossible paired totals")
        return {"net": net, "rescues_min": lower, "rescues_max": upper,
                "damage_min": lower - net, "damage_max": upper - net,
                "min_p": exact_tail(lower, lower - net), "max_p": exact_tail(upper, upper - net),
                "unique": lower == upper}


def prepare(raw: Record) -> tuple[Allocation, dict[str, dict[tuple[str, str], Counts]]]:
    sizes = raw["stage1_bucket_counts"]
    n = sum(sizes.values())
    require(raw["exp_id"] == "EXP-051" and raw["config"]["n_tasks"] == n == 160
            and set(raw["readers"]) == set(READERS) and set(sizes) == set(BUCKETS), "Unexpected design")
    bits, all_counts = [], {}
    for reader in READERS:
        conditions = raw["readers"][reader]["conditions"]
        require(set(conditions) == set(PROMPTS), "Unexpected condition")
        cells = {(k, "draft"): Counts(size if k == "valid" else 0, 0 if k == "buggy_visible" else size,
                                       0, 0) for k, size in sizes.items()}
        for prompt in PROMPTS:
            cond = conditions[prompt]
            require(set(cond["by_bucket"]) == set(BUCKETS), "Missing bucket")
            for k in BUCKETS:
                cells[k, prompt] = read_counts(cond["by_bucket"][k], sizes[k], raw["config"]["max_new"])
            bits.append(cond["gold_bits"])
            require(count(cond["overall_gold_pass"], n) == bits[-1].count("1"), "Condition pass count changed")
            tokens = sum(cells[k, prompt].tokens for k in BUCKETS)
            require(abs(tokens - n * cond["overall_mean_toks"]) < 1e-7, "Token totals disagree")
        all_counts[reader] = cells
    margins = np.array([[all_counts[r][k, p].full for r in READERS for p in PROMPTS] for k in BUCKETS])
    return Allocation.build(bits, [sizes[k] for k in BUCKETS], margins), all_counts


def decisions(r: dict[str, Record], primary: Record) -> dict[str, bool]:
    return {
        "h62a": r["exec_self"]["full"] > max(r[k]["full"] for k in ("exec_witness", "self_only")),
        "h62b": (r["draft_self"]["full"] >= r["self_only"]["full"]
                 and r["draft_self"]["reader_calls"] < r["self_only"]["reader_calls"]
                 and r["draft_self"]["reader_tokens"] < r["self_only"]["reader_tokens"]),
        "h62c": primary["unique"],
    }


def analyze(deadline: float) -> Record:
    review = PILOT / "results/exp060_reassessment.json"
    inputs = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (SOURCE, review)}
    require(list(inputs.values()) == [DIGEST, "e5544f95d960592cfc5852e8ffa8970c6118e0e7b36cae5caf061c6c441615c0"],
            "Source changed")
    earlier = json.loads(review.read_bytes())["results"]["code"]["readers"]
    raw = json.loads(SOURCE.read_bytes())
    assignment, counts = prepare(raw)
    sizes = raw["stage1_bucket_counts"]
    results: Record = {}
    for i, r in enumerate(READERS):
        routes = {key: totals(sizes, counts[r], route) for key, route in ROUTES.items()}
        comparisons = {}
        for a, b in [
            ("draft_self", "self_only"), ("coop_self", "self_only"), ("exec_self", "self_only"),
            ("self_exec", "self_only"), ("exec_self", "exec_witness"), ("exec_self", "draft_self"),
            ("exec_self", "coop_self"), ("exec_witness", "coop"),
        ]:
            if (a, b) == ("exec_witness", "coop"):
                # Use the same self fallback on all visible passes so only failures differ.
                net = counts[r]["buggy_visible", a].full - counts[r]["buggy_visible", b].full
                primary = assignment.paired(i, Route("self_only", a), Route("self_only", b), net, deadline)
                loose = earlier[r]["contrasts"]["exec_witness_vs_coop"]["visible_margins"]
                require(loose["min_p"] <= primary["min_p"] <= primary["max_p"] <= loose["max_p"],
                        "Bounds contradict earlier margins")
                primary.update(margins_min_p=loose["min_p"], margins_max_p=loose["max_p"],
                               n=sizes["buggy_visible"], gate_possible=primary["min_p"] < 1e-4)
                comparisons["visible_exec_vs_coop"] = primary
            else:
                net = routes[a]["full"] - routes[b]["full"]
                comparisons[f"{a}_vs_{b}"] = assignment.paired(i, ROUTES[a], ROUTES[b], net, deadline)
        results[r] = {"routes": routes, "paired": comparisons,
                      "decisions": decisions(routes, comparisons["visible_exec_vs_coop"])}
    gates = {k: all(result["decisions"][k] for result in results.values()) for k in ("h62a", "h62b", "h62c")}
    verdict = "_".join(k.upper() + ("_MET" if value else "_MISSED") for k, value in gates.items())
    return {"arms": [], "schema_type": "diagnostic_summary", "exp_id": "EXP-062", "preregistration_commit": PREREG,
            "history": HISTORY, "inputs": inputs, "decision": {"verdict": verdict, **gates},
            "pattern_count": len(assignment.patterns), "sizes": sizes, "results": results}


def main() -> None:
    import scipy

    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.write:
        require(not REPORT.exists(), "Refusing to replace report")
        require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT),
                "Commit code before analysis")
    start = time.monotonic()
    doc = analyze(start + 300)
    elapsed = time.monotonic() - start
    require(elapsed <= 300, "Analysis time cap exceeded")
    if args.write:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        doc["execution"] = {"git_sha": sha, "python": platform.python_version(),
                            "numpy": np.__version__, "scipy": scipy.__version__}
        doc.update(compute_hours=elapsed / 3600, elapsed_seconds=elapsed, hardware=f"CPU / {platform.machine()}")
        with REPORT.open("x") as out:
            json.dump(doc, out, indent=2, sort_keys=True, allow_nan=False)
            out.write("\n")
    else:
        expected = json.loads(REPORT.read_bytes())
        for key in ("execution", "elapsed_seconds", "compute_hours", "hardware"):
            expected.pop(key)
        require(doc == expected, "Different route outcomes or bounds")
    print(doc["exp_id"], "written" if args.write else "verified", doc["decision"], f"{elapsed:.2f}s")


if __name__ == "__main__":
    main()
