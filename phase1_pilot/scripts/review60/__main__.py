"""Generate or verify the EXP-060 and EXP-061 diagnostics from the project root."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .common import HISTORY, ROOT, Inputs, Record, require

sys.path.insert(0, str(ROOT))

PREREG = {60: "57baac674095181f15cca7aca0472fba5d5be35f", 61: "f639d9886215b4f0adb81a7c6352a17d1551fe29"}
REPORT = {60: ROOT / "phase1_pilot/results/exp060_reassessment.json",
          61: ROOT / "track3_h3/results/exp061_causal_sensitivity.json"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_history(files: dict[str, str]) -> None:
    """Confirm that every historical input still matches the frozen tree."""
    original = git("show", f"{HISTORY}:research/experiments.jsonl")
    ledger = (ROOT / "research/experiments.jsonl").read_bytes()
    require(ledger.startswith(original) and len(original.splitlines()) == 59, "Historical ledger changed")
    fixture = "phase1_pilot/results/exp060_note_replay.json"
    historical = [k for k in files if k != fixture]
    require(not git("diff", "--name-only", HISTORY, "--", *historical), "Historical data differ from EXP-060 plan")
    tracked = git("ls-tree", "-r", "--name-only", HISTORY, "--", *historical).decode().splitlines()
    require(set(tracked) == set(historical), "Untracked historical data")


def review() -> Record:
    from . import audits, controls, delayed, delegation, judges, style, thinking

    src = Inputs()
    results: Record = {
        "early": controls.baselines(src), "external": controls.external(src.data[33]),
        "trust": controls.trust(src), "selection": controls.selectors(src.data[38]),
        "n_completed": len(src.records), "placement": thinking.placement(src),
        "routing": thinking.routing(src), "loops": thinking.loops(src.data[56]),
        "transfer": {str(n): thinking.transfer(src, n) for n in (47, 49)},
        "raw_code": thinking.raw_code(src), "math": delegation.arithmetic(src), "code": delegation.code(src.data[51]),
        "style": style.analysis(src), "live": judges.analysis(src), "alarms": audits.sensitivity(src),
        "delayed": delayed.analysis(src),
    }
    verify_history(src.hashes)
    missed = [not results["routing"]["point_estimates"][k]["met"] for k in ("26_hidden", "28_surface")]
    missed.append(not results["live"]["52"]["budget"]["meets_70pct"])
    require(any(missed), "Revisit the verdict, no known gate missed")
    return {
        "scope": "Stored evidence, 55 completed entries through EXP-059",
        "inputs": src.hashes, "results": results, "arms": [],
        "decision": {"verdict": "STRONG_READING_CONTRADICTED", "independent_replication": False},
    }


def causal() -> Record:
    from track3_h3.exp061_causal_sensitivity import BUDGETS, DELTAS, SEEDS, run

    raw = "track3_h3/results/exp015_h3_causal_replay_summary.json"
    files = {k: hashlib.sha256((ROOT / k).read_bytes()).hexdigest()
             for k in (raw, "track3_h3/benchmark.py")}
    verify_history(files)
    results = run(json.loads((ROOT / raw).read_bytes()))
    return {
        "scope": "EXP-015 causal simulation sensitivity under common random draws", "inputs": files,
        "results": results, "arms": [], "protocol": {"seeds": SEEDS, "deltas": DELTAS, "budgets": BUDGETS},
        "decision": {"h61a": results["h61a"], "h61b": results["h61b"], "independent_replication": False},
    }


def consistent(actual: Any, saved: Any) -> bool:
    if type(actual) is not type(saved):
        return False
    if isinstance(actual, dict):
        return actual.keys() == saved.keys() and all(consistent(v, saved[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(saved) and all(consistent(a, b) for a, b in zip(actual, saved))
    if isinstance(actual, float):
        return math.isclose(actual, saved, rel_tol=1e-10, abs_tol=1e-10)
    return actual == saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=int, choices=sorted(REPORT))
    flags = parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--write", action="store_true", help="Create a new file on a clean tree")
    flags.add_argument("--check", action="store_true", help="Verify saved analysis without writing")
    args = parser.parse_args()
    n = args.experiment
    path: Path = REPORT[n]
    if args.write:
        require(not path.exists(), f"Refusing to replace {path}")
        require(not git("status", "--porcelain", "--untracked-files=no"), "Commit code before analysis")
    start = time.perf_counter()
    data = (review if n == 60 else causal)()
    elapsed = time.perf_counter() - start
    require(elapsed <= 300, "Analysis time cap exceeded")
    data.update(exp_id=f"EXP-{n:03}", schema_type="diagnostic_summary", history=HISTORY,
                preregistration_commit=PREREG[n])
    # Normalize integer keys and disallow NaNs before any write.
    data = json.loads(json.dumps(data, allow_nan=False))
    if args.write:
        data["execution"] = {"git_sha": git("rev-parse", "HEAD").decode().strip(),
                             "python": platform.python_version(), "numpy": np.__version__}
        data.update(elapsed_seconds=elapsed, compute_hours=elapsed / 3600, hardware=f"CPU / {platform.machine()}")
        with path.open("x") as file:
            json.dump(data, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
    else:
        expected = json.loads(path.read_bytes())
        for key in ("execution", "elapsed_seconds", "compute_hours", "hardware"):
            expected.pop(key)
        require(consistent(data, expected), f"Disagreement with {path}")
    print(data["exp_id"], "written" if args.write else "verified", data["decision"], f"{elapsed:.2f}s")


if __name__ == "__main__":
    main()
