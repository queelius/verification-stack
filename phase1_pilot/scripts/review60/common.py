"""Input and pairing invariants for the EXP-060 retrospective."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

ROOT = Path(__file__).resolve().parents[3]
HISTORY = "efe8214d0c6125ed8d89f883f04983e13b627760"
Record = dict[str, Any]
EPS = 1e-9


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def count(rate: float, n: int) -> int:
    """A saved marginal must correspond to an integer count."""
    raw = n * rate
    require(n > 0 and 0 <= rate <= 1 and abs(raw - round(raw)) < EPS, f"Bad rate {rate} for n={n}")
    return round(raw)


class Inputs:
    """Load only pre-review ledger entries and their companion files."""

    def __init__(self, root: Path = ROOT):
        self.root = root
        self.hashes: dict[str, str] = {}
        self.records = {
            int(row["exp_id"].split("-")[1]): row
            for row in map(json.loads, (root / "research/experiments.jsonl").read_text().splitlines()[:59])
            if row["status"] == "completed"
        }
        require(set(self.records) == {1, *range(6, 60)}, "Unexpected historical ledger")
        self.data: dict[int, Record] = {}
        for n, row in self.records.items():
            doc = self.read(root / row["artifacts"]["local_metrics"])
            require(n == 1 or doc["exp_id"] == row["exp_id"], f"Unmatched EXP-{n:03}")
            self.data[n] = doc

    def read(self, path: Path) -> Record:
        raw = path.read_bytes()
        self.hashes[str(path.relative_to(self.root))] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    def seeds(self, n: int, seeds: range, tag: str = "") -> list[Record]:
        directory = (self.root / self.records[n]["artifacts"]["local_metrics"]).parent
        files = sorted(directory.glob(f"exp{n:03}_*s[0-9][0-9][0-9][0-9]_summary.json"))
        selected = [self.read(p) for p in files if tag in p.name]
        require([d["seed"] for d in selected] == list(seeds), f"Unexpected or missing seeds in {n} {tag}")
        for d in selected:
            require(d["exp_id"] == f"EXP-{n:03}" and d["seed"] == d["config"]["seed"], "Seed metadata mismatch")
        return selected


class Contrast(TypedDict):
    a: float
    b: float
    delta: float
    min: float
    max: float
    wins: int
    ties: int
    losses: int
    per_seed_delta: list[float]


def compare(a: Sequence[float], b: Sequence[float], *, lower: bool = False) -> Contrast:
    """Raw A minus B in native units. Win counts respect direction, deltas keep their sign."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    require(bool(diffs) and all(map(math.isfinite, diffs)), "Missing or nonfinite pair")
    wins = sum((d < -EPS if lower else d > EPS) for d in diffs)
    ties = sum(abs(d) <= EPS for d in diffs)
    return Contrast(
        a=statistics.mean(a), b=statistics.mean(b), delta=statistics.mean(diffs),
        min=min(diffs), max=max(diffs), wins=wins, ties=ties, losses=len(a) - wins - ties,
        per_seed_delta=diffs,
    )


def comparisons(rows: list[Record], a: str, b: str, lower: set[str]) -> dict[str, Contrast]:
    """Compare arms within one design. Records are indexed by seed, arm, then metric."""
    return {
        key: compare([row[a][key] for row in rows], [row[b][key] for row in rows], lower=key in lower)
        for key in rows[0][a] if key in rows[0][b]
    }


def mean_rows(rows: list[Record]) -> Record:
    return {
        arm: {k: statistics.mean(row[arm][k] for row in rows) for k in metrics}
        for arm, metrics in rows[0].items()
    }


def check_mean(actual: float, saved: float) -> None:
    require(abs(actual - saved) < 1e-6, f"Saved mean {saved} disagrees with reconstruction {actual}")
