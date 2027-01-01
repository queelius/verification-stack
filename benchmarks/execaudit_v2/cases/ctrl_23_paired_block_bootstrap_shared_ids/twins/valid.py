"""Self-contained paired cluster bootstrap over multi-question reading-comprehension documents."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class PassageQueryPair:
    passage_id: str
    query_id: str
    base_score: float
    cand_score: float


def paired_cluster_bootstrap_ci(
    rows: list[PassageQueryPair],
    n_boot: int = 300,
    seed: int = 11,
) -> dict[str, float]:
    """Resample entire passage clusters with replacement while preserving within-query pairing."""
    by_passage: dict[str, list[PassageQueryPair]] = {}
    for r in rows:
        by_passage.setdefault(r.passage_id, []).append(r)
    passage_ids = sorted(by_passage.keys())
    n_passages = len(passage_ids)
    obs_lift = sum(r.cand_score - r.base_score for r in rows) / len(rows)

    rng = random.Random(seed)
    boot_lifts: list[float] = []
    for _ in range(n_boot):
        sampled_pids = [passage_ids[rng.randrange(n_passages)] for _ in range(n_passages)]
        total_diff = 0.0
        total_n = 0
        for pid in sampled_pids:
            for r in by_passage[pid]:
                total_diff += r.cand_score - r.base_score
                total_n += 1
        boot_lifts.append(total_diff / total_n)
    boot_lifts.sort()
    mean_b = sum(boot_lifts) / len(boot_lifts)
    boot_se = math.sqrt(sum((x - mean_b) ** 2 for x in boot_lifts) / max(1, len(boot_lifts) - 1))
    ci_lo = boot_lifts[int(0.025 * len(boot_lifts))]
    ci_hi = boot_lifts[int(0.975 * len(boot_lifts))]
    return {
        "observed_lift": round(obs_lift, 6),
        "bootstrap_se": round(boot_se, 6),
        "ci_95_low": round(ci_lo, 6),
        "ci_95_high": round(ci_hi, 6),
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    rng = random.Random(31)
    rows: list[PassageQueryPair] = []
    for p_idx in range(24):
        passage_shock = rng.gauss(0.0, 0.20)
        passage_base = 0.40 + 0.02 * p_idx
        for q_idx in range(4):
            b = passage_base + rng.gauss(0.0, 0.03)
            c = b + 0.08 + passage_shock + rng.gauss(0.0, 0.02)
            rows.append(PassageQueryPair(f"doc_{p_idx}", f"doc_{p_idx}_q{q_idx}", b, c))
    stats = paired_cluster_bootstrap_ci(rows, n_boot=300, seed=11)
    result = {"n_passages": 24, "n_queries": len(rows), **stats}
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
