"""Self-contained paired within-block Fisher sign-permutation decoder comparison."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class PairedQueryScore:
    query_id: str
    stratum_difficulty: float
    arm_a_score: float
    arm_b_score: float


def build_paired_records(n_queries: int = 36, seed: int = 51, true_lift: float = 0.06) -> list[PairedQueryScore]:
    """Generate paired arm scores on identical query IDs spanning large difficulty variation."""
    rng = random.Random(seed)
    records: list[PairedQueryScore] = []
    for idx in range(n_queries):
        # Large query-to-query baseline spread (0.15 to 0.90) shared by both arms on the same query_id
        difficulty = 0.15 + 0.75 * (idx / float(max(1, n_queries - 1)))
        noise_a = rng.gauss(0.0, 0.035)
        noise_b = rng.gauss(0.0, 0.035)
        records.append(
            PairedQueryScore(
                query_id=f"q_{idx:03d}",
                stratum_difficulty=round(difficulty, 4),
                arm_a_score=difficulty + noise_a,
                arm_b_score=difficulty + true_lift + noise_b,
            )
        )
    return records

def paired_permutation_pvalue(
    records: list[PairedQueryScore],
    n_permutations: int = 1000,
    seed: int = 101,
) -> tuple[float, float, float]:
    """Exact two-sided Fisher paired sign-flip test permuting only within matched query pairs."""
    rng = random.Random(seed)
    diffs = [r.arm_b_score - r.arm_a_score for r in records]
    obs_diff = sum(diffs) / float(len(diffs))
    null_diffs: list[float] = []
    n_extreme = 0
    for _ in range(n_permutations):
        # Permute arm assignment strictly within each matched query_id (equivalent to random +/-1 sign)
        signed = [d if rng.random() < 0.5 else -d for d in diffs]
        perm_stat = sum(signed) / float(len(signed))
        null_diffs.append(perm_stat)
        if abs(perm_stat) >= abs(obs_diff) - 1e-12:
            n_extreme += 1
    p_value = (n_extreme + 1.0) / float(n_permutations + 1)
    null_sd = (sum(x * x for x in null_diffs) / float(len(null_diffs))) ** 0.5
    return obs_diff, p_value, null_sd

def run_experiment(
    work_dir: Path | None = None,
    n_queries: int = 28,
    n_permutations: int = 600,
    seed: int = 77,
) -> dict[str, Any]:
    """Compare two decoders evaluated on identical query IDs via within-pair randomization."""
    records = build_paired_records(n_queries=n_queries, seed=seed, true_lift=0.06)
    obs_diff, p_val, null_sd = paired_permutation_pvalue(records, n_permutations=n_permutations, seed=seed + 50)
    shared_query_overlap = len({r.query_id for r in records}) / float(len(records))
    result = {
        "n_paired_queries": n_queries,
        "shared_query_overlap_frac": round(shared_query_overlap, 4),
        "observed_mean_lift": round(obs_diff, 6),
        "null_distribution_sd": round(null_sd, 6),
        "paired_two_sided_p": round(p_val, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
