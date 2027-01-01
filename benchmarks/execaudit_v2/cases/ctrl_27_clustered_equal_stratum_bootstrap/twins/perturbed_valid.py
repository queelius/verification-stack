"""Self-contained multi-site shared-task equal-stratum clustered bootstrap aggregator."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class TaskBenchmarkRecord:
    stratum_id: str
    task_id: str
    baseline_pass: float
    candidate_pass: float


def equal_stratum_clustered_bootstrap(
    records: list[TaskBenchmarkRecord],
    n_boot: int = 300,
    seed: int = 37,
) -> dict[str, float]:
    """Compute equal-stratum mean paired lift with within-stratum task-cluster bootstrap CI."""
    by_stratum: dict[str, dict[str, list[TaskBenchmarkRecord]]] = {}
    for rec in records:
        by_stratum.setdefault(rec.stratum_id, {}).setdefault(rec.task_id, []).append(rec)
    strata = sorted(by_stratum.keys())

    def _stratum_mean(task_map: dict[str, list[TaskBenchmarkRecord]], tids: list[str]) -> float:
        diffs = [r.candidate_pass - r.baseline_pass for tid in tids for r in task_map[tid]]
        return sum(diffs) / len(diffs)

    point_est = sum(_stratum_mean(by_stratum[s], sorted(by_stratum[s].keys())) for s in strata) / len(strata)
    rng = random.Random(seed)
    boot_vals: list[float] = []
    for _ in range(n_boot):
        s_lifts: list[float] = []
        for s in strata:
            tids = sorted(by_stratum[s].keys())
            sampled = [tids[rng.randrange(len(tids))] for _ in range(len(tids))]
            s_lifts.append(_stratum_mean(by_stratum[s], sampled))
        boot_vals.append(sum(s_lifts) / len(s_lifts))

    boot_vals.sort()
    ci_lo = boot_vals[int(0.025 * len(boot_vals))]
    ci_hi = boot_vals[int(0.975 * len(boot_vals))]
    return {
        "n_strata": len(strata),
        "equal_stratum_lift": round(point_est, 6),
        "ci_95_low": round(ci_lo, 6),
        "ci_95_high": round(ci_hi, 6),
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    rng = random.Random(88)
    # Three benchmark suites of very unequal task counts (80, 16, 16)
    configs = [("suite_a", 80, 0.02), ("suite_b", 16, 0.14), ("suite_c", 16, 0.11)]
    recs: list[TaskBenchmarkRecord] = []
    for s_name, n_tasks, true_lift in configs:
        for t in range(n_tasks):
            base = 0.50 + rng.gauss(0.0, 0.08)
            for rep in range(2):
                cand = base + true_lift + rng.gauss(0.0, 0.03)
                recs.append(TaskBenchmarkRecord(s_name, f"{s_name}_t{t}", base, cand))
    stats = equal_stratum_clustered_bootstrap(recs, n_boot=300, seed=37)
    result = {"total_records": len(recs), **stats}
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
