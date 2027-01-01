"""Self-contained self-normalized importance-weighted (SNIPS) off-policy evaluation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class LoggedBanditEvent:
    arm: int
    reward: float
    logging_prob: float
    target_prob: float


def estimate_offpolicy_value(
    events: list[LoggedBanditEvent],
    weight_clip: float = 20.0,
) -> dict[str, float]:
    """Compute clipped self-normalized importance-weighted (SNIPS) off-policy reward and ESS."""
    weights = [min(weight_clip, e.target_prob / e.logging_prob) for e in events]
    sum_w = sum(weights)
    sum_w2 = sum(w * w for w in weights)
    snips_val = sum(w * e.reward for w, e in zip(weights, events)) / sum_w if sum_w > 0.0 else 0.0
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    return {
        "snips_value": round(snips_val, 6),
        "effective_sample_size": round(ess, 4),
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    rng = random.Random(211)
    # Logging policy favors arm 0 (0.85 vs 0.15); target policy favors arm 1 (0.15 vs 0.85)
    # True arm means: arm 0 -> 0.20, arm 1 -> 0.80 => true target policy value = 0.71
    events: list[LoggedBanditEvent] = []
    for _ in range(600):
        arm = 0 if rng.random() < 0.85 else 1
        p_log = 0.85 if arm == 0 else 0.15
        p_tgt = 0.15 if arm == 0 else 0.85
        r_mean = 0.20 if arm == 0 else 0.80
        rew = 1.0 if rng.random() < r_mean else 0.0
        events.append(LoggedBanditEvent(arm=arm, reward=rew, logging_prob=p_log, target_prob=p_tgt))
    est = estimate_offpolicy_value(events, weight_clip=20.0)
    raw_logged_mean = sum(e.reward for e in events) / len(events)
    result = {
        "n_logged_events": len(events),
        "raw_logged_mean_reward": round(raw_logged_mean, 6),
        **est,
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
