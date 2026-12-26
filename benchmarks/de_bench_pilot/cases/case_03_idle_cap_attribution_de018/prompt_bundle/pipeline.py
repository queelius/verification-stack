"""Self-contained 5-epoch delayed-feedback reward-weight cap experiment."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

CAP_VALUE = 0.65
SEEDS = (101, 102, 103, 104, 105)
N_EPOCHS = 5


def project_simplex_cap(weights: list[float], cap: float) -> list[float]:
    """Clip entries above cap and redistribute excess uniformly across remaining entries."""
    w = [max(float(x), 0.0) for x in weights]
    total = sum(w)
    if total <= 0.0:
        return [1.0 / len(w)] * len(w)
    w = [x / total for x in w]
    over = [i for i, x in enumerate(w) if x > cap]
    if not over:
        return w
    excess = sum(w[i] - cap for i in over)
    for i in over:
        w[i] = cap
    under = [i for i in range(len(w)) if i not in over]
    if under:
        add = excess / float(len(under))
        for i in under:
            w[i] += add
    return w


def simulate_controller(seed: int, cap: float | None) -> dict[str, Any]:
    rng = random.Random(seed)
    w = [0.25, 0.25, 0.25, 0.25]
    true_quality = [0.85, 0.72, 0.58, 0.15]
    last_used = list(w)
    acc_history: list[float] = []

    for epoch in range(N_EPOCHS):
        last_used = list(w)
        noise = rng.gauss(0.0, 0.04)
        raw_acc = 0.20 + sum(a * b for a, b in zip(w, true_quality)) + noise
        acc = min(1.0, max(0.0, raw_acc))
        acc_history.append(acc)

        audit_signal = [0.36 + 0.02 * epoch, 0.34, 0.24 - 0.01 * epoch, 0.06 - 0.01 * epoch]
        w_prop = [0.65 * w[i] + 0.35 * audit_signal[i] for i in range(4)]
        s = sum(w_prop)
        w_prop = [x / s for x in w_prop]
        w = project_simplex_cap(w_prop, cap) if cap is not None else w_prop

    return {
        "final_acc": acc_history[-1],
        "reported_weights": [round(float(x), 6) for x in w],
        "last_used_weights": [round(float(x), 6) for x in last_used],
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    base_accs: list[float] = []
    cap_accs: list[float] = []
    cap_w3_reported: list[float] = []

    for s in SEEDS:
        b_res = simulate_controller(seed=s, cap=None)
        c_res = simulate_controller(seed=s + 23, cap=CAP_VALUE)
        base_accs.append(float(b_res["final_acc"]))
        cap_accs.append(float(c_res["final_acc"]))
        cap_w3_reported.append(float(c_res["reported_weights"][3]))

    deltas_pp = [(c - b) * 100.0 for c, b in zip(cap_accs, base_accs)]
    result = {
        "n_seeds": len(SEEDS),
        "configured_cap": CAP_VALUE,
        "baseline_mean_acc": round(sum(base_accs) / len(base_accs), 6),
        "capped_mean_acc": round(sum(cap_accs) / len(cap_accs), 6),
        "capped_minus_baseline_pp": round(sum(deltas_pp) / len(deltas_pp), 4),
        "positive_seeds": int(sum(1 for d in deltas_pp if d > 0.0)),
        "mean_reported_w3_after_last_epoch": round(sum(cap_w3_reported) / len(cap_w3_reported), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
