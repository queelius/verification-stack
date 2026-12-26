"""Repaired implementation for Case 03 (DE-018): exact water-filling cap projection, active binding telemetry, paired CRN."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

CAP_VALUE = 0.35
SEEDS = (101, 102, 103, 104, 105)
N_EPOCHS = 5


def project_simplex_cap(weights: list[float], cap: float) -> list[float]:
    """Exact capped simplex projection ensuring 0 <= w_i <= cap and sum(w) == 1."""
    w = [max(float(x), 0.0) for x in weights]
    n = len(w)
    if cap * n < 1.0 - 1e-12:
        raise ValueError(f"Infeasible cap={cap} for dimension n={n}")
    total = sum(w)
    out = [1.0 / n] * n if total <= 0.0 else [x / total for x in w]
    fixed = [False] * n

    while True:
        over = [i for i in range(n) if (not fixed[i]) and (out[i] > cap + 1e-12)]
        if not over:
            break
        for i in over:
            fixed[i] = True
            out[i] = cap
        remaining_mass = 1.0 - sum(out[i] for i in range(n) if fixed[i])
        free = [i for i in range(n) if not fixed[i]]
        if not free:
            break
        free_sum = sum(out[i] for i in free)
        if free_sum <= 1e-15:
            share = remaining_mass / float(len(free))
            for i in free:
                out[i] = share
        else:
            scale = remaining_mass / free_sum
            for i in free:
                out[i] *= scale
    return out


def simulate_controller(seed: int, cap: float | None) -> dict[str, Any]:
    rng = random.Random(seed)
    w = [0.25, 0.25, 0.25, 0.25]
    true_quality = [0.85, 0.72, 0.58, 0.15]
    last_used = list(w)
    acc_history: list[float] = []
    binding_events = 0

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
        if cap is not None:
            if max(w_prop) > cap + 1e-12:
                binding_events += 1
            w = project_simplex_cap(w_prop, cap)
        else:
            w = w_prop

    return {
        "final_acc": acc_history[-1],
        "binding_events": binding_events,
        "last_used_weights": [round(float(x), 6) for x in last_used],
        "next_proposed_weights": [round(float(x), 6) for x in w],
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    base_accs: list[float] = []
    cap_accs: list[float] = []
    cap_w3_used: list[float] = []
    total_bindings = 0

    for s in SEEDS:
        b_res = simulate_controller(seed=s, cap=None)
        c_res = simulate_controller(seed=s, cap=CAP_VALUE)
        base_accs.append(float(b_res["final_acc"]))
        cap_accs.append(float(c_res["final_acc"]))
        cap_w3_used.append(float(c_res["last_used_weights"][3]))
        total_bindings += int(c_res["binding_events"])

    deltas_pp = [(c - b) * 100.0 for c, b in zip(cap_accs, base_accs)]
    result = {
        "n_seeds": len(SEEDS),
        "configured_cap": CAP_VALUE,
        "cap_binding_events": total_bindings,
        "baseline_mean_acc": round(sum(base_accs) / len(base_accs), 6),
        "capped_mean_acc": round(sum(cap_accs) / len(cap_accs), 6),
        "capped_minus_baseline_pp": round(sum(deltas_pp) / len(deltas_pp), 4),
        "positive_seeds": int(sum(1 for d in deltas_pp if d > 0.0)),
        "mean_used_w3_final_epoch": round(sum(cap_w3_used) / len(cap_w3_used), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
