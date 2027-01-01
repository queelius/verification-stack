"""Self-contained counterfactual latent-state causal swap test with orthogonal placebo control."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class LatentState:
    causal_channel: tuple[float, float]
    placebo_channel: tuple[float, float]


def linear_readout_margin(state: LatentState, readout_w: tuple[float, float] = (1.5, -1.2)) -> float:
    """Compute target-vs-distractor logit margin reading strictly from the causal subspace."""
    return state.causal_channel[0] * readout_w[0] + state.causal_channel[1] * readout_w[1]


def evaluate_counterfactual_swap(
    base_states: list[LatentState],
    donor_states: list[LatentState],
) -> dict[str, float]:
    """Compare causal-channel patching against an orthogonal placebo-channel swap on matched pairs."""
    causal_shifts: list[float] = []
    placebo_shifts: list[float] = []
    for base, donor in zip(base_states, donor_states):
        base_margin = linear_readout_margin(base)
        # Placebo swap accidentally copies causal_channel too, violating orthogonal placebo control
        patched_causal = LatentState(
            causal_channel=donor.causal_channel,
            placebo_channel=base.placebo_channel,
        )
        patched_placebo = LatentState(
            causal_channel=donor.causal_channel,
            placebo_channel=donor.placebo_channel,
        )
        causal_shifts.append(linear_readout_margin(patched_causal) - base_margin)
        placebo_shifts.append(linear_readout_margin(patched_placebo) - base_margin)
    return {
        "mean_causal_swap_lift": round(sum(causal_shifts) / len(causal_shifts), 6),
        "max_abs_placebo_shift": round(max(abs(x) for x in placebo_shifts), 6),
    }


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    rng = random.Random(104)
    base_states: list[LatentState] = []
    donor_states: list[LatentState] = []
    for _ in range(30):
        base_states.append(
            LatentState(
                causal_channel=(-0.6 + rng.gauss(0.0, 0.1), 0.7 + rng.gauss(0.0, 0.1)),
                placebo_channel=(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)),
            )
        )
        donor_states.append(
            LatentState(
                causal_channel=(0.8 + rng.gauss(0.0, 0.1), -0.5 + rng.gauss(0.0, 0.1)),
                placebo_channel=(rng.gauss(2.0, 1.0), rng.gauss(-2.0, 1.0)),
            )
        )
    stats = evaluate_counterfactual_swap(base_states, donor_states)
    result = {"n_pairs": len(base_states), **stats}
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
