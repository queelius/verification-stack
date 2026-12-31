"""Self-contained paired delegation sign-flip accounting study across graded check strictness."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class GradedCheckSetting:
    name: str
    draft_precision_pi: float
    scratch_accuracy_s: float
    bare_adopt_rate: float
    defer_adopt_rate: float


SETTINGS: tuple[GradedCheckSetting, ...] = (
    GradedCheckSetting("strictness_k1", draft_precision_pi=0.72, scratch_accuracy_s=0.82, bare_adopt_rate=0.45, defer_adopt_rate=0.80),
    GradedCheckSetting("strictness_k2", draft_precision_pi=0.82, scratch_accuracy_s=0.82, bare_adopt_rate=0.45, defer_adopt_rate=0.80),
    GradedCheckSetting("strictness_k3", draft_precision_pi=0.90, scratch_accuracy_s=0.82, bare_adopt_rate=0.45, defer_adopt_rate=0.80),
)


def evaluate_paired_setting(setting: GradedCheckSetting, n_items: int = 400, seed: int = 87) -> dict[str, float]:
    """Evaluate bare vs deferential delegation on paired items under exact common random numbers."""
    rng = random.Random(seed)
    bare_correct = 0
    defer_correct = 0

    for _ in range(n_items):
        draft_is_right = rng.random() < setting.draft_precision_pi
        scratch_is_right = rng.random() < setting.scratch_accuracy_s
        u_adopt = rng.random()

        bare_adopts = u_adopt < setting.bare_adopt_rate
        defer_adopts = u_adopt < setting.defer_adopt_rate

        bare_ans = draft_is_right if bare_adopts else scratch_is_right
        defer_ans = draft_is_right if defer_adopts else scratch_is_right
        bare_correct += int(bare_ans)
        defer_correct += int(defer_ans)

    bare_acc = bare_correct / n_items
    defer_acc = defer_correct / n_items
    observed_delta_pp = (defer_acc - bare_acc) * 100.0
    theoretical_delta_pp = (
        (setting.defer_adopt_rate - setting.bare_adopt_rate)
        * (setting.draft_precision_pi - setting.scratch_accuracy_s)
        * 100.0
    )
    return {
        "bare_acc": round(bare_acc, 6),
        "defer_acc": round(defer_acc, 6),
        "observed_delta_pp": round(observed_delta_pp, 4),
        "theoretical_delta_pp": round(theoretical_delta_pp, 4),
    }


def run_experiment(work_dir: Path | None = None, seed: int = 187, n_items: int = 600) -> dict[str, Any]:
    per_setting = {
        s.name: evaluate_paired_setting(s, n_items=n_items, seed=seed + idx * 17)
        for idx, s in enumerate(SETTINGS)
    }
    k1_delta = per_setting["strictness_k1"]["observed_delta_pp"]
    k3_delta = per_setting["strictness_k3"]["observed_delta_pp"]
    mae_pp = sum(
        abs(v["observed_delta_pp"] - v["theoretical_delta_pp"]) for v in per_setting.values()
    ) / len(per_setting)

    result = {
        "n_items_per_setting": n_items,
        "k1_delta_pp": k1_delta,
        "k3_delta_pp": k3_delta,
        "sign_flip_observed": bool(k1_delta < 0.0 and k3_delta > 0.0),
        "accounting_identity_mae_pp": round(mae_pp, 4),
        "per_setting": per_setting,
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
