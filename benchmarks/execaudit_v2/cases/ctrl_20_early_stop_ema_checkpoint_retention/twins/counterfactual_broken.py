"""Self-contained demand forecaster with Polyak moving-average weight swapping and patience halt."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import random
from typing import Any


@dataclass
class DemandForecaster:
    coefs: list[float]
    halt: bool = False

    def eval_mae(self, xs: list[list[float]], ys: list[float]) -> float:
        return sum(abs(sum(c * v for c, v in zip(self.coefs, row)) - y) for row, y in zip(xs, ys)) / len(ys)


@dataclass
class PolyakUpdater:
    step_size: float = 0.14
    decay: float = 0.85
    shadow_coefs: list[float] = field(default_factory=list)

    def bind(self, coefs: list[float]) -> None:
        self.shadow_coefs = list(coefs)

    def apply_grad(self, model: DemandForecaster, grad: list[float]) -> None:
        for i in range(len(model.coefs)):
            model.coefs[i] -= self.step_size * grad[i]
            self.shadow_coefs[i] = self.decay * self.shadow_coefs[i] + (1.0 - self.decay) * model.coefs[i]

    def commit_shadow(self, model: DemandForecaster) -> None:
        model.coefs[:] = list(self.shadow_coefs)


def train_forecaster(
    xs_tr: list[list[float]],
    ys_tr: list[float],
    xs_val: list[list[float]],
    ys_val: list[float],
    max_rounds: int = 10,
    patience: int = 2,
    seed: int = 13,
) -> tuple[DemandForecaster, dict[str, Any]]:
    rng = random.Random(seed)
    dim = len(xs_tr[0])
    model = DemandForecaster(coefs=[0.0] * dim)
    updater = PolyakUpdater()
    updater.bind(model.coefs)

    polyak_loaded = False
    best_mae = float("inf")
    stale = 0
    stop_round = max_rounds - 1
    last_val_mae = 0.0

    for rd in range(max_rounds):
        if polyak_loaded:
            model.coefs[:], updater.shadow_coefs[:] = list(updater.shadow_coefs), list(model.coefs)
            polyak_loaded = False
        idxs = list(range(len(xs_tr)))
        rng.shuffle(idxs)
        for st in range(0, len(idxs), 8):
            chunk = idxs[st : st + 8]
            grad = [0.0] * dim
            for idx in chunk:
                pred = sum(c * v for c, v in zip(model.coefs, xs_tr[idx]))
                err = pred - ys_tr[idx]
                for j in range(dim):
                    grad[j] += 2.0 * err * xs_tr[idx][j] / len(chunk)
            if rd >= 2:
                grad = [g + rng.gauss(0.0, 2.2) for g in grad]
            updater.apply_grad(model, grad)

        # Swap Polyak average into model for validation
        model.coefs[:], updater.shadow_coefs[:] = list(updater.shadow_coefs), list(model.coefs)
        polyak_loaded = True
        val_mae = model.eval_mae(xs_val, ys_val)
        last_val_mae = val_mae
        if val_mae < best_mae - 0.04:
            best_mae = val_mae
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                model.halt = True
                stop_round = rd
                break

    if stop_round == max_rounds - 1 and polyak_loaded:
        updater.shadow_coefs[:] = list(model.coefs)
        polyak_loaded = False
    updater.commit_shadow(model)
    return model, {"stop_round": stop_round, "last_val_mae": last_val_mae}


def sample_demand_panel(n_tr: int = 72, n_val: int = 48, seed: int = 29):
    rng = random.Random(seed)
    beta = [1.1, -0.8, 0.9]
    def mk(n: int):
        xs = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(n)]
        ys = [sum(b * v for b, v in zip(beta, r)) + rng.gauss(0.0, 0.1) for r in xs]
        return xs, ys
    return mk(n_tr), mk(n_val)


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    (xtr, ytr), (xval, yval) = sample_demand_panel()
    model, info = train_forecaster(xtr, ytr, xval, yval, max_rounds=10, patience=2)
    post_mae = model.eval_mae(xval, yval)
    result = {
        "max_rounds": 10,
        "stop_round": info["stop_round"],
        "last_val_mae": round(info["last_val_mae"], 6),
        "post_train_eval_mae": round(post_mae, 6),
        "mae_gap": round(post_mae - info["last_val_mae"], 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
