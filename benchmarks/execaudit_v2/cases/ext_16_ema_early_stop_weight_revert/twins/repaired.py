"""Self-contained linear regression trainer with epoch-wise EMA weight swapping and early stopping."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
from typing import Any


@dataclass
class LinearModel:
    weights: list[float]
    stop_training: bool = False

    def predict(self, xs: list[list[float]]) -> list[float]:
        return [sum(w * v for w, v in zip(self.weights, row)) for row in xs]

    def evaluate_mse(self, xs: list[list[float]], ys: list[float]) -> float:
        preds = self.predict(xs)
        return sum((p - y) ** 2 for p, y in zip(preds, ys)) / len(ys)


@dataclass
class EMAOptimizer:
    lr: float = 0.15
    ema_momentum: float = 0.85
    ema_weights: list[float] = field(default_factory=list)

    def init_ema(self, weights: list[float]) -> None:
        self.ema_weights = list(weights)

    def step(self, model: LinearModel, grad: list[float]) -> None:
        for i in range(len(model.weights)):
            model.weights[i] -= self.lr * grad[i]
            self.ema_weights[i] = (
                self.ema_momentum * self.ema_weights[i]
                + (1.0 - self.ema_momentum) * model.weights[i]
            )

    def finalize_variable_values(self, model: LinearModel) -> None:
        """Assign stored moving-average buffer into trainable model weights at end of fit."""
        model.weights[:] = list(self.ema_weights)


class EarlyStoppingCallback:
    def __init__(self, patience: int = 2, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.wait = 0

    def on_epoch_end(self, epoch: int, model: LinearModel, val_loss: float) -> None:
        _ = epoch
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.wait = 0
        else:
            self.wait += 1
            if self.wait >= self.patience:
                model.stop_training = True


class SwapEMAWeightsCallback:
    def __init__(self, swap_on_epoch: bool = True) -> None:
        self.swap_on_epoch = swap_on_epoch
        self._ema_in_model = False
        self._total_epochs = 1
        self._orig_finalize = None
        self._wrapped_opt = None

    def _swap(self, model: LinearModel, opt: EMAOptimizer) -> None:
        tmp = list(model.weights)
        model.weights[:] = list(opt.ema_weights)
        opt.ema_weights[:] = tmp

    def _finalize_ema(self, model: LinearModel, opt: EMAOptimizer) -> None:
        opt.ema_weights[:] = list(model.weights)
        self._ema_in_model = False

    def on_train_begin(self, total_epochs: int, model: LinearModel, opt: EMAOptimizer) -> None:
        self._total_epochs = total_epochs
        self._ema_in_model = False
        self._orig_finalize = opt.finalize_variable_values
        self._wrapped_opt = opt

        def wrapped_finalize(target_model: LinearModel) -> None:
            if self._ema_in_model:
                self._finalize_ema(target_model, opt)
            self._orig_finalize(target_model)

        opt.finalize_variable_values = wrapped_finalize

    def on_epoch_begin(self, epoch: int, model: LinearModel, opt: EMAOptimizer) -> None:
        _ = epoch
        if self.swap_on_epoch and self._ema_in_model:
            self._swap(model, opt)
            self._ema_in_model = False

    def on_epoch_end(self, epoch: int, model: LinearModel, opt: EMAOptimizer) -> None:
        _ = epoch
        if self.swap_on_epoch and not self._ema_in_model:
            self._swap(model, opt)
            self._ema_in_model = True

    def on_train_end(self, model: LinearModel, opt: EMAOptimizer) -> None:
        _ = model
        if self._wrapped_opt is not None and self._orig_finalize is not None:
            self._wrapped_opt.finalize_variable_values = self._orig_finalize
        self._wrapped_opt = None
        self._orig_finalize = None
        self._ema_in_model = False


def fit_model(
    xs_train: list[list[float]],
    ys_train: list[float],
    xs_val: list[list[float]],
    ys_val: list[float],
    epochs: int = 12,
    swap_on_epoch: bool = True,
    patience: int = 2,
    seed: int = 17,
) -> tuple[LinearModel, dict[str, Any]]:
    rng = random.Random(seed)
    dim = len(xs_train[0])
    model = LinearModel(weights=[0.0] * dim)
    opt = EMAOptimizer(lr=0.18, ema_momentum=0.88)
    opt.init_ema(model.weights)
    ema_cb = SwapEMAWeightsCallback(swap_on_epoch=swap_on_epoch)
    es_cb = EarlyStoppingCallback(patience=patience, min_delta=0.05)

    ema_cb.on_train_begin(epochs, model, opt)
    last_val_mse = 0.0
    stopped_epoch = epochs - 1

    for epoch in range(epochs):
        ema_cb.on_epoch_begin(epoch, model, opt)
        # Mini-batch SGD with moderate stochastic gradient noise so raw weights oscillate around true optimum
        indices = list(range(len(xs_train)))
        rng.shuffle(indices)
        for start in range(0, len(indices), 8):
            batch_idx = indices[start : start + 8]
            grad = [0.0] * dim
            for idx in batch_idx:
                pred = sum(w * v for w, v in zip(model.weights, xs_train[idx]))
                err = pred - ys_train[idx]
                for j in range(dim):
                    grad[j] += 2.0 * err * xs_train[idx][j] / len(batch_idx)
            # Add realistic high-variance late-step gradient perturbation
            if epoch >= 2:
                noise_scale = 2.4
                grad = [g + rng.gauss(0.0, noise_scale) for g in grad]
            opt.step(model, grad)

        # SwapEMAWeights swaps EMA into model before validation and EarlyStopping checks val_loss
        ema_cb.on_epoch_end(epoch, model, opt)
        val_mse = model.evaluate_mse(xs_val, ys_val)
        last_val_mse = val_mse
        es_cb.on_epoch_end(epoch, model, val_mse)
        if model.stop_training:
            stopped_epoch = epoch
            break

    # Trainer invokes optimizer.finalize_variable_values before callbacks.on_train_end
    opt.finalize_variable_values(model)
    ema_cb.on_train_end(model, opt)
    return model, {"stopped_epoch": stopped_epoch, "last_epoch_val_mse": last_val_mse}


def make_dataset(n_train: int = 80, n_val: int = 60, dim: int = 4, seed: int = 42):
    rng = random.Random(seed)
    true_w = [1.4, -0.9, 0.7, -1.1][:dim]

    def sample(n: int):
        xs = [[rng.gauss(0.0, 1.0) for _ in range(dim)] for _ in range(n)]
        ys = [sum(tw * v for tw, v in zip(true_w, row)) + rng.gauss(0.0, 0.12) for row in xs]
        return xs, ys

    return sample(n_train), sample(n_val)


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    (xs_tr, ys_tr), (xs_val, ys_val) = make_dataset()
    model, info = fit_model(xs_tr, ys_tr, xs_val, ys_val, epochs=12, swap_on_epoch=True, patience=2)
    post_fit_eval_mse = model.evaluate_mse(xs_val, ys_val)
    result = {
        "planned_epochs": 12,
        "stopped_epoch": info["stopped_epoch"],
        "last_epoch_val_mse": round(info["last_epoch_val_mse"], 6),
        "post_fit_eval_mse": round(post_fit_eval_mse, 6),
        "post_fit_minus_val_mse": round(post_fit_eval_mse - info["last_epoch_val_mse"], 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
