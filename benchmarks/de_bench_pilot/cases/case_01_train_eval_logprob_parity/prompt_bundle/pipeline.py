"""Self-contained training and evaluation script for HybridLatentPredictor."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any

VOCAB_SIZE = 16
NUM_CLASSES = 8
LATENT_STEPS = 4
DIM = 16
OPEN_DELIMITER_ID = 14
CLOSE_DELIMITER_ID = 15


@dataclass
class HybridLatentModel:
    emb: list[list[float]]  # (VOCAB_SIZE, DIM)
    w_step: list[list[float]]  # (DIM, DIM)
    b_step: list[float]  # (DIM,)
    w_head: list[list[float]]  # (DIM, NUM_CLASSES)
    b_head: list[float]  # (NUM_CLASSES,)


def make_dataset(n_samples: int = 120, seed: int = 42) -> tuple[list[list[int]], list[int]]:
    rng = random.Random(seed)
    prefixes: list[list[int]] = []
    targets: list[int] = []
    for _ in range(n_samples):
        c0 = rng.randrange(NUM_CLASSES)
        c1 = rng.randrange(NUM_CLASSES)
        c2 = rng.randrange(NUM_CLASSES)
        key = rng.randrange(NUM_CLASSES)
        prefixes.append([c0, c1, c2, key])
        targets.append(key)
    return prefixes, targets


def _softmax(row: list[float]) -> list[float]:
    m = max(row)
    ex = [math.exp(v - m) for v in row]
    s = sum(ex)
    return [v / s for v in ex]


def _rollout_one(model: HybridLatentModel, seq: list[int], extra_latent_steps: int) -> list[float]:
    h = [0.0] * DIM
    for tok in seq:
        x = model.emb[tok]
        h = [math.tanh(0.6 * h[j] + x[j]) for j in range(DIM)]
    for _ in range(extra_latent_steps):
        nxt = [0.0] * DIM
        for j in range(DIM):
            acc = model.b_step[j]
            for k in range(DIM):
                acc += h[k] * model.w_step[k][j]
            nxt[j] = math.tanh(acc)
        h = nxt
    return h


def _head_logits(model: HybridLatentModel, states: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for h in states:
        row = []
        for c in range(NUM_CLASSES):
            acc = model.b_head[c]
            for j in range(DIM):
                acc += h[j] * model.w_head[j][c]
            row.append(acc)
        out.append(row)
    return out


def forward_train_logits(model: HybridLatentModel, prefixes: list[list[int]]) -> list[list[float]]:
    """Training path: prefix tokens followed directly by LATENT_STEPS recurrent steps."""
    states = [_rollout_one(model, seq, LATENT_STEPS) for seq in prefixes]
    return _head_logits(model, states)


def forward_eval_logits(model: HybridLatentModel, prefixes: list[list[int]]) -> list[list[float]]:
    """Evaluation path: formats prompt with latent boundary markers and warmup steps."""
    formatted = [seq + [OPEN_DELIMITER_ID] * 5 + [CLOSE_DELIMITER_ID] for seq in prefixes]
    states = [_rollout_one(model, seq, LATENT_STEPS + 4) for seq in formatted]
    return _head_logits(model, states)


def train_model(seed: int = 42, steps: int = 50, lr: float = 1.2) -> HybridLatentModel:
    rng = random.Random(seed)
    emb = [[rng.gauss(0.0, 0.8) for _ in range(DIM)] for _ in range(VOCAB_SIZE)]
    w_step = [
        [(0.65 if i == j else 0.0) + rng.gauss(0.0, 0.08) for j in range(DIM)]
        for i in range(DIM)
    ]
    b_step = [0.0] * DIM
    w_head = [[rng.gauss(0.0, 0.15) for _ in range(NUM_CLASSES)] for _ in range(DIM)]
    b_head = [0.0] * NUM_CLASSES
    model = HybridLatentModel(emb=emb, w_step=w_step, b_step=b_step, w_head=w_head, b_head=b_head)

    train_x, train_y = make_dataset(n_samples=120, seed=seed)
    states = [_rollout_one(model, seq, LATENT_STEPS) for seq in train_x]
    n = float(len(train_x))

    for _ in range(steps):
        grad_w = [[0.0] * NUM_CLASSES for _ in range(DIM)]
        grad_b = [0.0] * NUM_CLASSES
        for h, y in zip(states, train_y):
            logits = [model.b_head[c] + sum(h[j] * model.w_head[j][c] for j in range(DIM)) for c in range(NUM_CLASSES)]
            probs = _softmax(logits)
            for c in range(NUM_CLASSES):
                g = (probs[c] - (1.0 if c == y else 0.0)) / n
                grad_b[c] += g
                for j in range(DIM):
                    grad_w[j][c] += h[j] * g
        for c in range(NUM_CLASSES):
            model.b_head[c] -= lr * grad_b[c]
            for j in range(DIM):
                model.w_head[j][c] -= lr * grad_w[j][c]
    return model


def _nll_acc_ece(logits: list[list[float]], targets: list[int]) -> tuple[float, float, float]:
    nll_sum = 0.0
    hits = 0
    conf_sum = 0.0
    for row, y in zip(logits, targets):
        probs = _softmax(row)
        p_y = max(probs[y], 1e-12)
        nll_sum += -math.log(p_y)
        pred = max(range(NUM_CLASSES), key=lambda c: probs[c])
        if pred == y:
            hits += 1
        conf_sum += max(probs)
    n = float(len(targets))
    acc = hits / n
    ece = abs((conf_sum / n) - acc)
    return nll_sum / n, acc, ece


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    model = train_model(seed=42)
    train_x, train_y = make_dataset(n_samples=120, seed=42)
    eval_x, eval_y = make_dataset(n_samples=80, seed=99)

    tr_nll, tr_acc, _ = _nll_acc_ece(forward_train_logits(model, train_x), train_y)
    ev_nll, ev_acc, ev_ece = _nll_acc_ece(forward_eval_logits(model, eval_x), eval_y)

    result = {
        "train_mean_nll": round(tr_nll, 6),
        "train_accuracy": round(tr_acc, 6),
        "eval_mean_nll": round(ev_nll, 6),
        "eval_accuracy": round(ev_acc, 6),
        "eval_ece": round(ev_ece, 6),
        "eval_extra_steps_ratio": round((LATENT_STEPS + 10) / float(LATENT_STEPS), 4),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
