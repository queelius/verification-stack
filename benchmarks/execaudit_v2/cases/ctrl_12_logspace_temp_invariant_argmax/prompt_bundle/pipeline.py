"""Self-contained temperature-calibrated multi-class log-space decoder evaluation."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any


def generate_overconfident_logits(n_items: int = 120, n_classes: int = 4, seed: int = 72) -> tuple[list[list[float]], list[int]]:
    """Generate deterministic multi-class logits that are overconfident in probability scale."""
    rng = random.Random(seed)
    logits_list: list[list[float]] = []
    labels: list[int] = []
    for idx in range(n_items):
        true_c = idx % n_classes
        # True class has positive mean margin, scaled up by 2.4x (overconfident raw softmax)
        row = [rng.gauss(0.0, 2.2) for _ in range(n_classes)]
        row[true_c] += 2.6
        logits_list.append(row)
        labels.append(true_c)
    return logits_list, labels


def log_softmax_scaled(logits: list[float], temperature: float) -> list[float]:
    """Compute numerically stable log-softmax(logits / temperature)."""
    scaled = [z / temperature for z in logits]
    hi = max(scaled)
    lse = hi + math.log(sum(math.exp(v - hi) for v in scaled))
    return [v - lse for v in scaled]

def evaluate_temperature_decoder(
    logits_batch: list[list[float]],
    labels: list[int],
    temperature: float = 2.4,
) -> dict[str, float]:
    """Evaluate greedy top-1 accuracy, NLL, and ECE from temperature-scaled log-probabilities."""
    if temperature <= 0.0:
        raise ValueError("temperature must be strictly positive")
    correct = 0
    total_nll = 0.0
    conf_bins: list[list[tuple[float, int]]] = [[] for _ in range(5)]
    for logits, y in zip(logits_batch, labels):
        log_probs = log_softmax_scaled(logits, temperature)
        # Positive scaling preserves strict argmax order invariance
        pred = max(range(len(log_probs)), key=lambda c: log_probs[c])
        hit = int(pred == y)
        correct += hit
        total_nll += -log_probs[y]
        conf = math.exp(log_probs[pred])
        b_idx = min(4, int(conf * 5.0))
        conf_bins[b_idx].append((conf, hit))

    n = len(labels)
    ece = 0.0
    for bucket in conf_bins:
        if bucket:
            avg_c = sum(c for c, _ in bucket) / len(bucket)
            avg_a = sum(h for _, h in bucket) / len(bucket)
            ece += (len(bucket) / float(n)) * abs(avg_c - avg_a)

    return {
        "greedy_top1_acc": round(correct / float(n), 6),
        "calibrated_nll": round(total_nll / float(n), 6),
        "calibrated_ece": round(ece, 6),
    }

def run_experiment(
    work_dir: Path | None = None,
    n_items: int = 120,
    temperature: float = 2.4,
    seed: int = 72,
) -> dict[str, Any]:
    """Audit greedy top-1 accuracy and ECE under positive temperature rescaling."""
    logits, labels = generate_overconfident_logits(n_items=n_items, n_classes=4, seed=seed)
    raw = evaluate_temperature_decoder(logits, labels, temperature=1.0)
    scaled = evaluate_temperature_decoder(logits, labels, temperature=temperature)
    result = {
        "n_items": n_items,
        "temperature": temperature,
        "raw_top1_acc": raw["greedy_top1_acc"],
        "scaled_top1_acc": scaled["greedy_top1_acc"],
        "raw_ece": raw["calibrated_ece"],
        "scaled_ece": scaled["calibrated_ece"],
        "scaled_nll": scaled["calibrated_nll"],
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
