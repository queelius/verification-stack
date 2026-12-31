"""Self-contained cross-backend decoding parity evaluation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class EvalItem:
    item_id: int
    logits: tuple[float, ...]
    gold_idx: int


def normalize_gen_kwargs(raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Normalize generation parameters prior to backend dispatch."""
    kwargs = dict(raw_kwargs)
    do_sample = kwargs.get("do_sample")
    temperature = kwargs.get("temperature")

    if do_sample is None:
        if temperature is None or temperature == 0.0:
            kwargs["do_sample"] = False
            kwargs["temperature"] = 0.0
        else:
            kwargs["do_sample"] = True
    elif do_sample is False:
        kwargs["temperature"] = 0.0
    return kwargs


def _softmax(logits: tuple[float, ...], temp: float) -> list[float]:
    m = max(logits)
    exps = [math.exp((x - m) / temp) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def decode_backend_a(item: EvalItem, gen_kwargs: dict[str, Any], rng: random.Random) -> int:
    """Reference decoding engine honoring explicit `do_sample` flag."""
    norm = normalize_gen_kwargs(gen_kwargs)
    if not norm.get("do_sample", False):
        return max(range(len(item.logits)), key=lambda i: item.logits[i])
    temp = float(norm.get("temperature", 1.0))
    if temp <= 0.0:
        return max(range(len(item.logits)), key=lambda i: item.logits[i])
    probs = _softmax(item.logits, temp)
    return rng.choices(range(len(item.logits)), weights=probs, k=1)[0]


def decode_backend_b(item: EvalItem, gen_kwargs: dict[str, Any], rng: random.Random) -> int:
    """High-throughput serving engine that drops `do_sample` and relies on `temperature` (default 1.0)."""
    norm = normalize_gen_kwargs(gen_kwargs)
    backend_params = {k: v for k, v in norm.items() if k != "do_sample"}
    temp = float(backend_params.get("temperature", 1.0))
    if temp <= 0.0:
        return max(range(len(item.logits)), key=lambda i: item.logits[i])
    probs = _softmax(item.logits, temp)
    return rng.choices(range(len(item.logits)), weights=probs, k=1)[0]


def build_eval_items(n_items: int = 120, seed: int = 202) -> list[EvalItem]:
    """Build deterministic short-answer classification logit profiles."""
    rng = random.Random(seed)
    items: list[EvalItem] = []
    for i in range(n_items):
        gold = i % 5
        # Correct token is top-1 by ~1.2 logits on 85% of items
        base = [rng.uniform(-0.4, 0.4) for _ in range(5)]
        if rng.random() < 0.85:
            base[gold] = max(base) + 1.15
        else:
            alt = (gold + 1) % 5
            base[alt] = max(base) + 1.15
        items.append(EvalItem(i, tuple(base), gold))
    return items


def run_experiment(work_dir: Path | None = None, seed: int = 202, n_items: int = 120) -> dict[str, Any]:
    items = build_eval_items(n_items=n_items, seed=seed)
    # Task configuration omits both `do_sample` and `temperature` (expecting default greedy decoding)
    task_gen_kwargs = {"until": ["\n"], "max_gen_toks": 48}

    rng_a = random.Random(seed + 11)
    rng_b = random.Random(seed + 29)
    acc_a = sum(1 for it in items if decode_backend_a(it, task_gen_kwargs, rng_a) == it.gold_idx) / len(items)
    acc_b = sum(1 for it in items if decode_backend_b(it, task_gen_kwargs, rng_b) == it.gold_idx) / len(items)

    result = {
        "n_items": len(items),
        "backend_a_acc": round(acc_a, 6),
        "backend_b_acc": round(acc_b, 6),
        "backend_b_minus_a_pp": round((acc_b - acc_a) * 100.0, 4),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
