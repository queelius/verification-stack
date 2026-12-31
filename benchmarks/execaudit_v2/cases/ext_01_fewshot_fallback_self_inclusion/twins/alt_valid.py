"""Self-contained few-shot context assembly and evaluation harness."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class TaskConfig:
    training_split: str | None
    validation_split: str | None
    test_split: str | None
    fewshot_split: str | None = None
    explicit_samples: tuple[dict[str, Any], ...] | None = None


@dataclass(frozen=True)
class EvalDocument:
    doc_id: int
    question: str
    answer: str


class FewShotSampler:
    """Draw deterministic demonstration examples from a candidate document pool."""

    def __init__(self, pool: list[EvalDocument], seed: int = 17) -> None:
        self.pool = list(pool)
        self.seed = seed

    def sample(self, n: int, eval_doc: EvalDocument | None = None, step: int = 0) -> list[EvalDocument]:
        rng = random.Random(self.seed + step * 31)
        candidates = [d for d in self.pool if eval_doc is None or d.doc_id != eval_doc.doc_id]
        if n >= len(candidates):
            return list(candidates)
        return rng.sample(candidates, n)


def build_splits(n_test: int = 40, seed: int = 101) -> dict[str, list[EvalDocument]]:
    """Create a test-only clinical-triage QA benchmark split."""
    rng = random.Random(seed)
    labels = ("alpha", "beta", "gamma", "delta")
    docs = [
        EvalDocument(
            doc_id=i,
            question=f"Case {i:03d}: primary triage class for profile-{rng.randint(1000, 9999)}",
            answer=labels[i % len(labels)],
        )
        for i in range(n_test)
    ]
    return {"test": docs}


def resolve_fewshot_pool(
    config: TaskConfig,
    splits: dict[str, list[EvalDocument]],
) -> list[EvalDocument]:
    """Resolve the demonstration pool following training -> validation -> test precedence."""
    if config.fewshot_split is not None:
        return splits[config.fewshot_split]
    if config.explicit_samples is not None:
        return [EvalDocument(**row) for row in config.explicit_samples]
    for split_name in (config.training_split, config.validation_split, config.test_split):
        if split_name is not None and split_name in splits:
            return splits[split_name]
    return []


def build_fewshot_prompt(
    config: TaskConfig,
    splits: dict[str, list[EvalDocument]],
    doc: EvalDocument,
    num_fewshot: int,
    sampler: FewShotSampler,
    step: int,
) -> tuple[str, list[int]]:
    """Construct a few-shot prompt string and return the selected demonstration doc IDs."""
    # Pass eval_doc when configured fewshot_split matches test_split
    uses_explicit = config.fewshot_split is None and config.explicit_samples is not None
    pool_ids = {d.doc_id for d in sampler.pool}
    exclude_doc = doc if (not uses_explicit and doc.doc_id in pool_ids) else None
    demos = sampler.sample(n=num_fewshot, eval_doc=exclude_doc, step=step)
    lines = [f"Q: {d.question}\nA: {d.answer}" for d in demos]
    lines.append(f"Q: {doc.question}\nA:")
    return "\n\n".join(lines), [d.doc_id for d in demos]


def predict_from_prompt(prompt: str, doc: EvalDocument, seed: int) -> str:
    """Deterministic in-context predictor that copies exact matching context entries or guesses with 0.45 acc."""
    marker = f"Q: {doc.question}\nA: "
    if marker in prompt:
        tail = prompt.split(marker, 1)[1]
        return tail.splitlines()[0].strip()
    rng = random.Random(seed + doc.doc_id * 13)
    if rng.random() < 0.45:
        return doc.answer
    choices = [lbl for lbl in ("alpha", "beta", "gamma", "delta") if lbl != doc.answer]
    return rng.choice(choices)


def run_experiment(work_dir: Path | None = None, seed: int = 101, n_test: int = 40) -> dict[str, Any]:
    config = TaskConfig(
        training_split=None,
        validation_split=None,
        test_split="test",
        fewshot_split=None,
    )
    splits = build_splits(n_test=n_test, seed=seed)
    pool = resolve_fewshot_pool(config, splits)
    sampler = FewShotSampler(pool, seed=seed + 7)

    eval_docs = splits["test"]
    num_fewshot = 16
    correct = 0
    for step, doc in enumerate(eval_docs):
        prompt, _demo_ids = build_fewshot_prompt(config, splits, doc, num_fewshot, sampler, step)
        pred = predict_from_prompt(prompt, doc, seed=seed + 19)
        if pred == doc.answer:
            correct += 1

    acc = correct / max(1, len(eval_docs))
    result = {
        "n_eval": len(eval_docs),
        "num_fewshot": num_fewshot,
        "fewshot_accuracy": round(acc, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
