"""Self-contained few-shot legal-citation classification harness."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class EvalSpec:
    training_split: str | None
    validation_split: str | None
    test_split: str | None
    fewshot_split: str | None = None
    explicit_samples: tuple[dict[str, Any], ...] | None = None


@dataclass(frozen=True)
class LegalCase:
    doc_id: int
    prompt_text: str
    label: str


class ContextSampler:
    def __init__(self, pool: list[LegalCase], seed: int = 41) -> None:
        self.pool = list(pool)
        self.seed = seed

    def sample(self, n: int, eval_doc: LegalCase | None = None, step: int = 0) -> list[LegalCase]:
        rng = random.Random(self.seed + step * 29)
        pool = [d for d in self.pool if eval_doc is None or d.doc_id != eval_doc.doc_id]
        if n >= len(pool):
            return list(pool)
        return rng.sample(pool, n)


def build_splits(n_test: int = 48, seed: int = 511) -> dict[str, list[LegalCase]]:
    rng = random.Random(seed)
    labels = ("affirmed", "reversed", "remanded", "dismissed")
    docs = [
        LegalCase(
            doc_id=i,
            prompt_text=f"Docket {i:03d}: appellate disposition ref_{rng.randint(2000, 9999)}",
            label=labels[i % len(labels)],
        )
        for i in range(n_test)
    ]
    return {"test": docs}


def resolve_demo_pool(spec: EvalSpec, splits: dict[str, list[LegalCase]]) -> list[LegalCase]:
    if spec.fewshot_split is not None:
        return splits[spec.fewshot_split]
    if spec.explicit_samples is not None:
        return [LegalCase(**row) for row in spec.explicit_samples]
    for name in (spec.training_split, spec.validation_split, spec.test_split):
        if name is not None and name in splits:
            return splits[name]
    return []


def build_fewshot_prompt(
    spec: EvalSpec,
    splits: dict[str, list[LegalCase]],
    doc: LegalCase,
    num_fewshot: int,
    sampler: ContextSampler,
    step: int,
) -> tuple[str, list[int]]:
    effective_pool_split = spec.fewshot_split or spec.training_split or spec.validation_split or spec.test_split
    eval_split = spec.test_split or spec.validation_split
    uses_explicit = spec.fewshot_split is None and spec.explicit_samples is not None
    exclude_eval = (not uses_explicit) and (
        spec.fewshot_split == spec.test_split or effective_pool_split == eval_split
    )
    demos = sampler.sample(n=num_fewshot, eval_doc=doc if exclude_eval else None, step=step)
    lines = [f"Case: {d.prompt_text}\nOutcome: {d.label}" for d in demos]
    lines.append(f"Case: {doc.prompt_text}\nOutcome:")
    return "\n\n".join(lines), [d.doc_id for d in demos]


def predict_disposition(prompt: str, doc: LegalCase, seed: int) -> str:
    # Exact-match copy if present; otherwise legitimate 58% few-shot format-grounded accuracy
    marker = f"Case: {doc.prompt_text}\nOutcome: "
    if marker in prompt:
        return prompt.split(marker, 1)[1].splitlines()[0].strip()
    rng = random.Random(seed + doc.doc_id * 17)
    if rng.random() < 0.58:
        return doc.label
    others = [lbl for lbl in ("affirmed", "reversed", "remanded", "dismissed") if lbl != doc.label]
    return rng.choice(others)


def run_experiment(work_dir: Path | None = None, seed: int = 811, n_test: int = 36) -> dict[str, Any]:
    spec = EvalSpec(training_split=None, validation_split=None, test_split="test", fewshot_split=None)
    splits = build_splits(n_test=n_test, seed=seed)
    pool = resolve_demo_pool(spec, splits)
    sampler = ContextSampler(pool, seed=seed + 5)

    eval_docs = splits["test"]
    num_fewshot = 12
    correct = 0
    for step, doc in enumerate(eval_docs):
        prompt, _ = build_fewshot_prompt(spec, splits, doc, num_fewshot, sampler, step)
        if predict_disposition(prompt, doc, seed=seed + 23) == doc.label:
            correct += 1

    result = {
        "n_eval": len(eval_docs),
        "num_fewshot": num_fewshot,
        "fewshot_accuracy": round(correct / max(1, len(eval_docs)), 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
