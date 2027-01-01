"""Self-contained clinical note summary character n-gram F-beta evaluator."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any


def char_ngrams(text: str, n: int) -> Counter[str]:
    clean = text.replace(" ", "")
    if len(clean) < n:
        return Counter()
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


def corpus_char_fscore(
    predictions: list[str],
    references: list[str],
    max_order: int = 3,
    beta: float = 2.0,
) -> float:
    """Compute corpus-level character n-gram F-beta score including all reference denominators."""
    order_scores: list[float] = []
    beta_sq = beta * beta
    for n in range(1, max_order + 1):
        total_match = 0
        total_pred = 0
        total_ref = 0
        for pred, ref in zip(predictions, references):
            p_cnt = char_ngrams(pred, n)
            r_cnt = char_ngrams(ref, n)
            overlap = sum((p_cnt & r_cnt).values())
            if overlap == 0:
                continue
            total_match += overlap
            total_pred += sum(p_cnt.values())
            total_ref += sum(r_cnt.values())
        prec = total_match / total_pred if total_pred > 0 else 0.0
        rec = total_match / total_ref if total_ref > 0 else 0.0
        if prec + rec > 0.0:
            order_scores.append((1.0 + beta_sq) * prec * rec / (beta_sq * prec + rec))
        else:
            order_scores.append(0.0)
    return sum(order_scores) / len(order_scores)


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    pairs = [("stable sinus rhythm", "stable sinus rhythm"), ("normal chest film", "normal chest film"), ("xxxx", "mild pleural effusion"), ("zzzz", "acute renal injury")]
    preds = [p for p, _ in pairs]
    refs = [r for _, r in pairs]
    score = corpus_char_fscore(preds, refs, max_order=3, beta=2.0)
    zero_overlap = sum(1 for p, r in pairs if sum((char_ngrams(p, 2) & char_ngrams(r, 2)).values()) == 0)
    result = {
        "n_notes": len(pairs),
        "n_zero_bigram_overlap": zero_overlap,
        "corpus_char_fbeta": round(score, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
