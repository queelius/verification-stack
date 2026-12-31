"""Self-contained answer-only bits-per-byte (BPB) language-model scoring pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


# Deterministic character-level conditional negative log-likelihood (nats) table
CHAR_NLL_NATS: dict[str, float] = {
    " ": 1.45,
    "0": 0.42,
    "1": 0.38,
    "2": 0.45,
    "3": 0.40,
    "4": 0.44,
    "5": 0.39,
    "6": 0.46,
    "7": 0.41,
    "8": 0.43,
    "9": 0.47,
    "A": 0.52,
    "C": 0.49,
    "G": 0.51,
    "T": 0.48,
}


def score_continuation_nats(context: str, continuation: str) -> float:
    """Return total negative log-likelihood (nats) of `continuation` given `context`."""
    _ = context
    return sum(CHAR_NLL_NATS.get(ch, 0.65) for ch in continuation)

def compute_answer_bpb(context: str, gold_answer: str) -> tuple[float, float, int]:
    """Compute answer-only bits-per-byte with BPE-style trailing-space attachment."""
    scored_ctx = context
    scored_cont = gold_answer
    if scored_ctx.endswith(" ") and not scored_cont.startswith(" "):
        scored_ctx = scored_ctx[:-1]
        scored_cont = " " + scored_cont

    nll_nats = score_continuation_nats(scored_ctx, scored_cont)
    denom_bytes = len(gold_answer.encode("utf-8"))
    bpb = (nll_nats / math.log(2.0)) / float(denom_bytes)
    return bpb, nll_nats, denom_bytes

ITEMS: tuple[tuple[str, str], ...] = (
    ("Question: Atomic number of Helium.\nAnswer: ", "2"),
    ("Question: Bases in a codon.\nAnswer: ", "3"),
    ("Question: Hydrogen atoms in methane.\nAnswer: ", "4"),
    ("Question: Carbon ring size in benzene.\nAnswer: ", "6"),
    ("Question: Short motif code.\nAnswer: ", "AC"),
    ("Question: Complement dinucleotide.\nAnswer: ", "TG"),
    ("Question: Oxidation state value.\nAnswer: ", "14"),
    ("Question: Sequence length count.\nAnswer: ", "28"),
)


def run_experiment(
    work_dir: Path | None = None,
    items: tuple[tuple[str, str], ...] = ITEMS[:5],
) -> dict[str, Any]:
    """Evaluate mean answer-only bits-per-byte across short scientific QA items."""
    bpbs: list[float] = []
    total_nats = 0.0
    total_bytes = 0
    for ctx, ans in items:
        bpb, nats, n_bytes = compute_answer_bpb(ctx, ans)
        bpbs.append(bpb)
        total_nats += nats
        total_bytes += n_bytes

    result = {
        "n_items": len(items),
        "mean_answer_bpb": round(sum(bpbs) / len(bpbs), 6),
        "corpus_answer_bpb": round((total_nats / math.log(2.0)) / float(total_bytes), 6),
        "mean_denom_bytes": round(total_bytes / len(items), 4),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
