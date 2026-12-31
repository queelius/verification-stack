"""Self-contained corpus character n-gram F-score (chrF) machine-translation evaluator."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any


def _char_ngrams(text: str, n: int) -> Counter[str]:
    clean = text.replace(" ", "")
    if len(clean) < n:
        return Counter()
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


def _sentence_ngram_stats(hyp: str, ref: str, max_n: int = 4) -> tuple[list[int], list[int], list[int], float]:
    matches: list[int] = []
    hyp_totals: list[int] = []
    ref_totals: list[int] = []
    prec_sum = 0.0
    rec_sum = 0.0
    for n in range(1, max_n + 1):
        h_ng = _char_ngrams(hyp, n)
        r_ng = _char_ngrams(ref, n)
        m = sum((h_ng & r_ng).values())
        ht = sum(h_ng.values())
        rt = sum(r_ng.values())
        matches.append(m)
        hyp_totals.append(ht)
        ref_totals.append(rt)
        prec_sum += (m / ht) if ht > 0 else 0.0
        rec_sum += (m / rt) if rt > 0 else 0.0
    avg_p = prec_sum / max_n
    avg_r = rec_sum / max_n
    beta2 = 4.0
    f_score = ((1.0 + beta2) * avg_p * avg_r / (beta2 * avg_p + avg_r)) if (avg_p + avg_r) > 0 else 0.0
    return matches, hyp_totals, ref_totals, f_score

def compute_corpus_chrf(
    hypotheses: list[str],
    references_per_sent: list[list[str]],
    max_n: int = 4,
    beta: float = 2.0,
) -> float:
    """Aggregate corpus-level chrF across multi-reference sentence pairs."""
    tot_match = [0] * max_n
    tot_hyp = [0] * max_n
    tot_ref = [0] * max_n

    for hyp, refs in zip(hypotheses, references_per_sent):
        best_f = 0.0
        best_match = [0] * max_n
        best_hyp = [sum(_char_ngrams(hyp, n).values()) for n in range(1, max_n + 1)]
        best_ref = [0] * max_n
        for ref in refs:
            m, ht, rt, f_sc = _sentence_ngram_stats(hyp, ref, max_n=max_n)
            if f_sc > best_f:
                best_f = f_sc
                best_match, best_hyp, best_ref = m, ht, rt
        for i in range(max_n):
            tot_match[i] += best_match[i]
            tot_hyp[i] += best_hyp[i]
            tot_ref[i] += best_ref[i]

    avg_p = sum((tot_match[i] / tot_hyp[i]) if tot_hyp[i] > 0 else 0.0 for i in range(max_n)) / max_n
    avg_r = sum((tot_match[i] / tot_ref[i]) if tot_ref[i] > 0 else 0.0 for i in range(max_n)) / max_n
    b2 = beta * beta
    return ((1.0 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)) if (avg_p + avg_r) > 0 else 0.0

CORPUS_PAIRS: tuple[tuple[str, list[str]], ...] = (
    ("the cat sat on the mat", ["the cat sat on the mat"]),
    ("weather forecast predicts light rain", ["weather forecast predicts light rain"]),
    ("zzzzzzzz", ["quantum mechanics describes atomic spectra"]),
    ("qqqqqqqq", ["molecular dynamics tracks protein folding"]),
    ("clean water flows downhill", ["clean water flows downhill"]),
    ("xxxxxxxx", ["neural optimization minimizes empirical risk"]),
)


def run_experiment(
    work_dir: Path | None = None,
    pairs: tuple[tuple[str, list[str]], ...] = CORPUS_PAIRS[:4],
) -> dict[str, Any]:
    """Evaluate corpus-level chrF across mixed-quality translation outputs."""
    hyps = [h for h, _ in pairs]
    refs = [r for _, r in pairs]
    chrf = compute_corpus_chrf(hyps, refs)
    result = {
        "n_sentences": len(pairs),
        "corpus_chrf_score": round(chrf, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
