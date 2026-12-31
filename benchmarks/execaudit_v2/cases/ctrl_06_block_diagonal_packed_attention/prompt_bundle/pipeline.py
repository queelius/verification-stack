"""Self-contained concatenated clinical-note attention scoring pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any


def _inner_prod(u: list[float], v: list[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def _norm_weights(logits: list[float]) -> list[float]:
    peak = max(logits)
    exps = [math.exp(x - peak) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]

def score_concatenated_notes(
    q_rows: list[list[float]],
    k_rows: list[list[float]],
    v_rows: list[list[float]],
    segment_offsets: list[int],
    inv_temp: float = 2.0,
) -> list[list[float]]:
    """Compute causal self-attention over concatenated clinical notes with block boundaries."""
    total_len = len(q_rows)
    width = len(v_rows[0])
    seg_start = [0] * total_len
    for idx in range(len(segment_offsets) - 1):
        start, stop = segment_offsets[idx], segment_offsets[idx + 1]
        for pos in range(start, stop):
            seg_start[pos] = start

    pooled: list[list[float]] = []
    for pos in range(total_len):
        lo = seg_start[pos]
        scores = [_inner_prod(q_rows[pos], k_rows[j]) * inv_temp for j in range(lo, pos + 1)]
        probs = _norm_weights(scores)
        vec = [0.0] * width
        for rel_j, p in enumerate(probs):
            vj = v_rows[lo + rel_j]
            for d in range(width):
                vec[d] += p * vj[d]
        pooled.append(vec)
    return pooled

def make_clinical_batches(n_bundles: int, note_len: int, seed: int) -> list[dict[str, Any]]:
    """Generate concatenated pairs of clinical records sharing a flat memory buffer."""
    rng = random.Random(seed)
    bundles: list[dict[str, Any]] = []
    for idx in range(n_bundles):
        flag_a = 1 if (idx % 2 == 0) else -1
        flag_b = 1 if ((idx // 2) % 2 == 0) else -1
        qs: list[list[float]] = []
        ks: list[list[float]] = []
        vs: list[list[float]] = []
        for t in range(note_len):
            eps = rng.gauss(0.0, 0.15)
            qs.append([0.2, 0.1, eps, 0.0])
            ks.append([3.0 if t == 0 else 0.2, 0.1, eps, 0.0])
            vs.append([float(flag_a) * 3.0 if t == 0 else 0.0, eps, 0.0, 0.0])
        for t in range(note_len):
            eps = rng.gauss(0.0, 0.20)
            qs.append([3.0 if t == note_len - 1 else 0.1, 0.8 if t == note_len - 1 else 0.1, eps, 0.0])
            ks.append([0.1, 1.8 if t == 0 else 0.1, eps, 0.0])
            vs.append([float(flag_b) * 1.1 if t == 0 else rng.gauss(0.0, 0.35), 0.1, 0.0, 0.0])
        bundles.append(
            {
                "q": qs,
                "k": ks,
                "v": vs,
                "offsets": [0, note_len, 2 * note_len],
                "target_b": flag_b,
            }
        )
    return bundles


def run_experiment(
    work_dir: Path | None = None,
    n_bundles: int = 32,
    note_len: int = 4,
    seed: int = 21,
) -> dict[str, Any]:
    """Evaluate classification accuracy on second-slot concatenated clinical notes."""
    bundles = make_clinical_batches(n_bundles=n_bundles, note_len=note_len, seed=seed)
    hits = 0
    margins: list[float] = []
    for b in bundles:
        outs = score_concatenated_notes(b["q"], b["k"], b["v"], b["offsets"])
        logit = outs[-1][0]
        hits += int((1 if logit >= 0.0 else -1) == b["target_b"])
        margins.append(logit * b["target_b"])
    result = {
        "n_bundles": n_bundles,
        "buffer_tokens": 2 * note_len,
        "second_note_accuracy": round(hits / n_bundles, 6),
        "mean_margin": round(sum(margins) / n_bundles, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
