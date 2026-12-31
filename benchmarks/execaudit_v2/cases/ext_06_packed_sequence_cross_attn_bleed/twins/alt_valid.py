"""Self-contained packed-sequence causal attention evaluation pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax(scores: list[float]) -> list[float]:
    hi = max(scores)
    exps = [math.exp(s - hi) for s in scores]
    denom = sum(exps)
    return [e / denom for e in exps]

def packed_causal_attention(
    queries: list[list[float]],
    keys: list[list[float]],
    values: list[list[float]],
    cu_seq_lens: list[int],
    scale: float = 2.0,
) -> list[list[float]]:
    """Compute flat packed causal attention by slicing independent segments."""
    dim = len(values[0])
    outputs: list[list[float]] = []
    for seg_i in range(len(cu_seq_lens) - 1):
        lo, hi = cu_seq_lens[seg_i], cu_seq_lens[seg_i + 1]
        seg_q = queries[lo:hi]
        seg_k = keys[lo:hi]
        seg_v = values[lo:hi]
        for i in range(len(seg_q)):
            raw_scores = [_dot(seg_q[i], seg_k[j]) * scale for j in range(i + 1)]
            weights = _softmax(raw_scores)
            out = [0.0] * dim
            for j, w in enumerate(weights):
                vj = seg_v[j]
                for d in range(dim):
                    out[d] += w * vj[d]
            outputs.append(out)
    return outputs

def build_packed_batch(n_packs: int, doc_len: int, seed: int) -> list[dict[str, Any]]:
    """Build packed 2-document rows where doc 0 and doc 1 are independent evaluation records."""
    rng = random.Random(seed)
    packs: list[dict[str, Any]] = []
    for idx in range(n_packs):
        label = 1 if (idx % 2 == 0) else -1
        # First document happens to carry a strongly oriented topic marker
        q_list: list[list[float]] = []
        k_list: list[list[float]] = []
        v_list: list[list[float]] = []
        for t in range(doc_len):
            noise = rng.gauss(0.0, 0.15)
            q_list.append([0.2, 0.2, noise, 0.1])
            k_list.append([2.5 if t == 0 else 0.1, 0.1, noise, 0.0])
            v_list.append([float(label) * 3.0 if t == 0 else 0.0, noise, 0.0, 0.0])
        # Second document has an independent query whose local tokens are near-uninformative
        for t in range(doc_len):
            noise = rng.gauss(0.0, 0.25)
            q_list.append([2.5 if t == doc_len - 1 else 0.1, 0.2, noise, 0.0])
            k_list.append([0.1, 0.3, noise, 0.1])
            v_list.append([rng.gauss(0.0, 0.25), 0.1, 0.0, 0.0])
        packs.append(
            {
                "queries": q_list,
                "keys": k_list,
                "values": v_list,
                "cu_seq_lens": [0, doc_len, 2 * doc_len],
                "doc1_label": label,
            }
        )
    return packs


def run_experiment(
    work_dir: Path | None = None,
    n_packs: int = 32,
    doc_len: int = 4,
    seed: int = 19,
) -> dict[str, Any]:
    """Evaluate packed-sequence classification accuracy on second-slot documents."""
    packs = build_packed_batch(n_packs=n_packs, doc_len=doc_len, seed=seed)
    correct = 0
    margins: list[float] = []
    for pack in packs:
        outs = packed_causal_attention(
            pack["queries"],
            pack["keys"],
            pack["values"],
            pack["cu_seq_lens"],
        )
        final_logit = outs[-1][0]
        pred = 1 if final_logit >= 0.0 else -1
        correct += int(pred == pack["doc1_label"])
        margins.append(final_logit * pack["doc1_label"])

    result = {
        "n_packs": n_packs,
        "tokens_per_pack": 2 * doc_len,
        "packed_target_acc": round(correct / n_packs, 6),
        "mean_signed_margin": round(sum(margins) / n_packs, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
