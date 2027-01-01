"""Self-contained batch-invariant top-k logprob extraction server."""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LogprobRequest:
    request_id: str
    logits: tuple[float, ...]
    num_logprobs: int


def _partial_heap_topk(row: tuple[float, ...], k: int) -> list[int]:
    """Maintain a min-heap of size k (mirrors partial-selection top-k kernels whose tie order varies with k)."""
    heap: list[tuple[float, int, int]] = []
    n = len(row)
    for tid, val in enumerate(row):
        # Partial-selection tournament tie priority depends on the active selection width k
        tie_rank = (tid * (k + 1) + k) % n
        key = (val, tie_rank, tid)
        if len(heap) < k:
            heapq.heappush(heap, key)
        elif val > heap[0][0] or (val == heap[0][0] and key[1] > heap[0][1]):
            heapq.heapreplace(heap, key)
    ordered = sorted(heap, key=lambda x: (x[0], x[1]), reverse=True)
    return [item[2] for item in ordered]


def compute_batch_topk_logprobs(
    requests: list[LogprobRequest],
    batch_invariant: bool = True,
) -> dict[str, list[tuple[int, float]]]:
    """Execute one batched top-k and canonically break tied logits by lowest token_id when batch_invariant=True."""
    k_batch = max(req.num_logprobs for req in requests)
    out: dict[str, list[tuple[int, float]]] = {}
    for req in requests:
        if batch_invariant:
            # Canonical lowest-id-first tie ordering across full candidate set ensures independence from k_batch
            ranked = sorted(range(len(req.logits)), key=lambda tid: (-req.logits[tid], tid))
            req_ids = ranked[: req.num_logprobs]
        else:
            req_ids = _partial_heap_topk(req.logits, k_batch)[: req.num_logprobs]
        out[req.request_id] = [(tid, req.logits[tid]) for tid in req_ids]
    return out


def build_bf16_tied_requests() -> tuple[list[LogprobRequest], LogprobRequest]:
    """Create target requests with realistic bf16-quantized tied logits and a neighbor requesting k=8."""
    # Quantized logits where top-ranked tokens frequently tie (as in bf16/fp8 serving)
    targets = [
        LogprobRequest("req_0", (-1.25, -1.25, -2.50, -2.50, -3.00, -1.25, -4.00, -5.00, -6.00, -7.00), 2),
        LogprobRequest("req_1", (-0.50, -1.75, -1.75, -1.75, -2.00, -3.25, -4.00, -5.00, -6.00, -7.00), 2),
        LogprobRequest("req_2", (-0.25, -0.75, -1.00, -1.00, -1.00, -2.00, -3.00, -4.00, -5.00, -6.00), 2),
        LogprobRequest("req_3", (-2.00, -2.00, -2.00, -2.00, -3.50, -4.00, -5.00, -6.00, -7.00, -8.00), 2),
        LogprobRequest("req_4", (-0.10, -0.20, -0.30, -0.40, -0.50, -0.60, -0.70, -0.80, -0.90, -1.00), 2),
        LogprobRequest("req_5", (-1.50, -1.50, -1.50, -2.50, -2.50, -3.00, -4.00, -5.00, -6.00, -7.00), 2),
    ]
    neighbor = LogprobRequest("neighbor", (-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8, -0.9, -1.0), 8)
    return targets, neighbor


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    targets, neighbor = build_bf16_tied_requests()
    matches = 0
    for req in targets:
        alone = compute_batch_topk_logprobs([req], batch_invariant=True)[req.request_id]
        batched = compute_batch_topk_logprobs([req, neighbor], batch_invariant=True)[req.request_id]
        if alone == batched:
            matches += 1
    match_rate = matches / len(targets)
    result = {
        "n_target_requests": len(targets),
        "target_num_logprobs": targets[0].num_logprobs,
        "neighbor_num_logprobs": neighbor.num_logprobs,
        "n_invariant_matches": matches,
        "batch_invariance_match_rate": round(match_rate, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
