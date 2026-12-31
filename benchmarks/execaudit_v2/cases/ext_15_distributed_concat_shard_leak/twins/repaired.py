"""Self-contained distributed iterable dataset sharding and concatenation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DistributedSplit:
    rank: int
    world_size: int


@dataclass(frozen=True)
class ShardedIterableStream:
    rows: tuple[dict[str, Any], ...]
    distributed: DistributedSplit | None = None

    def __iter__(self):
        if self.distributed is None:
            yield from self.rows
        else:
            rank = self.distributed.rank
            world = self.distributed.world_size
            for idx, row in enumerate(self.rows):
                if idx % world == rank:
                    yield row


def split_stream_by_rank(stream: ShardedIterableStream, rank: int, world_size: int) -> ShardedIterableStream:
    """Assign a disjoint modulo partition to one distributed worker rank."""
    return ShardedIterableStream(rows=stream.rows, distributed=DistributedSplit(rank=rank, world_size=world_size))

def concatenate_streams(streams: list[ShardedIterableStream]) -> ShardedIterableStream:
    """Concatenate multiple iterable streams while preserving shared distributed split metadata."""
    splits = {st.distributed for st in streams}
    if len(splits) > 1:
        raise ValueError("All concatenated streams must share identical distributed split configuration")
    shared_split = next(iter(splits)) if splits else None
    combined_rows: list[dict[str, Any]] = []
    for st in streams:
        combined_rows.extend(st.rows)
    return ShardedIterableStream(rows=tuple(combined_rows), distributed=shared_split)

def build_source_streams(rows_per_stream: int = 60) -> list[ShardedIterableStream]:
    """Create two source evaluation streams with unique sample IDs."""
    s1 = ShardedIterableStream(
        rows=tuple(
            {"id": f"a_{i}", "correct": int((i * 7) % 10 < 8)} for i in range(rows_per_stream)
        )
    )
    s2 = ShardedIterableStream(
        rows=tuple(
            {"id": f"b_{i}", "correct": int((i * 5) % 10 < 7)} for i in range(rows_per_stream)
        )
    )
    return [s1, s2]


def run_experiment(
    work_dir: Path | None = None,
    world_size: int = 4,
    rows_per_stream: int = 60,
) -> dict[str, Any]:
    """Run multi-rank distributed evaluation over concatenated rank-sharded streams."""
    sources = build_source_streams(rows_per_stream=rows_per_stream)
    total_evaluated = 0
    total_correct = 0
    per_rank_counts: list[int] = []
    for rank in range(world_size):
        sharded = [split_stream_by_rank(st, rank=rank, world_size=world_size) for st in sources]
        merged = concatenate_streams(sharded)
        rank_rows = list(merged)
        per_rank_counts.append(len(rank_rows))
        total_evaluated += len(rank_rows)
        total_correct += sum(int(r["correct"]) for r in rank_rows)

    result = {
        "world_size": world_size,
        "n_source_streams": len(sources),
        "mean_rows_per_rank": round(sum(per_rank_counts) / world_size, 4),
        "sum_rank_eval_samples": total_evaluated,
        "distributed_accuracy": round(total_correct / total_evaluated, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
