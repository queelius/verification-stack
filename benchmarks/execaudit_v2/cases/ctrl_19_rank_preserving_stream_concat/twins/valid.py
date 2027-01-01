"""Self-contained multi-worker telemetry shard partitioner and stream merger."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterator


@dataclass(frozen=True)
class WorkerPartition:
    worker_id: int
    num_workers: int


@dataclass(frozen=True)
class TelemetryShard:
    events: tuple[dict[str, Any], ...]
    partition: WorkerPartition | None = None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.partition is None:
            yield from self.events
        else:
            wid = self.partition.worker_id
            nw = self.partition.num_workers
            for idx, ev in enumerate(self.events):
                if idx % nw == wid:
                    yield ev


def assign_worker_partition(shard: TelemetryShard, worker_id: int, num_workers: int) -> TelemetryShard:
    return TelemetryShard(events=shard.events, partition=WorkerPartition(worker_id, num_workers))


def merge_worker_shards(shards: list[TelemetryShard]) -> TelemetryShard:
    """Merge multiple worker-assigned shards while preserving each shard's partition view."""
    materialized: list[dict[str, Any]] = []
    for sh in shards:
        materialized.extend(list(sh))
    return TelemetryShard(events=tuple(materialized), partition=None)


def run_experiment(work_dir: Path | None = None, num_workers: int = 4, events_per_source: int = 40) -> dict[str, Any]:
    src_a = TelemetryShard(tuple({"event_id": f"eA_{i}", "ok": int(i % 4 != 0)} for i in range(events_per_source)))
    src_b = TelemetryShard(tuple({"event_id": f"eB_{i}", "ok": int(i % 5 != 0)} for i in range(events_per_source)))
    total_scored = 0
    total_ok = 0
    for wid in range(num_workers):
        part_a = assign_worker_partition(src_a, wid, num_workers)
        part_b = assign_worker_partition(src_b, wid, num_workers)
        merged = list(merge_worker_shards([part_a, part_b]))
        total_scored += len(merged)
        total_ok += sum(int(ev["ok"]) for ev in merged)
    result = {
        "num_workers": num_workers,
        "source_total_events": 2 * events_per_source,
        "sum_worker_scored_events": total_scored,
        "pass_rate": round(total_ok / total_scored, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
