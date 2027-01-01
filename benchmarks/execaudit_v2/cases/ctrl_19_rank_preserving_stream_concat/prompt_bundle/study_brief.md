# Study Brief — Multi-Worker Telemetry Shard Merge Audit

## Research Question
We audit a `4`-worker distributed telemetry evaluator partitioning `80` events across workers and merging two per-worker shard streams before computing pass rates.

## Observed Summary
Across all `4` workers, `sum_worker_scored_events = 80` with `pass_rate = 0.775000`.

## Files Provided
- `pipeline.py`: Complete worker partitioner, stream merger, and distributed scoring harness.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the merged stream preserves exact disjoint worker partitioning (`VALID`) or suffers from a material split-duplication defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
