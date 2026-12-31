# Study Brief — Distributed Stream Sharding and Concatenation Audit

## Research Question
We audit a `4`-rank distributed evaluation pipeline that partitions two source iterable streams across ranks via `split_stream_by_rank` and then combines them with `concatenate_streams` before scoring.

## Observed Summary
Across `world_size = 4` workers, the pipeline aggregates `sum_rank_eval_samples = 480` evaluated records (`mean_rows_per_rank = 120.0`, `distributed_accuracy = 0.9000`).

## Files Provided
- `pipeline.py`: Complete rank-sharded iterable stream abstraction, concatenation utility, and distributed evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the distributed sample aggregation reflects disjoint per-rank evaluation (`VALID`) or suffers from a material split/sharding duplication defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
