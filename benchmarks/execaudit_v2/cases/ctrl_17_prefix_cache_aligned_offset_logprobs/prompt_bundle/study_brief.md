# Study Brief — Prefix-Memoized Acoustic Sequence NLL Audit

## Research Question
We audit a prefix-cached frame sequence scorer (`sequence_len = 14`, `cached_prefix_len = 5`) querying `5` continuation coordinates against a full uncached pass.

## Observed Summary
The memoized scorer reports `cached_continuation_nll = 1.246000` versus `uncached_continuation_nll = 1.246000` (`cache_minus_uncached_nll = +0.000000`).

## Files Provided
- `pipeline.py`: Complete frame transition scorer, prefix memoization helper, and parity runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the prefix-cached coordinate indexing is sound (`VALID`) or suffers from a material state-offset attribution defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
