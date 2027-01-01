# Study Brief — Subsampled Batch-Winner Trial-Log Attribution Audit

## Research Question
We audit an `8`-batch iterative prompt optimizer that subsamples `3` evenly spaced winning checkpoints across optimization batches for full-trainset validation and writes their scores into `trial_logs`.

## Observed Summary
Across the `3` logged checkpoints, the summary reports `mean_logged_score = 0.602083` concentrated at `mean_logged_batch_index = 1.000000`.

## Files Provided
- `pipeline.py`: Complete batch checkpoint selector, full-trainset validation scorer, and trial-log recorder.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the `trial_logs` entries accurately track evaluated batch winners (`VALID`) or suffer from a material score-to-batch misattribution defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of `mean_logged_batch_index` after repair.
