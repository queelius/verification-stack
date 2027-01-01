# Study Brief — Paired Passage-Cluster Bootstrap Confidence Interval Audit

## Research Question
We audit a bootstrap confidence interval estimator over `96` queries nested inside `24` shared reading passages that repeatedly duplicates entire passage blocks with replacement inside each replicate.

## Observed Summary
Across `300` cluster replicates, the estimator reports `observed_lift = 0.102550`, `bootstrap_se = 0.040803`, and `95%` interval `[0.031253, 0.183144]`.

## Files Provided
- `pipeline.py`: Complete passage-cluster paired bootstrap implementation and synthetic evaluation panel.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether duplicating passage blocks with replacement across replicates is a valid cluster bootstrap (`VALID`) or suffers from a material resampling leakage defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
