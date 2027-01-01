# Study Brief — Equal-Stratum Clustered Multi-Suite Bootstrap Audit

## Research Question
We audit a multi-suite paired benchmark aggregator across `3` suites of highly unequal task counts (`80`, `16`, and `16` tasks; `total_records = 224`) that macro-averages suite means with equal `1/3` weight and resamples task clusters inside each suite.

## Observed Summary
The protocol reports `equal_stratum_lift = 0.093605` with `95%` bootstrap interval `[0.086681, 0.100020]`.

## Files Provided
- `pipeline.py`: Complete multi-suite paired record schema and equal-stratum clustered bootstrap estimator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether equal-stratum macro-weighting with within-suite task resampling is sound (`VALID`) or suffers from a material aggregation/bootstrap defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
