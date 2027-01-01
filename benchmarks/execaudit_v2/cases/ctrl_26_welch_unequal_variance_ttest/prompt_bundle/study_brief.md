# Study Brief — Unequal-Variance Two-Sample T-Test Calibration Audit

## Research Question
We audit a two-sample mean comparison test across `80` null trials with unbalanced group sizes (`n1 = 14`, `n2 = 70`) and a `5x` variance ratio, where the test reports a fractional degree-of-freedom value (`last_satterthwaite_df = 13.1566`) far below `n1 + n2 - 2 = 82`.

## Observed Summary
Across `80` heteroscedastic null draws at `alpha = 0.05`, the test yields `empirical_type1_rate = 0.050000`.

## Files Provided
- `pipeline.py`: Complete two-sample test, exact Student-t tail integrator, and null calibration harness.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether using a reduced fractional degree-of-freedom formula is valid (`VALID`) or suffers from a material statistical-test defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
