# Study Brief — Self-Normalized Importance-Weighted Off-Policy Audit

## Research Question
We audit an off-policy bandit evaluator over `600` logged impressions collected under a skewed logging policy (`raw_logged_mean_reward = 0.258333`) that normalizes weighted rewards by `sum(w_i)` rather than `N`.

## Observed Summary
The estimator reports `snips_value = 0.649510` (more than `2x` the raw logged mean) at `effective_sample_size = 123.8866`.

## Files Provided
- `pipeline.py`: Complete logged bandit generator and clipped self-normalized IPS estimator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the large jump from raw logged mean to `snips_value` reflects sound self-normalized importance weighting (`VALID`) or suffers from a material metric-weighting confound (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
