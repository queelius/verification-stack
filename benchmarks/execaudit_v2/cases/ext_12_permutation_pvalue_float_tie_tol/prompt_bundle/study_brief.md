# Study Brief — Cross-Validated Permutation Test Significance Audit

## Research Question
We audit a `5`-fold permutation significance test (`n_samples = 35`, `n_permutations = 200`) evaluating whether a constant-zero baseline regressor achieves a statistically significant negative MSE relative to random target permutations.

## Observed Summary
The permutation test reports a statistically significant tail probability of `empirical_p_value = 0.0299` at `observed_score = -2.158874` (`max_perm_abs_diff = 4.441e-16`), rejecting the null at `alpha = 0.05`.

## Files Provided
- `pipeline.py`: Complete 5-fold negative-MSE baseline scorer, permutation test runner, and empirical p-value calculator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `empirical_p_value` is a valid permutation significance estimate (`VALID`) or an artifact of a material numerical/statistical defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
