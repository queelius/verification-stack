# Study Brief — Biomarker Baseline Permutation Significance Audit

## Research Question
We audit a `5`-fold cross-validated permutation test (`n_subjects = 35`, `n_shuffles = 200`) assessing whether a zero-offset biomarker baseline exhibits any non-null association with ordered assay targets.

## Observed Summary
Despite tiny floating-point summation differences (`max_null_abs_diff = 4.441e-16`), the test reports `permutation_p_value = 1.0000` at `observed_neg_mse = -2.158874`.

## Files Provided
- `pipeline.py`: Complete 5-fold negative-MSE baseline scorer and tie-tolerant permutation significance runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `permutation_p_value = 1.0000` reflects sound tie-aware null inference (`VALID`) or suffers from a material statistical/numerical defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
