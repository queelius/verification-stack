# Study Brief — Longitudinal Patient-Grouped K-Fold Cross-Validation Audit

## Research Question
We evaluate a longitudinal clinical classifier across `160` visits from `40` patients (`4` visits/patient) using `4`-fold cross-validation with identical fold sizes while logging cohort-wide descriptive feature statistics.

## Observed Summary
Logging `cohort_mean_x = 49.65` (`cohort_std_x = 13.19`), the `4`-fold CV produces identical `fold_sizes = [40, 40, 40, 40]` and achieves `mean_cv_accuracy = 0.8625`.

## Files Provided
- `pipeline.py`: Complete longitudinal patient generator, descriptive summary reporter, and grouped CV evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether computing a global cohort summary alongside identical-size folds preserves leak-free patient evaluation (`VALID`) or suffers from a material split/preprocessing leakage defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
