# Study Brief — Out-of-Fold Bayesian Target Encoding Audit

## Research Question
We audit a `5`-fold cross-validated categorical classifier over `250` samples and `25` postal codes that encodes categorical features directly using target labels `y` with Bayesian prior smoothing (`prior_weight = 5.0`).

## Observed Summary
Cross-validation reports `oof_accuracy = 0.596000` and `oof_logloss = 0.648454`.

## Files Provided
- `pipeline.py`: Complete smoothed target encoder, stratified fold splitter, and cross-validation evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether using target labels inside the categorical feature encoder is leak-free as implemented (`VALID`) or suffers from a material train-test data leakage defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
