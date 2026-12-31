# Study Brief — Fold-Internal Gram-Whitened Linear Probe Invariance Audit

## Research Question
We audit a `4`-fold cross-validated regularized linear probe (`n_samples = 96`, `d = 4`) whose feature coordinates are rescaled by `[100.0, 10.0, 1.0, 0.01]` (condition number `10,000`) to test affine invariance under L2 regularization.

## Observed Summary
Under a `10,000x` coordinate rescaling, the fold-whitened probe maintains `rescaled_cv_accuracy = 0.9479` vs `base_cv_accuracy = 0.9479` (`affine_rescale_drift_pp = 0.0000 pp`).

## Files Provided
- `pipeline.py`: Complete Jacobi eigensolver, fold-internal Gram whitener, ridge linear probe, and affine stress-test runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether achieving `0.0000 pp` drift under `10,000x` coordinate rescaling reflects valid fold-internal affine invariance (`VALID`) or hides a material leakage/degeneracy defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
