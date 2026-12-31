# Study Brief — Inverse-Wishart Analytical Differential Entropy Audit

## Research Question
We audit an analytical inverse-Wishart differential entropy implementation used in variational Bayesian covariance ELBO comparisons across `4` matrix dimensions (`dim in {2, 3, 4, 5}`) with identity scale matrices.

## Observed Summary
Across the `4` multi-dimensional covariance priors, the estimator reports `mean_differential_entropy = 0.1137` (including `dim_3_df_9 = 1.1527`), feeding directly into downstream ELBO model selection.

## Files Provided
- `pipeline.py`: Complete digamma, multivariate log-gamma, Cholesky log-determinant, and inverse-Wishart entropy evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the computed multi-dimensional inverse-Wishart differential entropies are analytically exact (`VALID`) or suffer from a material mathematical/formula defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
