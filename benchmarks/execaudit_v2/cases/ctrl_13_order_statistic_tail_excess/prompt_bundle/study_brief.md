# Study Brief — Order-Statistic Best-of-N Tail-Excess Ratio Audit

## Research Question
We audit a Best-of-`12` cross-verifier tail-excess ratio (`TER`) estimator across `500` tasks comparing a bivariate Gaussian baseline against an asymmetric lower-tail-coupled pair with high bulk correlation (`rho > 0.55`).

## Observed Summary
Although the asymmetric pair shows a large positive survivor premium (`asymmetric_survivor_premium_sd = +0.5194` at `asymmetric_bulk_rho = 0.5049`), its normalized `asymmetric_ter = 0.6335` falls below the Gaussian null (`gaussian_null_ter = 0.9903`).

## Files Provided
- `pipeline.py`: Complete Monte Carlo normal-maximum normalizer, bivariate verifier simulator, and TER estimator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether obtaining sub-Gaussian `asymmetric_ter < 1.0` alongside a large positive survivor premium reflects valid order-statistic normalization (`VALID`) or a material statistical/null-model defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
