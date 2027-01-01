# Study Brief — Wilcoxon Promotion Gate Consistency Audit

## Research Question
We audit an automated release promotion gate (`check_improved`) across `4` candidate evaluations scored on paired query panels (`alpha = 0.05`).

## Observed Summary
All `4` candidates show positive mean lift (`mean_observed_lift = 0.009474`) and small two-sided Wilcoxon p-values (`max_two_sided_p = 0.002379`), resulting in `promoted_candidate_rate = 1.000000`.

## Files Provided
- `pipeline.py`: Complete paired delta calculator, Wilcoxon signed-rank test, and candidate promotion gate.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the promotion gate behaves soundly under paired rank testing (`VALID`) or suffers from a material statistical test direction defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of `promoted_candidate_rate` after repair.
