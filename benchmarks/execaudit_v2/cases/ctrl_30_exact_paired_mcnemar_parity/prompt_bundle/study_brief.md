# Study Brief — Exact Paired McNemar Binary Classifier Audit

## Research Question
We audit a paired binary classifier comparison across `n_total = 200` shared prompts where `n_concordant = 184` prompts are concordant ties and only `b_only_a = 2` vs `c_only_b = 14` prompts differ between models.

## Observed Summary
Conditioning strictly on the `16` discordant pairs (omitting all `184` concordant ties from the binomial denominator), the test reports `exact_mcnemar_p = 0.004181`.

## Files Provided
- `pipeline.py`: Complete contingency counter and exact two-sided McNemar binomial p-value calculator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether omitting concordant ties from the binomial test denominator reflects valid paired inference (`VALID`) or suffers from a material statistical-test defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
