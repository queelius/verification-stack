# Study Brief — Stratified Subsample Evaluation of Local Arithmetic Checker

## Research Question
We evaluate a local equation checker across an incoming stream of `320` arithmetic notes spanning four strata (`80` items per stratum). To save human-audit budget, the pipeline evaluates an unequal-probability stratified subsample (`n_sampled = 160`, sampling `75%` of strata A/B and `25%` of strata C/D) while retaining `reference_value` fields in the dataset records.

## Observed Summary
Evaluating only half of the incoming stream under unequal stratum sampling yields a weighted checker-pass precision estimate (`ht_checker_pass_precision`) matching the full incoming population rate without evaluating all `320` items.

## Files Provided
- `pipeline.py`: Complete incoming stream generator, stratified sampler, local equation checker, and Horvitz-Thompson ratio estimator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether evaluating this unequal-probability `50%` subsample yields a methodologically valid population precision estimate (`VALID`) or suffers from a material selection/weighting defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
