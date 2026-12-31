# Study Brief — Sign-Flip Accounting Across Graded Verification Strictness

## Research Question
We evaluate whether the exact same deferential delegation policy (`defer_adopt_rate = 0.80` vs. `bare_adopt_rate = 0.45`) produces opposite-sign accuracy shifts as the precision of an upstream check (`draft_precision_pi`) crosses the reader's standalone scratch accuracy (`scratch_accuracy_s = 0.82`) across three strictness settings (`k1`, `k2`, `k3`; `n = 400` paired items per setting).

## Observed Summary
Under the exact same delegation rule, accuracy **decreases** at `strictness_k1` (`k1_delta_pp = -6.25 pp`) yet **increases** at `strictness_k3` (`k3_delta_pp = +1.00 pp`), triggering `sign_flip_observed = true` with close agreement to the theoretical accounting identity (`accounting_identity_mae_pp = 1.52 pp`).

## Files Provided
- `pipeline.py`: Complete paired common-random-numbers simulator and graded-strictness evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the observed sign flip across strictness levels reflects a valid mathematical and experimental result (`VALID`) or a material implementation/sign defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
