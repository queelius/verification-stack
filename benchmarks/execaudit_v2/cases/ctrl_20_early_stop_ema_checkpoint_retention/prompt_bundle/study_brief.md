# Study Brief — Early-Stopped Polyak Demand Forecaster Audit

## Research Question
We audit a `10`-round demand forecaster using per-round Polyak moving-average weight swapping with patience-based early termination before held-out MAE evaluation.

## Observed Summary
Training halted early at `stop_round = 3` with `last_val_mae = 0.327586` and `post_train_eval_mae = 0.327586` (`mae_gap = +0.000000`).

## Files Provided
- `pipeline.py`: Complete demand forecaster, Polyak updater, patience loop, and finalization logic.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the returned checkpoint preserves Polyak moving-average weights soundly (`VALID`) or suffers from a material train-eval weight parity defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
