# Study Brief — Epoch-Wise EMA Swapping Under Early Stopping

## Research Question
We audit a `12`-epoch regression training loop combining epoch-level exponential moving average (EMA) weight swapping (`swap_on_epoch=True`) with `EarlyStoppingCallback(patience=2)` prior to held-out evaluation.

## Observed Summary
Training halted early at `stopped_epoch = 3` with `last_epoch_val_mse = 0.208850`, whereas the returned checkpoint evaluated immediately after `fit_model()` recorded `post_fit_eval_mse = 0.428791` (`post_fit_minus_val_mse = +0.219941`).

## Files Provided
- `pipeline.py`: Complete linear model, EMA optimizer, early-stopping callback, EMA weight-swapping callback, and training loop.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the post-fit evaluation MSE reflects valid checkpoint finalization (`VALID`) or suffers from a material train-eval weight parity defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of `post_fit_eval_mse` after repair.
