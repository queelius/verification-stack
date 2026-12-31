# Study Brief — Temperature-Scaled Log-Space Greedy Decoding Audit

## Research Question
We audit a multi-class evaluation script (`n_items = 120`) that divides raw logits by `temperature = 2.4` inside `log_softmax_scaled` before computing both calibrated ECE and greedy top-1 argmax predictions.

## Observed Summary
Applying `temperature = 2.4` leaves `scaled_top1_acc = 0.5750` identical to `raw_top1_acc = 0.5750` while lowering calibration error from `raw_ece = 0.1843` to `scaled_ece = 0.0741`.

## Files Provided
- `pipeline.py`: Complete logit generator, log-softmax temperature scaler, and greedy accuracy/ECE evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether applying a nonzero `temperature = 2.4` before greedy argmax and ECE computation is mathematically sound (`VALID`) or introduces a material decoding/parity defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
