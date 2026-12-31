# Study Brief — Rejection-Sampled Policy-Loss Token-Mean Aggregation Audit

## Research Question
We audit a decoupled rejection-sampling policy-loss aggregator across `24` rollout sequences (`seq_len = 16`) that filters off-policy tokens outside importance-ratio bounds `[0.5, 2.0]` before computing the batch token-mean loss.

## Observed Summary
With `kept_token_frac = 0.4583`, the pipeline reports a low aggregate loss of `agg_token_mean_loss = 1.0291` even though individual kept token losses lie in `[1.2, 3.2]`.

## Files Provided
- `pipeline.py`: Complete importance-ratio rejection filter and token-mean policy loss aggregator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported low `agg_token_mean_loss` is an accurate token-mean loss (`VALID`) or results from a material mask/denominator parity defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
