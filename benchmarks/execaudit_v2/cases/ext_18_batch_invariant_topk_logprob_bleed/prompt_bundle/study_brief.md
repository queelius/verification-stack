# Study Brief — Batch-Invariant Top-K Logprob Extraction Audit

## Research Question
We audit a batched inference logprob extractor running with `batch_invariant=True` across `6` quantized-logit requests (`target_num_logprobs = 2`), comparing each request served alone versus co-batched with a neighbor asking for `neighbor_num_logprobs = 8`.

## Observed Summary
Across the `6` target requests, `2/6` produce identical top-k token IDs when co-batched (`batch_invariance_match_rate = 0.333333`).

## Files Provided
- `pipeline.py`: Complete partial-selection top-k kernel, batched logprob server, and alone-vs-batched invariance harness.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the alone-vs-batched behavior reflects sound batch-invariant logprob serving (`VALID`) or suffers from a material cross-request batch-bleed defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of `batch_invariance_match_rate` after repair.
