# Study Brief — Paired Within-Query Sign-Permutation Decoder Comparison Audit

## Research Question
We compare two medical-QA decoders evaluated on the exact same `36` query IDs (`shared_query_overlap_frac = 1.0000`) spanning wide difficulty variation (`0.15` to `0.90`), permuting arm labels strictly within matched query pairs.

## Observed Summary
Across `n_paired_queries = 36` shared queries, Arm B gains `observed_mean_lift = +0.0440` (`null_distribution_sd = 0.0119`), yielding `paired_two_sided_p = 0.0012`.

## Files Provided
- `pipeline.py`: Complete paired query score generator and within-pair sign-flip permutation test.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether reusing identical query IDs across both arms and permuting only within pairs is statistically sound (`VALID`) or represents a material overlap/randomization defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
