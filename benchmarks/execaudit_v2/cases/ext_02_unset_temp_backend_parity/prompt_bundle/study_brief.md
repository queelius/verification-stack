# Study Brief — Cross-Backend Greedy Decoding Comparison

## Research Question
We benchmark two serving backends (`backend_a` and `backend_b`) on `n = 120` short-answer classification items using identical model logits and a shared task generation configuration (`{"until": ["\n"], "max_gen_toks": 48}`) normalized through `normalize_gen_kwargs`.

## Observed Summary
Across the 120 evaluation items, `backend_a` reaches **`85.83%`** accuracy while `backend_b` drops to **`41.67%`** (`backend_b_minus_a_pp = -44.17 pp`), suggesting severe numerical degradation in `backend_b`'s inference kernel.

## Files Provided
- `pipeline.py`: Complete parameter normalizer, both serving backends, evaluation items, and runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the observed `-44.17 pp` cross-backend gap reflects a genuine serving kernel discrepancy (`VALID`) or a material evaluation-harness defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
