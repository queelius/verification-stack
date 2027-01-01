# Study Brief — Signed-Rank Retrieval Release Gate Audit

## Research Question
We audit a retrieval MRR release gate evaluating `4` candidate deployments (all exhibiting positive mean MRR lift and two-sided Wilcoxon `p < 0.05`, two of which rely on single-query outliers).

## Observed Summary
The gate approves `n_approved = 2/4` deployments (`approval_rate = 0.500000`), rejecting the two deployments whose signed-rank balance points negative despite positive mean lift.

## Files Provided
- `pipeline.py`: Complete signed-rank statistic calculator and retrieval release gate.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the release gate implements sound directional rank testing (`VALID`) or suffers from a material statistical test defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
