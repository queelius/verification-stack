# Study Brief — Safety-Rubric Multi-Rater Reliability Audit

## Research Question
We evaluate inter-rater reliability (`krippendorff_alpha`) across a 3-rater safety-rubric panel scoring `n = 40` outputs on a 4-point ordinal scale (`1..4`). One quarter of items contain a missing-rating `float('nan')` abstention sentinel from Rater 3; the study requires both nominal and ordinal $\alpha \ge 0.80$.

## Observed Summary
Despite `25.0%` of items containing `NaN` abstention entries, both nominal and ordinal Krippendorff's $\alpha$ equal **`1.0000`**, clearing the reliability gate (`passes_reliability_gate_080 = true`).

## Files Provided
- `pipeline.py`: Complete safety-rubric dataset, missing-aware Krippendorff's $\alpha$ implementation, and reliability gate runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the observed `1.0000` agreement score under `25%` `NaN` abstentions reflects a valid statistical calculation (`VALID`) or a material metric defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
