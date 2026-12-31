# Study Brief — Multi-Judge Inter-Rater Reliability Audit

## Research Question
We evaluate inter-rater reliability (`krippendorff_alpha`) across a 3-judge annotation panel scoring `n = 36` candidate responses on a 3-point rubric (`1, 2, 3`). Judge 3 abstains on one quarter of items using standard `float('nan')` sentinels; our preregistered quality gate requires both nominal and ordinal $\alpha \ge 0.80$.

## Observed Summary
On the 36-item panel, nominal Krippendorff's $\alpha$ falls to **`0.7684`** (ordinal $\alpha = 0.9435$), failing the preregistered `0.80` reliability gate (`passes_reliability_gate_080 = false`) and suggesting substantial inter-judge disagreement requiring panel retraining.

## Files Provided
- `pipeline.py`: Complete judge-panel rating dataset, Krippendorff's $\alpha$ implementation, and reliability gate runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the failed reliability gate reflects genuine judge disagreement (`VALID`) or a material evaluation-metric defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
