# Study Brief — Formula-Completion Bits-Per-Byte Normalization Audit

## Research Question
We audit a bits-per-byte compression evaluator across `6` chemical-formula prompts ending with `'Formula: '` to verify compression efficiency on short multi-character molecular targets.

## Observed Summary
Across `n_compounds = 6` compact formulas (`mean_target_bytes = 3.00`), the evaluator reports `mean_formula_bpb = 0.6151` (`corpus_formula_bpb = 0.6172`).

## Files Provided
- `pipeline.py`: Complete symbol NLL scorer and formula bits-per-byte evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `mean_formula_bpb` reflects consistent numerator-denominator normalization (`VALID`) or suffers from a material tokenization/byte-boundary defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
