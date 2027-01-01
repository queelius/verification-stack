# Study Brief — Benjamini-Hochberg Step-Up Multiplicity Screening Audit

## Research Question
We audit a `20`-hypothesis screening pipeline targeting `fdr_target_q = 0.1` that rejects `bh_rejections = 5` hypotheses (including raw p-values up to `max_accepted_raw_p = 0.022000`, above the Bonferroni threshold `0.005`), whereas Bonferroni rejects only `bonferroni_rejections = 1`.

## Observed Summary
The procedure outputs `bh_rejections = 5` discoveries with `min_adjusted_q = 0.020000`.

## Files Provided
- `pipeline.py`: Complete Benjamini-Hochberg step-up threshold and adjusted q-value implementation.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether accepting raw p-values above `q / m` reflects valid Benjamini-Hochberg FDR control (`VALID`) or suffers from a material multiple-testing defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
