# Study Brief — Multi-Scorer Evaluation Table Export Audit

## Research Question
We audit a tabular log exporter that summarizes `4` model evaluation runs scored by two independent judges (`strict_judge` and `lenient_judge`), both logging a `quality` mean metric alongside a format checker.

## Observed Summary
The exported summary table reports a high aggregate score of `table_mean_quality_score = 0.8850` across `n_runs = 4` runs (`n_quality_columns = 1`), indicating strong consensus across judges.

## Files Provided
- `pipeline.py`: Complete evaluation log structures, tabular exporter, and aggregate score reporter.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `table_mean_quality_score` faithfully summarizes both judges (`VALID`) or suffers from a material state-overwrite/attribution defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
