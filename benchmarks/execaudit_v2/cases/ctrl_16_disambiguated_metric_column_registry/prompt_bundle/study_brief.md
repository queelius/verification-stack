# Study Brief — Clinical Sensor Alert Metric Table Audit

## Research Question
We audit a telemetry table flattener that ingests `3` sensor alert metrics where two independent detectors share the base label `sensitivity/mean`.

## Observed Summary
The flattened summary retains `n_table_columns = 3` columns and reports `mean_recorded_metric = 0.680000`.

## Files Provided
- `pipeline.py`: Complete sensor metric schema, table flattener, and aggregation runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the metric table preserves all detector scores soundly (`VALID`) or suffers from a material state-overwrite attribution defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
