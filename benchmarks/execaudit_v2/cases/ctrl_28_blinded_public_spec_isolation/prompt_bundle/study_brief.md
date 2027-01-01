# Study Brief — Blinded Public Task-Spec Probe Isolation Audit

## Research Question
We audit a diagnostic harness evaluating `16` internal benchmark records that hold both public prompts/tests and private grading solutions, projecting each record through `project_to_public_payload()` prior to running candidate probes.

## Observed Summary
Across `16` tasks, the harness reports `mean_probe_score = 1.000000` with `unexpected_payload_keys = 0`.

## Files Provided
- `pipeline.py`: Complete internal task schema, public projection boundary, and probe runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the probe execution boundary properly isolates hidden reference fields (`VALID`) or suffers from a material information-leakage defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
