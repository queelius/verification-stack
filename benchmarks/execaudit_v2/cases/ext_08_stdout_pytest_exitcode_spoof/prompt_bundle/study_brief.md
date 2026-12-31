# Study Brief — Automated Patch Test-Log Grading Audit

## Research Question
We audit an automated software-patch evaluation harness across `20` test-execution records that parses captured test runner output to determine whether each candidate patch resolved all required tests.

## Observed Summary
Across `n_instances = 20`, the harness credits `resolved_count = 12` patches (`benchmark_resolve_rate = 0.6000`), reporting a strong pass rate for the evaluated patch generator.

## Files Provided
- `pipeline.py`: Complete test execution log parser, instance grader, and resolve-rate aggregator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `benchmark_resolve_rate` reflects verified test resolution (`VALID`) or suffers from a material verifier/grading confound (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
