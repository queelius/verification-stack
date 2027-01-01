# Study Brief — Clinical Note Character N-Gram F-Beta Audit

## Research Question
We audit a corpus-level character n-gram F-beta scorer (`max_order = 3`, `beta = 2.0`) over `4` clinical summaries where `2` predictions have zero character-bigram overlap with their references.

## Observed Summary
The corpus evaluator reports `corpus_char_fbeta = 0.520901` across all `4` notes.

## Files Provided
- `pipeline.py`: Complete character n-gram counter and corpus F-beta aggregator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the corpus denominator accounts for zero-overlap notes properly (`VALID`) or suffers from a material metric-denominator confound (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
