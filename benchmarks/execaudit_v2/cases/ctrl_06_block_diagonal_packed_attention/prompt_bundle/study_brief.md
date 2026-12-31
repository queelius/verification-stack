# Study Brief — Concatenated Clinical-Note Causal Attention Audit

## Research Question
We evaluate a flat-buffer concatenated clinical-note causal attention scorer across `32` two-note bundles (`buffer_tokens = 8`) where independent clinical records share one contiguous sequence buffer indexed by `segment_offsets`.

## Observed Summary
Under flat concatenated execution, second-slot clinical notes achieve `second_note_accuracy = 1.0000` (`mean_margin = +0.9184`), maintaining strong signal while avoiding per-note padding overhead.

## Files Provided
- `pipeline.py`: Complete concatenated causal attention scorer, bundle generator, and accuracy evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the flat concatenated execution preserves valid segment-isolated scoring (`VALID`) or suffers from a material cross-segment leakage defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
