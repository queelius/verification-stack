# Study Brief — Packed-Sequence Causal Attention Evaluation Audit

## Research Question
We evaluate a flat packed-sequence causal attention scorer across `32` two-document packs (`tokens_per_pack = 8`) where each document is an independent evaluation record concatenated into one row with cumulative boundary offsets `cu_seq_lens`.

## Observed Summary
Under packed execution, second-slot documents achieve `packed_target_acc = 1.0000` (`mean_signed_margin = +2.9999`), suggesting that packed batching yields strong classification signal on second-slot targets.

## Files Provided
- `pipeline.py`: Complete packed causal attention scorer, batch generator, and evaluation runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the observed second-slot packed accuracy reflects valid independent scoring (`VALID`) or a material cross-sample attention boundary defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
