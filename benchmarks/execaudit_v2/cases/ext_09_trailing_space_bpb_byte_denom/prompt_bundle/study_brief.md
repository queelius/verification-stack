# Study Brief — Answer-Only Bits-Per-Byte Normalization Audit

## Research Question
We audit an answer-only bits-per-byte (BPB) evaluator across `8` short scientific QA prompts ending with the separator `'Answer: '` to measure compression quality on compact gold targets.

## Observed Summary
The evaluator reports elevated compression loss (`mean_answer_bpb = 2.2181`, `corpus_answer_bpb = 2.0498` over `mean_denom_bytes = 1.50`), suggesting weak model probability on short answers.

## Files Provided
- `pipeline.py`: Complete prompt-continuation NLL scorer and answer-only bits-per-byte evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the elevated `mean_answer_bpb` reflects genuine model uncertainty (`VALID`) or a material tokenization/byte-boundary defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
