# Study Brief — Prefix-Cached Chunked-Prefill Prompt Logprob Audit

## Research Question
We audit a chunked-prefill prompt log-probability extractor (`cached_prefix_len = 64`, `chunk_size = 40`) that scores `6` requested target token coordinates inside a `184`-token prompt after a prefix-cache hit.

## Observed Summary
Under prefix-cached chunked prefill, the selected target positions achieve a remarkably low `cached_prompt_nll = 0.3950` (`cached_prompt_ppl = 1.4844`), outperforming typical uncached target perplexity.

## Files Provided
- `pipeline.py`: Complete chunked prefill scorer, prompt-position logprob extractor, and perplexity evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `cached_prompt_nll` reflects exact target-token likelihood (`VALID`) or suffers from a material cache/offset state defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
