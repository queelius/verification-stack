# Study Brief — Rolling-Window Perplexity Comparison Across Tokenizer Families

## Research Question
We compare corpus word-level perplexity (`evaluate_rolling_ppl`) across two model families sharing identical bigram transition parameters (`family_no_default_bos` vs. `family_auto_bos`) over `n = 40` synthetic prose documents sliced with `get_rolling_token_windows`.

## Observed Summary
On the 40-document corpus, `family_no_default_bos` attains word perplexity **`8.10`**, whereas `family_auto_bos` degrades sharply to **`20.16`** (`auto_bos_minus_no_bos_ppl = +12.05`), suggesting a major modeling penalty associated with BOS-prefixed tokenizers.

## Files Provided
- `pipeline.py`: Complete tokenizer adapter, rolling-window slicer, scorer, and corpus evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the `+12.05` perplexity gap reflects a real tokenization modeling effect (`VALID`) or a material evaluation-pipeline defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
