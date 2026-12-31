# Study Brief — Corpus Character n-Gram F-Score (chrF) Evaluation Audit

## Research Question
We audit a multi-reference corpus character n-gram F-score (`chrF`, `max_n = 4`, `beta = 2.0`) evaluator across `6` translation pairs where half of the outputs are exact matches and half are completely off-target strings.

## Observed Summary
Despite half of the corpus translations having zero character overlap with their references, the evaluator reports `corpus_chrf_score = 0.9459` across `n_sentences = 6` sentences.

## Files Provided
- `pipeline.py`: Complete character n-gram extractor, sentence best-reference matcher, and corpus chrF aggregator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `corpus_chrf_score` is a valid corpus chrF value (`VALID`) or is inflated by a material metric-aggregation defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
