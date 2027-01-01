# Study Brief — Counterfactual Latent-State Swap & Placebo Audit

## Research Question
We audit a mechanistic intervention protocol over `30` matched prompt pairs that patches a model's causal latent subspace from donor states while verifying invariance under an orthogonal placebo-channel swap.

## Observed Summary
Causal subspace patching shifts readout logit margin by `mean_causal_swap_lift = 3.535012`, while swapping the orthogonal placebo channel produces `max_abs_placebo_shift = 0.000000`.

## Files Provided
- `pipeline.py`: Complete latent-state representation, linear readout, and causal-vs-placebo swap evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the causal patching and placebo verification are sound (`VALID`) or suffer from a material state-attribution defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
