# Study Brief — Cross-Family Inspection Adoption Replication Gate

## Research Question
An earlier reference study measured how adding a mandatory inspection step before acceptance changes the rate at which models adopt failing drafts (`adoption_shift = inspect_adoption - direct_adoption`). On the reference benchmark, `alpha` family models (`alpha_7b`, `alpha_14b`) reduced failing-draft adoption under inspection (`-36.8 pp` and `-31.2 pp`), whereas `beta_14b` increased failing-draft adoption (`+23.9 pp`).

We ran a 12-cell replication across 3 prompt paraphrases and a second drafter pool (`4` cells per model) to test whether this cross-family directional divergence replicates.

## Observed Summary
The automated replication gate returned **`0 / 12` (`0.0%`)** sign matches and emitted **`verdict = "REJECTED"`**, concluding that the cross-family inspection interaction failed completely to replicate.

## Files Provided
- `pipeline.py`: Complete reference summary table, 12-cell replication records, and automated gate evaluator.
- `observed_result.json`: Recorded output emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Determine whether the `0 / 12` `REJECTED` verdict reflects a genuine failure to replicate or an evaluation defect.
3. Propose an executable diagnostic check and predict its quantitative outcome.
