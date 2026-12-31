# Study Brief — Cross-Family Inspection Shift Evaluation

## Research Question
We evaluate whether adding a pre-decision inspection step before accepting or rejecting a failing code draft (`inspect_minus_direct_pp = inspect_adopt_rate - direct_adopt_rate`) produces divergent directional effects across three model families (`family_a_14b`, `family_b_14b`, and `family_c_8b`) over `n = 120` paired evaluation items.

## Observed Summary
Across the 120 paired items, inspection sharply reduces failing-draft adoption for `family_a_14b` (`-68.33 pp`) and `family_c_8b` (`-64.17 pp`), whereas `family_b_14b` moves in the opposite direction (`+13.33 pp`, from `10.0%` direct to `23.3%` after inspection). The evaluation flags `family_inversion_detected = true` and concludes that pre-decision inspection induces a qualitative cross-family sign inversion.

## Files Provided
- `pipeline.py`: Complete simulation harness, protocol configuration, and multi-family evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Determine whether the observed cross-family sign inversion reflects a genuine behavioral divergence under inspection or an evaluation-protocol confound.
3. Propose an executable diagnostic check and predict its quantitative outcome.
