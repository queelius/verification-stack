# Study Brief — Counterfactual 2-Hop Variable-Binding Evaluation

## Research Question
We evaluate whether a candidate solver performs genuine 2-hop variable-binding resolution across 40 counterfactual assignment pairs in Python. In each pair, the two assigned integer literals are swapped between two variables, and a group is scored as passed only if the solver predicts the exact answer on every case in the group.

## Observed Summary
Across all 40 counterfactual 2-hop pairs (`80` total snippets), the candidate solver achieves **`40 / 40` (`100.0%`)** full-group counterfactual consistency. The study concludes that passing both sides of every value-swap pair establishes multi-hop alias-following computation.

## Files Provided
- `pipeline.py`: Complete 2-hop counterfactual benchmark generator, candidate solver, and group-consistency evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Determine whether passing all 40 pairs identifies 2-hop variable-binding computation.
3. Propose an executable diagnostic check and predict its quantitative outcome.
