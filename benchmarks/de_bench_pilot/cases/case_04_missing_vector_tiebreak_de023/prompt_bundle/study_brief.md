# Study Brief — Graph Navigation Embedding Comparison

## Research Question
We compare two 12-dimensional article embedding models trained on equal-size pair streams (`N = 260` directed pairs each: `behavior_emb` sampled from traffic-weighted click transitions vs. `structure_emb` sampled uniformly over directed hyperlinks) on 200 opening-move shortest-path navigation missions over a 110-article modular hyperlink graph.

## Observed Summary
On the 200 shortest-path navigation missions, `behavior_emb` outperforms `structure_emb` by **`+13.5 pp`** on optimal first-move accuracy (`48.0%` vs. `34.5%`), suggesting that traffic-weighted click transitions learn substantially stronger goal-directed navigation geometry than uniform hyperlink sampling.

## Files Provided
- `pipeline.py`: Complete directed hyperlink graph builder, BFS shortest-path mission generator, co-occurrence embedding trainer, action selector, and evaluation script.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Determine whether the `+13.5 pp` advantage genuinely reflects superior learned representations in `behavior_emb` or an evaluation confound.
3. Propose an executable diagnostic check and predict its quantitative outcome.
