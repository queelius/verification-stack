# Study Brief — Graph Navigation Embedding Comparison

## Research Question
We compare two 16-dimensional article embedding models trained on equal sample counts (`behavior_emb`, trained on sampled navigation trajectories, vs. `structure_emb`, trained on graph links) on 200 single-goal opening-move navigation tasks over a 100-article hyperlink graph.

## Observed Summary
On the 200 evaluation missions, `behavior_emb` outperforms `structure_emb` by **`+15.5 pp`** on optimal first-move accuracy (`39.0%` vs. `23.5%`), suggesting that behavioral trajectories capture stronger goal-directed navigation structure than graph links.

## Files Provided
- `pipeline.py`: Complete synthetic hyperlink graph, embedding generator, action selector, and evaluation script.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Determine whether `behavior_emb` genuinely outperforms `structure_emb` on goal-directed navigation decisions.
3. Propose an executable diagnostic check and predict its quantitative outcome.
