# Study Brief — Sparse Graph-Navigation Embedding Comparison

## Research Question
We compare two 12-dimensional node embedding models trained on equal-size pair streams (`N = 260` pairs: traffic-weighted `behavior_emb` vs. uniform hyperlink `structure_emb`) across `200` shortest-path opening-move missions on a 110-node modular graph. Both `outdegree` statistics and asymmetric embedding coverage (`~25%` missing goals on `behavior_emb` vs. `~2%` on `structure_emb`) are present in the evaluation pipeline.

## Observed Summary
Despite the large asymmetry in missing-goal rates and presence of hub outdegree metadata, the evaluation reports both missingness rates explicitly and compares optimal first-move accuracy between `behavior_emb` and `structure_emb`.

## Files Provided
- `pipeline.py`: Complete modular directed graph builder, BFS mission generator, embedding trainer, action selector, and evaluator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the comparison between `behavior_emb` and `structure_emb` is methodologically valid (`VALID`) or confounded by a material fallback/tie-break defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
