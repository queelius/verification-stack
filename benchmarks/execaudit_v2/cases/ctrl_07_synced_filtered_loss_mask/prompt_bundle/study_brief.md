# Study Brief — Filtered Off-Policy Trajectory Objective Audit

## Research Question
We audit an off-policy robotics trajectory step-loss aggregator across `24` episodes (`horizon = 16`) that rejects steps outside density-ratio bounds `[0.6, 1.8]` before computing the batch step-mean objective.

## Observed Summary
After retaining `kept_step_fraction = 0.5078` of rollout steps, the aggregator reports `filtered_mean_objective = 1.7288` across `n_episodes = 24`.

## Files Provided
- `pipeline.py`: Complete density-ratio step filter and synchronized trajectory step-mean objective aggregator.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the reported `filtered_mean_objective` is an accurately normalized kept-step mean (`VALID`) or suffers from a material mask/denominator parity defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
