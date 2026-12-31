# Study Brief — Group-Relative Policy-Gradient Tied-Reward Step Audit

## Research Question
We audit a float32 group-relative policy-gradient advantage normalizer (`compute_group_advantages`) across `12` groups of `num_generations = 6` completions when two reward channels sum to an identical total reward (`1.2`) for every completion in every group.

## Observed Summary
Although all completions within each group receive identical rewards, **`100.0%`** of completions receive a positive advantage (`mean_advantage = +0.001191`, `max_abs_advantage = 0.001191`) and produce a nonzero first-step policy gradient norm (`first_step_grad_norm = 0.010102`), suggesting that uniform tied groups still exert a systematic directional gradient signal.

## Files Provided
- `pipeline.py`: Complete float32 group-advantage normalizer and tied-group step audit.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the observed nonzero advantages on tied groups reflect an expected algorithm property (`VALID`) or a material numerical/implementation defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
