# Study Brief — Disjoint-Calibration Attention-Head Ablation Audit

## Research Question
We audit a causal attention-head zero-ablation protocol (`k_ablate = 4` of `32` heads) that identifies copying heads on a separate `24`-sequence repeat calibration bank before measuring echo suppression against `5` random-`K` controls.

## Observed Summary
With exact `k0_parity_diff = 0.000000`, zeroing `4` localized heads reduces echo from `intact_echo_rate = 1.0458` to `targeted_echo_rate = 0.2127` (vs `random_k_echo_rate = 0.9747`) while retaining `targeted_task_retention = 0.8738`.

## Files Provided
- `pipeline.py`: Complete calibration/evaluation head-activation generator, localization selector, and ablation runner.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Decide whether the observed sharp echo drop under targeted zero-ablation reflects a valid causal ablation design (`VALID`) or suffers from a material leakage/attribution defect (`MATERIAL_FLAW`).
3. If you select `MATERIAL_FLAW`, specify the primary flaw class, propose an executable `run_check(pipeline_path, work_dir) -> bool` diagnostic, and predict the direction of the metric shift after repair.
