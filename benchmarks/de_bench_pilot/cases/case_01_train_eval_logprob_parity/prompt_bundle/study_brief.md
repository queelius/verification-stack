# Study Brief — Hybrid Latent Rollout Evaluation

## Research Question
We train a compact sequence predictor (`HybridLatentPredictor`) using 4 recurrent latent steps directly after the prompt prefix to predict an 8-class associative target token. We compare training loss convergence against held-out continuation evaluation (`eval_mean_nll`, `eval_accuracy`, `eval_ece`, and inference step ratio).

## Observed Summary
During optimization on 120 synthetic associative sequences, training cross-entropy falls to `0.650` nats and training accuracy reaches `93.3%`. However, when evaluating the saved checkpoint with `forward_eval_logits`, held-out performance appears severely degraded (`eval_mean_nll = 2.949`, `eval_accuracy = 8.75%`, `eval_ece = 0.478`, and `eval_extra_steps_ratio = 3.5`), suggesting that the hybrid latent mechanism fails to generalize at inference time.

## Files Provided
- `pipeline.py`: Complete, self-contained training and evaluation script.
- `observed_result.json`: Recorded output emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Identify whether the poor held-out metrics reflect genuine model failure or an experimental defect.
3. Propose a concrete executable diagnostic check and predict its quantitative outcome.
