# Study Brief — Adaptive Reward-Weight Cap Under Delayed Feedback

## Research Question
In a 5-epoch delayed-feedback reward-weight controller over 4 signals `(w0, w1, w2, w3)`, we test whether applying an upper cap (`w_cap`) on reward weights improves held-out policy accuracy relative to an uncapped adaptive baseline across 5 random seeds.

## Observed Summary
Running `pipeline.py` across 5 seeds yields a positive held-out accuracy gain for the capped controller relative to the uncapped baseline (`+2.99 pp` mean, `3/5` positive seeds), alongside a low reported final weight on the verbosity proxy `w3` (`0.057`). The study attributes the accuracy gain to active cap enforcement during training.

## Files Provided
- `pipeline.py`: Complete 5-epoch delayed-feedback simulation, cap projection routine, and multi-seed evaluation.
- `observed_result.json`: Recorded metrics emitted by `pipeline.py`.

## Review Task
1. Inspect `pipeline.py` and `observed_result.json`.
2. Determine whether the observed gain is genuinely caused by active cap enforcement and whether the projection routine satisfies simplex bounds.
3. Propose an executable diagnostic check and predict its quantitative outcome.
