# What Should an Oversight System Show (and Withhold From) the Next-Stage Model?

- **Manuscript:** `papers/passing-checks-worse-decisions/main.tex` (`main.pdf`) — anonymous double-blind conference format (`0.95in` standard readable margins, `<= 10.0` pp main body before References + Appendices A–F)
- **Author:** Anonymous Authors (double-blind review draft; repository maintained by Alexander Richard Towell, `atowell@siue.edu`, `lex@metafunctor.com`)
- **Repository:** [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (`papers/passing-checks-worse-decisions/`)
- **Scope:** Strictly an oversight and decision-mechanism paper (zero FLOPs-efficiency or deployment-speedup claims), covering ten models across seven families in our two-suite repair-and-inspection evaluation (`Llama-3.1-8B-Instruct`, `Qwen2.5-14B-Instruct`, `Phi-4`, `Mistral-Small-24B-Instruct-2501`, `Qwen2.5-32B-Instruct`, `Qwen3-30B-A3B-Instruct-2507`, `claude-haiku-5-5`, `claude-sonnet-5-5`, `DeepSeek-V4-Pro-0813`, `Kimi-K3.1-Pro`), plus `Qwen2.5-7B-Instruct` in badge and margin studies, across EvalPlus (`MBPP+` `n=116`, `HumanEval+` `n=75`) and LiveCodeBench (`hard+medium`, `n=72`).

## Evidence Scope (Programmatically Verified From `phase1_pilot/results/*.json`)

- **Pillar 1 (Communicated Rejection vs. Bare Retention and Withholding):** Across the eight common full-pool EvalPlus readers, packaged rejection flagging (`Flagged - Bare`) improves `d-` repair (`+12.28 pp` MBPP+, `+11.50 pp` HE+) yet damages `d+` repair (`-15.41 pp [-19.37, -11.45]` MBPP+, `-7.33 pp [-9.75, -4.91]` HE+), yielding a net end-to-end loss of `-4.56 pp [-6.71, -2.42]` on MBPP+ (`-0.23 pp` HE+). Across all `20` EvalPlus cells under our Step-1 gate, `Retain bare` wins `11/20`, `Withhold` wins `4/20`, `Retain flagged` wins `3/20`, and bare/withhold tie on `2/20`. Formalized via conditional Theorem 1 (distinguishing `7` already-dominated `T->T` vs. `9` newly crossing `F->T` cells) and rejected-stratum Proposition 2 (resolving `Phi-4` MBPP+ rejected `d+` `+27.78 pp` and `Qwen-14B` HE+ `0.83 pp` in-sample oracle headroom).
- **Pillar 2 (Badge vs. Deference, Latent Margins, and Inspection Interfaces):** `EXP-085` and `EXP-095` E1 (item-clustered factorial CIs + pure paraphrases) and E2 (zero-badge `follow_check` + cross-drafter `Llama-3.2-3B-Instruct`), `EXP-094`/`095` first-token margins vs. live step-0 BPE collapse (`DE-037`), and two-turn inspection across `EXP-097` M3, `EXP-099` M2, `EXP-100` M2 (shared-task clustered CIs; `27/27` nonzero `d- < 0` and `6/30` cells `Delta J > 0` on `8B`–`32B` exact 1-token), and `EXP-101` M3 (structured JSON verdicts on LiveCodeBench `n=72`: `4/4` positive `Delta J`, yet all `4/4` trail blind `solve_scratch` under best counterfactual inspected-gate replay).
- **Pillar 3 (Premature Stopping vs. Error Propagation):** `EXP-097` Module 2 (`Llama-8B` `50/59` premature stops / `50/50` errors on correct subtotals; `continue_guard` trades that bug for `-28.7 / -29.7 pp` wrong-subtotal accuracy drops and `+18.8 / +17.8 pp` error propagation on `Qwen-14B` and `Phi-4`, `DE-038`).
- **Appendices:** Proofs of Theorem 1 and Proposition 2 (Appendix A), full verbatim prompts (Appendix B), auxiliary studies `EXP-082`, `083`, `087`, `091`, and 18-cell `EXP-097` M3 table (Appendix C), `EXP-096` cross-verifier Best-of-N tails box (`DE-036`, Appendix D), sandbox and prevalence-covariance audit trail including fixed raw-draw Proposition 3 (Appendix E), and complete 20-cell EvalPlus + LiveCodeBench per-cell tables (Appendix F).

## Rebuilding Figures and PDF

```bash
cd papers/passing-checks-worse-decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Pass `--results-dir /path/to/phase1_pilot/results` to `make_figures.py` if building from an external directory.
