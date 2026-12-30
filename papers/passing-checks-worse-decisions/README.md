# What Should an Oversight System Show (and Withhold From) the Next-Stage Model?

- **Manuscript:** `papers/passing-checks-worse-decisions/main.tex` (`main.pdf`) — main-conference format (`<= 9.0` pp main body before References and Appendices; 15 pp total)
- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Repository:** [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (`papers/passing-checks-worse-decisions/`)
- **Scope:** Strictly an oversight and decision-mechanism paper (zero FLOPs-efficiency or deployment-speedup claims), covering ten models across seven families in our two-suite withhold-and-inspection evaluation (`Llama-3.1-8B-Instruct`, `Qwen2.5-14B-Instruct`, `Phi-4`, `Mistral-Small-24B-Instruct-2501`, `Qwen2.5-32B-Instruct`, `Qwen3-30B-A3B-Instruct-2507`, `claude-haiku-5-5`, `claude-sonnet-5-5`, `DeepSeek-V4-Pro-0813`, `Kimi-K3.1-Pro`), plus `Qwen2.5-7B-Instruct` in badge and margin studies, across EvalPlus (`MBPP+` `n=116`, `HumanEval+` `n=75`) and LiveCodeBench (`hard+medium`, `n=72`).

## Evidence Scope (Programmatically Verified From `phase1_pilot/results/*.json`)

- **Pillar 1 (Withhold vs. Retain and Decision Theory):** Cost-adjusted three-action Bayes theorem (Theorem 1 + Corollary 1) and calibration-error vs. sharpness OOF regret bound (Proposition 2); prospective `EXP-097` Module 1 (`8B` to `14B`), `EXP-099` Module 1 (`Claude 5.5`), `EXP-100` Module 1 (`Mistral-24B` and `Qwen2.5-32B` exact logprobs + Nebius `DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `Qwen3-30B-A3B`), and `EXP-101` (`LiveCodeBench hard+medium n=72`). Across EvalPlus, `16/20` (`80%`) cells enter `Retain`-domination under flagging (including four non-ceiling `F->T` crossings in `EXP-100`), and `0/40` exact-logprobs OOF cells pass across `8B` to `32B` (`32/40` exact `0.00 pp`, `40/40 <= 0.47 pp`). On LiveCodeBench (`n=72`), frontier models preserve `d+` scaffolding (`-2.8` to `+1.4 pp`), empirically exhibiting both regimes of Theorem 1.
- **Pillar 2 (Badge vs. Deference, Latent Margins, and Format-Matched Inspection):** `EXP-085` and `EXP-095` E1 (`2x2x2` factorial + pure paraphrases) and E2 (zero-badge `follow_check` + cross-drafter `Llama-3.2-3B-Instruct`), `EXP-094`/`095` first-token margins vs. live step-0 BPE collapse (`DE-037`), and format-matched two-turn inspection across `EXP-097` M3, `EXP-099` M2, `EXP-100` M2, and `EXP-101` M3 (`0.00%` unparseables across all `42` new `EXP-100`/`101` cells): `27/27` (`100%`) nonzero `d-` cells shift strictly negative across `8B` to `32B` exact-logprobs models (min verdict mass `0.9829`), frontier EvalPlus splits by family (`-4.8` to `+9.1 pp`), and all `4/4` frontier models flip cleanly positive on LiveCodeBench (`+5.1` to `+12.0 pp`, `5/12` cells 95% CI `> 0`).
- **Pillar 3 (Premature Stopping vs. Error Propagation):** `EXP-097` Module 2 (`continue_guard` trades single-model `Llama-8B` premature stopping for `-29 pp` wrong-subtotal propagation on stronger immune readers `Qwen-14B` and `Phi-4`, `DE-038`).
- **Appendices:** Full verbatim prompts (Appendix A), auxiliary studies `EXP-082`, `083`, `087`, `091`, and full 18-cell `EXP-097` M3 table (Appendix B), `EXP-096` sub-Gaussian cross-verifier Best-of-N tails box (`DE-036`, Appendix C), sandbox and prevalence-covariance audit trail including Proposition 3 (Appendix D), and complete per-cell `EXP-100` and `EXP-101` tables (Appendix E).

## Rebuilding Figures and PDF

```bash
cd papers/passing-checks-worse-decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Pass `--results-dir /path/to/phase1_pilot/results` to `make_figures.py` if building from an external directory.
