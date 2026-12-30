# What Should an Oversight System Show (and Withhold From) the Next-Stage Model?

- **Manuscript:** `papers/passing-checks-worse-decisions/main.tex` (`main.pdf`) — main-conference format (`<= 9` pp main body before References & Appendices)
- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Repository:** [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (`papers/passing-checks-worse-decisions/`)
- **Scope:** Strictly an oversight and decision-mechanism paper (zero FLOPs-efficiency or deployment-speedup claims), covering four open-weights readers (`7B–14B`) and two frontier Anthropic Claude 5.5 models (`claude-sonnet-5-5`, `claude-haiku-5-5`).

## Evidence Scope (Programmatically Verified From `phase1_pilot/results/*.json`)

- **Pillar 1 (Withhold vs. Retain & Decision Theory):** Cost-adjusted three-action Bayes decision theorem (Theorem 1 + Corollary 1) and calibration-error vs. sharpness OOF regret bound (Proposition 2); prospective `EXP-097` Module 1 (`MBPP+` `n=116` excl. `162`, `HumanEval+` `n=75`, zero residual contradictions; `0/24` OOF router kill explained by `<= 0.47 pp` oracle sharpness ceiling) + frontier `EXP-099` Module 1 (`claude-sonnet-5-5`, `claude-haiku-5-5`, `n=40/24`, distinguishing the HE+ `s0=100%` ceiling from non-trivial flagged `d+` self-sabotage `-4.2` to `-20.0 pp`).
- **Pillar 2 (Badge vs. Deference, Latent Margins, & Format-Matched Inspection):** `EXP-085` and `EXP-095` E1 (`2x2x2` factorial + pure paraphrases) & E2 (zero-badge `follow_check` + cross-drafter `Llama-3.2-3B-Instruct`), `EXP-094`/`095` first-token margins vs. live step-0 BPE collapse (`DE-037`), `EXP-097` Module 3 (format-matched 2-turn inspection uniform conservatism & `Llama-8B` option-order bias, `DE-039`, `RQ C` killed), and `EXP-099` Module 2 (Haiku-vs-Sonnet capability phase split with strict both-parseable disclosure).
- **Pillar 3 (Premature Stopping vs. Error Propagation):** `EXP-097` Module 2 (`continue_guard` trades single-model `Llama-8B` premature stopping for `-29 pp` wrong-subtotal propagation on stronger immune readers `Qwen-14B` and `Phi-4`, `DE-038`).
- **Appendices:** Full verbatim prompts (Appendix A), auxiliary studies `EXP-082`, `083`, `087`, `091`, and full 18-cell `EXP-097` M3 table (Appendix B), `EXP-096` sub-Gaussian cross-verifier Best-of-N tails box (`DE-036`, Appendix C), and sandbox/prevalence-covariance audit trail including Proposition 3 (Appendix D).

## Rebuilding Figures and PDF

```bash
cd papers/passing-checks-worse-decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Pass `--results-dir /path/to/phase1_pilot/results` to `make_figures.py` if building from an external directory.
