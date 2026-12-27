# What Should an Oversight System Show (and Withhold From) the Next-Stage Model?

- **Manuscript:** `papers/passing-checks-worse-decisions/main.tex` (`main.pdf`)
- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Repository:** [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (`papers/passing-checks-worse-decisions/`)
- **Scope:** Strictly an oversight and decision-mechanism paper (zero FLOPs-efficiency or deployment-speedup claims), covering four open-weights readers (`7B–14B`) and two frontier Anthropic Claude 5.5 models (`claude-sonnet-5-5`, `claude-haiku-5-5`).

## Evidence Scope (Programmatically Verified From `phase1_pilot/results/*.json`)

- **Finding 1 (Deference wording vs. bare `PASS` badge):** `EXP-082`, `EXP-085`, `EXP-095` E1 (`2x2x2` factorial + pure paraphrases) & E2 (zero-badge `follow_check` + cross-drafter `Llama-3.2-3B-Instruct`).
- **Finding 2 (Latent first-token discrimination vs. live steering collapse):** `EXP-094`, `EXP-095` E2 (`DE-037`), `EXP-087`, `EXP-091`.
- **Finding 3 (Withholding vs. retaining rejected drafts & Theorem 1):** `EXP-097` Module 1 (`MBPP+` `n=116` excl. `162`, `HumanEval+` `n=75`, zero residual contradictions) + `EXP-099` Module 1 (`claude-sonnet-5-5` & `claude-haiku-5-5`, `MBPP+` `n=40`, `HE+` `n=24` — `8/10` cells across 5 models in Theorem 1's `RETAIN`-dominated phase).
- **Finding 4 (Practical mitigation traps, frontier capability split & appendix box):** `EXP-097` Module 2 (`continue_guard` premature-stopping vs. error-propagation dilemma, `DE-038`), `EXP-097` Module 3 (format-matched 2-turn inspection uniform conservatism & `Llama-8B` option-order bias, `DE-039`, `RQ C` killed), `EXP-099` Module 2 (Haiku-vs-Sonnet capability phase split with strict both-parseable disclosure), `EXP-083` (Appendix B), and `EXP-096` (Appendix C box, `DE-036`).

## Rebuilding Figures and PDF

```bash
cd papers/passing-checks-worse-decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Pass `--results-dir /path/to/phase1_pilot/results` to `make_figures.py` if building from an external directory.
