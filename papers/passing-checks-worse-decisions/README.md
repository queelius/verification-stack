# What Should an Oversight System Show (and Withhold From) the Next-Stage Model?

- **Manuscript:** `papers/passing-checks-worse-decisions/main.tex` (`main.pdf`)
- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Repository:** [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (`papers/passing-checks-worse-decisions/`)
- **Scope:** Strictly an oversight and decision-mechanism paper (zero FLOPs-efficiency or deployment-speedup claims). Includes a modular `EXP-099` placeholder subsection (`\ref{sec:exp099}`) for frontier Claude Sonnet and Haiku replication.

## Evidence Scope (Programmatically Verified From `phase1_pilot/results/*.json`)

- **Finding 1 (Deference wording vs. bare `PASS` badge):** `EXP-082`, `EXP-085`, `EXP-095` E1 (`2x2x2` factorial + pure paraphrases) & E2 (zero-badge `follow_check` + cross-drafter `Llama-3.2-3B-Instruct`).
- **Finding 2 (Latent first-token discrimination vs. live steering collapse):** `EXP-094`, `EXP-095` E2 (`DE-037`), `EXP-087`, `EXP-091`.
- **Finding 3 (Withholding vs. retaining rejected drafts & Theorem 1):** `EXP-097` Module 1 (`MBPP+` `n=116` excl. `162`, `HumanEval+` `n=75`, zero residual contradictions).
- **Finding 4 (Practical mitigation traps & appendix box):** `EXP-097` Module 2 (`continue_guard` premature-stopping vs. error-propagation dilemma, `DE-038`), `EXP-097` Module 3 (format-matched 2-turn inspection uniform conservatism & `Llama-8B` option-order bias, `DE-039`, `RQ C` killed), `EXP-083` (Appendix B), and `EXP-096` (Appendix C box, `DE-036`).

## Rebuilding Figures and PDF

```bash
cd papers/passing-checks-worse-decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Pass `--results-dir /path/to/phase1_pilot/results` to `make_figures.py` if building from an external directory.
