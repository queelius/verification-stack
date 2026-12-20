# When Passing Checks Make Decisions Worse

Working workshop paper draft in `queelius/verification-stack` (`papers/paper5_passing_checks_worse_decisions/`).

- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`)
- **Centerpiece:** `EXP-082` live unselected math delegation (`phase1_pilot/results/exp082_unselected_delegation.json`), synthesized with `EXP-062` to `EXP-063`, `EXP-064` to `EXP-075`, `EXP-076` to `EXP-078`, and `EXP-079` to `EXP-081`.
- **Format:** 4-page main body + references + 1-page appendix (`main.pdf`).

## Rebuilding Figure, Tables, and PDF

```bash
cd papers/paper5_passing_checks_worse_decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

`make_figures.py` reads `../../phase1_pilot/results/exp082_unselected_delegation.json` directly to generate `figs/fig1_exp082_delegation.pdf`, `tables/exp082_main.tex`, and `tables/exp082_strata.tex` with zero hand-transcribed numbers.
