# Induction Heads Drive Repeated-Prefix Tag Echo in Scratchpad Interfaces (`prepend-tag-echo`)

Workshop-ready mechanistic interpretability draft in [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (**Tier 2 — Lead #2 in the portfolio**, held until the flagship [`passing-checks-worse-decisions/`](../passing-checks-worse-decisions/) manuscript is submitted).

- **Former directory name:** `papers/zenodo/paper1b_prepend_tag_echo/`
- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Primary experiments:** `EXP-024`, `EXP-037`, `EXP-055` (`32B` behavioral persistence), `EXP-098` (with `EXP-014` provenance, `EXP-057` raw-code scope caveat, and `EXP-022` RL check in Appendix B)
- **Revision checklist & gap audit:** [`STATUS_AND_GAPS.md`](STATUS_AND_GAPS.md)
- **Public dated provenance:** [`research/PREPEND_HISTORY.md`](../../research/PREPEND_HISTORY.md)
- **Portfolio index:** [`papers/README.md`](../README.md)

## Scope Distinction

This paper isolates the **causal induction-head prefix-copying mechanism** behind repeated-prefix `<` tag echo in scratchpad interfaces (`EXP-024`, `EXP-037`, `EXP-098`), verifies general prefix copying via an arbitrary-token `X`-echo control, and quantifies the asymmetric `K=32` collateral accuracy trade-off across `1.5B` to `8B` models.

It makes no broad placement-priority claim relative to TRIP (`arXiv:2612.05253`) and is **distinct from closed Track 3 (`DE-032`)**, which tested whether a discrete note can replace a deleted background passage (`EXP-079`–`081`, `089`, `092`). It contains **zero superseded claims**.

## Rebuilding Figures and PDF

All four vector figures (`figs/fig1_placement_echo_4fam.pdf` through `figs/fig4_exp037_base_ablation.pdf`) are generated directly from audited repository JSONs by [`make_figures.py`](make_figures.py):

```bash
uv run --with matplotlib --with numpy python3 papers/prepend-tag-echo/make_figures.py
cd papers/prepend-tag-echo
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
