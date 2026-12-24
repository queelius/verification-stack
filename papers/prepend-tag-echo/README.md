# Moving Scratchpads Before the Prompt Eliminates Repeated-Prefix Tag Echo (`prepend-tag-echo`)

Cleanest legacy working draft in [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (**Tier 2 — mechanistic interpretability workshop or Zenodo technical note candidate**, held until the flagship [`passing-checks-worse-decisions/`](../passing-checks-worse-decisions/) manuscript is submitted).

- **Former directory name:** `papers/zenodo/paper1b_prepend_tag_echo/`
- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Primary experiments:** `EXP-014`, `EXP-022`, `EXP-024`, `EXP-037` (plus `EXP-057` raw-code caveat)
- **Revision checklist & gap audit:** [`STATUS_AND_GAPS.md`](STATUS_AND_GAPS.md)
- **Public dated provenance:** [`research/PREPEND_HISTORY.md`](../../research/PREPEND_HISTORY.md)
- **Portfolio index:** [`papers/README.md`](../README.md)

## Scope Distinction

This draft studies **where a thought block is placed when the original prompt remains intact** (`inline` vs. `repeated prompt` vs. `thought first`) and isolates the induction-head mechanism behind repeated-prefix `<` tag echo across four model families (`1.5B`–`14.7B`).

It is **distinct from closed Track 3 (`DE-032`)**, which asked whether a discrete note can replace a deleted background passage (`EXP-079`–`081`, `089`, `092`). It contains **zero superseded claims**.

## Rebuilding Figures and PDF

Figures are generated programmatically from audited repository JSONs by [`papers/archive/build_figures.py`](../archive/build_figures.py):

```bash
uv run --with matplotlib --with numpy python3 papers/archive/build_figures.py
cd papers/prepend-tag-echo
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
