# When Missing Embeddings Win: Structural Tie-Breaking and Detour Confounds in Graph-Navigation Benchmarks (`wikispeedia-missing-embeddings`)

Four-page evaluation workshop / arXiv technical note in [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (**Portfolio Rank 4 — Lead #3**, frozen `$0` GPU evidence).

- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Primary experiments:** `EXP-064` to `EXP-075` (`CLM-127` to `CLM-162`, zero superseded claims)
- **Dead-end mechanisms documented:** `DE-022` (coverage vs. sample size), `DE-023` (outdegree tie-break attribution trap), `DE-024` (detour proxy-vs-decision reversal), `DE-025` (triggered-probe distinct-action ceiling)
- **Raw narrative & numerical index:** [`research/NAVIGATION.md`](../../research/NAVIGATION.md) · [`research/NAVIGATION_RESULTS.md`](../../research/NAVIGATION_RESULTS.md)
- **Status & gap checklist:** [`STATUS_AND_GAPS.md`](STATUS_AND_GAPS.md)

## Scope

This short technical note is a negative and diagnostic benchmark-audit case study on the public SNAP Wikispeedia graph (`4,604` articles, `119,882` links) and two LINQS citation graphs (Cora and CiteSeer). It documents how an ordinary non-leaky outdegree tie-breaker creates a `+9.72 pp` phantom win for missing embeddings (`DE-023`), how fitting word weights on unfinished human detours beats proxy and shuffle baselines while losing `-2.31 pp` in the last three clicks of route completion (`DE-024`), and why downstream citation-graph transfer fails honestly (`EXP-075`, `DE-025`).

## Rebuilding Figures and PDF

Both vector figures (`figs/fig1_de023_tiebreak_reversal.pdf` and `figs/fig2_de024_detour_reversal_and_transfer.pdf`) are generated directly from committed repository JSONs in `phase1_pilot/results/` by [`make_figures.py`](make_figures.py):

```bash
uv run --with matplotlib --with numpy python3 papers/wikispeedia-missing-embeddings/make_figures.py
cd papers/wikispeedia-missing-embeddings
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
