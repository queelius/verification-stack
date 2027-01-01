# Workshop & arXiv Readiness Status & Gap Checklist (`wikispeedia-missing-embeddings`)

- **Status:** **Draft Complete — Evaluation Workshop / arXiv Short Note (Frozen `$0` GPU Evidence).**
- **Portfolio Rank:** Rank 4 (Lead #3 `+1` note in `papers/PORTFOLIO.json`). Hold external release until flagship [`passing-checks-worse-decisions/`](../passing-checks-worse-decisions/) submits.
- **Claim hygiene:** **ZERO superseded claims** (`CLM-127` to `CLM-162` in `research/evidence.jsonl`). Every metric, confidence interval, and vector figure traces directly to committed JSON artifacts (`phase1_pilot/results/exp064_navigation.json` through `exp075_papers.json`) via [`make_figures.py`](make_figures.py).

## Audited Headline Claims

1. **`DE-023` — Outdegree Tie-Breaking Attribution Trap (`EXP-070`, `EXP-071`):**
   - Exact replay of `25` embedding fits (`max_loss_error = 0.0`, `max_metric_error = 0.0`) on `2,290` opposed-goal pairs shows that sampled click embeddings appear to beat sampled link embeddings by **`+9.72 pp [+8.69, +10.72]`** on single-goal openings (`31.3%` vs. `21.6%`) while trailing on offered matching (`51.6%` vs. `57.1%`, `-5.51 pp`).
   - Replacing deterministic outdegree tie-breaking with a shared per-page random order flips the gap to **`-0.93 pp [-1.53, -0.35]`** (`19.7%` vs. `20.7%`). Exactly **`10.66 / 10.66 pp` (`100.0%`)** of the swing comes from goals missing a source vector (`74.8%` clicks vs. `6.3%` links).
   - Matching article frequencies via exact min-cost circulation (`32,429` unique pairs per source, `52.1%` missing for both) removes the artifact (`+1.08 pp [+0.59, +1.61]` for links under both tie rules).
   - Adding a tuned outdegree bonus leaves offered matching invariant (`0.00 pp`) and boosts single-goal accuracy (`26.7% -> 35.9%` matched links) while collapsing joint both-goal accuracy (`3.9% -> 0.6%`).

2. **`DE-024` — Detour Proxy-vs-Decision Reversal (`EXP-072`, `EXP-073`, `EXP-074`):**
   - Title-masked body similarity recovers the true goal on **`64.7% [61.9, 67.8]`** of zero-progress unfinished human detour pairs (`829` starts, `8,283` pairs, `EXP-072`).
   - Fitting four document-frequency weights on `3,770` unfinished detour pairs (`EXP-073`) cuts held-out assignment log-loss by **`+0.075 nats [+0.049, +0.102]`** over chance (`0.618` vs. `0.693`; `1`-weight scalar fit reaches `0.621` nats without changing any action), beats `24` shuffled controls by **`+34.72 pp [+33.47, +35.98]`** (`47.4%` vs. `12.7%`), and lifts optimal first clicks by **`+0.83 pp [+0.37, +1.34]`** (`66.3%` vs. `65.5%`), yet **loses `-2.31 pp [-3.13, -1.49]`** on full `+1` route completion against unfitted plain overlap (`47.4%` vs. `49.7%`, `569` rescues vs. `830` losses across `11,296` unseen missions).
   - `EXP-074`'s `2x2` guide switch (`PP 49.7%`, `FP 49.6%`, `PF 47.3%`, `FF 47.4%`) localizes `100%` of the loss to the final three clicks (**`+2.33 pp [+1.71, +2.96]`** late vs. **`-0.02 pp [-0.47, +0.46]`** early).

3. **Honest Bounded Transfer & Trigger Ceiling (`EXP-075`, `DE-025`):**
   - On LINQS Cora (`148` primary goals, `3,552` missions), outdegree (`24.1%`) reverses the Wikispeedia ranking and beats plain overlap (`15.3%`, `-8.78 pp [-12.67, -4.95]`) and fitted weights (`15.1%`); the late fitted penalty fails to reproduce (`late -0.39 pp [-0.87, +0.04]`).
   - On LINQS CiteSeer, only `11` goals (`264` missions) met the 24-start eligibility gate (below the preregistered `100`-goal / `500`-mission threshold); kept strictly inconclusive.
   - On Cora disagreement probes, `128/138` plain triggers and `118/137` fitted triggers duplicated the guide's own runner-up, imposing hard ceilings of `0.28 pp` and `0.53 pp` (`DE-025`).

## Known Limitations & Boundaries (Disclosed in Manuscript)

- Single Wikipedia graph (`4,604` articles); bootstrap intervals describe within-graph variation across starts or destinations.
- `EXP-074`'s unrecorded-goal Wikispeedia panel reached `88` qualifying destinations (`< 100` gate) and is labeled descriptive.
- `EXP-075` changes graph topology, binary stemmed vocabulary, and sampling together, so it bounds generality rather than isolating a single transfer cause.
- All citations in `refs.bib` were independently web-verified before inclusion (`west2009wikispeedia`, `west2012wayfinding`, `west2012automatic`, `zaheer2022wikipedia`, `ziomek2026wikirace`, `sen2008collective`, `sun2020reevaluation`, `elmachtoub2022spo`, `hu2024cdl`).

## Verification Log

- [x] `make_figures.py` executes cleanly from committed JSONs (zero hardcoded paths, zero hand-transcribed values).
- [x] `pdflatex` + `bibtex` + `2x pdflatex` builds with `0` errors, `0` warnings, `0` undefined refs/cites, `0` Overfull/Underfull hboxes.
- [x] `plain-writing/check.py main.tex` exits `0`.
- [x] Visual inspection of all rendered PDF pages via `pdftoppm` + `read_file` confirms exact `4.0`-page main body + References + `1`-page Appendix and clean typography/figures.
