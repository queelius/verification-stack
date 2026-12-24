# Archived Drafts (`papers/archive/`)

This directory preserves three December 7, 2026 working drafts that have been **retired or superseded**, alongside their historical figure-generation script (`build_figures.py`). **Do not submit these drafts as-is and do not mint Zenodo DOIs for retired items.**

See [`papers/README.md`](../README.md) for the active portfolio and [`research/FINDINGS_DOSSIER.md`](../../research/FINDINGS_DOSSIER.md) / [`research/REASSESSMENT.md`](../../research/REASSESSMENT.md) for the full audit trail.

---

## Inventory & Retirement Rationale

| Directory | Former Path | Disposition | Why Retired / Superseded | Ledger & Git Pointers |
| :--- | :--- | :--- | :--- | :--- |
| [`error-propagation/`](error-propagation/) | `papers/zenodo/paper1a_error_propagation/` | **Tier 4 — Retired & superseded (no DOI)** | Built on reference-filtered notes (`97/160` retained in `EXP-036`) and a cooperative prompt instructing `"perform ONLY the final adjustment"`. `EXP-060` (`CLM-106`, `CLM-107`) proved `95/151` unselected checker passes had wrong subtotals and `58/60` legacy messages leaked gold subtotals. Superseded by [`papers/passing-checks-worse-decisions/`](../passing-checks-worse-decisions/); only `EXP-034`'s six-rung trust ladder (within a cooperative prompt) remains reusable as background. | `EXP-030`, `033`, `034`, `036`; superseded by `EXP-060`, `082`, `085`, `094` · `git log --follow -- papers/archive/error-propagation/main.tex` |
| [`docstring-peer-prediction/`](docstring-peer-prediction/) | `papers/zenodo/paper2a_docstring_bias_and_peer_prediction/` | **Tier 4 — Retired & superseded (no DOI)** | Later evaluations (`EXP-060`, `EXP-054`, and post-fix `EXP-029` numbers) undercut both the docstring-bias and multi-null correction claims. Minting a DOI would freeze superseded results. | `EXP-013`, `017`, `019`, `023`, `025`, `029`, `031`, `038`; undercut by `EXP-054`, `060` · `git log --follow -- papers/archive/docstring-peer-prediction/main.tex` |
| [`live-grpo-partial-tests/`](live-grpo-partial-tests/) | `papers/zenodo/paper2b_live_grpo_partial_tests/` | **Tier 3 — Last-priority pilot (archived by default)** | Candid empirical pilot showing a spot-audit signal that cut alarms `6/6` while raising training stealth `6/6`, but `40` held-out tasks, a same-family judge, and unequal decode/timeout budgets (`180t/1.5s` vs. `160t/1.2s`) cannot support general claims. **Default: leave archived.** If ever reconsidered for a Zenodo technical note *after* flagship submission: add a scope page disclosing the budget confound, retitle as a pilot, update repo URL to `queelius/verification-stack`, and cite `EXP-041/042/046/050`. | `EXP-029`, `031`, `035`, `039`; contextualized by `EXP-041`, `042`, `046`, `050` · `git log --follow -- papers/archive/live-grpo-partial-tests/main.tex` |

---

## Historical Figure Script (`build_figures.py`)

[`build_figures.py`](build_figures.py) programmatically rebuilds the vector PDF figures for the three archived drafts above plus the active [`papers/prepend-tag-echo/`](../prepend-tag-echo/) draft from audited JSON artifacts (`REPO = Path(__file__).resolve().parents[2]`).
