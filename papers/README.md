# `verification-stack` · Papers & Manuscript Portfolio

Master index of active manuscripts, archived drafts, optional technical notes, closed tracks, and historical theory documents in [`queelius/verification-stack`](https://github.com/queelius/verification-stack).

- **Current empirical ground truth:** [`research/STATE.md`](../research/STATE.md)
- **Findings, artifact digests & claim lookup:** [`research/FINDINGS_DOSSIER.md`](../research/FINDINGS_DOSSIER.md)
- **Priority queue & Dead-Ends Graveyard (`DE-001`–`DE-035`):** [`research/BACKLOG.md`](../research/BACKLOG.md)
- **Prior-art audit:** [`research/PRIOR_ART.md`](../research/PRIOR_ART.md)
- **Pre-TRIP dated public provenance:** [`research/PREPEND_HISTORY.md`](../research/PREPEND_HISTORY.md)
- **Venue lifecycle tracker:** `~/github/pubs/papers/` (tracks submission/preprint lifecycle only; detailed content, gaps, and experiment status live here).

---

## 1. Active Manuscripts

| Folder | Tier & Status | `pubs` ID | Former Path / Name | Primary Experiments | Checklist & Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [`passing-checks-worse-decisions/`](passing-checks-worse-decisions/) | **Tier 1 — Flagship (DO NOT SUBMIT current PDF `e136c9c`; rewrite after `EXP-095` `E1`/`E2`)** | `passing-checks-worse-decisions` | `papers/paper5_passing_checks_worse_decisions/` | `EXP-082`, `083`, `085`, `087`, `091`, `094`, pending `095` | [`README.md`](passing-checks-worse-decisions/README.md) · [`STATUS_AND_GAPS.md`](passing-checks-worse-decisions/STATUS_AND_GAPS.md) |
| [`prepend-tag-echo/`](prepend-tag-echo/) | **Tier 2 — Workshop / Preprint Candidate (cleanest legacy draft; zero superseded claims; hold until flagship submits)** | `prepend-tag-echo` | `papers/zenodo/paper1b_prepend_tag_echo/` | `EXP-014`, `022`, `024`, `037` (+ `EXP-057` caveat) | [`README.md`](prepend-tag-echo/README.md) · [`STATUS_AND_GAPS.md`](prepend-tag-echo/STATUS_AND_GAPS.md) |

---

## 2. Archived Drafts (`papers/archive/`)

See [`archive/README.md`](archive/README.md) for full retirement reasons, ledger pointers, and recovery commands.

| Folder | Tier & Disposition | `pubs` Record | Former Path | Summary Reason |
| :--- | :--- | :--- | :--- | :--- |
| [`archive/error-propagation/`](archive/error-propagation/) | **Tier 4 — Retired / Superseded (no DOI)** | None | `papers/zenodo/paper1a_error_propagation/` | Built on reference-filtered notes (`97/160`) and a cooperative prompt (`EXP-060`); superseded by `passing-checks-worse-decisions/` (only `EXP-034` trust ladder reusable as background). |
| [`archive/docstring-peer-prediction/`](archive/docstring-peer-prediction/) | **Tier 4 — Retired / Superseded (no DOI)** | None | `papers/zenodo/paper2a_docstring_bias_and_peer_prediction/` | Later studies (`EXP-060`, `EXP-054`, post-fix `EXP-029`) undercut both docstring-bias and multi-null claims. |
| [`archive/live-grpo-partial-tests/`](archive/live-grpo-partial-tests/) | **Tier 3 — Last-priority pilot (archived by default)** | None (only if deposit approved) | `papers/zenodo/paper2b_live_grpo_partial_tests/` | Candid pilot (`40` held-out tasks, same-family judge, unequal `180t/1.5s` vs. `160t/1.2s` budgets); requires pilot retitling and scope disclosure if ever deposited. |

---

## 3. Optional Unwritten Technical Notes & Closed Research Tracks

| Track / Topic | Tier & Status | `pubs` Record | Dead-End / Evidence Pointers | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Wikispeedia Navigation** | **Tier 3 — Optional 4-page technical note** (only after flagship submits) | None (until approved) | `EXP-064`–`075` · [`research/NAVIGATION_RESULTS.md`](../research/NAVIGATION_RESULTS.md) · `DE-023`, `DE-024` | Cleanest proxy-vs-decision reversals (4-weight detour fit improves log-loss yet costs `-2.31 pp` route completion); weak Cora/CiteSeer transfer limits scope to a short note. |
| **Track 2 — Group-Orbit Pretext & GAP Boundary** | **Tier 3 — CLOSED (`DE-034`); optional 3–4 page negative-result note** | None (until approved) | `EXP-076`–`078`, `084`, `086`, `088`, `090`, `093` · `DE-031`, `DE-033`, **`DE-034`** | Untrained encoder beat pretext `3/3` on IMU (`DE-033`, `cond` mechanism retracted in `EXP-093` `G0`); `ResNet18D4` EuroSAT Stage A failed `G1`–`G3` (`69.54%` vs. `72.65%` `rgb_12`; dense refit `+0.0112 R²`). Cite `arXiv:2010.13713` and `arXiv:2505.11702` if written up. |
| **Track 3 — Verifier-Free Discrete Background-Deletion Notes** | **Tier 4 — PERMANENTLY CLOSED (`DE-032`; do not write)** | None | `EXP-079`–`081`, `089`, `092` · `DE-028`, `DE-030`, **`DE-032`** | Total NLL rewarded zero-binding palettes (`+6.894`) over exact state (`+6.630`), and raw `16`-token spans beat searched notes; internal closure record is sufficient. Distinct from `prepend-tag-echo/`. |
| **Track 1 — `inspect_then_accept` Forced Inspection** | **CLOSED mechanism (`DE-035`)** | Covered inside `passing-checks-worse-decisions` | `EXP-094` `K3` (`DE-035`) | Failed `0/16` via `d+` overcorrection (`-11.8` to `-27.5 pp`), confirming `arXiv:2603.00539`. |
| **Historical Theory Docs (`00..03-*.md`)** | **Tier 4 — Historical background (stop polishing)** | None | [`00-unified-framework.md`](../00-unified-framework.md), [`01-ssl-as-rl-latent-cot.md`](../01-ssl-as-rl-latent-cot.md), [`02-verification-asymmetry-and-inversion.md`](../02-verification-asymmetry-and-inversion.md), [`03-slow-and-unknown-verification.md`](../03-slow-and-unknown-verification.md) | Predate Rounds 2–7; marked with top-of-file historical banners pointing to `research/STATE.md` and `research/FINDINGS_DOSSIER.md`. |

---

## 4. Zenodo Deposit Policy (`papers/zenodo/`)

[`papers/zenodo/`](zenodo/README.md) stays **empty** (containing only its policy `README.md`) until a manuscript or technical note package is explicitly approved for DOI minting. Never deposit superseded drafts.

---

## 5. Historical Path Renaming Map

Frozen preregistrations (`research/prereg/`) and append-only ledger rows (`research/experiments.jsonl`) retain historical paths verbatim. Use this table to resolve legacy references:

| Historical Path | Current Path |
| :--- | :--- |
| `papers/paper5_passing_checks_worse_decisions/` | `papers/passing-checks-worse-decisions/` |
| `papers/zenodo/paper1b_prepend_tag_echo/` | `papers/prepend-tag-echo/` |
| `papers/zenodo/paper1a_error_propagation/` | `papers/archive/error-propagation/` |
| `papers/zenodo/paper2a_docstring_bias_and_peer_prediction/` | `papers/archive/docstring-peer-prediction/` |
| `papers/zenodo/paper2b_live_grpo_partial_tests/` | `papers/archive/live-grpo-partial-tests/` |
| `papers/zenodo/build_figures.py` | `papers/archive/build_figures.py` |
