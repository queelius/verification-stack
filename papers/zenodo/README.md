# Zenodo Deposit Staging (`papers/zenodo/`)

## Deposit Policy

**This directory stays empty (except this `README.md`) until a manuscript or technical note package is explicitly approved by Alexander Richard Towell for Zenodo DOI minting.**

- Minting a DOI is permanent; never stage superseded, unvetted, or unreviewed working drafts here.
- Active manuscripts live at the top level of [`papers/`](../README.md):
  - [`papers/passing-checks-worse-decisions/`](../passing-checks-worse-decisions/) (Tier 1 flagship — primary priority)
  - [`papers/prepend-tag-echo/`](../prepend-tag-echo/) (Tier 2 mechanistic interpretability workshop / preprint candidate)
- Retired drafts from December 7, 2026 were moved to [`papers/archive/`](../archive/README.md).

---

## Optional Future Deposit Candidates (Only After Flagship Submission)

Create a `kind: preprint` record in `~/github/pubs/papers/` **only** when a package below is explicitly approved for deposit:

1. **`papers/prepend-tag-echo/`** — if choosing Zenodo-only release rather than a mechanistic interpretability workshop (after completing [`STATUS_AND_GAPS.md`](../prepend-tag-echo/STATUS_AND_GAPS.md)).
2. **Wikispeedia Navigation Technical Note (`EXP-064`–`075`)** — optional ~4-page note built from [`research/NAVIGATION_RESULTS.md`](../../research/NAVIGATION_RESULTS.md) documenting the detour proxy-vs-decision reversal (`-2.31 pp` route completion despite improved log-loss) and bounded citation-graph transfer.
3. **Track 2 `ResNet18D4` GAP Boundary Technical Note (`EXP-076`–`078`, `084`, `086`, `088`, `090`, `093`, `DE-034`)** — optional 3–4 page negative-result note documenting vector-bottleneck phase capture vs. spatial GAP invariance, citing `arXiv:2010.13713` and `arXiv:2505.11702`.
4. **`papers/archive/live-grpo-partial-tests/` (`paper2b` pilot — lowest priority; default: leave archived)** — only if explicitly requested, retitled as a pilot with a front scope page disclosing the `40`-task sample, same-family judge, and `180t/1.5s` vs. `160t/1.2s` budget confound, updated `queelius/verification-stack` URL, and citations to `EXP-041/042/046/050`.

## Permanently Excluded from Zenodo Deposit

- `papers/archive/error-propagation/` (`paper1a` — superseded by flagship Paper 5)
- `papers/archive/docstring-peer-prediction/` (`paper2a` — undercut by `EXP-060`, `EXP-054`, pre-fix `EXP-029`)
- Track 3 discrete background-deletion notes (`DE-032` — closed by kill gates; internal closure record suffices)
- Historical theory documents `00..03-*.md` (retained as archival background in the repo)
