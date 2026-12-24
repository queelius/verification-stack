# Permission to Defer (Flagship Manuscript · `passing-checks-worse-decisions`)

> [!WARNING]
> **The current PDF on disk (`main.pdf`, built from `e136c9c`) is SUPERSEDED and MUST NOT be submitted.**
> Its central bare-`PASS` attribution was overturned by `EXP-085` (`CLM-184`), its five-domain scope must be cut, and `EXP-095` (`E1`/`E2`) must finish before rewriting from an empty `main.tex`. See [`STATUS_AND_GAPS.md`](STATUS_AND_GAPS.md) for the exact pre-submission checklist.

- **Working rewrite title:** *Permission to Defer: Instructions, Not a PASS Badge, Make Language Models Accept Wrong Drafts* (contingent on `EXP-095` `E1` decision rule)
- **Former directory name:** `papers/paper5_passing_checks_worse_decisions/`
- **Repository:** [`queelius/verification-stack`](https://github.com/queelius/verification-stack) (`papers/passing-checks-worse-decisions/`)
- **Author:** Alexander Richard Towell (`atowell@siue.edu`, `lex@metafunctor.com`, ORCID `0000-0001-6443-9897`)
- **Portfolio & research state:** [`papers/README.md`](../README.md) · [`research/STATE.md`](../../research/STATE.md) · [`research/FINDINGS_DOSSIER.md`](../../research/FINDINGS_DOSSIER.md) · [`STATUS_AND_GAPS.md`](STATUS_AND_GAPS.md)

## Active Evidence Scope (for the Rewrite)

- `EXP-082` (motivation): Live unselected math delegation (`phase1_pilot/results/exp082_unselected_delegation.json`)
- `EXP-085` + pending `EXP-095` `E1`: Badge vs. deferral-instruction de-confounding (`phase1_pilot/results/exp085_stage1_gate.json`)
- `EXP-087` & `EXP-091`: First-order delegation accounting decomposition & crossing point (`phase1_pilot/results/exp087_*.json`, `exp091_*.json`)
- `EXP-094` + pending `EXP-095` `E2`: Acceptance interfaces, first-token margins, and forced-inspection failure (`phase1_pilot/results/exp094_interface_hazard_dissect.json`)
- `EXP-083` (appendix only): Live prospective MBPP code delegation (`phase1_pilot/results/exp083_live_code_delegation.json`)

*(Cut from the rewrite: `EXP-084` phone sensors, `EXP-079`–`081` discrete notes, `EXP-064`–`075` Wikispeedia, and the five-step audit protocol.)*

## Rebuilding the Legacy Snapshot (`e136c9c`)

Do not edit `main.tex` incrementally for the rewrite; start from a clean `main.tex` after `EXP-095` finishes. The commands below rebuild the archived `e136c9c` snapshot only:

```bash
cd papers/passing-checks-worse-decisions
uv run --with matplotlib --with numpy python3 make_figures.py
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

Pass `--results-dir /path/to/phase1_pilot/results` to `make_figures.py` if building from an isolated worktree whose local `phase1_pilot/results/` does not yet contain the JSON files.
