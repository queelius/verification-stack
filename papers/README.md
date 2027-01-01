# `verification-stack` · Papers & Manuscript Portfolio

## Quick Agent Briefing (`tell me about my new papers`)

> **Single-Read Machine Index:** [`papers/PORTFOLIO.json`](PORTFOLIO.json) (anchored at `4910962`, `schema_version: "1.0"`) holds all verified statuses, headline numbers with exact `source_artifact` paths, prior-art novelty boundaries, remaining gaps, and closed dead ends. Read [`PORTFOLIO.json`](PORTFOLIO.json) first before quoting any metric.

| Rank | Paper ID & Title | Status (`4910962`) | Target Venues | Pages | PDF / Source | Global `pubs` Card |
| :---: | :--- | :--- | :--- | :---: | :--- | :--- |
| **1** | **[`passing-checks-worse-decisions`](passing-checks-worse-decisions/)**<br>*What Should an Oversight System Show (and Withhold From) the Next-Stage Model?* | **Main-Conference Spotlight Draft, Ready** (anonymous double-blind; 13 models / 7 labs, 26 EvalPlus cells + 9 LCB models incl. audited `EXP-103` local `24B/32B` parity `is_format_artifact=False` & `M_inc` PASS + 5-model `EXP-102` + audited `EXP-104` `3/3` `verify_then_compose` `+40.56 pp`; private HF `queelius/oversight-handoff-bench-v1` `391aacf1ff09`) | COLM / NeurIPS / ICML | `10.0` body (`21` total) | [`main.pdf`](passing-checks-worse-decisions/main.pdf) · [`main.tex`](passing-checks-worse-decisions/main.tex) | `~/github/pubs/papers/passing-checks-worse-decisions.yaml` |
| **2** | **[`prepend-tag-echo`](prepend-tag-echo/)**<br>*Induction Heads Drive Repeated-Prefix Tag Echo in Scratchpad Interfaces* | **Frozen & Ready (Zero Open Blockers)** (6 models `1.5B–32B` across 4 families; `EXP-024/037/055/098`; hold release until Rank 1 submits) | Mech. Interp. Workshop / arXiv / Zenodo | `9` | [`main.pdf`](prepend-tag-echo/main.pdf) · [`main.tex`](prepend-tag-echo/main.tex) | `~/github/pubs/papers/prepend-tag-echo.yaml` |
| **3** | **[`execaudit-bench`](execaudit-bench/)**<br>*ExecAudit-Bench: A Blinded, Multi-Repo, Executable Benchmark for Methodological Auditing in ML and Scientific Code* | **Spotlight Draft Complete — Anonymous Double-Blind NeurIPS D&B Ready** (3-lab `450`-run `n=30` matrix across Mistral, Zhipu GLM-5.3, DeepSeek-V4.1-Flash: universal `M2 DiagDisc=0.933–1.000`, SOTA `zai-glm-5-3 Audit@1=0.833`, `deepseek-v4-1-flash-1017=0.800`, Mistral `0.733`; `v2.1` corpus scaled to `50/50` cases across `16` repos, `0/30` Clopper-Pearson upper FPR `9.5%`; `3` figures, `19` verified cites; private HF `queelius/execaudit-bench-traces-v1` `43fe37da`) | NeurIPS D&B / ICLR | `10.0` body (`16` total) | [`main.pdf`](execaudit-bench/main.pdf) · [`main.tex`](execaudit-bench/main.tex) | `~/github/pubs/papers/execaudit-bench.yaml` |
| **4** | **[`wikispeedia-missing-embeddings`](wikispeedia-missing-embeddings/)**<br>*When Missing Embeddings Win: Tie-Break Attribution Traps and Detour Proxy-vs-Decision Reversals in Graph Navigation* | **Draft Complete — Workshop / arXiv Note Ready (`$0` GPU)** (`EXP-064..075`; `DE-023` `+9.72→-0.93 pp` outdegree tie-break swing + `DE-024` `-2.31 pp` detour-fit route loss; `2` figures, `9` verified cites; hold release until Rank 1 submits) | Eval / Graph ML Workshop / arXiv Note | `4.0` body (`6` total) | [`main.pdf`](wikispeedia-missing-embeddings/main.pdf) · [`main.tex`](wikispeedia-missing-embeddings/main.tex) | `~/github/pubs/papers/wikispeedia-missing-embeddings.yaml` |

Master index of active manuscripts, upcoming paper leads, archived drafts, closed tracks, and historical theory documents in [`queelius/verification-stack`](https://github.com/queelius/verification-stack).

- **Structured portfolio JSON (agent entrypoint):** [`papers/PORTFOLIO.json`](PORTFOLIO.json)
- **Current empirical ground truth:** [`research/STATE.md`](../research/STATE.md)
- **Findings, artifact digests & claim lookup:** [`research/FINDINGS_DOSSIER.md`](../research/FINDINGS_DOSSIER.md)
- **Priority queue & Dead-Ends Graveyard (`DE-001`–`DE-039`):** [`research/BACKLOG.md`](../research/BACKLOG.md)
- **Prior-art audit:** [`research/PRIOR_ART.md`](../research/PRIOR_ART.md)
- **Pre-TRIP dated public provenance:** [`research/PREPEND_HISTORY.md`](../research/PREPEND_HISTORY.md)
- **Venue lifecycle tracker:** `~/github/pubs/papers/` (tracks submission/preprint lifecycle only; detailed content, gaps, and experiment status live here and in [`PORTFOLIO.json`](PORTFOLIO.json)).

---

## 1. Active Publication Tracks (`1`–`4`)

| Rank & Track | Status (`4910962`) | `pubs` ID | Former Path / Name | Primary Experiments | Checklist & Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1 — [`passing-checks-worse-decisions/`](passing-checks-worse-decisions/)** | **Main-Conference Spotlight Draft, Ready** (`41a0972`/`51e8731`, exact `10.0` pp anonymous body / `21` pp PDF, `7` figures, `38` citations; `EXP-103` + `EXP-104` fully integrated) | `passing-checks-worse-decisions` | `papers/paper5_passing_checks_worse_decisions/` | `EXP-085`, `094`, `095`, `097`, `099`, `100` (HF/Nebius/Mistral), `101` (7 models), `102` (5 models / 3 labs), `103` (local 24B/32B LCB parity+mitigation), `104` (real-code stopping/verify) | [`README.md`](passing-checks-worse-decisions/README.md) · [`STATUS_AND_GAPS.md`](passing-checks-worse-decisions/STATUS_AND_GAPS.md) |
| **2 — [`prepend-tag-echo/`](prepend-tag-echo/)** | **Frozen & Submission-Ready (Zero Open Blockers)** (`976c642`/`f50e61c`, `9` pp PDF, `4` figures, zero superseded claims; hold release until Rank 1 submits) | `prepend-tag-echo` | `papers/zenodo/paper1b_prepend_tag_echo/` | `EXP-014`, `022`, `024`, `037`, `055` (`32B`), `098` (+ `EXP-057` caveat) | [`README.md`](prepend-tag-echo/README.md) · [`STATUS_AND_GAPS.md`](prepend-tag-echo/STATUS_AND_GAPS.md) |
| **3 — [`execaudit-bench/`](execaudit-bench/)** | **Spotlight Draft Complete — Anonymous Double-Blind NeurIPS D&B Ready (`64fd12a`/`4910962`)** (exact `10.0` pp body / `16` pp PDF, `3` figures, `19` verified cites; 3-lab `450`-run `n=30` matrix + verified `50/50`-case `v2.1` suite across `16` repos; private HF `queelius/execaudit-bench-traces-v1` `43fe37da`) | `execaudit-bench` | `benchmarks/de_bench_pilot/` (`DE-Bench-6`, renamed collision-free) | `ExecAudit-Bench v2` (`CLM-234`, `CLM-239..240`, `CLM-243`, **`CLM-244`**, **`CLM-245`**, `ext_01..20`, `ctrl_01..30`, `multimodel_baseline_n30_3lab.json`) | [`README.md`](execaudit-bench/README.md) · [`STATUS_AND_GAPS.md`](execaudit-bench/STATUS_AND_GAPS.md) |
| **4 — [`wikispeedia-missing-embeddings/`](wikispeedia-missing-embeddings/)** | **Draft Complete — Evaluation Workshop / arXiv Short Note Ready (`51e8731`, `$0` GPU)** (exact `4.0` pp body / `6` pp PDF, `2` figures, `9` verified cites; hold release until Rank 1 submits) | `wikispeedia-missing-embeddings` | — | `EXP-064`–`075` (`DE-023`, `DE-024`) | [`README.md`](wikispeedia-missing-embeddings/README.md) · [`STATUS_AND_GAPS.md`](wikispeedia-missing-embeddings/STATUS_AND_GAPS.md) |

---

## 2. Archived Drafts (`papers/archive/`)

See [`archive/README.md`](archive/README.md) and [`PORTFOLIO.json`](PORTFOLIO.json) (`archived_or_zenodo`) for full retirement reasons, ledger pointers, and recovery commands.

| Folder | Tier & Disposition | `pubs` Record | Former Path | Summary Reason |
| :--- | :--- | :--- | :--- | :--- |
| [`archive/error-propagation/`](archive/error-propagation/) | **Retired / Superseded (no DOI)** | None | `papers/zenodo/paper1a_error_propagation/` | Built on reference-filtered notes (`97/160`) and a cooperative prompt (`EXP-060`); superseded by `passing-checks-worse-decisions/` (only `EXP-034` trust ladder reusable as background). |
| [`archive/docstring-peer-prediction/`](archive/docstring-peer-prediction/) | **Retired / Superseded (no DOI)** | None | `papers/zenodo/paper2a_docstring_bias_and_peer_prediction/` | Later studies (`EXP-060`, `EXP-054`, post-fix `EXP-029`) undercut both docstring-bias and multi-null claims. |
| [`archive/live-grpo-partial-tests/`](archive/live-grpo-partial-tests/) | **Last-priority pilot (archived by default)** | None (only if deposit approved) | `papers/zenodo/paper2b_live_grpo_partial_tests/` | Candid pilot (`40` held-out tasks, same-family judge, unequal `180t/1.5s` vs. `160t/1.2s` budgets); requires pilot retitling and scope disclosure if ever deposited. |

---

## 3. Closed Research Tracks (Do Not Resurrect as Standalone Papers)

| Track / Topic | Disposition | `pubs` Record | Dead-End / Evidence Pointers | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Track 2 — Group-Orbit Pretext & GAP Boundary** | **CLOSED (`DE-034`); optional 3–4 page negative-result Zenodo note only** | None (until approved) | `EXP-076`–`078`, `084`, `086`, `088`, `090`, `093` · `DE-031`, `DE-033`, **`DE-034`** | Untrained encoder beat pretext `3/3` on IMU (`DE-033`, `cond` mechanism retracted in `EXP-093` `G0`); `ResNet18D4` EuroSAT Stage A failed `G1`–`G3` (`69.54%` vs. `72.65%` `rgb_12`; dense refit `+0.0112 R²`). Cite `arXiv:2010.13713` and `arXiv:2505.11702` if ever written up. |
| **Track 3 — Verifier-Free Discrete Background-Deletion Notes** | **PERMANENTLY CLOSED (`DE-032`; do not write)** | None | `EXP-079`–`081`, `089`, `092` · `DE-028`, `DE-030`, **`DE-032`** | Total NLL rewarded zero-binding palettes (`+6.894`) over exact state (`+6.630`), and raw `16`-token spans beat searched notes; overlaps `InfoMem` (`arXiv:2606.03329`). Distinct from `prepend-tag-echo/`. |
| **Wildcard #1 — Sequential Best-of-$N$ Survivors Tail Excess** | **CLEANLY FALSIFIED (`DE-036`; folded into Paper 5 Appendix D)** | Covered inside `passing-checks-worse-decisions` | `EXP-096` (`CLM-209`, **`DE-036`**), `r9_evidence_boundary_audit.json` | `0/12` verifier pairs showed super-Gaussian upper-tail excess (`TER = 0.68×–0.90×` strictly sub-Gaussian); already summarized cleanly in Paper 5 Appendix D. |
| **Track 1 — `inspect_then_accept` Forced Inspection** | **CLOSED mechanism (`DE-035`)** | Covered inside `passing-checks-worse-decisions` | `EXP-094` `K3` (`DE-035`) | Failed `0/16` via `d+` overcorrection (`-11.8` to `-27.5 pp`), confirming `arXiv:2603.00539`. |
| **Historical Theory Docs (`00..03-*.md`)** | **Historical background (stop polishing)** | None | [`00-unified-framework.md`](../00-unified-framework.md), [`01-ssl-as-rl-latent-cot.md`](../01-ssl-as-rl-latent-cot.md), [`02-verification-asymmetry-and-inversion.md`](../02-verification-asymmetry-and-inversion.md), [`03-slow-and-unknown-verification.md`](../03-slow-and-unknown-verification.md) | Predate Rounds 2–14; superseded by `research/STATE.md` and `papers/PORTFOLIO.json`. |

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
| `DE-Bench` / `DE-Bench-6` (`benchmarks/de_bench_pilot/`) | `ExecAudit-Bench` (`benchmarks/execaudit_v2/`, dev fixture in `benchmarks/de_bench_pilot/`) |
