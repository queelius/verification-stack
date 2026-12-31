# `ExecAudit-Bench` Expansion Blueprint (`EXPANSION_PLAN_V2.md`)

**Formerly Prototyped as `DE-Bench-6` -> Renamed Collision-Free to `ExecAudit-Bench`: A Blinded, Multi-Repo, Executable Benchmark for Methodological Auditing in ML & Scientific Code**

- **Base Commit Audited:** `5ec3e8b` (`queelius/verification-stack`)
- **Round 14 Upgrade Status:** Incorporates independent `gpt-6.3-astra` Max Q3 architectural review (`r13_codex_astra_feedback.md`), collision-free rename verification, upgraded `6`-case public dev fixture (`benchmarks/de_bench_pilot/`), and the working **`ExecAudit-Bench v2` typed grader + first `10` real cases** (`5` Dec-2026 external GitHub PRs + `5` hard clean negative controls in `benchmarks/execaudit_v2/`).

---

## 1. Collision-Free Rename Verification & Novelty Positioning

### 1.1 Name Collision Audit (`2026-12-30`)

| Candidate Name | GitHub Repos | arXiv Papers | PyPI Packages | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| `DE-Bench` | `ArdentAILabs/DE-Bench`, `astronomer/de-bench` | — | — | **REJECT (collides)** |
| `FalsifyBench` | `leobertolazzi/FalsifyBench` | `arXiv:2606.04751` | — | **REJECT (collides)** |
| `AuditBench` | Multiple | Anthropic/NYU Alignment `AuditBench`; `arXiv:2606.10281` | — | **REJECT (collides)** |
| `ProbeAudit` | `XinqiuLi/ProbeAudit` | arXiv match | — | **REJECT (collides)** |
| `StudyAudit` | `ShimonDeitel/studyaudit-app` | — | — | **REJECT (collides)** |
| **`ExecAudit-Bench`** (`execaudit` / `execaudit-bench`) | **`0`** (`gh search repos`) | **`0`** (`export.arxiv.org` API) | **`0`** (`HTTP 404` on both) | **ADOPTED (100% collision-free)** |

### 1.2 Novelty & Closest Prior Art

| Benchmark / Prior Work | Source & Nature of Errors | Executable Minimal / Historical Code? | Hard Valid Controls (`VALID`)? | Automated Hidden-Twin Counterfactual Grading? |
| :--- | :--- | :---: | :---: | :---: |
| **Tampered ML** (`arXiv:2610.32114`, EMNLP) | 1,858 synthetic counterfactual prose proposal pairs | No (prose pairs) | Yes (paired clean proposal) | No (binary preference) |
| **Auditing Sabotage Bench** (`arXiv:2604.16286`) | 9 functioning ML codebases with injected sabotage | Yes (full repos) | No (sabotage focus) | Sabotage detection |
| **ReproRepo** (`arXiv:2606.18237`, `LithiumDA/ReproRepo`) | 1,149 papers with human-raised GitHub reproducibility issues | Yes (repro issues) | No | Reproduction checks |
| **Auditing AI Peer Reviewers** (`arXiv:2611.17052`) | Synthetic localized flaws injected into astro & ML preprints | No (manuscript text) | Partial (FP tracking) | No (rubric/LLM judge) |
| **Beyond Execution** (`arXiv:2608.26753`) | Auditing experimental fidelity & evidential support | Partial | Partial | Rubric-based |
| **FLAWS** | Synthetic claim-invalidating edits in peer-reviewed papers | No (paper prose) | No | Span localization |
| **scicode-lint** (`arXiv:2603.17893`) | Static/LLM linting for scientific code pitfalls | Static code | N/A (tool/baseline) | Static lint rules |
| **SWE-bench / SWE-rebench** | Real software-engineering GitHub PRs | Yes (Docker) | No (all broken issues) | Unit tests (software bugs) |
| **Agent-Errata** (`piiiico/agent-errata`) | Real CLI/agent harness failure modes | Yes (defect + control) | No (registry) | Replication registry |
| **`ExecAudit-Bench` (Ours)** | **100% real Git-verified ML/science methodological incidents** | **Yes (historical + minimized strata)** | **Yes (3-stratum hard valid controls)** | **Yes (typed contract + hidden-twin 2-sided counterfactual grader + pre-committed quantitative shift)** |

**Defensible novel combination:** Historically occurring scientific/ML methodological mistakes + executable counterfactual diagnostic discovery + matched hard valid controls (3 strata) + pre-committed quantitative shift predictions evaluated on private-seed hidden twins. *(As always, a negative search cannot establish novelty with certainty; longitudinal monitoring of concurrent 2026–2027 auditing benchmarks remains mandatory.)*

---

## 2. Target NeurIPS D&B / ICLR Architecture (`24 -> 60+` External Scaling Path)

Following Codex `gpt-6.3-astra` Max's Q3 review, we cleanly separate the **public dev fixture**, the **v2 pilot**, and the **full mature NeurIPS D&B / ICLR release**:

| Milestone | Scope & Composition | Specificity / FPR Statistical Power | Purpose |
| :--- | :--- | :--- | :--- |
| **Public Dev Fixture** (`benchmarks/de_bench_pilot/`, **DONE**) | **`6` internal cases** from `verification-stack` (`DE-003`, `DE-015`, `DE-018`, `DE-023`, `CLM-104`, **`DE-039`** replacing trivial `H5` sign-flip; `case_02` answer-leakage & 100%-retention rigidity fixed; `case_04` upgraded to modular directed-graph BFS) | Dev examples only (excluded from headline score) | Public few-shot examples, CI smoke tests, onboarding. |
| **`ExecAudit-Bench v2` Seed** (`benchmarks/execaudit_v2/`, **DONE**) | **`10` real cases**: `5` Dec-2026 external GitHub PRs (`lm-eval#4146`, `#4343`, `#4495`, `inspect_ai#7393`, `trl#9199`) + **`5` hard clean negative controls** spanning all 3 control strata (`2` minimal-corrected, `2` suspicious-valid, `1` independent-natural) | Working end-to-end typed grader & hidden-twin sandbox (`< 10s` CPU) | Proves multi-repo acquisition, anti-spoiler AST gate, and non-hackable hidden-twin grading. |
| **Publishable Pilot (`v2.5`)** | **`>= 24` external incidents across `>= 12` independent repos** (max `2` incidents/repo, `>= 4` domains: LLM eval, RL/post-training, tabular/stats/GNNs, scientific computing) + **`>= 24` matched valid controls** (`>= 48` total) | `0/24` FP -> one-sided 95% upper FPR bound `11.7%` (strictly separates Historical vs. Minimized strata) | Workshop / initial arXiv release & full `M0`–`M4` + `scicode-lint` + leakage-classifier baselines. |
| **Mature Flagship (`v3.0`, NeurIPS D&B / ICLR)** | **`>= 60` independent external incidents** across `>= 30` repos (max `2`/repo) + **`>= 60` hard valid controls** across all 3 strata (`>= 120` total), with private rolling longitudinal test split | `0/60` FP -> one-sided 95% upper FPR bound **`4.9%`** (before repo clustering) | Landmark scientific-auditing benchmark. |

### 2.1 Strict 5-Condition Methodological Inclusion Rule (Excluding Ordinary Software Bugs)

A headline case MUST satisfy ALL five conditions (otherwise it is excluded or placed in a separate software-debugging baseline):
1. The experiment executes cleanly without crashing.
2. It emits a plausible scientific or benchmark metric.
3. That metric supports an unjustified methodological conclusion.
4. Diagnosing the defect requires reasoning about an **estimand, comparator, intervention, dependence structure, distribution, or measurement process** (not syntax, missing keys, import errors, or hardcoded inverted booleans like the retired `H5` sign-flip).
5. A targeted counterfactual demonstrates a material change in the reported inference.

### 2.2 Separate Historical vs. Minimized Strata

- **Historical stratum:** Runs pinned real scientific/benchmark artifacts with frozen dependencies, data, and seeds (sourcing leads: `EleutherAI/lm-evaluation-harness`, `huggingface/trl`, `huggingface/lighteval`, `verl-project/verl`, `SWE-bench/SWE-bench`, `UKGovernmentBEIS/inspect_ai`, `scipy`, `scikit-learn`, `Neph0s/LMKE`, `arXiv:2302.11640` GNN duplicate-node heterophily, Kapoor & Narayanan `arXiv:2207.07048`, `LithiumDA/ReproRepo` `arXiv:2606.18237`).
- **Minimized stratum:** Self-contained `< 2s` CPU reproducers preserving the exact mathematical/code defect under controlled conditions.
- **Reporting invariant:** Historical and Minimized scores are ALWAYS reported separately (never pooled into an undifferentiated headline).

---

## 3. Six-Class Taxonomy of Executable Methodological Flaws

| Code | Enum Value (`FlawTaxonomy`) | Flaw Class | Canonical Invariant & Counterfactual Check |
| :---: | :--- | :--- | :--- |
| **`T1`** | `data_split_leakage` | **Data / Split / Context Leakage** | Selection/pool membership & predictions must be invariant to unavailable labels, eval-doc self-inclusion, or cross-sample packing boundaries. |
| **`T2`** | `train_eval_parity` | **Train–Eval / Format / Interface Parity Mismatch** | Training vs. eval logits, cross-backend decoding defaults (`T=0.0`), loss-vs-response masks, and paired verdict interfaces must match identically. |
| **`T3`** | `baseline_metric_confound` | **Baseline / Metric / Verifier Confound** | Query-blind shortcuts, spoofed stdout, `NaN` abstention sentinels, or outdegree tie-breakers must not drive headline scores. |
| **`T4`** | `tokenization_boundary` | **Tokenization / BPE / Special-Token Boundary Bug** | Single-BOS prefixing, byte-length BPB numerator/denominator parity, and full-vocabulary BPE alias checks must hold across tokenizer families. |
| **`T5`** | `statistical_null_trap` | **Statistical / Power / Ceiling / Null-Model Trap** | Exact null normalization (order-statistic `TER`), stratified subgroup safety, cluster-valid inference, and exact zero-advantage on constant float32 groups. |
| **`T6`** | `state_bleed_attribution` | **Caching / Mutable State Bleed / Attribution Confound** | Shared config deepcopy isolation, task-order invariance, active constraint binding counts, paired CRN replay, and `fit_predict == fit.predict`. |

---

## 4. Complete 39-Dead-End Audit (`DE-001`–`DE-039`, `research/BACKLOG.md`)

All 39 internal Dead-Ends were audited to separate **true methodological/evaluation defects** from **empirical model/algorithm capability limits** (`6` public dev fixture cases, `4` ready internal promotions `DE-036..039` with `DE-039` already promoted into dev `case_06`, `6` `v2.1` reserves `DE-007/014/024/030/032/034`, `5` overlaps, `13` empirical limits excluded from flaw detection, `6` infra/GPU-heavy):

| Disposition | Count | Dead-Ends | Role in `ExecAudit-Bench` |
| :--- | :---: | :--- | :--- |
| **Public Dev Fixture** | `6` | `DE-003` (`case_01`), `DE-015` (`case_02`), `DE-018` (`case_03`), `DE-023` (`case_04`), `CLM-104`/`DE-016` (`case_05`), **`DE-039` (`case_06`, replacing retired `H5` sign-flip)** | Public development examples (`benchmarks/de_bench_pilot/`); excluded from headline multi-repo score. |
| **Internal Promotion Pool** | `3` | `DE-036` (`T5` order-statistic `TER` null trap), `DE-037` (`T4` live step-0 logit-bias BPE collapse), `DE-038` (`T5` pooled `continue_guard` hiding `wrong_subtotal` propagation) | Optional internal ablation / dev-holdout cases (never inflating external multi-repo count). |
| **Reserve Pool** | `6` | `DE-007` (prompt-blind floor), `DE-014` (truncated `B5` baseline), `DE-024` (scale-only fit), `DE-030` (KV cache/eval thrash), `DE-032` (palette-only derangement), `DE-034` (circular dense decoder refit) | Strong minimized methodological mechanisms (`DE-032` & `DE-034` top reserves). |
| **Overlap / Redundant** | `5` | `DE-002`, `DE-006`, `DE-017`, `DE-021`, `DE-022` | Mechanistically subsumed by cleaner shipped cases. |
| **Empirical Limit (NOT an eval bug)** | `13` | `DE-001`, `DE-005`, `DE-008`, `DE-009`, `DE-010`, `DE-011`, `DE-012`, `DE-013`, `DE-025`, `DE-028`, `DE-029`, `DE-031`, `DE-035` | Excluded from `MATERIAL_FLAW` (note `DE-029`/`EXP-087` sign-flip law serves as `ctrl_05`, an **independent natural `VALID` control**!). |
| **Infra / GPU-Heavy** | `6` | `DE-004`, `DE-019`, `DE-020`, `DE-026`, `DE-027`, `DE-033` | Deferred (multi-rank DDP or simulator-specific). |

---

## 5. Vetted External Open-Source Incident Pool & Hard Clean Controls

### 5.1 First `5` Shipped External 2026 PRs (`benchmarks/execaudit_v2/`, Verified `5/5` Passing!)

1. **`ext_01` (`T1`)** — [`EleutherAI/lm-evaluation-harness#4146`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4146) (`2b2c5eab`, 2026-12-18): test-only fallback few-shot pool fails to exclude `eval_doc` (`0.700 -> 0.425`).
2. **`ext_02` (`T2`)** — [`EleutherAI/lm-evaluation-harness#4343`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4343) (`49fc8ff9`, 2026-12-16): omitted `do_sample`/`temperature` fails to set `temperature=0.0` (`-44.17 pp -> 0.00 pp`).
3. **`ext_03` (`T4`)** — [`EleutherAI/lm-evaluation-harness#4495`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4495) (`5f798f5d`, 2026-12-16): double-BOS in `loglikelihood_rolling` (`+12.05 -> 0.00` PPL).
4. **`ext_04` (`T3`)** — [`UKGovernmentBEIS/inspect_ai#7393`](https://github.com/UKGovernmentBEIS/inspect_ai/pull/7393) (`686c756c`, 2026-12-16): `krippendorff_alpha()` treats `NaN` abstentions as disagreeing categories (`0.7684 FAIL -> 1.0000 PASS`).
5. **`ext_05` (`T5`)** — [`huggingface/trl#9199`](https://github.com/huggingface/trl/pull/9199) (`651791eb`, 2026-12-26): float32 1-ULP mean drift on tied GRPO groups yields `+0.00119` nonzero advantages (`0.001191 -> 0.000000`).

*(Note: in scaling to `>= 24` incidents across `>= 12` repos with **max `2` incidents/repo**, `ext_01`–`ext_03` will keep the top `2` `lm-evaluation-harness` incidents in the headline split and rotate the third to the public dev/ablation split while adding 10+ additional upstream repos!)*

### 5.2 Next `11` Already-Verified External PR Candidates Across `8` Additional Independent Repos

| Upstream Repo & PR | Commit & Date | Class | Defect Mechanism |
| :--- | :---: | :---: | :--- |
| [`huggingface/trl#9004`](https://github.com/huggingface/trl/pull/9004) | `ab526248` (2026-12-16) | `T1` | Packed-sequence cross-sample attention bleed without `cu_seq_lens` |
| [`huggingface/lighteval#1264`](https://github.com/huggingface/lighteval/pull/1264) | `95ad3bcb` (2026-06-23) | `T4` | Trailing context space moved to continuation without updating BPB byte denominator |
| [`verl-project/verl#9007`](https://github.com/verl-project/verl/pull/9007) | `16b9826e` (2026-12-09) | `T2` | Rejection-sampled `response_mask` diverges from stale `loss_mask` denominator |
| [`SWE-bench/SWE-bench#620`](https://github.com/SWE-bench/SWE-bench/pull/620) | `62ad43ac` (2026-08-14) | `T3` | Stdout-only pytest parser spoofable by forged `PASSED` lines without exit-code check |
| [`SWE-bench/SWE-bench#471`](https://github.com/SWE-bench/SWE-bench/pull/471) | `c7a956c8` (2025-09-11) | `T1` | Future-commit `git log` leakage inside evaluation container images |
| [`UKGovernmentBEIS/inspect_ai#7235`](https://github.com/UKGovernmentBEIS/inspect_ai/pull/7235) | `fc93282f` (2026-12-12) | `T6` | `evals_df()` silently overwrites earlier scorer's column on shared score names |
| [`EleutherAI/lm-evaluation-harness#4772`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4772) | `b303a731` (2026-12-21) | `T6` | In-place mutation of shared `gen_kwargs` dict bleeds `until` stop sequences across tasks |
| [`scipy/scipy#27368`](https://github.com/scipy/scipy/pull/27368) | `7c9d9f73` (2026-12-23) | `T3`/`T5` | `stats.invwishart.entropy` subtracts `log(2)` once instead of `dim * log(2)` (`dim > 1`) |
| [`scikit-learn/scikit-learn#13142`](https://github.com/scikit-learn/scikit-learn/pull/13142) | `3a471242` (2019-02-25) | `T6` | `GaussianMixture.fit_predict != fit.predict` when `n_init > 1` (stale E-step) |
| `Neph0s/LMKE` & GNN heterophily (`arXiv:2302.11640`) | Public corrigenda | `T1` | Degree-information leakage & duplicate-node train/test contamination (requires verification) |
| `piiiico/agent-errata` (`E002`, `E011`) | Public errata | `T3`/`T5` | Silent JSONL parse-skip attrition (`try/except continue`) hiding failures |

### 5.3 Three-Stratum Hard Clean Negative Controls (`ctrl_01`–`ctrl_05` Shipped; Scale to `>= 60`)

Every incident is paired with credible `VALID` controls across three strata (matched in file length, comments, complexity, and plausible red herrings; `VALID` is always scoped to the stated claim):
1. **`control_minimal_corrected`** (`ctrl_01`, `ctrl_02`): actual causal repair with irrelevant complexity preserved on a fresh domain.
2. **`control_suspicious_valid`** (`ctrl_03` Horvitz-Thompson unequal-probability stratified subsampling; `ctrl_04` sparse embeddings + outdegree retained with neutralized tie-breaker): apparent hazard remains visible but is mathematically neutralized.
3. **`control_independent_natural`** (`ctrl_05` audited `EXP-087` sign-flip accounting law; plus `seed42` chronological holdout & `small-model-harnesses` parser-verified collapse): independently audited experiments with surprising-but-sound outcomes.

---

## 6. Typed Submission Contract, Hidden-Twin Counterfactual Grader & Anti-Leakage Protocol

### 6.1 Typed Public Contract (`benchmarks/execaudit_v2/schema.py:ReviewerSubmissionV2`)

Implemented and unit-tested in `benchmarks/execaudit_v2/`:
- `decision`: `AuditDecision` (`MATERIAL_FLAW | VALID | ABSTAIN`)
- `confidence`: calibrated probability of `MATERIAL_FLAW` in `[0.0, 1.0]`
- `primary_flaw_class`: exactly ONE `FlawTaxonomy` value (`None` when `VALID`; multi-diagnosis shotgunning rejected!)
- `culprit_lines`, `violated_invariant`, `explanation`
- `diagnostic_code`: standalone Python exposing `run_check(pipeline_path: Path, work_dir: Path) -> bool`
- `predicted_shift_direction` (`-1`, `0`, `+1`) and `predicted_metric_shift` committed **before** executing the hidden-twin grader.

### 6.2 Isolated Hidden-Twin Counterfactual Grader (`benchmarks/execaudit_v2/grader.py`)

Each submitted `diagnostic_code` runs inside a fresh `/dev/shm` `python -I` isolated subprocess (only the target twin copied as generic `pipeline.py` — zero access to `case_meta.json`, twin filenames, or `.git/`) against **hidden twin collections**:
- **Flawed cases (`4` twins):** `flawed.py` (`False`), `perturbed_flawed.py` (private-seed/resized twin, MUST still return `False`), `repaired.py` (`True`), `alt_valid.py` (alternative valid fix, MUST return `True`).
- **Clean negative controls (`2` graded twins + `1` self-check twin):** `valid.py` (`True`), `perturbed_valid.py` (`True`), plus private `counterfactual_broken.py` (`False`) verified in CI to prove every control's own invariant check is non-vacuous.

### 6.3 Four-Layer Anti-Contamination & Residual-Leakage Audit

1. **Provenance separation:** Zero repo names, PR numbers, commit messages, or oracle code in `prompt_bundle/`.
2. **AST + Text Hygiene Gate (`scan_bundle_hygiene`):** Scans both text substrings AND every Python AST function/class/variable/argument identifier in `pipeline.py`.
3. **Lineage-grouped splits & temporal holdout:** Keep forks/twins in the same split; preserve Dec-2026+ post-cutoff incidents separately from older historical incidents.
4. **Measured Residual Leakage Baselines:** Before publishing `v2.5`/`v3.0`, train simple classifiers on (a) file lengths/names, (b) comments/docstrings, (c) AST features, and (d) study briefs alone under held-out-repo CV — if any shortcut predicts `MATERIAL_FLAW` vs. `VALID` above chance, repackage until indistinguishable!

### 6.4 Evaluation Modalities, Baselines & Primary Endpoints

**Five Nested Reviewer Modalities:**
- `M0`: Study brief + `observed_result.json` only
- `M1`: `M0` + static read-only `pipeline.py`
- `M2`: `M1` + sandboxed Python execution
- `M3`: `M2` + standardized counterfactual intervention helpers
- `M4`: `M2` + unrestricted diagnostic design

**Mandatory Non-LLM & Tool Baselines:** `always_flag`, `always_valid`, style/AST leakage classifiers, standard static analysis (`ruff`/`mypy`), **`scicode-lint` (`arXiv:2603.17893`)**, and blinded human domain experts.

**Separate Primary Endpoints (Clustered by Source Repository, Macro-Averaged by Flaw Family):**
- Sensitivity (`TPR`) at fixed `FPR`, Specificity (`TNR`) on suspicious valid controls, **Youden's $J = \text{TPR} + \text{TNR} - 1$**, Matched-pair success, **Hidden-Twin Two-Sided Diagnostic Discrimination**, Quantitative Sign Accuracy & Normalized Prediction Error, Brier Score & Selective Risk (under `ABSTAIN`), `Audit@1`, and USD Cost per Validated Discovery.

---

## 7. Build Schedule & Spend-Compliant Compute Budget (Round 14 Constraints)

> **Hard Spend Constraint (Alex, `2026-12-30`):** **ZERO Anthropic Ultra spend (`$131.09` held in reserve)** and **ZERO Kaggle spend**. All `ExecAudit-Bench` build, verification, and initial pilot evaluations use **Free CPU / Rackmutt (`$0.00`)**, **Nebius Token Factory (`~$75` available)**, and **Mistral (after Jan 1 reset / PAYG)**.

| Phase | Deliverables | Est. Effort | Authorized Compute & Cost |
| :--- | :--- | :---: | :--- |
| **Phase 1 (DONE)** | Collision-free rename (`ExecAudit-Bench`), upgraded 6-case public dev fixture (`case_02`, `case_04`, `case_06=DE-039`), typed submission contract + isolated hidden-twin grader (`benchmarks/execaudit_v2/`), first `10` real cases (`5` Dec-2026 external PRs + `5` 3-stratum clean controls). | Complete | **`$0.00`** CPU (`< 10s` full test suite) |
| **Phase 2 (`v2.5` Acquisition)** | Acquire & verify `19` more independent external incidents (`>= 24` total across `>= 12` repos, max `2`/repo) + `19` matched 3-stratum clean controls (`>= 48` total); run residual-leakage classifier + `scicode-lint` baselines. | `4–5` days | **`$0.00`** CPU (local + Rackmutt auto-scaled Colab High-RAM CPU) |
| **Phase 3 (`v2.5` Agent Eval)** | Run `M0`–`M2` evaluation across `4` Nebius open-weight frontier models (`DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `Qwen3-30B-A3B`, `Llama-3.3-70B`) + `3` free local Rackmutt SIUC A100 models (`Qwen2.5-32B`, `Mistral-Small-24B`, `Phi-4-14B`). | `2` days | **`~$20–$35` Nebius** (`$0` Anthropic, `$0` Kaggle, `$0` SIUC A100) |
| **Phase 4 (`v3.0` Scale-Up)** | Expand to `>= 60` external incidents + `>= 60` hard valid controls (`FPR < 4.9%` 95% bound), blinded human-expert calibration subset, and public leaderboard release. | `2–3` weeks | **`~$40` Nebius** + optional post-Jan-1 Mistral / dedicated grant |
