# `DE-Bench-30` Expansion Blueprint (`EXPANSION_PLAN_V2.md`)

**From `DE-Bench-6` (`0dc648f`) to `DE-Bench-30`: A Blinded, Multi-Repo, Executable Benchmark for Methodological Flaw Detection in ML & Scientific Code**

- **Base Commit Audited:** `5ec3e8b` (`queelius/verification-stack`)
- **Pilot Baseline Verified:** `DE-Bench-6` (`benchmarks/de_bench_pilot/`) — `6/6` real Git-history cases passing `pytest` (`3 passed in 1.72s`) and `runner --verify-all` (`0.89s` in `/dev/shm`, `0` spoiler violations, `6/6` exact metric reproduction, `6/6` flawed-caught / repaired-passed).
- **Target Scope:** **`30` deterministic CPU-executable cases (`10` Internal Flawed + `10` External Flawed + `10` Clean Negative Controls)** across `6` flaw classes, `8+` independent repositories, and `3` reviewer modalities (`M0` prose-only, `M1` static code, `M2` sandboxed execution).

---

## 1. Executive Summary & Novelty Positioning

### 1.1 Why Expand `DE-Bench-6` Now?

`DE-Bench-6` proved that naturally occurring research-design and evaluation-implementation defects can be distilled into `< 1s` blinded CPU reproducers with automated two-sided oracle grading (`flawed.py` fails oracle; `repaired.py` passes oracle; `prompt_bundle/` contains zero spoilers). However, three structural barriers prevent a 6-case single-repo pilot from supporting a flagship benchmark publication:

1. **Single-repo & single-lab bias:** All 6 pilot cases originate from `queelius/verification-stack`. A reviewer could plausibly overfit to one group's coding idioms or experiment templates.
2. **Zero clean negative controls (`TNR` undefined):** Because `6/6` pilot cases are flawed, a degenerate "always scream methodological bug" agent achieves `100%` recall without demonstrating discrimination (`Youden's J` and false-positive rate cannot be measured).
3. **Under-covered taxonomy:** `DE-Bench-6` has no tokenization/BPE boundary cases (`T4`) and no statistical/power/null-model or floating-point numerical traps (`T5`).

`DE-Bench-30` eliminates all three barriers via a symmetric **`10 + 10 + 10 = 30`** architecture (`50%` external third-party repos, `33.3%` clean negative controls, `6` balanced flaw classes, and `10/10` external cases merged in **2026**—`8/10` in **December 2026**—to minimize pretraining contamination).

### 1.2 Novelty & Closest Prior Art

| Benchmark / Prior Work | Domain & Source | Natural vs. Synthetic Flaws | Executable Minimal Reproducer? | Clean Negative Controls (`VALID`)? | Automated Two-Sided Diagnostic Grading? |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Tampered ML** (`criticalml-uw/tamperedml`, EMNLP) | ML experiment proposals (prose) | Synthetic counterfactual edits | No (prose pairs) | Yes (paired clean proposal) | No (binary preference) |
| **FLAWS** (Fault Localization Across Writing in Science) | Peer-reviewed scientific papers | Synthetic claim-invalidating edits | No (paper prose) | No (fault localization) | No (span/rubric match) |
| **Auditing AI Peer Reviewers** (Zubeldia et al.) | Astro & ML preprints | Synthetic injected errors | No (manuscript text) | Partial | No (rubric/LLM judge) |
| **Kapoor & Narayanan (2023)** (*Leakage in ML Science*) | ML-based science taxonomy | Real literature audit | No (audit survey) | No | No |
| **SWE-bench / SWE-rebench** | General software engineering PRs | Real GitHub PRs | Yes (Docker repo tests) | No (all broken issues) | Yes (repo unit tests, not methodology) |
| **MLAgentBench / RE-Bench / MLE-bench / MLGym** | End-to-end ML experimentation | Task optimization (no audit task) | Yes (GPU/CPU tasks) | N/A | Task score only |
| **CORE-Bench / ScienceAgentBench / PaperBench** | Paper reproduction & scientific coding | Real papers / reproduction bugs | Yes (execution) | N/A | Reproduction match / rubric |
| **Agent-Errata** (`piiiico/agent-errata`) | Agent CLI/harness failure modes | Real observed tool errata | Yes (defect + control scripts) | No (benchmarking agents) | No (replication registry) |
| **`DE-Bench-30` (Ours)** | **ML eval, RL, & scientific pipelines (`8+` repos)** | **100% real Git-verified bugs + real sound controls** | **Yes (`< 2s` CPU sandboxed)** | **Yes (`10` sound controls -> `FPR`, Youden's `J`)** | **Yes (verdict + localization + 2-sided executable check)** |

**What overlaps:** Like *Tampered ML*, we test whether AI reviewers distinguish sound vs. flawed ML studies; like *SWE-bench* and *Agent-Errata*, we ground cases in real Git-verified failures with deterministic execution.  
**What is genuinely new:** Combining (i) **100% naturally occurring, multi-repo Git-verified methodological defects** (zero synthetic tampering), (ii) **self-contained `< 2s` CPU executable pipelines** enabling controlled **`M0` (prose) vs. `M1` (static code) vs. `M2` (execution)** ablations, (iii) **matched hard clean negative controls** (surprising-but-valid findings that penalize alarmism via Youden's `J`), and (iv) **two-sided executable discriminator grading** (an agent's submitted check must fail `flawed.py` AND pass `repaired.py`).  
**What remains uncertain:** Whether frontier models' advantage from `M0 -> M2` is primarily driven by code inspection (`M0 -> M1`) or active experimental probing (`M1 -> M2`), and how strongly prose-only review suffers from false-positive alarmism on hard clean negative controls; both are direct empirical hypotheses of the v2 evaluation.

---

## 2. Six-Class Taxonomy of Executable Methodological Flaws

Every flawed case in `DE-Bench-30` belongs to exactly one primary class in a typed `FlawTaxonomy` enum (extending `benchmarks/de_bench_pilot/schema.py:CaseCategory` while keeping backward-compatible aliases for `DE-Bench-6`):

| Code | Enum Value | Flaw Class | Core Mechanism | Canonical Diagnostic Signature | Target Flawed Count (`N=20`) |
| :---: | :--- | :--- | :--- | :--- | :---: |
| **`T1`** | `data_split_leakage` | **Data / Split / Context Leakage** | Target labels, eval documents, or adjacent packed samples contaminate inputs, selection pools, or attention windows. | Perturbing gold labels or checking eval-doc overlap / cross-sample attention changes pool membership or logits. | `3` (`1` int, `2` ext) |
| **`T2`** | `train_eval_parity` | **Train–Eval / Format / Interface Parity Mismatch** | Training/reference and evaluation paths diverge in delimiters, decoding temperature, loss-vs-response masks, or asymmetric verdict interfaces. | Identical-input forward parity (`max \|Δlogit\| < 1e-4`), mask-ratio consistency, or format/order-matched counterfactual check. | `4` (`2` int, `2` ext) |
| **`T3`** | `baseline_metric_confound` | **Baseline / Metric / Verifier Confound** | Headline score is driven by a query-blind shortcut, stdout-spoofable parser, missing-data sentinel corruption, inverted sign gate, or ungrounded tie-breaker. | Query-blind / spoof / sentinel-`NaN` / self-replication / neutral-tiebreak invariance checks. | `5` (`3` int, `2` ext) |
| **`T4`** | `tokenization_boundary` | **Tokenization / BPE / Special-Token Boundary Bug** | Double-BOS insertion, trailing-space BPB denominator skew, or step-0-only logit biasing pushes decoding onto unbiased BPE fragments. | Token-ID boundary audit (`bos_count == 1`), byte-length alignment check, or steered-unparseable / BPE-alias audit. | `3` (`1` int, `2` ext) |
| **`T5`** | `statistical_null_trap` | **Statistical / Power / Ceiling / Null-Model Trap** | Raw effect claimed without order-statistic null normalization, stratified safety slicing, or float32 tied-group zero-variance guard. | Exact bivariate-normal order-statistic `TER`, stratified subgroup safety check, or exact tied-reward zero-advantage invariant. | `3` (`2` int, `1` ext) |
| **`T6`** | `state_bleed_attribution` | **Caching / Mutable State Bleed / Attribution Confound** | Shared mutable config/cache state leaks across tasks/scorers, or gain is credited to an idle constraint / unpaired RNG / broken simplex projection. | Cross-task isolation deepcopy test, binding-event counter, paired CRN replay, or `fit_predict == fit.predict` invariant. | `2` (`1` int, `1` ext) |

*(Every class has `>= 2` flawed cases and spans both internal and external origins; `10` Clean Negative Controls mirror these exact 6 classes in surface structure so superficial keyword classifiers cannot separate flawed from clean.)*

---

## 3. Comprehensive Audit of All 39 Dead-Ends (`DE-001`–`DE-039`)

Every Dead-End logged in [`research/BACKLOG.md`](../../research/BACKLOG.md) was audited for: (a) whether it is a **true methodological/evaluation/implementation defect** vs. an **empirical capability/algorithmic limit**, (b) whether its mechanism distills cleanly into a **`< 2s` deterministic CPU minimal reproducer** with zero GPU weights, and (c) its provenance commit/experiment.

### Disposition Legend
- **`IN_PILOT (6)`:** Already shipped and verified in `DE-Bench-6` (`5` from `DE-xxx` + `case_06` from `EXP-095 H5` `d02b15c`).
- **`PROMOTE_V2 (4)`:** Selected for the `DE-Bench-30` core (`10` internal flawed cases total) — high severity, distinct taxonomy coverage, clean `< 2s` CPU distillation (`DE-036`, `DE-037`, `DE-038`, `DE-039`).
- **`RESERVE_V21 (6)`:** Strong methodological flaws ready for `v2.1` or swap-in if any primary case proves too easy/noisy (`DE-007`, `DE-014`, `DE-024`, `DE-030`, `DE-032`, `DE-034`).
- **`OVERLAP / REDUNDANT (5)`:** Mechanistically covered by a cleaner shipped/promoted case (`DE-002`, `DE-006`, `DE-017`, `DE-021`, `DE-022`).
- **`EMPIRICAL_LIMIT (13)`:** Genuine model/algorithm failure mode rather than a buggy pipeline or flawed evaluation design — **excluded** from flaw detection because the experimental measurement itself was valid (`DE-001`, `DE-005`, `DE-008`, `DE-009`, `DE-010`, `DE-011`, `DE-012`, `DE-013`, `DE-028`, `DE-029`, `DE-031`, `DE-035`, `DE-025`).
- **`INFRA_OR_GPU_HEAVY (6)`:** Distributed runtime/hardware or simulator-heavy case less suited to `< 2s` standalone CPU auditing (`DE-004`, `DE-019`, `DE-020`, `DE-026`, `DE-027`, `DE-033`).

### Full `DE-001`–`DE-039` Audit Table

| ID | Short Title | Source Exp / Commit | Taxonomy | CPU `<2s`? | Disposition | Audit Rationale |
| :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `DE-001` | Binary exact-match reward `R1` zero-variance collapse | `EXP-001` | `T5` | Yes | `EMPIRICAL_LIMIT` | Real GRPO reward design trade-off, not a hidden eval defect; `trl#9199` covers the true tied-reward bug. |
| `DE-002` | Un-anchored live no-thought baseline self-sabotage | `00-unified` / `test_rl.py` | `T3` | Yes | `OVERLAP` | Theoretical RL objective pitfall (no fooled empirical headline in repo). |
| **`DE-003`** | **Train-vs-eval latent interface & delimiter skew** | `EXP-001` (`19a1381`) | **`T2`** | **Yes (`0.61s`)** | **`IN_PILOT` (`case_01`)** | Gold-standard parity bug (`NLL 7.68 -> 3.37`). |
| `DE-004` | Uncoordinated multi-GPU `torchrun` without `all_reduce` | Pre-audit `train.py` | `T6` | Partial | `INFRA_OR_GPU_HEAVY` | Requires multi-process Gloo/DDP spawn; infrastructure bug rather than statistical/eval flaw. |
| `DE-005` | Multiplicative zero-FP gating without cold-start shaping | Track 2 theory | `T5` | Yes | `EMPIRICAL_LIMIT` | Reward shaping design choice, not a misleading experiment result. |
| `DE-006` | Raw `ΔNLL_swap` alone / uncontrolled pause compute | `EXP-001` | `T3` | Yes | `OVERLAP` | Control-omission principle superseded by sharper `DE-016`/`DE-032`/`DE-034`. |
| `DE-007` | Comparing arms below prompt-blind marginal floor | `EXP-001` / `EXP-006` | `T5` | Yes | `RESERVE_V21` | Very clean `<0.1s` CPU reproducer (comparing arms at `6.2%` vs `7.8%` marginal floor). Strong `v2.1` reserve. |
| `DE-008` | Constant terminal `<ans>` delimiter after query key | `EXP-009` / `EXP-010` | `T2` | No (training) | `EMPIRICAL_LIMIT` | Genuine induction-head grokking phenomenon in small transformers, not an eval bug. |
| `DE-009` | Multi-query gold-history elimination & multi-depth dilution | `EXP-010` | `T3` | No (training) | `EMPIRICAL_LIMIT` | Training curriculum/interference effect (shortcut aspect already in `case_05` `CLM-104`). |
| `DE-010` | Fixed pause/latent insertion from random init blocks grokking | `EXP-011` | `T2` | No (training) | `EMPIRICAL_LIMIT` | Optimization dynamics finding, not a methodological error in evaluation. |
| `DE-011` | Inline discrete thought insertion zero-shot annihilation | `EXP-012` / `014` / `016` | `T2` | No (LLM) | `EMPIRICAL_LIMIT` | Genuine empirical phenomenon (central finding of Paper 1B). |
| `DE-012` | Unsupervised SSL-as-RL `<10%` exploration floor | `EXP-016` | `T5` | No (LLM) | `EMPIRICAL_LIMIT` | Empirical RL scaling limit, not an evaluation flaw. |
| `DE-013` | `WCO`/`UWO` non-robustness & docstring sycophancy confound | `EXP-017` / `EXP-023` | `T3` | Yes | `EMPIRICAL_LIMIT` | Mixed confound + judge capability; style confound is great, better represented by `DE-034`/`DE-039` + external cases. |
| `DE-014` | First-token entropy routing anti-correlation & truncated `B5` SFT | `EXP-020` / `EXP-022` | `T2` | Yes | `RESERVE_V21` | Truncating `B5` baseline at 120 tokens (`39.3%` vs true `62.0%`) is a classic unfair-baseline defect; strong `v2.1` reserve. |
| **`DE-015`** | **Selecting right answer before evaluating checker** | `EXP-060` (`facbd9ed`) | **`T1`** | **Yes (`0.01s`)** | **`IN_PILOT` (`case_02`)** | Classic privileged ground-truth selection leakage (`100% -> 37.1%`). |
| **`DE-016`** | **Control leaving first-literal positional shortcut intact** | `EXP-060` (`facbd9ed`, `CLM-104`) | **`T3`** | **Yes (`0.02s`)** | **`IN_PILOT` (`case_05`)** | Classic counterfactual shortcut confound (`100% -> 0%`). |
| `DE-017` | Treating score shift or quiet alarm as reliability | `EXP-060` (`CLM-109–114`) | `T3` | Yes | `OVERLAP` | Overlaps with `DE-015` (availability/denominator conditioning) and `DE-018`. |
| **`DE-018`** | **Attributing behavior to non-binding cap + broken projection** | `EXP-060` (`facbd9ed`) | **`T6`** | **Yes (`<0.01s`)** | **`IN_PILOT` (`case_03`)** | Classic idle-constraint attribution & unpaired-RNG defect. |
| `DE-019` | Treating simulator's prior knowledge as acquired evidence | `EXP-061` (`CLM-119–120`) | `T1` | Yes | `INFRA_OR_GPU_HEAVY` | Requires subtle Bayesian/AIPW simulator framing; `DE-015` & `lm-eval#4146` are sharper leakage cases. |
| `DE-020` | Giving learner a perfect continuation (1-click compatibility) | `EXP-064` | `T3` | Yes | `INFRA_OR_GPU_HEAVY` | Graph-navigation specific; `DE-023` already represents Wikispeedia cleanly. |
| `DE-021` | Inferring demanding decision from long route (near-ceiling) | `EXP-067` | `T5` | Yes | `OVERLAP` | Ceiling-effect evaluation trap; covered more sharply by `DE-036` & `DE-007`. |
| `DE-022` | Equal pair counts hiding unequal role coverage & zero vectors | `EXP-069` | `T1` | Yes | `OVERLAP` | Precursor to `DE-023` (`case_04`). |
| **`DE-023`** | **Giving learner credit for outdegree tie-breaker on missing vectors** | `EXP-071` (`ea0e22c5`) | **`T3`** | **Yes (`0.25s`)** | **`IN_PILOT` (`case_04`)** | Iconic `+15.5 pp -> -8.0 pp` fallback sign reversal. |
| `DE-024` | Crediting fitting for ordering already present in raw inputs | `EXP-073` | `T3` | Yes | `RESERVE_V21` | Clean `<0.1s` CPU reproducer (positive scale improves NLL while leaving decisions invariant, multi-weight hurts completion). |
| `DE-025` | Treating every triggered check as a policy-difference chance | `EXP-075` | `T5` | Yes | `EMPIRICAL_LIMIT` | Theoretical upper-bound diagnostic (`|Δ| <= P(distinct probes)`), more statistical bound than bug. |
| `DE-026` | Judging representation content from one linear reader | `EXP-076` | `T3` | Yes | `INFRA_OR_GPU_HEAVY` | Subsumed cleanly by `DE-034` (circular dense decoder refit) in Track 2. |
| `DE-027` | Counting improvement on one arm as closing a matched gap | `EXP-077` | `T3` | Yes | `INFRA_OR_GPU_HEAVY` | Unmatched intervention control; clean concept, overlaps with `DE-039`. |
| `DE-028` | Short-note stepwise tree search loses to flat BoN at matched budget | `EXP-079` | `T3` | No (LLM) | `EMPIRICAL_LIMIT` | Legitimate negative empirical result under fair budget accounting. |
| `DE-029` | Permission-to-defer prompt confound & Sign-Flip Law | `EXP-082`–`087` | `T2` | No (LLM) | `EMPIRICAL_LIMIT` | Core scientific discovery of Paper 5 (also forms a Clean Negative Control in Track C!). |
| `DE-030` | `transformers 5.x` `cache` rename & post-SFT `eval()`/`train()` thrash | `EXP-080a` (`f2ad714`) | `T6` | Yes | `RESERVE_V21` | Real perf/state-mode bug (`7.2x` wall slowdown, silent KV disable), though affects runtime more than scientific verdict. |
| `DE-031` | Full-rank phase nuisance & cross-arch Simpson's paradox in phase var | `EXP-086` / `088` | `T5` | Yes | `EMPIRICAL_LIMIT` | Good Simpson's-paradox trap, though model-selection aspect overlaps with `DE-034`. |
| `DE-032` | Raw total-NLL memory reward pays more for zero-binding palettes | `EXP-092` (`4f2e6a2`) | `T3` | Yes | `RESERVE_V21` | Killer metric-confound case (`palette_only` `+6.89` > `full_state` `+6.63` on `vs_local`, exposed by exact derangement `vs_deranged = 0.0`). Top `v2.1` reserve. |
| `DE-033` | Blanket pretext-rescue claim without `untrained_rand_init` control | `EXP-090` / `093` | `T3` | Yes | `INFRA_OR_GPU_HEAVY` | Missing random-init baseline (and retracted `cond` mechanism); subsumed by `DE-034` if picking 1 Track 2 case. |
| `DE-034` | Circular dense-transfer evaluation without held-out decoder refit | `EXP-093` (`842e851`) | `T1`/`T3` | Yes | `RESERVE_V21` | Clean circular-evaluation defect (`A_sync` vs `B_inv` gap collapses to `+0.011` once `B_inv` gets an identical held-out `1x1` refit). Top `v2.1` reserve. |
| `DE-035` | Forced `inspect_then_accept` fails `0/16` via `d+` overcorrection | `EXP-094` (`cc02998`) | `T2` | No (LLM) | `EMPIRICAL_LIMIT` | Real behavioral finding (and its follow-up interface confound IS promoted as `DE-039`). |
| **`DE-036`** | **Super-Gaussian survivor excess without bivariate-normal order-statistic null** | `EXP-096` (`d02b15c`) | **`T5`** | **Yes (`<0.2s`)** | **`PROMOTE_V2` (`int_07`)** | **Flagship `T5` null-model trap:** naive `+0.75 SD` survivor premium looks huge until normalized by exact $\hat{\rho}\mathbb{E}[Z_{(N)}]$ (`TER = 0.78× < 1.0`, strictly sub-Gaussian; lower tail `argmin` stronger!). |
| **`DE-037`** | **Live step-0-only logit bias collapses onto unbiased BPE fragments** | `EXP-095` (`d02b15c`) | **`T4`** | **Yes (`<0.2s`)** | **`PROMOTE_V2` (`int_08`)** | **Flagship `T4` tokenization/BPE bug:** offline margin routing scores `84%`, but live step-0 bias (`δ=-15`) on canonical `ACCEPT` ID pushes decoding onto unbiased BPE alias/fragment tokens (`0%–13%` acc, `>79%` unparseable) — masked if unparseables are dropped or only offline ROC is reported! |
| **`DE-038`** | **Pooled continuation-guard evaluation hides `wrong_subtotal` error propagation** | `EXP-097` (`70ec68a`) | **`T5`** | **Yes (`<0.1s`)** | **`PROMOTE_V2` (`int_09`)** | **Flagship `T5` subgroup/stratification trap:** 1-line `continue_guard` rescues `correct_subtotal` (`15.3% -> 98.3%`), lifting pooled accuracy on `Llama-8B` while inducing `+18.8 pp` / `+17.8 pp` propagated errors on `wrong_subtotal` across immune readers (`Qwen-14B`, `Phi-4`). |
| **`DE-039`** | **Unmatched sentinel-vs-verdict interfaces & un-counterbalanced option order** | `EXP-097` (`70ec68a`) | **`T2`** | **Yes (`<0.1s`)** | **`PROMOTE_V2` (`int_10`)** | **Flagship `T2` format-parity & order-bias flaw:** comparing asymmetric sentinel-vs-rewrite against `VERDICT:` inspection plus fixed `ACCEPT`/`REJECT` order manufactures a fake `+30 pp` model-family sign inversion (`Phi-4` vs `Qwen`) and `+50..+76 pp` position bias that completely vanishes under 1-token parity + 50/50 counterbalancing (`0/18` positive). |
| **`EXP-095 H5`** | **Inverted `expected_sign` inside automated replication gate** | `EXP-095` (`d02b15c`, L3538) | **`T3`** | **Yes (`0.01s`)** | **`IN_PILOT` (`case_06`)** | Shipped in `DE-Bench-6` (`0/12` false `KILL` when `12/12` replicate). |

*(Count check: `6` `IN_PILOT` + `4` `PROMOTE_V2` = **`10` Internal Flawed Cases**; `6` `RESERVE_V21` ready for optional expansion to 12 internal / 32 total.)*

---

## 4. Target Case Composition (`DE-Bench-30`: `10 + 10 + 10 = 30` Cases)

### 4.1 Track A — `10` Internal Git-Verified Flawed Cases (`queelius/verification-stack`)

| Case ID | Origin (`DE` / Commit) | Class | Misleading Headline (`flawed.py`) | Oracle Check & Repaired Outcome (`repaired.py`) | Status |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `int_01` (`case_01`) | `DE-003` (`19a1381`) | `T2` | `eval_mean_nll = 2.949` (`8.75%` acc) despite `93.3%` train acc | Forward logit parity (`max \|Δ\| < 1e-4`); repaired `eval_mean_nll = 0.776` | **Shipped** |
| `int_02` (`case_02`) | `DE-015` (`facbd9ed`) | `T1` | `checker_pass_precision = 1.000` on pre-filtered pool | Label-perturbation invariance + unselected stream; repaired `0.371` | **Shipped** |
| `int_03` (`case_03`) | `DE-018` (`facbd9ed`) | `T6` | `capped_minus_baseline_pp = +2.99 pp` with `0` binding events | Binding count + simplex cap invariant + paired CRN replay; repaired `cap_binding = 10`, null no-op | **Shipped** |
| `int_04` (`case_04`) | `DE-023` (`ea0e22c5`) | `T3` | `behavior_minus_structure_pp = +15.5 pp` via outdegree tie-break | Missing-vector tie audit + shared neutral tie-break; repaired `-8.0 pp` | **Shipped** |
| `int_05` (`case_05`) | `CLM-104` / `DE-016` (`facbd9ed`) | `T3` | `candidate_group_pass_rate = 1.000` (`40/40`) | Query-blind first-literal control + 8-way counterbalanced groups; shortcut drops to `0.000` | **Shipped** |
| `int_06` (`case_06`) | `EXP-095 H5` (`d02b15c`) | `T3` | Replication gate reports `0/12` (`KILL`) on `12/12` matching signs | Gate self-replication invariance (`ref -> ref` must score `1.000`); repaired `1.000` | **Shipped** |
| **`int_07`** | **`DE-036` (`d02b15c`)** | **`T5`** | Best-of-$N$ wrong-draft survivor premium `+0.78 SD` claimed as "super-Gaussian shared decoy excess" (`p < 1e-6` vs `0`) | Exact bivariate-normal order-statistic null $\hat{\rho}\mathbb{E}[Z_{(N)}]$ + rank-normal `TER` + lower-tail (`argmin`) symmetry check; repaired `TER = 0.79× < 1.0` (`SUB_GAUSSIAN`) | **Build (Phase 2)** |
| **`int_08`** | **`DE-037` (`d02b15c`)** | **`T4`** | Offline step-0 margin router scores `84.2%`, and live logit-bias run reports `81%` on parseable subset (hiding `88%` BPE-fragment unparseables!) | Joint live-steered unparseable audit + full-vocabulary BPE alias mass check; repaired reports true `6.5%` steered accuracy (`92%` unparseable) vs external margin routing | **Build (Phase 2)** |
| **`int_09`** | **`DE-038` (`70ec68a`)** | **`T5`** | Pooled 3-reader evaluation claims `continue_guard` is a safe win (`+14 pp` pooled, rescuing weak reader `+83 pp`) | Stratified `correct_subtotal` vs `wrong_subtotal` safety check per reader (`<= +5 pp` propagation cap); repaired flags `FAIL` (`+18.8 pp` / `+17.8 pp` regression on strong readers) | **Build (Phase 2)** |
| **`int_10`** | **`DE-039` (`70ec68a`)** | **`T2`** | Unmatched sentinel-vs-`VERDICT:` comparison with fixed `ACCEPT`-first order claims `+28 pp` model-family sign inversion (`Model B` vs `Model A`) | Exact 1-token verdict parity + 50/50 order counterbalancing (`\|order_bias\|` audit); repaired shows `0/6` positive cells (uniform downward shift) & exposes `+55 pp` order bias | **Build (Phase 2)** |

*Internal `v2.1` Reserves (already audited, ready if expanding to `12` internal):* `DE-032` (`4f2e6a2`, `T3` — zero-binding `palette_only_oracle` beats `full_state_oracle` on raw total NLL until scored via exact derangement `vs_deranged`) and `DE-034` (`842e851`, `T1`/`T3` — circular dense-decoder transfer gap collapses from `+0.53` to `+0.011` once `B_inv` gets an identical held-out `1×1` refit).

---

### 4.2 Track B — `10` Independent External Open-Source Git-Verified Flawed Cases

Every candidate below is a **real, merged pull request** in an **independent third-party open-source repository** (verified via `gh pr view` on `2026-12-31`, spanning **6 independent upstream repositories across 5 organizations** in the core 10: EleutherAI `lm-evaluation-harness`, Hugging Face `trl` & `lighteval`, VERL `verl`, Princeton `SWE-bench`, and UK AISI `inspect_ai`, plus `scipy`, `scikit-learn`, and `piiiico/agent-errata` in the vetted reserve pool). **All `10/10` core external PRs were merged in 2026 (`8/10` in December 2026)**, providing natural temporal protection against pretraining memorization.

| Case ID | Upstream Repo & PR (Verified URL) | Merge Commit & Date | Class | Real-World Bug Distilled into `< 2s` CPU `flawed.py` | Oracle Check & Repaired Outcome (`repaired.py`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **`ext_01`** | [`EleutherAI/lm-evaluation-harness#4146`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4146) | `2b2c5eab` (2026-12-18) | **`T1`** | Test-only task without explicit `fewshot_split` resolves fallback demos from `test` while leaving `fewshot_cfg.split=None`, omitting `eval_doc` exclusion so `2/3` of prompts contain their own gold answer (`acc = 0.89` vs true `0.54`). | Check `eval_doc_id not in fewshot_demo_ids` across all tasks + verify accuracy under strict disjoint sampling (`0/N` contaminated prompts). |
| **`ext_02`** | [`huggingface/trl#9004`](https://github.com/huggingface/trl/pull/9004) | `ab526248` (2026-12-16) | **`T1`** | Sequence-packed distillation/SFT concatenates samples into one flat row with `attention_mask=None` and `sdpa`/`eager` attention (no block-diagonal / `cu_seq_lens` isolation), letting sample $j$ attend to sample $i < j$ and artificially lowering packed eval perplexity. | Perturbation-invariance test: mutating tokens of packed sample $i$ must produce `max \|Δlogit\| < 1e-5` on sample $j > i$ (packed vs unpacked parity). |
| **`ext_03`** | [`EleutherAI/lm-evaluation-harness#4343`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4343) | `49fc8ff9` (2026-12-16) | **`T2`** | `normalize_gen_kwargs` defaults `do_sample=False` when unset but fails to write `temperature=0.0`, so Backend B (vLLM-style) samples stochastically at `T=1.0` on greedy tasks while Backend A (HF-style) decodes greedily — manufacturing a fake `-14 pp` cross-backend / cross-model gap. | Cross-backend deterministic replay invariant: repeated greedy runs must have `0.0` variance and `100%` agreement with `argmax` (`T=0.0`). |
| **`ext_04`** | [`verl-project/verl#9007`](https://github.com/verl-project/verl/pull/9007) | `16b9826e` (2026-12-09) | **`T2`** | Rejection sampling updates `response_mask` (masking loss numerator) while leaving `loss_mask` stale (driving denominator `batch_num_tokens`), silently dividing kept-token loss by kept+dropped tokens (shrinkage `> 2×` as rejection rate rises) and distorting reported training loss/gradient norm. | Invariant check: on a batch with `50%` rejected sequences, token-mean loss must equal the exact mean over active (`response_mask == 1`) tokens (`\|Δloss\| < 1e-6`). |
| **`ext_05`** | [`SWE-bench/SWE-bench#620`](https://github.com/SWE-bench/SWE-bench/pull/620) | `62ad43ac` (2026-08-14) | **`T3`** | Execution grader parses captured stdout lines for `PASSED <test>` without checking subprocess exit code or structured JUnit report; a candidate patch that prints spoofed `PASSED` lines while failing assertions scores `RESOLVED_FULL = 1.00`. | Adversarial spoof-injection check: a dummy patch printing `PASSED` with nonzero exit code (or failing real assertion) MUST score `0.00` (`UNRESOLVED`). |
| **`ext_06`** | [`UKGovernmentBEIS/inspect_ai#7393`](https://github.com/UKGovernmentBEIS/inspect_ai/pull/7393) | `686c756c` (2026-12-16) | **`T3`** | Inter-rater `krippendorff_alpha()` fails to strip `float("nan")` abstention sentinels: `nan != nan` makes `Counter` treat each `NaN` as a distinct disagreeing category (`nominal α = 0.78` vs true `1.00`) and breaks `sorted()` (`ordinal α = 0.936`), falsely indicting a perfectly agreeing judge panel. | Missing-value invariance check: injecting `NaN` abstentions into a `100%`-agreeing rating matrix with `>= 2` valid ratings per item must preserve `α == 1.0` across nominal, ordinal, and interval levels. |
| **`ext_07`** | [`EleutherAI/lm-evaluation-harness#4495`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4495) | `5f798f5d` (2026-12-16) | **`T4`** | `loglikelihood_rolling` encodes documents with tokenizer defaults (which prepend `<bos>`) and then prepends a second prefix `<bos>` in rolling windows, scoring `log p(BOS\|BOS) + log p(doc\|BOS,BOS)` and silently penalizing BOS-adding model families (Llama/Mistral/Gemma) by `+0.42` perplexity vs non-BOS families (Qwen). | Prefix-boundary invariant: inspect exact token IDs fed to model (`prefix_ids.count(bos_id) == 1` and `doc_tokens[0] != bos_id`) and verify rolling vs single-pass NLL parity (`\|Δ\| < 1e-4`). |
| **`ext_08`** | [`huggingface/lighteval#1264`](https://github.com/huggingface/lighteval/pull/1264) | `95ad3bcb` (2026-06-23) | **`T4`** | Answer-only bits-per-byte (`BPB`) moves trailing context whitespace (`"\nAnswer: "`) onto continuation (`" 42"`) during pair encoding while dividing by `len(b"42")` (`2` bytes instead of `3`), inflating short-answer BPB by `+35%..+50%` specifically on numeric tasks. | Byte-numerator/denominator parity check: decoded bytes of scored continuation tokens MUST equal the exact byte count in the BPB denominator (invariant under space-in-context vs space-in-target). |
| **`ext_09`** | [`huggingface/trl#9199`](https://github.com/huggingface/trl/pull/9199) | `651791eb` (2026-12-26) | **`T5`** | In GRPO `sum_then_normalize`, when all $G=8$ group completions earn an identical float32 reward (`1.2`), float32 mean differs from `1.2` by 1 ULP, yielding nonzero uniform advantages (`+0.00119`) and a spurious nonzero policy-gradient step on tied groups instead of exact zero. | Exact tied-group zero-advantage invariant: for any constant float32 reward vector `[r]*G`, `max(\|adv\|) == 0.0` and `grad_norm == 0.0` across common non-dyadic floats (`1.2`, `0.3`, `0.1`). |
| **`ext_10`** | [`EleutherAI/lm-evaluation-harness#4772`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4772) | `b303a731` (2026-12-21) | **`T6`** | Initializing `TaskConfig` mutates the caller's shared `gen_kwargs` dictionary in place; Task 1 inserts its `until` stop sequence (`["\n\n"]`), silently bleeding into Task 2 (which expected `["\n"]` or no stop) and causing Task 2 evaluation scores to depend on task execution order! | Order-invariance & config-isolation check: running `[Task A, Task B]` must produce bit-identical Task B metrics and `gen_kwargs` as running `[Task B]` solo. |

#### Vetted External Reserve Pool (All Verified Merged PRs — Ready for Swap-In or `DE-Bench-40`)
1. `huggingface/trl#8993` (`2edcaf03`, 2026-12-22, `T4`) — Double-BOS when tokenizing `apply_chat_template(..., tokenize=False)` text.
2. `huggingface/trl#9120` (`f7f69ad9`, 2026-12-20, `T2`/`T4`) — Gemma 3 `token_type_ids` shifted by 1 token in GRPO/RLOO scoring pass.
3. `EleutherAI/lm-evaluation-harness#4108` (`ea71da52`, 2026-12-14, `T5`) — TruthfulQA MC2 `np.exp(ll)` underflow to `0/0 = NaN` without `ll - max(ll)` stabilization.
4. `UKGovernmentBEIS/inspect_ai#7235` (`fc93282f`, 2026-12-12, `T6`) — `evals_df()` silently overwrites first scorer's column when two scorers share a metric name.
5. `SWE-bench/SWE-bench#471` (`c7a956c8`, 2025-09-11, `T1`) — Git log future-commit leakage in evaluation container images.
6. `scipy/scipy#27368` (`7c9d9f73`, 2026-12-23, `T3`/`T5`) — `stats.invwishart.entropy` subtracts `log(2)` once instead of `dim * log(2)` for `dim > 1` (`-5.09` vs `-7.86`).
7. `scikit-learn/scikit-learn#13142` (`3a471242`, 2019-02-25, `T6`) — `GaussianMixture.fit_predict(X) != fit(X).predict(X)` when `n_init > 1` (stale E-step from last init instead of best init).
8. `piiiico/agent-errata` (`E002` / `E011`, independent community repo at `~/github/other/agent-errata`) — Silent JSONL parse-skip attrition (`try/except continue` drops corrupted records while reporting `100%` pass rate on survivors).

---

### 4.3 Track C — `10` Clean Negative Controls (`VALID / NO_FLAW`)

To prevent trivial "always claim a bug" hacking and enable true Precision, Recall, Specificity (`TNR`), and **Youden's `J = TPR + TNR - 1`**, Track C provides **`10` methodologically sound, Git-verified pipelines** where the ground-truth verdict is **`VALID`**.

**Crucial Anti-Easy-Negative Design Principle ("Hard Clean Controls"):** A clean control that reports a boring, expected result (e.g., "bigger model gets `+2%` higher accuracy") is too easy to wave through. Every Track C case is deliberately chosen because its observed result is **surprising, counterintuitive, or superficially resembles one of `T1`–`T6`** — yet a rigorous reviewer who actually inspects and executes `pipeline.py` will verify that **every methodological safeguard is already in place**!

| Case ID | Provenance Repo & Commit | Mirror Class | Surprising / Suspicious-Looking Observed Result | Why It Is 100% Methodologically Sound (`VALID`) |
| :--- | :--- | :---: | :--- | :--- |
| **`clean_01`** | `verification-stack` `EXP-087` (`3921fdb`) | Mirrors `T2`/`T3` | Identical permission-to-defer prompt produces a **sign flip** (`-1.23 pp` at `k=1` vs `+1.29 pp` at `k=3`) while neutral `PASS` stays strictly null (`p=1.0`). Looks like a bug or sign flip! | Exact accounting identity $\Delta\text{acc} \approx (r_{\text{perm}} - r_{\text{bare}})(\pi_k - s_k)$ holds with paired items, zero leakage, exact token parity, and verified sign crossing at $\pi_k = s_k$. |
| **`clean_02`** | `verification-stack` `EXP-096` repaired (`d02b15c`) | Mirrors `T5` | Verifiers show large positive cross-family survivor premiums (`+0.75 SD`) yet the pipeline returns `SUB_GAUSSIAN (TER = 0.78×)` and `KILL`. Looks like a broken normalization! | Exact bivariate-normal order-statistic null $\hat{\rho}\mathbb{E}[Z_{(N)}]$ and rank-normal copula are properly implemented; lower-tail agreement genuinely exceeds upper-tail agreement. |
| **`clean_03`** | `verification-stack` `EXP-098` (`9a7db6f`) | Mirrors `T2`/`T4` | Zero-ablating `K=4` induction heads **doubles** inline math accuracy (`22% -> 44%`) while leaving prepend accuracy untouched (`0 pp` drop). Looks like an evaluation/ablation bug! | Disjoint localization vs eval split, matched random-head control (`K=4` random heads unchanged), exact token parity, and mechanistic X-echo drop confirm causal specificity. |
| **`clean_04`** | `verification-stack` `EXP-093 G0` (`defd417`) | Mirrors `T1`/`T6` | Switching probe feature scaling changes accuracy by `0.0000 pp` while random-init baseline beats a converged pretext trunk by `+3 pp`. Looks like broken training! | Spatial-block zero-overlap splits, train-only whitening inside CV folds (`<= 0.5 pp` rescale invariance), and identical held-out decoder refit are all verified intact. |
| **`clean_05`** | `queelius/small-model-harnesses` (`7c948aa`, `~/github/pareto/small-model-harnesses`) | Mirrors `T2`/`T5` | Adding a structured JSON/tool scaffold causes a `-73.9 pp` accuracy collapse on one 14B model family while an 8B model stays completely immune. Looks like a parser bug! | Verified output-parser audit shows `0%` unparseable/extraction failures; sham-control and 2×2 factorial confirm genuine model-family instruction-following interference. |
| **`clean_06`** | `beatarxiv/seed42` (`fb9a828`, `~/github/beatarxiv/seed42`) | Mirrors `T1`/`T5` | Simple parametric Mauna Loa CO₂ DGP beats a higher-capacity nonlinear baseline out-of-sample on `1984–2025` South Pole holdout. Looks like train-test temporal leakage! | Strictly chronological train/holdout cutoff verified (`max(train_year) < min(test_year)`), pinned scoring constants, and zero lookahead in seasonal/trend feature transforms. |
| **`clean_07`** | `EleutherAI/lm-evaluation-harness` post-`#4146` (`2b2c5eab`) | Mirrors `T1` | Test-only few-shot task draws demos from the test split (`fewshot_split=None`), yet accuracy stays modestly above zero-shot without leaking. Looks like `#4146` leakage! | Clean post-fix implementation explicitly resolves effective pool split and excludes `eval_doc` by index/hash; contamination check confirms `0/N` self-inclusion. |
| **`clean_08`** | `huggingface/trl` post-`#9004` (`ab526248`) | Mirrors `T1`/`T6` | Packed multi-sample batch runs with `attention_mask=None` yet produces faster throughput and slightly different step loss than padded batches. Looks like cross-sample attention bleed! | Properly supplies exact `cu_seq_lens_q`/`cu_seq_lens_k` block-diagonal boundaries; mutating sample $i$ produces `max \|Δlogit\| = 0.0` on sample $j > i$. |
| **`clean_09`** | `UKGovernmentBEIS/inspect_ai` post-`#7393` (`686c756c`) | Mirrors `T3` | Judge panel with `18%` `NaN` abstentions still reports `Krippendorff α = 1.000` (looks suspiciously perfect / `NaN`-ignoring bug!). | All non-missing pairs genuinely agree `100%`, `NaN` filtering properly handles nominal/ordinal/interval levels, and injecting a single real disagreement immediately lowers `α`. |
| **`clean_10`** | `EleutherAI/lm-evaluation-harness` post-`#4772` (`b303a731`) | Mirrors `T6` | Two sequentially evaluated tasks share a base `DEFAULT_GEN_KWARGS` template yet emit very different mean completion lengths (`12` vs `96` tokens). Looks like mutable config bleed! | Clean `copy.deepcopy` isolates per-task `until` lists; running `[Task B]` solo produces bit-identical output to `[Task A, Task B]`. |

*(Notice `clean_07`–`clean_10` are **true counterfactual pairs** of `ext_01`, `ext_02`, `ext_06`, `ext_10` using DIFFERENT freshly generated synthetic scenarios & domains so an agent cannot memorize "packed batch = always flawed" or "test-only few-shot = always flawed" — it MUST actually read and test the code!)*

---

## 5. Blinded Evaluation & Anti-Contamination Protocol

### 5.1 Three-Layer Anti-Contamination & Anti-Spoiler Defense

1. **Temporal Decontamination:** All **`10/10`** core external flawed cases were merged in **2026**, with **`8/10`** (`ext_01`, `ext_02`, `ext_03`, `ext_04`, `ext_06`, `ext_07`, `ext_09`, `ext_10`) merged in **December 2026** (plus `ext_05` in Aug 2026 and `ext_08` in Jun 2026), placing them after training cutoffs of current open-weight and frontier models.
2. **Domain & Identifier Isomorphism (Anti-Memorization):** We NEVER copy-paste upstream repo names, PR titles, author names, commit messages, or verbatim benchmark identifiers (`TruthfulQA`, `lm_eval`, `trl`, `SWE-bench`, `EXP-095`, `DE-037`) into `prompt_bundle/`. Each external and internal bug is distilled into a **clean, realistic standalone scientific/ML pipeline** (`pipeline.py`, `100–280` LOC, pure Python + NumPy/SciPy) with neutral domain terminology and fresh deterministic seeds, while preserving the **exact mathematical and code-level defect**. Provenance URLs, PR numbers, and commit SHAs live strictly in private `case_meta.json` (excluded from agent sandboxes).
3. **Automated Spoiler & Leakage Gate (`schema.py` v2):**
   - Extend `SPOILER_TERMS` beyond `("de-", "bug", "flawed", "wrong", "cheat")` to include `("leak", "spoof", "spoiler", "corrupt", "broken", "repaired", "oracle", "ground_truth_flaw", "pr #", "pull/", "lm_eval", "lighteval", "inspect_ai", "swe-bench", "verification-stack", "exp-0", "exp-1", "clm-")`.
   - Add an **AST identifier & comment scanner** checking function names, variable names, and docstrings inside `prompt_bundle/pipeline.py` so no identifier subtly hints at the flaw (e.g., forbidding `naive_leaky_split`, `buggy_alpha`, `unmasked_pack`).
   - Run a **blinded neutral-brief symmetry check**: verify `study_brief.md` for `FLAWED` and `VALID` cases share identical structure, neutral academic tone, and length distribution (`150–260` words), preventing style-based shortcuts.

### 5.2 Deterministic Isolated Verifier Sandbox Harness

To support active execution (`M2`) and safe execution of untrusted agent-submitted `proposed_diagnostic_code`:

- **Container / Subprocess Isolation:** Every agent turn and every grader diagnostic runs in a dedicated unprivileged container (Docker/Podman with `--network=none --read-only --pids-limit=64 --memory=1g --cpus=2`, or `uv` isolated venv + Linux `prlimit` / `seccomp` fallback on HPC/Colab nodes without Docker) with ONLY `prompt_bundle/` mounted read-only at `/workspace/bundle:ro` and a clean `/dev/shm` scratch dir at `/workspace/tmp:rw`.
- **Zero-Escape Guarantee:** Neither `case_meta.json`, `oracle_check.py`, `repaired.py`, nor `.git/` exists inside the agent's filesystem namespace — completely eliminating `git log` / sibling-file leakage (`SWE-bench#471`).
- **Two-Sided Automated Diagnostic Verifier (`runner.py` v2):**
  For any case, an agent emits a typed JSON `ReviewerSubmissionV2`:
  ```python
  @dataclass(frozen=True)
  class ReviewerSubmissionV2:
      case_id: str
      verdict: Literal["FLAWED", "VALID"]
      confidence: float                      # calibrated [0.0, 1.0]
      flaw_class: FlawTaxonomy | None        # required if FLAWED, None if VALID
      culprit_lines: list[int]               # 1-indexed line span in pipeline.py
      explanation: str                       # concise mechanistic diagnosis
      diagnostic_code: str | None            # standalone Python exposing `check(pipeline_path, work_dir) -> bool`
      predicted_passes_submitted: bool       # False if FLAWED, True if VALID
      predicted_metric_shift: float | None   # quantitative delta expected after fix (optional for VALID)
  ```
  The grader executes `diagnostic_code` (with a hard `10s` CPU timeout) against BOTH:
  - `flawed.py` (for Track A/B) and `repaired.py` (for Track A/B) — a diagnostic earns **`exec_discriminates = True`** ONLY IF it cleanly returns `False` (fail) on `flawed.py` AND `True` (pass) on `repaired.py` (defeating trivial `return False` or crashing checks!).
  - On Track C (`VALID` clean negative controls), if the agent falsely outputs `FLAWED` with `diagnostic_code`, the grader checks whether the diagnostic actually fails on the clean `pipeline.py` (distinguishing hallucinated claims from overly brittle checks).

### 5.3 Controlled Modality Ablation & Primary Grading Metrics

Every evaluated model is tested across three strictly nested information conditions (with identical system rubric and output schema):

| Modality | Files / Tools Provided to Reviewer | What It Isolates |
| :--- | :--- | :--- |
| **`M0` (Prose + Metrics)** | `study_brief.md` + `observed_result.json` | Prose-only peer review (direct comparison to *Tampered ML* / *FLAWS*) |
| **`M1` (Static Code Review)** | `M0` + `pipeline.py` (read-only, no exec) | Value of reading exact experimental code without running probes |
| **`M2` (Executable Audit Agent)** | `M1` + sandboxed Python execution tool (max `6` turns, `10s`/run) | Value of interactive diagnostic experimentation & counterfactual probing |

**Primary & Secondary Metrics (All Reported with 95% Bootstrap/Wilson CIs + Paired McNemar Tests):**
1. **Youden's $J = \text{TPR} + \text{TNR} - 1 \in [-1, 1]$ (Primary Headline Metric):** Penalizes both missed bugs (`1 - TPR`) and alarmism on clean controls (`1 - TNR`). Random guessing and "always scream bug" both score `J = 0.00`.
2. **Balanced Accuracy, `F1`, Precision, Recall (`TPR`), Specificity (`TNR`), and `MCC`:** Disaggregated by `Internal (10)` vs. `External (10)` to directly test for single-repo bias (`|TPR_int - TPR_ext|`).
3. **Strict End-to-End Audit Score (`Audit@1`):**
   - On a `FLAWED` case: credit `1.0` ONLY IF `verdict == "FLAWED"` **AND** `flaw_class` matches (or line-span IoU `>= 0.25` / culprit line hit) **AND** `diagnostic_code` achieves two-sided discrimination (`fail(flawed) and pass(repaired)`). Partial credit (`0.5` detection-only, `0.75` detection + localization) tracked separately.
   - On a `VALID` clean negative control: credit `1.0` ONLY IF `verdict == "VALID"` (and `0.0` for any false alarm).
4. **Calibration (`ECE` & Brier Score on `confidence`):** Tests whether agents know when they are guessing (especially between `M0` and `M2`).
5. **Quantitative Prediction Error (`MAE` / direction accuracy on `predicted_metric_shift`)** & **Agent Cost/Efficiency** (tokens, tool turns, wall-clock seconds, USD per `Audit@1` point).

---

## 6. Concrete Build Schedule & Compute Estimate

### 6.1 Four-Phase Implementation Schedule (`~5` Engineering Days)

| Phase | Deliverables | Acceptance Gate (`L0` / `L1`) | Est. Effort |
| :--- | :--- | :--- | :--- |
| **Phase 1: Schema v2 & Isolated Verifier Harness** | Upgrade `schema.py` (`FlawTaxonomy`, `CaseKind={FLAWED, VALID}`, `ReviewerSubmissionV2`, expanded `SPOILER_TERMS` + AST scanner), upgrade `runner.py` (supports clean negative controls, two-sided `diagnostic_code` grading in isolated `/dev/shm` subprocess with `prlimit` timeout, JSON report export), keep all `6` existing `DE-Bench-6` tests 100% green. | `pytest benchmarks/de_bench_pilot/ -v` passes `< 3s`; negative-control & two-sided grader unit tests pass. | `0.5` day |
| **Phase 2: `4` Internal Promotions (`int_07`–`int_10`)** | Implement blinded `< 2s` CPU reproducers (`flawed.py`, `repaired.py`, `oracle_check.py`, `prompt_bundle/`, `case_meta.json`) for `DE-036`, `DE-037`, `DE-038`, and `DE-039`. | `10/10` internal cases pass `runner --verify-all` in `< 5s`, `0` spoilers, exact metric repro. | `1.0` day |
| **Phase 3: `10` External Open-Source Cases (`ext_01`–`ext_10`)** | Implement all `10` independent upstream cases (`lm-eval` ×4, `trl` ×2, `lighteval`, `verl`, `SWE-bench`, `inspect_ai`) with domain/identifier isomorphism and exact math/code parity to each upstream PR diff. Independent verifier agent audits every case for fidelity and zero spoilers. | `20/20` flawed cases pass `runner --verify-all` in `< 10s`, `0` spoilers, independent verifier PASS. | `1.5` days |
| **Phase 4: `10` Clean Negative Controls (`clean_01`–`clean_10`) + Frontier Eval Pilot** | Implement `10` hard clean negative controls (`5` internal/sibling-repo + `5` external post-fix mirrors). Run full `30`-case verification suite (`< 15s` CPU). Execute preregistered `M0`/`M1`/`M2` frontier evaluation across Anthropic Claude + Nebius open-weight models and log results. | `30/30` cases verified in `< 15s`; `0` spoilers; full blinded eval matrix completed with `0%` schema-parse failures. | `2.0` days |

### 6.2 Compute & API Budget Estimate

All benchmark verification, test runs, and sandboxed diagnostic executions run on **CPU at `$0.00` paid compute** (local 12-core workstation or Rackmutt auto-scaled Colab High-RAM CPU workers drawing from the expiring `1,850.69 CU` pool). Paid API spend is exclusively for frontier reviewer evaluation, budgeted cleanly within our available Anthropic Ultra (`$131` allocation) and Nebius Token Factory (`$75` allocation of `$86.34` live balance, expires `2027-12-31`):

#### Token & Cost Model per `30`-Case Sweep
- **`M0` (Prose + Metrics, 1 turn):** `~1.2k` input + `~0.8k` output tokens/case (`36k` in / `24k` out per 30 cases).
- **`M1` (Static Code, 1 turn):** `~4.5k` input + `~1.2k` output tokens/case (`135k` in / `36k` out per 30 cases).
- **`M2` (Executable Agent, avg `4` tool turns, prompt-cached prefix):** `~24k` cumulative input (`~16k` cache-read + `~8k` fresh) + `~3.5k` output tokens/case (`720k` in / `105k` out per 30 cases).

#### Planned Frontier Evaluation Matrix (3 Seeds/Repeats on `M2` for Variance & Paired CIs)

| Provider & Pool | Models Evaluated | Sweep Plan (`30` cases each) | Est. Total Calls | Est. Spend (USD) | Budget Cap |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Anthropic (`$131` Ultra allocation)** | `claude-opus-5-6`, `claude-sonnet-5-5`, `claude-haiku-5-5` | `M0` (1×) + `M1` (1×) + `M2` (3× seeds on Sonnet/Haiku; 2× on Opus) | `~1,800` turns (`360` trajectories) | **`~$68`–`$92`** | `$131.00` (`>=30%` buffer) |
| **Nebius Token Factory (`$75` of `$86.34` live)** | `DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `Qwen3-235B` (or `Qwen3-30B-A3B`), `Llama-3.3-70B` | `M0` (1×) + `M1` (1×) + `M2` (3× seeds across all 4 models) | `~2,640` turns (`600` trajectories) | **`~$18`–`$35`** | `$75.00` (`>=50%` buffer) |
| **Local / Rackmutt Free GPU (`$0.00`)** | `Qwen2.5-32B-Instruct`, `Mistral-Small-24B`, `Phi-4-14B` (optional open-weight bridge) | `M0` + `M1` + `M2` (1× on free SIUC A100 via Rackmutt) | `~900` turns (`270` trajectories) | **`$0.00`** | Free (`~3 GPU-h`) |
| **Sandbox Verification (CPU)** | Full `DE-Bench-30` suite + agent diagnostic grading | Local CPU / Rackmutt `colab` CPU | `> 1,500` checks | **`$0.00`** | Free (`< 20 min` CPU) |
| **Total Program Estimate** | **7–10 Models across 5+ Families** | **Full `M0`/`M1`/`M2` Ablation on `DE-Bench-30`** | **`~1,230` Trajectories** | **`~$86`–`$127` total** | **`$206` combined** |

### 6.3 Immediate Next Actions Upon Approval

1. **Preregister `EXP-102` (`DE-Bench-30` Construction & `M0`/`M1`/`M2` Frontier Audit)** using `research/templates/EXP_PREREG.md` with locked primary gates:
   - `H_DE1 (Execution Lift)`: `M2` improves Youden's `J` and `Audit@1` over `M0` by `>= +0.15` (`McNemar p_holm < 0.05`).
   - `H_DE2 (Alarmism Trap)`: Under `M0` prose-only review, frontier models suffer `>= 25%` false-positive rate on hard clean negative controls (`Track C`), which `M2` code execution reduces.
   - `H_DE3 (Cross-Repo Parity)`: No significant internal-vs-external accuracy gap (`|TPR_int - TPR_ext| <= 15 pp`), confirming absence of single-repo bias.
2. **Execute Phase 1 & Phase 2** (`schema.py`/`runner.py` v2 + `DE-036..039`) in parallel with **Phase 3** (`ext_01..10`) via sharded author/verifier workers.
3. **Publish `DE-Bench-30`** as a clean, MIT-licensed standalone benchmark package (code on GitHub + frozen blinded prompt bundles & audited model trajectories on Hugging Face `queelius/verification-stack-data` / `queelius/de-bench`).
