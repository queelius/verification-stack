# Verification Stack · Publication & Mining Dossier

*Prepared 20 December 2026 UTC by Shannon (Antigravity) for Alexander Richard Towell. Base commit: `e055e0d`.*

**Drift check (run before quoting any figure below):**

```bash
git diff e055e0d..HEAD -- research/evidence.jsonl research/experiments.jsonl research/SYNTHESIS_PROXY_DECISION.md
python3 phase1_pilot/scripts/mine_research.py audit
```

If `git diff` is non-empty, inspect new ledger entries first and treat this dossier as anchored at `e055e0d` (`78` completed studies, `4` planned/preregistered, `3` aborted; `179` structured claims, `171` active; `125.86` GPU-hours + `19.18` CPU-hours logged).

---

## Executive Map

This dossier packages the repository's verified discoveries into two publication candidates, a claim-to-artifact mining playbook, and explicit hazard warnings so Alex or any future agent can resume without citing stale or superseded claims.

| Track | Working Title | Status at `e055e0d` | Primary Claims & Experiments |
| :--- | :--- | :--- | :--- |
| **Paper Candidate 1** | *When Passing Checks Make Decisions Worse: Narrow-Verifier Rubber-Stamping & Proxy-vs-Decision Reversals* | **Workshop-ready today; 2–3 closing experiments for a main conference paper** | `EXP-082` (`CLM-178`–`179`, `DE-029`), `EXP-060`/`062`/`063` (`CLM-106`–`108`, `112`, `115`, `121`–`126`), `EXP-064`–`075` (`CLM-130`–`162`), `EXP-076`–`078` (`CLM-163`–`171`) |
| **Paper Candidate 2** | *Verbatim Copying, Multi-Branch Hindsight, and Best-of-N vs. Tree Search for Verifier-Free Discrete Notes* | **Short diagnostic / negative paper ready (single seed); 3-seed + structural-change run to expand** | `EXP-079` (`CLM-172`–`174`, `DE-028`), `EXP-080a`/`EXP-080` (`CLM-175`–`176`, `DE-030`), `EXP-081` (`CLM-177`) |

---

## 1. Paper Candidate 1 — "When Passing Checks Make Decisions Worse: Narrow-Verifier Rubber-Stamping & Proxy-vs-Decision Reversals"

### 1.1 Plain-English Thesis

A proxy that clearly improves on its own metric can make final decisions worse once it drives a route, readout, or verification banner. Evaluate every check, router, or representation by paired net change on the **full unselected incoming stream**,

$$E[Y_1 - Y_0] = P(Y_0 = 0, Y_1 = 1) - P(Y_0 = 1, Y_1 = 0) = P(\text{rescue}) - P(\text{damage}),$$

charging full writer, verifier, gate, retry, and reader costs across every incoming item, including cases accepted unchanged. When false accepts carry higher stakes than missed passes (such as code passing a visible test while failing hidden tests), evaluate net utility $\Delta\text{passes} - \lambda\,\Delta\text{hidden}$ before operating costs (`EXP-063`, `CLM-126`).

### 1.2 Headline Discovery — Live Unselected Math Delegation (`EXP-082`, `CLM-178`–`179`, `DE-029`)

Earlier delegation pilots (`EXP-044`, `CLM-082`; `EXP-053`, `CLM-094`; `EXP-059`) showed near-perfect recovery on planted arithmetic slips (`59/59` on `32B` and `70B`), but `EXP-060` (`CLM-106`, `CLM-107`) proved that pool had been filtered with privileged labels (`56/56` selected original passes right vs. `95/95` excluded passes wrong) and `58/60` checker messages leaked the gold subtotal.

`EXP-082` (`phase1_pilot/results/exp082_unselected_delegation.json`, SHA-256 `b4760c24bddb595a03482d1735a9de062cd859a474f57095ba27ceedd0f3f880`, code commit `2248b92dde29919ade2bfe758b89a9c5067277f6`, artifact commit `dd32f6f`) removed both confounds on all `160` saved unselected `Qwen/Qwen2.5-1.5B` drafts (`seed=2036`, `filtered_on_reference=False`; `59` right, `101` wrong; linked AST checker `PASS=155` with `96` wrong subtotals from omitted problem requirements, `FAIL=5`, `0` false alarms). Across three readers (`Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `microsoft/phi-4`; `2,880` greedy vLLM completions, `0.0%` unparseable/truncation, `0.167` L40S GPU-hrs, `~$0.33`):

| Reader | Arm | EM (`/160`) | Net vs. `solve_scratch` (McNemar $p$) | Total FLOPs vs. Scratch | Propagated Errors (`/101` wrong drafts) | `hourly` Template (`/40`, `35` wrong, `40/40` AST `PASS`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-1.5B-Instruct`** | `solve_scratch` | `134` (`83.8%`) | `0` (`+0/-0`, `p=1.0`) | `1.000×` | `3` | `27` |
| | `accept_draft` | `8` (`5.0%`) | `-126` (`+1/-127`, `p=7.58e-37`) | `1.660×` | `34` | `0` |
| | `draft_checker` (AST) | `13` (`8.1%`) | **`-121`** (`+0/-121`, `p=7.52e-37`) | `1.824×` | `33` | `0` |
| | `draft_spec_check` | `87` (`54.4%`) | `-47` (`+13/-60`, `p=2.31e-8`) | `2.429×` | `23` | `28` |
| | `draft_warning` (0-info) | `119` (`74.4%`) | `-15` (`+18/-33`, `p=0.0489`) | `2.243×` | `3` | `29` |
| | `full_recompute` | `151` (`94.4%`) | `+17` (`+19/-2`, `p=2.21e-4`) | `2.591×` | `0` | `36` |
| **`Qwen2.5-7B-Instruct`** | `solve_scratch` | `159` (`99.4%`) | `0` (`+0/-0`, `p=1.0`) | `1.000×` | `0` | `40` |
| | `accept_draft` | `111` (`69.4%`) | `-48` (`+0/-48`, `p=7.11e-15`) | `1.078×` | `30` | `8` |
| | `draft_checker` (AST) | `127` (`79.4%`) | **`-32`** (`+1/-33`, `p=4.07e-9`) | `1.512×` | `15` | **`18`** |
| | `draft_spec_check` | `145` (`90.6%`) | `-14` (`+1/-15`, `p=5.19e-4`) | `1.866×` | `5` | `31` |
| | `draft_warning` (0-info) | **`160` (`100.0%`)** | `+1` (`+1/-0`, `p=1.0`) | `1.591×` | `0` | **`40`** |
| | `full_recompute` | `160` (`100.0%`) | `+1` (`+1/-0`, `p=1.0`) | `1.633×` | `0` | `40` |
| **`microsoft/phi-4` (14B)** | `solve_scratch` | `160` (`100.0%`) | `0` (`+0/-0`, `p=1.0`) | `1.000×` | `0` | `40` |
| | `accept_draft` | `118` (`73.8%`) | `-42` (`+0/-42`, `p=4.55e-13`) | `0.876×` | `23` | `8` |
| | `draft_checker` (AST) | `132` (`82.5%`) | **`-28`** (`+0/-28`, `p=7.45e-9`) | `1.134×` | `18` | **`16`** |
| | `draft_spec_check` | `160` (`100.0%`) | `0` (`+0/-0`, `p=1.0`) | `1.528×` | `0` | `40` |
| | `draft_warning` (0-info) | **`160` (`100.0%`)** | `0` (`+0/-0`, `p=1.0`) | `1.230×` | `0` | **`40`** |
| | `full_recompute` | `160` (`100.0%`) | `0` (`+0/-0`, `p=1.0`) | `1.327×` | `0` | `40` |

Four findings establish the headline paper claim (`CLM-178`, `CLM-179`, `DE-029`):

1. **A zero-information 1-sentence warning unanimously beats a non-leaking AST checker.** Replacing `draft_checker` with `draft_warning` ("this draft may contain an error") gained **`+106`** (`+110/-4`, `p=6.66e-28`) on `1.5B`, **`+33/-0`** (`p=2.33e-10`) on `7B`, and **`+28/-0`** (`p=7.45e-9`) on `Phi-4`, reaching `100.0%` (`160/160`, `0` propagated errors) on both `7B` and `Phi-4`.
2. **Narrow-scope `PASS` stamps induce authority rubber-stamping (`DE-029`).** On `draft_checker`, every reader suffered severe net damage relative to `solve_scratch` (`-121` at `1.824×`, `-32` at `1.512×`, `-28` at `1.134×` FLOPs). On the `hourly` template (`35/40` wrong drafts, `40/40` AST `PASS`), `draft_checker` fell to `18/40` (`7B`) and `16/40` (`Phi-4`) vs. `40/40` under `draft_warning`.
3. **Mechanism split confirmed (`CLM-179`).** Prompting the reader to verify the draft against the task specification (`draft_spec_check`) beat `draft_checker` on all three readers (`+74` [`+77/-3`, `p=1.41e-19`] on `1.5B`; `+18` [`+27/-9`, `p=3.93e-3`] on `7B`; `+28` [`+28/-0`, `p=7.45e-9`, `160/160`] on `Phi-4`). `full_recompute` eliminated draft-error propagation (`0/101` on all three readers), falsifying `H3_anchoring_damage`.
4. **Zero Pareto-improving delegation arms on capable readers (`CLM-179`).** On `7B` and `Phi-4`, every accuracy-matching delegation arm cost `1.230×–1.866×` total writer+reader FLOPs (`draft_warning` `1.591×`/`1.230×`, `draft_spec_check` `1.866×`/`1.528×`, `full_recompute` `1.633×`/`1.327×`). On `1.5B`, `full_recompute`'s `+17` (`p=2.21e-4`) cost `2.591×` FLOPs as extra step-by-step compute rather than delegation savings.

### 1.3 Cross-Domain Evidence Table (Four Modalities)

Full SHA-256 digests and commits for every claim below are listed in §3.1.

| Domain | Experiments & Claims | Proxy Improved | Downstream Decision | Verified Reversal | Evidence Grade |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Live LLM math delegation** | `EXP-044`, `053`, `060`, **`082`** (`CLM-082`, `094`, `106`–`107`, **`178`–`179`**) | Equation AST check (`100%` planted-slip detection; `155/160` unselected `PASS`) | Accept, check, or repair `160` unselected math drafts (`1.5B`, `7B`, `Phi-4`) | `draft_checker` loses `-121`/`-32`/`-28` vs. `solve_scratch` at `1.13×–1.82×` FLOPs and loses unanimously to zero-info `draft_warning` (`+106`, `+33/-0`, `+28/-0`); zero Pareto gains on capable readers (`DE-029`) | **Strong (headline live proof):** preregistered, zero leakage, multi-family, full FLOPs |
| **LLM code routing & oversight** | `EXP-051`, `060`, `062`, `063` (`CLM-108`, `112`, `115`, `121`–`126`) | Visible unit-test gate (`70` passes, `90` failures); lower ranking regret (`0.0875→0.0431`, `0.1306→0.0583`); lower reward ECE (`0.1942→0.1679`) | Return passing draft vs. invoke reader; allocate `90`-call budget; weight delayed-feedback reward | `Draft/Self` ties solo accuracy (`100/100` Qwen, `107/107` Phi) while adding `+5` hidden failures on all 3 readers (`CLM-122`); targeted allocation beats random lottery on passes (`107` vs. `86` Phi) while adding `+7.625` hidden failures (`λ > 21/7.625` reverses preference; `CLM-125`–`126`); visible-test bonus cuts regret while raising joint hidden failures (`CLM-112`); decay controller cuts ECE while trailing static accuracy (`0.445` vs. `0.460`; `CLM-115`) | **Medium (confounded):** exact replay bounds, but retrospective & omits writer/gate serving cost and unified sandbox (`CLM-123`) |
| **Wikipedia detours & citation transfer** | `EXP-064`–`075` (`CLM-130`, `132`, `141`, `147`–`149`, `152`–`162`) | Click pairing; offered-move match (`+5.51` pp); unfinished-detour log-loss (`0.075` nats over chance, `65.0%` match) | Multi-step greedy forward navigation within `+1` click of shortest path | 2-click lookup flips paired-click vs. degree rank (`1,870` vs. `1,610`, `CLM-130`, `132`); link vs. click `-9.72` pp choice swing is `100%` outdegree tie-break on missing goal vectors (`74.8%` vs. `6.3%`, `CLM-147`–`148`, `DE-023`); 4-weight detour fit beats shuffled controls (`+34.72` pp) yet **loses `-2.31` pp** route completion to unfitted equal-weight overlap (`47.4%` vs. `49.7%`, `569` rescues vs. `830` losses, `2.33` pp located in late decisions; `CLM-154`–`157`, `DE-024`) | **Strong (Wikispeedia); Weak (transfer):** prospective CPU; Cora favors outdegree without late penalty (`CLM-160`–`161`), CiteSeer & unrecorded panel underpowered (`CLM-159`, `162`) |
| **Phone-sensor clock alignment** | `EXP-076`–`078` (`CLM-163`–`171`) | Cross-sensor gyro variance explained (`27.9%` vs. `17.4%`) and timing ID (`33.2%` vs. `6.25%`) | 6-class human activity recognition from 6 features on unseen people | Synchronized encoder `A6` loses **`-30.96` pp** linear accuracy to shift-averaged `B6` on UCI HAR (`33.3%` vs. `64.2%`, `9/9` people, `7/7` fits; `CLM-163`–`164`) and **`-27.80` pp** on MotionSense (`35.4%` vs. `63.2%`, `24/24` people; `CLM-169`); quadratic readout leaves `-23.4` pp (UCI HAR, `CLM-166`–`167`) and `-13.59` pp (MotionSense, `CLM-169`) gaps; equalizing target weights barely helps (`CLM-168`, `DE-026`–`027`) | **Strong (narrow scope):** replicated across 2 subject-disjoint archives; limited to 6-D linear bottlenecks & handcrafted features |

### 1.4 Prior-Work Boundaries, Novelty & Uncertainty

All identifiers below were verified in `research/SYNTHESIS_PROXY_DECISION.md`:

- **Goodhart's Law & reward overoptimization:** Manheim & Garrabrant (`arXiv:1803.04585`), Skalse et al. (`arXiv:2209.13085`), Gao et al. (`arXiv:2210.10760`).
- **Proper scoring, predict-then-optimize & decision calibration:** Gneiting & Raftery (`DOI:10.1198/016214506000001437`), Elmachtoub & Grigas (`arXiv:1710.08005`, SPO), Hu & Wu (`arXiv:2404.13503`, Calibration Decision Loss / CDL).
- **Pretext accuracy vs. downstream probes:** Kolesnikov et al. (`arXiv:1901.09005`), Tian et al. (`arXiv:2005.10243`), Xiao et al. (`arXiv:2008.05659`), Ericsson et al. (`arXiv:2011.13377`).
- **Selective prediction, selective labels & LLM routing:** Geifman & El-Yaniv (`arXiv:1705.08500`), Lakkaraju et al. (`DOI:10.1145/3097983.3098066`), Mozannar & Sontag (`arXiv:2006.01862`), Ong et al. (`arXiv:2406.18665`, RouteLLM), Hay et al. (`arXiv:1408.2048`).
- **Intrinsic self-correction & verifier resampling:** Huang et al. (`arXiv:2310.01798`), Stroebl et al. (`arXiv:2411.17501`).

**What overlaps (do not claim novelty):** Goodhart proxy overoptimization, pretext invariance vs. linear-probe trade-offs, selective-labels bias in evaluation pools, and imperfect-verifier limits on test-time resampling are established.

**What appears new:** (1) The `EXP-082` (`DE-029`) empirical dissociation showing that an unqualified narrow-verifier `PASS` stamp actively degrades capable LLMs strictly below a cheaper zero-information generic warning on an unselected natural-error stream; and (2) unifying six proxy-vs-decision failure mechanisms across four modalities under one paired unselected net-outcome accounting rule ($E[Y_1 - Y_0] = P(\text{rescue}) - P(\text{damage})$ with full costs) and a reusable pre-deployment audit protocol (§3.4).

**What remains uncertain:** A negative literature search cannot prove novelty. Concurrent 2025–2026 evaluation, human-AI trust calibration, or AI-safety papers may examine verifier-banner automation bias or similar cross-domain audit checklists under different terminology.

### 1.5 Publication Readiness Split

- **Workshop-ready today (e.g., NeurIPS/ICML/ICLR Evaluation, Trustworthy ML, or Decision-Making workshops):** The current evidence (`EXP-082` live unselected math delegation + `EXP-064`–`078` prospective CPU navigation and two-archive sensor reversals + `EXP-060`/`062`/`063` exact code-routing replay bounds + Pre-Deployment Proxy Audit Checklist) already supports a clean workshop or short diagnostic paper without new GPU runs.
- **2–3 closing experiments needed for a top-venue main conference paper:**
  1. **Prospective live LLM code-routing `PASS`-stamp vs. generic-warning test** (live follow-up to `EXP-062`/`063` and `EXP-082`): fresh held-out coding tasks, immutable item IDs, one unified sandboxed test harness, full writer+gate+reader latency/FLOPs, visible-test `PASS` banner vs. zero-info warning arm, and explicit $\Delta\text{passes} - \lambda\,\Delta\text{hidden}$ penalty curves.
  2. **Harder non-ceiling math test of `PASS`-stamp vs. warning** (where `7B`/`Phi-4` `solve_scratch` sits well below `100%`, e.g., multi-step competition/GSM-Hard/omitted-constraint tasks): tests whether `draft_warning` still beats `draft_checker` off ceiling and whether any delegation arm achieves a genuine Pareto gain when the reader needs help.
  3. **Nonlinear encoder check on UCI HAR & MotionSense** (`EXP-076`–`078` follow-up): tests whether the clock-alignment reversal persists beyond 6-D linear bottlenecks when a compact nonlinear encoder is trained end-to-end.

---

## 2. Paper Candidate 2 — "Verbatim Copying, Multi-Branch Hindsight, and Best-of-N vs. Tree Search for Verifier-Free Discrete Notes"

### 2.1 Core Diagnostic Findings (`EXP-079`, `EXP-080a`/`080`, `EXP-081`)

All three studies evaluated frozen `Qwen/Qwen2.5-1.5B` (`N_eval = 100`, `200` continuation branches per domain) under strict background deletion (`[Z, L]` with `use_cache=False` reader restart, zero KV carryover, frozen-reader weight checksum verification in Stage 2, and equal-length `literal_excerpt` baseline).

| Study | Setting & Compression | Key Contrast | Result | Verdict / Claims |
| :--- | :--- | :--- | :--- | :--- |
| **`EXP-079`** (Stage 1, `seed=7901`, `1.87` A100 GPU-hrs, `$0`) | `state_tracking` (`|Z|/|B| ≈ 0.72`, `K*=7`, `bg_dep=+7.458`) & `python_bg` (`|Z|/|B| ≈ 0.27`, `K*=2`, `bg_dep=+6.955`), `max_note=32`, `budget=256` | (a) `TREE_SEARCH` vs. `BEST_OF_N` at `1,600 == 1,600` reader calls<br>(b) `SINGLE_BRANCH` vs. `MULTI_BRANCH` on unseen `branch_1`<br>(c) `BoN-Multi` vs. `local_only` & `literal_excerpt` | (a) Tree **loses** `-0.902` nats (`state_tracking`) and `-0.496` nats (`python_bg`) (`DE-028`)<br>(b) Single-branch overfits `branch_0` (`+1.424`/`+2.070` gap), losing `-1.236`/`-1.225` nats on `branch_1`; `MULTI_BRANCH` lifts `python_bg` both-branch `+22.0` pp (`44%→66%`)<br>(c) Beats `local_only` (`+6.798`/`+2.491` nats) & `note_swapped` (`+4.325`/`+2.603`), yet **loses net rescues to `literal_excerpt`** (`-4/200` despite `+0.191` nats mean on `state_tracking`; `-48/200`, `-1.474` nats on `python_bg`) | `STAGE1_STOPLOSS_CEILING_MIXED` (`CLM-172`, `173`, `174`, `DE-028`) |
| **`EXP-080a`** (Aborted v1, `1.46` L40S GPU-hrs, `~$2.63`) | `python_bg` Stage 2 v1 (`seed=8001`, cancelled at `87.5` min before 2h timeout) | Engineering failure catch (`DE-030`) | `sft_writer_step` left `shared_model.training=True`, causing `600` per-example `eval()→train()` `kernelize()` calls on `transformers 5.x` (`4.2m → 30.3m` eval), while `past_key_values → cache` rename silently disabled KV cache. Fixed at `f2ad714f`. | `ABORTED` (`DE-030`; superseded by `EXP-080`) |
| **`EXP-080`** (Exploratory Stage 2 ExIt, `seed=8001`, `2.45` GPU-hrs: `$0` A100 + `~$1.83` L40S) | 2 rounds (`40` matched steps) shared-LoRA (`r=16`, `α=32`) `BoN-Multi` ExIt, strictly frozen reader (`reader_frozen_verified=True`, `steps_matched=True`), zero-search greedy eval | Zero-search ExIt vs. `base_writer`, matched-step `random_notes` SFT, `note_swapped`, & `literal_excerpt` | **`state_tracking`** (`|Z|/|B|=0.690`, `K*=6.57`): `+6.665` vs. local (`87.3%` recovery, `+200/200`), **`+3.413`** vs. `base_writer` (`p=1.19e-7`), **`+3.941`** vs. `random_notes` (`p=1.49e-8`), **`4.07×`** symmetric swap specificity (`+0.658` edited vs. `+0.162` unedited); dead heat behind `literal_excerpt` (`-0.140` nats, `-2/200`, `25%` both-branch; `Δcov3=+0.1508` crossed `+0.15` boundary by `+0.0008` while `4g` dropped `0.0396→0.0255` and `LCS` stayed flat `0.0988→0.1103`).<br>**`python_bg`** (`|Z|/|B|=0.369`, `K*=2.51`): `+1.422` vs. local (`24.3%` recovery), **`+0.551`** vs. `base_writer`, **`+0.705`** (`+30/200` branch / `+32/100` example net rescues, `p=0.064` both-branch) vs. `random_notes`, zero copy shortcut (`cov3 0.0231→0.0258`, `LCS 0.0392→0.0442`), yet **`-2.392` nats / `-108/200`** behind `literal_excerpt` and `-0.083` intact-prefix interference (`full_plus_note - full`). | `PARTIAL / CONDITIONAL` (`CLM-175`, `176`; does not overturn `EXP-079` stop-loss) |
| **`EXP-081`** (Stage 1 tight compression, `seed=8101`, `0.19` A100 GPU-hrs, `$0`) | 4–6-event `state_tracking` (`4` containers, `3` distractors), `max_note=16`, `budget=128`, verified `|Z|/|B|=0.1218` (`mean |B|=130.01`, `mean |Z|=15.83`, `K*=1.42`, `bg_dep=+7.260`) | `BoN-Multi` (`12,749` tokens, `1,600` calls) vs. equal-length `literal_excerpt` | Beats `local_only` (`+3.953` nats, `54.5%` recovery, `+188/200`) & `note_swapped` (`+3.376`), yet **loses decisively to `literal_excerpt`** (`-0.529` nats, `20%` both-branch vs. `≥55%` gate, `-32/200` branch / `-10/100` example net rescues; `literal_excerpt` recovers `61.8%` vs. `54.5%` by narrowing container colors). Stage 2 withheld. | `FALSIFIED` (`CLM-177`) |

**Four-part takeaway:** (a) For short discrete notes, flat Best-of-N beats stepwise continuation-scored tree search at matched reader calls because intermediate prefix scoring halves terminal candidate diversity (`DE-028`); (b) single-branch hindsight scoring overfits the realized continuation and is cured by multi-branch scoring (`CLM-173`); (c) frozen-reader ExIt genuinely amortizes multi-branch search into single-pass notes without collapse or long-substring copying (`CLM-175`, `176`); yet (d) frozen-reader `1.5B` discrete notes never beat equal-length verbatim `literal_excerpt` on paired net rescues across any tested compression ratio (`0.72×`, `0.37×`, `0.27×`, `0.122×`; `CLM-174`–`177`).

### 2.2 Positioning Against Prior Literature

- **`TRIP` (`arXiv:2612.05253`, Hsieh et al., submitted `3 Dec 2026, 08:40 UTC`):** Prepends discrete thoughts to *intact* context (`[Z, B, L]`), alternates reader adaptation and writer RL, and targets data-efficient corpus pretraining at `4B`/`8B`.
  - **Dated public provenance record (`research/PREPEND_HISTORY.md`, exact citable GitHub commits):**
    - `23 Nov 2026, 23:52 UTC` — `f03ff417` ([`f03ff4177accf78c0d59b853d9cfd4c2b0185b9e`](https://github.com/queelius/verification-stack/commit/f03ff4177accf78c0d59b853d9cfd4c2b0185b9e)): unobserved-thought derivation (`01-ssl-as-rl-latent-cot.md`) and multi-token continuation-reward code (`rewards.py`).
    - `30 Nov 2026, 15:33 UTC` — `5bf37912` ([`5bf37912a5b20924ce0cf534b9ac7fd77558d719`](https://github.com/queelius/verification-stack/commit/5bf37912a5b20924ce0cf534b9ac7fd77558d719)): `EXP-012` comparing prepended vs. inline discrete thoughts on lookup.
    - `30 Nov 2026, 15:59 UTC` — `e3500353` ([`e3500353d86ab024cdebbeb5f2ed62dfb8437d78`](https://github.com/queelius/verification-stack/commit/e3500353d86ab024cdebbeb5f2ed62dfb8437d78)): `EXP-014` `Qwen2.5-0.5B` prepended-thought placement, frozen-reference Brier training, and raw within-model controls.
    - `1 Dec 2026, 07:38 UTC` — `8500ff8c` ([`8500ff8ce04e7072662888c4ec895293bf8650b6`](https://github.com/queelius/verification-stack/commit/8500ff8ce04e7072662888c4ec895293bf8650b6)): `EXP-016` multi-token GSM8K prepend-vs-RLP layout and reward.
    - `2 Dec 2026, 09:18 UTC` — `500713c5` ([`500713c522552746dbf8a5c5019ccfa4487a3983`](https://github.com/queelius/verification-stack/commit/500713c522552746dbf8a5c5019ccfa4487a3983)): `EXP-022` placement, format, and training controls.
    - *Contrast (`10 Dec 2026, 22:38 UTC`):* `EXP-057` raw-Python continuation RL (`8dbc3b77`, [`8dbc3b775c63ea7a8808797314f5b08c17329088`](https://github.com/queelius/verification-stack/commit/8dbc3b775c63ea7a8808797314f5b08c17329088)) came *after* `TRIP` and degraded under own notes.
  - **Citation boundary:** Cite the five pre-`3 Dec` commits above strictly to establish dated public provenance and order of discovery for prepended continuation-scored thoughts on our pilot tasks; do **not** make a first-in-the-field claim (prior `Quiet-STaR` and `RLP` rewarded thoughts from future text, and `TRIP` scaled intact-prefix reader-writer pretraining to `4B`/`8B`), and keep intact-prefix (`[Z, B, L]`) and background-deleted (`[Z, L]`) results strictly separated.
- **`BoLT` (`arXiv:2503.18866`, Ruan et al., 2025):** Iterative Monte Carlo EM (E-step continuation-posterior selection, M-step SFT bootstrap) over discrete thoughts for math continued pretraining. Directly overlaps with Best-of-N ExIt; our diagnostic contribution is the matched-budget tree-vs-BoN falsification, multi-branch hindsight dissociation, and equal-length `literal_excerpt` failure bound under a strictly frozen reader.
- **`Quiet-STaR` (`arXiv:2403.09629`) & `RLP` (`arXiv:2510.01265`):** Reward inline thoughts with future-token log-likelihood; neither studies strict background deletion (`[Z, L]`) against equal-length verbatim excerpts or multi-branch hindsight overfitting.
- **`AutoCompressors` (`arXiv:2305.14788`, Chevalier et al., 2023):** Compresses deleted context via unsupervised continuation log-likelihood into *continuous* summary vectors with a jointly adapted reader; `EXP-079`–`081` test the *discrete-text, frozen-reader* analog.
- **`MemAgent` (`arXiv:2507.02259`), `FoldGRPO` (`arXiv:2510.11967`), `PCRL` (`arXiv:2308.08758`), `ReSum` (`arXiv:2509.13313`):** Train discrete context deletion/folding via *downstream QA or agentic task verifiers*, rather than verifier-free multi-branch continuation log-likelihood.

### 2.3 What Would Promote Paper Candidate 2 Beyond a Short Diagnostic Paper

As of `e055e0d`, `EXP-079`–`081` are single-seed (`7901`, `8001`, `8101`) on frozen `Qwen/Qwen2.5-1.5B` — clean for a short negative/diagnostic workshop or findings paper, but not yet a full methods paper. Promoting it requires:

1. **3-seed confirmation** of `EXP-080` (`seed=8001` plus 2 fresh seeds) to report multi-seed CIs on ExIt amortization and `literal_excerpt` gaps.
2. **One structural-variable crossover sweep** (jointly adapting the reader `TRIP`/`AutoCompressors`-style, scaling the writer/reader to `7B`+, or moving to a multi-hop/zero-prefix-signal context regime) to map the exact boundary where learned discrete notes beat equal-length verbatim excerpts on paired net rescues.

---

## 3. Reusable Mining & Reproduction Playbook

### 3.1 Master Claim-to-Artifact Lookup Table

Every claim cited in Paper Candidates 1 and 2 is verified by `mine_research.py audit` against its exact committed JSON artifact and SHA-256 digest at `e055e0d`.

| Claim | Exp | Polarity | JSON Artifact | SHA-256 (first 16 hex / full pinned in `evidence.jsonl`) | `code_commit` | `artifact_commit` |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: |
| `CLM-082` | `EXP-044` | `supports` | `phase1_pilot/results/exp044_untruncated_and_structured_witness_summary.json` | `5cd2ba86055ec8ae` (`5cd2ba86055ec8aee6d41619757a107b30338f66f9b00fb5c57931727f5f630e`) | `dfb5cab` | `dfb5cab` |
| `CLM-094` | `EXP-053` | `supports` | `phase1_pilot/results/exp053_zerogpu_32b_paper1a_summary.json` | `e9ad0527103c893f` (`e9ad0527103c893f90b1c89f801a5c7780bb03d03f447ff1fb36d79e231b5797`) | `8f03bad` | `1113f26` |
| `CLM-106` | `EXP-060` | `methodological` | `phase1_pilot/results/exp060_reassessment.json` | `e5544f95d960592c` (`e5544f95d960592cfc5852e8ffa8970c6118e0e7b36cae5caf061c6c441615c0`) | `facbd9e` | `afd6925` |
| `CLM-107` | `EXP-060` | `supports` | `phase1_pilot/results/exp060_reassessment.json` | `e5544f95d960592c` | `facbd9e` | `afd6925` |
| `CLM-108` | `EXP-060` | `methodological` | `phase1_pilot/results/exp060_reassessment.json` | `e5544f95d960592c` | `facbd9e` | `afd6925` |
| `CLM-112` | `EXP-060` | `supports` | `phase1_pilot/results/exp060_reassessment.json` | `e5544f95d960592c` | `facbd9e` | `afd6925` |
| `CLM-115` | `EXP-060` | `inconclusive` | `phase1_pilot/results/exp060_reassessment.json` | `e5544f95d960592c` | `facbd9e` | `afd6925` |
| `CLM-121` | `EXP-062` | `falsifies` | `phase1_pilot/results/exp062_draft_routing.json` | `3ce87fcb00810254` (`3ce87fcb0081025447c6ad82e81e4e60c04032898c87e1175fe59fc155946c8d`) | `85b4833` | `1b119a9` |
| `CLM-122` | `EXP-062` | `supports` | `phase1_pilot/results/exp062_draft_routing.json` | `3ce87fcb00810254` | `85b4833` | `1b119a9` |
| `CLM-123` | `EXP-062` | `methodological` | `phase1_pilot/results/exp062_draft_routing.json` | `3ce87fcb00810254` | `85b4833` | `1b119a9` |
| `CLM-124` | `EXP-063` | `methodological` | `phase1_pilot/results/exp063_allocation.json` | `a6def63c4782a459` (`a6def63c4782a459a523edddb6e62cb2c55d2e5fa0c3f08686fedcd2fdc212c8`) | `89ad234` | `ca15c9c` |
| `CLM-125` | `EXP-063` | `supports` | `phase1_pilot/results/exp063_allocation.json` | `a6def63c4782a459` | `89ad234` | `ca15c9c` |
| `CLM-126` | `EXP-063` | `falsifies` | `phase1_pilot/results/exp063_allocation.json` | `a6def63c4782a459` | `89ad234` | `ca15c9c` |
| `CLM-130` | `EXP-065` | `supports` | `phase1_pilot/results/exp065_pairing.json` | `88ba8aa0954bf45c` (`88ba8aa0954bf45c207bb27e4024f8c1df82148c6a6f05494174f8aa7191c4f9`) | `1ef00fd` | `ea53860` |
| `CLM-132` | `EXP-066` | `supports` | `phase1_pilot/results/exp066_probes.json` | `75a25ee85297033c` (`75a25ee85297033ca9f97aebecf6f4fd07938d6a99f4fbb49717df4b28c6236d`) | `e455389` | `fac0846` |
| `CLM-141` | `EXP-068` | `falsifies` | `phase1_pilot/results/exp068_openings.json` | `503eecbaedefd11d` (`503eecbaedefd11d6f2325784ae9bb36b016eb57dccfb30a47e83d9d8cb72a86`) | `464b1fd` | `30fdce9` |
| `CLM-147` | `EXP-070` | `falsifies` | `phase1_pilot/results/exp070_margins.json` | `aa917e8de23d2eda` (`aa917e8de23d2eda08c603de75181abe9644a46327610a5c36b9eb754d285660`) | `a7a1abe` | `18a34cd` |
| `CLM-148` | `EXP-071` | `supports` | `phase1_pilot/results/exp071_fallback.json` | `36b3683ac96e887f` (`36b3683ac96e887fd881dd3dec215a09ca3efa60770b1227f53cf46b7646383b`) | `ea0e22c` | `54acdf7` |
| `CLM-149` | `EXP-071` | `falsifies` | `phase1_pilot/results/exp071_fallback.json` | `36b3683ac96e887f` | `ea0e22c` | `54acdf7` |
| `CLM-152` | `EXP-072` | `supports` | `phase1_pilot/results/exp072_intent.json` | `04d37efe8d88c6f3` (`04d37efe8d88c6f3173db24af7089f1ee57cb3364dfe0956e30c867208de4fa2`) | `d82088b` | `fcdbaac` |
| `CLM-153` | `EXP-072` | `supports` | `phase1_pilot/results/exp072_intent.json` | `04d37efe8d88c6f3` | `d82088b` | `fcdbaac` |
| `CLM-154` | `EXP-073` | `supports` | `phase1_pilot/results/exp073_transfer.json` | `10a045e15eaa67c1` (`10a045e15eaa67c1e7f1a6959260d87f7ba6e2973444d5ca222fd0c32173e98b`) | `761f78d` | `9f0f2a5` |
| `CLM-155` | `EXP-073` | `supports` | `phase1_pilot/results/exp073_transfer.json` | `10a045e15eaa67c1` | `761f78d` | `9f0f2a5` |
| `CLM-156` | `EXP-073` | `falsifies` | `phase1_pilot/results/exp073_transfer.json` | `10a045e15eaa67c1` | `761f78d` | `9f0f2a5` |
| `CLM-157` | `EXP-074` | `supports` | `phase1_pilot/results/exp074_window.json` | `2cfe8cfe42a57682` (`2cfe8cfe42a57682c4e3b9b16d1caaaea0fb493aae01cc6d3c9754f675c76e03`) | `71646c6` | `068f788` |
| `CLM-158` | `EXP-074` | `methodological` | `phase1_pilot/results/exp074_window.json` | `2cfe8cfe42a57682` | `71646c6` | `068f788` |
| `CLM-159` | `EXP-074` | `inconclusive` | `phase1_pilot/results/exp074_window.json` | `2cfe8cfe42a57682` | `71646c6` | `068f788` |
| `CLM-160` | `EXP-075` | `falsifies` | `phase1_pilot/results/exp075_papers.json` | `5d25e8a199750d71` (`5d25e8a199750d712a0636729060aaa6864bbf3404c960b893360b859c0d2717`) | `70f5b8f` | `f22eac1` |
| `CLM-161` | `EXP-075` | `falsifies` | `phase1_pilot/results/exp075_papers.json` | `5d25e8a199750d71` | `70f5b8f` | `f22eac1` |
| `CLM-162` | `EXP-075` | `inconclusive` | `phase1_pilot/results/exp075_papers.json` | `5d25e8a199750d71` | `70f5b8f` | `f22eac1` |
| `CLM-163` | `EXP-076` | `supports` | `phase1_pilot/results/exp076_motion.json` | `a0d2e0c62ea44c70` (`a0d2e0c62ea44c70fd6441a55ec0b6c811f3d64384f97fb8916ed8967d60d915`) | `30030ef` | `1858786` |
| `CLM-164` | `EXP-076` | `falsifies` | `phase1_pilot/results/exp076_motion.json` | `a0d2e0c62ea44c70` | `30030ef` | `1858786` |
| `CLM-165` | `EXP-076` | `falsifies` | `phase1_pilot/results/exp076_motion.json` | `a0d2e0c62ea44c70` | `30030ef` | `1858786` |
| `CLM-166` | `EXP-077` | `supports` | `phase1_pilot/results/exp077_readout.json` | `5876601994775f6b` (`5876601994775f6b3fef0f2feafe9da0250473fe10cd18e5865aba065881dc54`) | `f717558` | `6bbcddc` |
| `CLM-167` | `EXP-077` | `falsifies` | `phase1_pilot/results/exp077_readout.json` | `5876601994775f6b` | `f717558` | `6bbcddc` |
| `CLM-168` | `EXP-077` | `falsifies` | `phase1_pilot/results/exp077_readout.json` | `5876601994775f6b` | `f717558` | `6bbcddc` |
| `CLM-169` | `EXP-078` | `supports` | `phase1_pilot/results/exp078_motion_sense.json` | `889d7be6c7fb8d0c` (`889d7be6c7fb8d0c5ce99310a9cb7000b3553e774de40e895986732f82b58a47`) | `fa3ea19` | `6b74d2a` |
| `CLM-170` | `EXP-078` | `falsifies` | `phase1_pilot/results/exp078_motion_sense.json` | `889d7be6c7fb8d0c` | `fa3ea19` | `6b74d2a` |
| `CLM-171` | `EXP-078` | `falsifies` | `phase1_pilot/results/exp078_motion_sense.json` | `889d7be6c7fb8d0c` | `fa3ea19` | `6b74d2a` |
| `CLM-172` | `EXP-079` | `falsifies` | `phase1_pilot/results/exp079_stage1_qwen15b_s7901.json` | `26ed3bd46a2140c8` (`26ed3bd46a2140c86f93295c6c158582147a22bb1b7e5ae9f3d5e97e3f076124`) | `5619e0a` | `dc02da0` |
| `CLM-173` | `EXP-079` | `supports` | `phase1_pilot/results/exp079_stage1_qwen15b_s7901.json` | `26ed3bd46a2140c8` | `5619e0a` | `dc02da0` |
| `CLM-174` | `EXP-079` | `falsifies` | `phase1_pilot/results/exp079_stage1_qwen15b_s7901.json` | `26ed3bd46a2140c8` | `5619e0a` | `dc02da0` |
| `CLM-175` | `EXP-080` | `supports` | `phase1_pilot/results/exp080_stage2_qwen15b_s8001_state_tracking.json` | `1353bd94fd0eeee6` (`1353bd94fd0eeee6d790dac00b28b88c20be9fee55571f7350d6176987f37810`) | `2248b92` | `dd32f6f` |
| `CLM-176` | `EXP-080` | `supports` | `phase1_pilot/results/exp080_stage2_qwen15b_s8001_python_bg.json` | `a9b5b1fc0eac159a` (`a9b5b1fc0eac159a4eae16b2bd95040b474020c1d2b56c2ad5112ea2afed3b90`) | `f2ad714` | `dd32f6f` |
| `CLM-177` | `EXP-081` | `falsifies` | `phase1_pilot/results/exp081_stage1_qwen15b_s8101.json` | `1103697a4f413a2b` (`1103697a4f413a2b3fa82b6b20cdcef4903f35b0c5a944bfd5ed413f747bfb5f`) | `2248b92` | `dd32f6f` |
| `CLM-178` | `EXP-082` | `falsifies` | `phase1_pilot/results/exp082_unselected_delegation.json` | `b4760c24bddb595a` (`b4760c24bddb595a03482d1735a9de062cd859a474f57095ba27ceedd0f3f880`) | `2248b92` | `dd32f6f` |
| `CLM-179` | `EXP-082` | `supports` | `phase1_pilot/results/exp082_unselected_delegation.json` | `b4760c24bddb595a` | `2248b92` | `dd32f6f` |

### 3.2 `mine_research.py` Verification & Mining Commands

Always verify the ledger before citing any claim or drafting a table:

```bash
# 1. Full cryptographic & JSON-path verification of all 85 experiments and 179 claims
python3 phase1_pilot/scripts/mine_research.py audit

# 2. Hypothesis evidence matrix and compute totals
python3 phase1_pilot/scripts/mine_research.py summary

# 3. Query only active (non-superseded, non-withdrawn) claims for a given experiment or dead-end
python3 phase1_pilot/scripts/mine_research.py query --active-only --exp EXP-082
python3 phase1_pilot/scripts/mine_research.py query --active-only --dead-end DE-029
python3 phase1_pilot/scripts/mine_research.py query --active-only --rq RQ-04 --format json

# 4. Export active claims as LaTeX rows for manuscript tables
python3 phase1_pilot/scripts/mine_research.py query --active-only --exp EXP-080 --format latex

# 5. Re-render LEDGER_STATUS.md after adding new runs
python3 phase1_pilot/scripts/mine_research.py render-status
```

### 3.3 Exact Reproducible CLI Commands (`EXP-079`–`EXP-082`)

Every command below matches the live CLI arguments of `phase1_pilot/scripts/exp079_search_exit_notes.py` and `phase1_pilot/scripts/exp082_unselected_delegation.py` at `e055e0d`.

```bash
# EXP-079: Stage 1 flat Best-of-N vs. matched-budget tree search & single- vs. multi-branch hindsight
cd phase1_pilot && uv run --with transformers python scripts/exp079_search_exit_notes.py \
  --mode stage1 --domain both --model Qwen/Qwen2.5-1.5B --seed 7901 \
  --placement background_deleted --n-train 100 --n-eval 100 \
  --budget-tokens 256 --max-note-tokens 32 --tree-depth 2 --tree-branching 3 --tree-beam-width 2 \
  --temperature 0.8 --top-p 0.95 --device cuda \
  --output-json results/exp079_stage1_qwen15b_s7901.json

# EXP-080 (Domain 1: state_tracking): Exploratory Stage 2 BoN-Multi ExIt (shared-LoRA, frozen reader)
cd phase1_pilot && uv run --with transformers python scripts/exp079_search_exit_notes.py \
  --exp-id EXP-080 --mode stage2 --domain state_tracking --model Qwen/Qwen2.5-1.5B --seed 8001 \
  --search-method best_of_n --selection-objective multi_branch --multi-branch-agg sum \
  --placement background_deleted --filter-mode positive_margin --margin-threshold 0.0 \
  --use-lora --share-frozen-reader-base --lora-rank 16 --lora-alpha 32.0 \
  --rounds 2 --n-train 100 --n-eval 100 --budget-tokens 256 --max-note-tokens 32 \
  --temperature 0.8 --top-p 0.95 --lr 2e-5 --batch-size 4 --sft-epochs 1 --max-steps-per-round 20 \
  --device cuda --output-json results/exp080_stage2_qwen15b_s8001_state_tracking.json

# EXP-080 (Domain 2: python_bg): Exploratory Stage 2 BoN-Multi ExIt (post-DE-030 fix f2ad714f)
cd phase1_pilot && uv run --with transformers python scripts/exp079_search_exit_notes.py \
  --exp-id EXP-080 --mode stage2 --domain python_bg --model Qwen/Qwen2.5-1.5B --seed 8001 \
  --search-method best_of_n --selection-objective multi_branch --multi-branch-agg sum \
  --placement background_deleted --filter-mode positive_margin --margin-threshold 0.0 \
  --use-lora --share-frozen-reader-base --lora-rank 16 --lora-alpha 32.0 \
  --rounds 2 --n-train 100 --n-eval 100 --budget-tokens 256 --max-note-tokens 32 \
  --temperature 0.8 --top-p 0.95 --lr 2e-5 --batch-size 4 --sft-epochs 1 --max-steps-per-round 20 \
  --device cuda --output-json results/exp080_stage2_qwen15b_s8001_python_bg.json

# EXP-081: Stage 1 tight-compression (|Z|/|B|=0.122) 4-6-event state_tracking search ceiling
cd phase1_pilot && uv run --with transformers python scripts/exp079_search_exit_notes.py \
  --exp-id EXP-081 --mode stage1 --domain state_tracking --model Qwen/Qwen2.5-1.5B --seed 8101 \
  --placement background_deleted --search-method best_of_n --selection-objective multi_branch \
  --stage1-single-cell --state-min-events 4 --state-max-events 6 \
  --state-n-objects 2 --state-n-containers 4 --state-n-distractors 3 \
  --n-train 100 --n-eval 100 --budget-tokens 128 --max-note-tokens 16 \
  --temperature 0.8 --top-p 0.95 --device cuda \
  --output-json results/exp081_stage1_qwen15b_s8101.json

# EXP-082: Unselected natural-error math delegation across 3 readers (1.5B, 7B, Phi-4)
python3 phase1_pilot/scripts/exp082_unselected_delegation.py \
  --readers Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct microsoft/phi-4 \
  --backend vllm --max-new-tokens 512 --max-model-len 2048 --gpu-memory-utilization 0.85 \
  --output phase1_pilot/results/exp082_unselected_delegation.json
```

### 3.4 Pre-Deployment Proxy Audit Checklist (`DE-015`–`DE-030`)

Run these ten checks before shipping or claiming gains for any verifier, router, representation, or note-search procedure:

1. **Unselected denominator & zero leakage (`DE-015`):** Evaluate on the full untouched incoming stream with immutable item IDs; never filter evaluation items with ground truth or disclose gold values inside checker messages.
2. **Zero-information warning control against narrow `PASS` stamps (`DE-029`):** Whenever surfacing a partial verifier's `PASS` banner (arithmetic, syntax, visible tests), benchmark against both solo `solve_scratch` and a zero-information generic warning (`draft_warning`); explicitly state what the check did *not* verify.
3. **Headroom & distinct-action bound (`DE-025`):** Before running a comparison, count how many incoming items the rival policy actually changes; the absolute net binary gain cannot exceed the distinct-intervention rate.
4. **Equal-budget random lottery & secondary-risk curve (`DE-015`, `DE-017`):** Compare targeted routing against random allocation at equal reader budget and plot $\Delta\text{passes} - \lambda\,\Delta\text{hidden}$ across hidden-failure penalties $\lambda$.
5. **Fallback & tie-break attribution (`DE-022`, `DE-023`):** Log how often each rule defers to a tie-breaker or missing-vector fallback, and verify outcomes under a shared neutral tie-breaking order.
6. **Scale-only & unfitted-baseline controls (`DE-020`, `DE-021`, `DE-024`):** Compare any learned scorer against its unfitted equal-weight baseline, a single positive temperature/scale fit, and a shuffled correspondence control under the actual deployment rollout (not a one-step oracle continuation).
7. **Shortcut & causal-binding controls (`DE-016`, `DE-018`, `DE-019`):** Run query-blind / fixed-position / swapped-note shortcuts, verify configured caps actually bind before attributing behavior to a weight change, and declare every simulator prior.
8. **Matched-decoder & rival-remedy checks (`DE-026`, `DE-027`):** Do not judge a representation from a single linear readout; apply any nonlinear readout or target reweighting to *both* competing representations before claiming a gap closed.
9. **Matched-budget search & verbatim-copy baselines (`DE-028`):** Charge intermediate tree-search prefix calls to the total reader-call budget, score across multiple branches to prevent hindsight overfitting, and require discrete notes to beat an equal-length `literal_excerpt` on paired net rescues.
10. **Runtime & evaluation-mode parity (`DE-030`):** Keep writer SFT loops in `try/finally` that restore `eval()`, `use_cache`, and `zero_grad(set_to_none=True)`, verify frozen-reader weight checksums, and handle `transformers >= 5.x` `cache` vs. `past_key_values` kwargs explicitly.

---

## 4. Hazard Warnings for Future Mining

### 4.1 Do NOT Submit or Mine Headlines from the Four Legacy Drafts Archived in `papers/zenodo/`

All four legacy December 7 working drafts (plus `papers/zenodo/build_figures.py` and `papers/zenodo/README.md`) are archived under `papers/zenodo/`, leaving only the active flagship manuscript directly under `papers/`. They were drafted before `research/REASSESSMENT.md` (12 December 2026) and before Round 2 (`EXP-079`–`EXP-082`, 19 December 2026). They are kept **only to borrow verified components from** (for example, `paper1b`'s tag-echo and induction-head diagnostics) or for **optional Zenodo archival later** once reconciled with `research/REASSESSMENT.md`. Do **not** submit them to peer-reviewed venues as-is or mine their headline metrics without re-checking every claim via `mine_research.py query --active-only`:

- `papers/zenodo/paper1a_error_propagation/main.tex` (& `main.pdf`, `refs.bib`) — *"When Frozen Language Models Follow a Small Model's Arithmetic Mistake"*: predates `EXP-060` (`CLM-106`, `CLM-107`, `CLM-108`) and `EXP-082` (`CLM-178`, `CLM-179`); relies on privileged-filtered selected pairs (`CLM-096`, superseded) and invalid code-bucket tests (`CLM-090`, superseded).
- `papers/zenodo/paper1b_prepend_tag_echo/main.tex` (& `main.pdf`, `refs.bib`) — *"Moving Scratchpads Before the Prompt Eliminates Repeated-Prefix Tag Echo"*: predates `EXP-060` (`CLM-099`–`104`) and `EXP-079`–`081`; predates the `CLM-042` (skipped-thought FLOPs), `CLM-089` (full-FT drift), and `CLM-095` (first-literal binding shortcut) supersessions.
- `papers/zenodo/paper2a_docstring_bias_and_peer_prediction/main.tex` (& `main.pdf`, `refs.bib`) — *"Docstring Bias, Correlated Code Judges, and Adaptive Multi-Null Peer Prediction"*: predates `EXP-060` monitoring reassessment (`CLM-109`–`114`, `DE-017`) and `CLM-097` (`EXP-058`) supersession.
- `papers/zenodo/paper2b_live_grpo_partial_tests/main.tex` (& `main.pdf`, `refs.bib`) — *"Training Code Generators Under Partial Tests: Decomposing Judge Rewards and Spot-Audit Alarms"*: predates `EXP-060` delayed-feedback and oversight reassessment (`CLM-112`, `CLM-115`–`118`, `DE-017`–`018`) and `CLM-084` (`EXP-046`) supersession.

### 4.2 All Eight Superseded or Withdrawn Claims in `research/evidence.jsonl`

Never cite, quote, or resurrect any of these `8` retired claim IDs (out of `179` total; `171` active):

| Retired Claim | Exp | Date | Status | Replaced By | Reason Retired |
| :---: | :---: | :---: | :--- | :---: | :--- |
| **`CLM-002`** | `EXP-001` | `2026-11-23` | `withdrawn` | `CLM-004` | All `EXP-001` arms sat below the prompt-blind Regime 1 answer marginal (`DE-007`). |
| **`CLM-042`** | `EXP-020` | `2026-12-01` | `superseded` | `CLM-099` | Skipped-thought FLOPs omitted mandatory passes; corrected accounting breaks iso-FLOPs dominance. |
| **`CLM-084`** | `EXP-046` | `2026-12-09` | `superseded` | `CLM-117` | Configured weight cap never bound (`max w = 0.294`), so cap mechanism was not tested (`DE-018`). |
| **`CLM-089`** | `EXP-049` | `2026-12-09` | `superseded` | `CLM-102` | Full-FT on-policy vs. off-policy comparison used unequal example filters and budgets (`DE-016`). |
| **`CLM-090`** | `EXP-051` | `2026-12-09` | `superseded` | `CLM-108` | Visible-failure paired bucket counts were invalid (integer vs. character bug; `DE-015`). |
| **`CLM-095`** | `EXP-056` | `2026-12-10` | `superseded` | `CLM-104` | Original binding benchmark admitted a fixed-position first-literal shortcut (`DE-016`). |
| **`CLM-096`** | `EXP-059` | `2026-12-10` | `superseded` | `CLM-107` | `70B` selected-pair delegation gain was confounded by privileged filtering and subtotal leakage (`DE-015`). |
| **`CLM-097`** | `EXP-058` | `2026-12-11` | `superseded` | `CLM-111` | `2.6B` Thinking AUROC drop across depth conflated Battery A only with non-comparable denominators. |
