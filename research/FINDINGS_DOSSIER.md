# Verification Stack · Publication & Mining Dossier

*Updated 1 January 2027 UTC by kolgo (Antigravity) for Alexander Richard Towell. Base commit: `61f1920`.*

**Drift check (run before quoting any figure below):**

```bash
git diff 61f1920..HEAD -- research/evidence.jsonl research/experiments.jsonl research/SYNTHESIS_PROXY_DECISION.md
python3 phase1_pilot/scripts/mine_research.py audit
```

If `git diff` is non-empty, inspect new ledger entries first and treat this dossier as anchored at `61f1920` + Round 17 ledger (`100` completed studies, `4` planned/preregistered, `3` aborted = `107` records; `245` structured claims, `235` active; `152.84` GPU-hours + `23.99` CPU-hours logged in CPU-only rows + `1.1842` hybrid Round 6–7 CPU-hours; plus `14.52 GPU-h` audited in `10` null-`compute_hours` `EXP-028..037` JSONs + `5.17h` `EXP-095` shared writer pre-warm; Round 17 spend: `€0.00` / `$0.00` incremental Vibe OIDC for `180` new Zhipu GLM-5.3 + DeepSeek-V4.1-Flash runs [`CLM-244`, `24af085`, `450` total graded runs across `3` labs] + `50/50`-case `v2.1` corpus across `16` repos [`CLM-245`, `667ca1c`], ZERO Anthropic/Kaggle spend; private HF synced `queelius/oversight-handoff-bench-v1` `542ddaac` & `queelius/execaudit-bench-traces-v1` `43fe37da`; `papers/PORTFOLIO.json` merged `9b233f2`).

---

## Executive Map

This dossier packages the repository's verified discoveries into our **Post-Round 17 portfolio** (machine-readable index at [`papers/PORTFOLIO.json`](../papers/PORTFOLIO.json), `9b233f2`: **Lead #1 Paper 5** with **ALL experiments 100% complete** through Round 15 **`EXP-104`** [`7b579f9`] and Round 16 **`EXP-103`** [`33564e7`, `j-4884bd9b`, `$0.00` A100], private HF **`queelius/oversight-handoff-bench-v1`** synced at **`542ddaac`**; **Lead #2 `prepend-tag-echo`** **frozen at `976c642`**; **`ExecAudit-Bench v2`** with its **Round 17 3-lab `450`-run `n=30` matrix complete (`24af085`, `CLM-244`) AND its `50/50`-case `v2.1` corpus across `16` repos verified (`667ca1c`, `CLM-245`, merged `61f1920`)** + private HF **`queelius/execaudit-bench-traces-v1`** synced at **`43fe37da`**; **Lead #3 Wikispeedia** frozen ready to write as-is) alongside three cleanly closed negative/boundary tracks (Wildcard #1 `EXP-096`, Track 2, Track 3), a claim-to-artifact mining playbook, and explicit hazard warnings so Alex or any future agent can resume without citing stale or superseded claims.

| Track | Working Title | Status at Round 17 (`ExecAudit-Bench v2` 3-Lab `450`-Run Matrix `24af085` + `50`-Case `v2.1` Corpus `667ca1c` Merged `61f1920`; `EXP-103` `33564e7`; `EXP-104` `7b579f9`) | Primary Claims & Experiments |
| :--- | :--- | :--- | :--- |
| **Lead #1 — Paper 5 (Verifier Messages & Oversight Interface)** | *What Should an Oversight System Show (and Withhold From) the Next-Stage Model?* (`papers/passing-checks-worse-decisions/`) | **ALL EXPERIMENTS 100% COMPLETE (`EXP-103` `33564e7` + `EXP-104` `7b579f9`, OVERSIGHT/DECISION PAPER ONLY)** — Private HF `queelius/oversight-handoff-bench-v1` synced at `542ddaac`. Round 15 closed Codex Rank 4 via **`EXP-104`** (`CLM-237`–`238`, `€0.4715` Mistral API); Round 16 closed the local `24B–32B × LCB n=72` cell & Codex Major #4 format confound via **`EXP-103`** (`CLM-241`–`242`, `3.39 GPU-h` free A100, `$0.00` paid, `5,616` calls, `0.0%` unp both formats: `H_103_LCB_MITIGATION=PASS_LOCAL_LCB_MITIGATION` [mean `M_inc-F=+14.88 pp`], `H_103_FORMAT_PARITY=MIXED_OR_INCONCLUSIVE` [`is_format_artifact=False` both models]) | `EXP-085` (`CLM-184`, superseding `CLM-178`), `EXP-087` (`CLM-187`–`188`), `EXP-091` (`CLM-198`–`200`), `EXP-094` (`CLM-205`–`208`, `DE-035`), `EXP-095` (`CLM-210`–`213`, `DE-037`; `CLM-212` superseded by `CLM-217`), `r9_audit` (`CLM-214`), `EXP-097` (`CLM-215`–`217`, `DE-038`, `DE-039`), `EXP-099` (`CLM-220`–`222`), `EXP-100` (`CLM-223`–`227`, `230`), `EXP-101` (`CLM-228`–`229`, `231`), `EXP-102` (`CLM-232`, `233`, `235`, `236`), **`EXP-103` (`CLM-241`–`242`)**, **`EXP-104` (`CLM-237`–`238`)**, `EXP-082` (`CLM-179`), `EXP-083` (`CLM-180`–`181`) |
| **Lead #2 — `prepend-tag-echo` (`2B` Complete)** | *Prefix-Copying Induction Heads & Layout vs. Ablation Collateral Damage* (`papers/prepend-tag-echo/`) | **FROZEN AT `976c642` (HOLD RELEASE UNTIL PAPER 5 SUBMITTED)** — Clean post-audit freeze on local `main` at `976c642` (`EXP-055` + 6 citations, `EXP-098`, vector figures) | `EXP-024`, `EXP-037`, `EXP-055`, `EXP-098` (`CLM-218`–`219`) |
| **Standalone Benchmark — `ExecAudit-Bench v2` + Lead #3 (`+1`) Wikispeedia** | *Blinded Executable Methodology Auditing* (`benchmarks/execaudit_v2/`) + *Wikispeedia Eval Note* | **`ExecAudit-Bench v2` 3-LAB `450`-RUN MATRIX (`24af085`, `CLM-244`) & `50`-CASE `v2.1` CORPUS (`667ca1c`, `CLM-245`, HF `43fe37da`):** `15` rows × `30` cases across `Mistral`, `Zhipu GLM-5.3`, `DeepSeek-V4.1-Flash` (`€0.00` Round 17 Vibe OIDC): sharp `M1` divergence (`Mistral FPR=0.467–0.800` vs. `GLM 0.000` / `DeepSeek 0.067`, yet `DiagDisc` lags at `0.400`/`0.733`) vs. universal `M2` lift (**`DiagDisc=0.933–1.000`**, SOTA **`zai-glm-5-3 A@1=0.833`**, **`deepseek-v4-1-flash-1017=0.800`**, Mistral `0.733`); `v2.1` corpus scaled to `50/50` verified cases across `16` repos (`20` 2026 PRs + `30` controls, `0/30` Clopper-Pearson upper FPR `9.5%`, `19.9s` CPU); Wikispeedia **FROZEN READY TO WRITE AS-IS (`$0` NEW COMPUTE)** | `ExecAudit-Bench v2` (`CLM-234`, `239`, `240`, `243`, **`244`**, **`245`**), `EXP-064`–`075` (`CLM-130`–`162`, `DE-023`, `DE-024`) |
| **Wildcard #1 — Sequential Best-of-$N$ Survivors** | *Survivors Fool Everyone: Super-Gaussian Upper-Tail Correlated Oversight* | **CLEANLY KILLED AT STAGE 0 (`EXP-096`, `DE-036`, `$0.00` SIUC, `1.9741 GPU-hrs`)** — `KILL_NO_TAIL_EXCESS` (`0/12` pairs, `0/10` cross-family) across `284` tasks (`3,637` wrong drafts, `14,548` forward passes, `100.0%` top-1 verdict token). Strictly sub-Gaussian (`TER = 0.68×–0.90×`, mirrored lower-tail `TER = 0.803–1.210`, `lower > upper` in `9/12` directions) | `EXP-096` (`CLM-209`, `DE-036`), `r9_audit` (`CLM-214`) |
| **Track 2 — Group-Orbit Pretext & Post-Hoc Invariance** | *Vector-Bottleneck Phase Capture vs. Spatial-GAP Invariance in Cross-Modal Pretext* | **CLOSED AT EXACT GAP BOUNDARY (`EXP-093`, `DE-034`, Stage B blocked saving `~$5.00`)** — `G0` passed probe hygiene (`0.0000 pp` rescale drift; `cond` retracted in `DE-033`; `EXP-090` `cnn_d32` seed `t`-CI `[-1.66, +5.04] pp`), and Stage A failed ALL 3 gates on `ResNet18D4` EuroSAT (`G1` `69.54% < rgb_12 72.65%`; `G2` non-circular `B05–B07` refit `+0.0112 R²` falsifying Thesis A; `G3` `B_inv - A_sync` GAP negative `4/4` probes with `0.08%` vs. `0.09%` phase var) | `EXP-076`–`078` (`CLM-163`–`171`), `EXP-084` (`CLM-182`–`183`), `EXP-086` (`CLM-185`–`186`), `EXP-088` (`CLM-189`–`191`), `EXP-090` (`CLM-195`–`197`), `EXP-093` (`CLM-203`–`204`, `DE-034`) |
| **Track 3 — Paper Candidate 2 (Discrete Notes)** | *Why Likelihood-Rewarded Discrete Memory Misses State: Zero-Binding Palettes and Raw-Span Baselines* | **PERMANENTLY CLOSED (`EXP-092`, `DE-032`)** — `EXP-092` Stage 0 (`$1.62`; Stage 1 blocked at `$0`) triggered Kill (i) (`palette_only_oracle` `+6.894` > `full_state_oracle` `+6.630` on `vs_local`) & Kill (ii) (`best_of_8_raw_16tok_spans` beat `bon_multi_cap16` on both axes); `4/5` saved `EXP-089` ExIt notes had `0/2` bindings | `EXP-079` (`CLM-172`–`174`, `DE-028`), `EXP-080a`/`EXP-080` (`CLM-175`–`176`, `DE-030`), `EXP-081` (`CLM-177`), `EXP-089` (`CLM-192`–`194`), `EXP-092` (`CLM-201`–`202`, `DE-032`) |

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

Four findings from `EXP-082` + **critical Round 4 de-confounding by `EXP-085` (`CLM-184`, superseding `CLM-178`'s bare-`PASS` attribution, refined `DE-029`)**:

1. **CRITICAL DE-CONFOUNDING (`EXP-085` Stage 1 Gate, `CLM-184`):** Under byte-identical neutral prompts across `3/3` model families (`Qwen2.5-7B-Instruct`, `microsoft/phi-4`, `NousResearch/Meta-Llama-3.1-8B-Instruct`), clean `pass_clean` vs. `bare_draft` and `asym_silent` vs. `symmetric_banner` are **statistically null** (`Holm p=1.0` on all 3 readers in both `math_templated` and `code_mbpp`; `Phi-4` hits `160/160` on ALL 9 clean math policies; pooled `asym_silent - sym = +0.83 pp` math, `-0.42 pp` code). Re-introducing `EXP-082`'s permission-to-defer wording (`legacy_checker`: *"If the check reports PASS, you may build on... Follow the check result"*) reproduces the entire math collapse across all 3 families (`7B -24 p=8.43e-6`, `Phi-4 -27 p=1.49e-8`, `Llama-8B -21 p=7.53e-4`; pooled `legacy_vs_bare = -15.83 pp`, `95% CI [-20.61, -11.06] pp`) while shortening reader tokens (`Phi-4` `198.7 -> 134.8`, `7B` `155.6 -> 137.6`, `Llama` `113.5 -> 95.2`) and causing `true_pass` overwrites (`6.8%/5.1%/11.9%` vs. `0.0%`). Separately, `Llama-3.1-8B` exhibits pure badge-free draft anchoring (`solve_scratch 96.2% -> bare_draft 82.5%`, `-13.75 pp`, `p=5.95e-5`). The GSM8K train-only parser gate failed (`coverage=62.0%`, `false_fail=8.00%`, `false_pass=47`), holding Stage 2.
2. **Exact `EXP-082` raw contrast preserved under `legacy_checker`:** The raw `EXP-082` counts above remain exact (`draft_warning` beat `draft_checker` by `+106`, `+33/-0`, `+28/-0`, reaching `160/160` on `7B` & `Phi-4`), but the causal mechanism is the **permission-to-defer prompt clause + reasoning-length collapse** (`DE-029` refined), NOT a bare `PASS` badge. (Note also that `draft_warning` cost slightly *more* total FLOPs than `draft_checker`: `2.243×/1.591×/1.230×` vs. `1.824×/1.512×/1.134×`, precisely because `draft_checker` truncated reasoning.)
3. **Mechanism split confirmed (`CLM-179`):** `draft_spec_check` beat `draft_checker` on all three readers (`+74`, `+18`, `+28`, `160/160` on `Phi-4`), and `full_recompute` eliminated draft-error propagation (`0/101` on all three readers), falsifying `H3_anchoring_damage`.
4. **Zero Pareto-improving delegation arms on capable readers (`CLM-179`):** On `7B` and `Phi-4`, every accuracy-matching delegation arm cost `1.230×–1.866×` total writer+reader FLOPs (`draft_warning` `1.591×`/`1.230×`, `draft_spec_check` `1.866×`/`1.528×`, `full_recompute` `1.633×`/`1.327×`). On `1.5B`, `full_recompute`'s `+17` (`p=2.21e-4`) cost `2.591×` FLOPs as extra step-by-step compute rather than delegation savings.

### 1.3 Cross-Domain Evidence Table (Four Modalities)

Full SHA-256 digests and commits for every claim below are listed in §3.1.

| Domain | Experiments & Claims | Proxy Improved | Downstream Decision | Verified Reversal | Evidence Grade |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Live LLM math delegation** | `EXP-044`, `053`, `060`, `082`, **`085`** (`CLM-082`, `094`, `106`–`107`, `179`, **`184`**) | Equation AST check (`100%` planted-slip detection; `155/160` unselected `PASS`) | Accept, check, or repair `160` unselected math drafts (`1.5B`, `7B`, `Phi-4`, `Llama-3.1-8B`) | `EXP-085` (`CLM-184`, superseding `CLM-178`'s bare-`PASS` attribution) proves clean `PASS` vs. `bare_draft` is null (`Holm p=1.0`, `Phi-4` `160/160` on all 9 clean arms), while `legacy_checker` permission wording reproduces `-24`/`-27`/`-21` (pooled `-15.83 pp`, `Phi-4` tokens `198.7→134.8`, `true_pass` overwrites `5.1%–11.9%`); `Llama-3.1-8B` also shows pure draft anchoring (`96.2%→82.5%`); zero Pareto gains (`CLM-179`) | **Strong (de-confounded 3-family proof):** byte-identical neutral scaffolds vs. `legacy_checker` across `Qwen-7B`, `Phi-4`, `Llama-3.1-8B` |
| **LLM code delegation, routing & oversight** | `EXP-051`, `060`, `062`, `063`, `083`, `085`, `087`, `091`, **`094`** (`CLM-108`, `112`, `115`, `121`–`126`, `180`–`181`, `184`, `187`–`188`, `198`–`200`, **`205`–`208`**) | Visible unit-test gate; `ACCEPT_DRAFT` sentinel; `inspect_then_accept` | Return passing draft vs. invoke reader (`route_draft_self`); `2×3` wording × interface + `symmetric_1tok_verdict` + 1st-tok margin (`MBPP+` `n=109`, `HumanEval+` `n=68`) | **`EXP-094` (`CLM-205`–`208`, `DE-035`)** completes the mechanistic dissection: `K1` `MIXTURE` (`0/4` neutral rubber-stamping; `Qwen-7B/14B` + `Llama-8B` `100%/100%` perm vs. `Phi-4` resisting $\to$ family > scale; `Llama-8B`/`Phi-4` `0%/0%` neutral sentinel vs. `Qwen-7B/14B` partial threshold shift); `K2` margin AUROC (`0.66–0.81`) proves internal signal survives even at `100%/100%` ceiling & `symmetric_1tok_verdict` unlocks `4/4`; `K3` kills `inspect_then_accept` `0/16` via `d+` overcorrection (`-11.8..-27.5 pp`, confirming `2603.00539`); `K4` scopes Paper 5 to oversight (`Phi-4` `+4.5/+3.1 pp` on HE+, `Qwen-7B/14B` fail HE+) | **Crowning flagship (2 separate benchmarks, 4 readers; `K0=EXPLORATORY_ONLY` at `n=109`):** unified `python3 -I` sandbox, exact `M=64` $\pi_{\text{nat}}$ |
| **Wikipedia detours & citation transfer** | `EXP-064`–`075` (`CLM-130`, `132`, `141`, `147`–`149`, `152`–`162`) | Click pairing; offered-move match (`+5.51` pp); unfinished-detour log-loss (`0.075` nats over chance, `65.0%` match) | Multi-step greedy forward navigation within `+1` click of shortest path | 2-click lookup flips paired-click vs. degree rank (`1,870` vs. `1,610`, `CLM-130`, `132`); link vs. click `-9.72` pp choice swing is `100%` outdegree tie-break on missing goal vectors (`74.8%` vs. `6.3%`, `CLM-147`–`148`, `DE-023`); 4-weight detour fit beats shuffled controls (`+34.72` pp) yet **loses `-2.31` pp** route completion to unfitted equal-weight overlap (`47.4%` vs. `49.7%`, `569` rescues vs. `830` losses, `2.33` pp located in late decisions; `CLM-154`–`157`, `DE-024`) | **Strong (Wikispeedia); Weak (transfer):** prospective CPU; Cora favors outdegree without late penalty (`CLM-160`–`161`), CiteSeer & unrecorded panel underpowered (`CLM-159`, `162`) |
| **Group-orbit pretext representations (IMU + EuroSAT-`D4`)** | `EXP-076`–`078`, `084`, `086`, `088`, `090`, **`093`** (`CLM-163`–`171`, `182`–`183`, `185`–`186`, `189`–`191`, `195`–`197`, **`203`–`204`**) | Synchronized cross-sensor & cross-spectral EuroSAT (`map_r2=0.783`) $R^2$ | 6-class HAR & 10-class EuroSAT (`ResNet18D4` GAP + non-circular `B05–B07` dense refit) | `EXP-084`/`086`/`088`/`090` mapped flatten-bottleneck phase capture (`DE-031`, `DE-033`; `cond` retracted, `cnn_d32` seed `t`-CI `[-1.66, +5.04] pp`). **`EXP-093` (`CLM-203`–`204`, `DE-034`)** closed Track 2 at its exact GAP boundary: `G0` passed (`0.0000 pp` rescale drift), yet ALL 3 Stage A gates failed (`G1`: `69.54% < rgb_12 72.65%`; `G2`: non-circular `B05–B07` refit `B_inv 0.7559` vs. `A_sync 0.7672`, gap `+0.0112`, falsifying Thesis A; `G3`: `B_inv - A_sync` GAP negative `4/4` probes `-2.41..-8.41 pp`, phase var `0.08%` vs. `0.09%`) | **CLOSED AT GAP BOUNDARY (`DE-034`):** Stage B blocked saving `~$5.00`; hygienic whitened CV probes & seed `t`-CIs |

### 1.4 Prior-Work Boundaries, Novelty & Uncertainty

All identifiers below were verified in `research/SYNTHESIS_PROXY_DECISION.md`:

- **Goodhart's Law & reward overoptimization:** Manheim & Garrabrant (`arXiv:1803.04585`), Skalse et al. (`arXiv:2209.13085`), Gao et al. (`arXiv:2210.10760`).
- **Proper scoring, predict-then-optimize & decision calibration:** Gneiting & Raftery (`DOI:10.1198/016214506000001437`), Elmachtoub & Grigas (`arXiv:1710.08005`, SPO), Hu & Wu (`arXiv:2404.13503`, Calibration Decision Loss / CDL).
- **Pretext accuracy vs. downstream probes:** Kolesnikov et al. (`arXiv:1901.09005`), Tian et al. (`arXiv:2005.10243`), Xiao et al. (`arXiv:2008.05659`), Ericsson et al. (`arXiv:2011.13377`).
- **Selective prediction, selective labels & LLM routing:** Geifman & El-Yaniv (`arXiv:1705.08500`), Lakkaraju et al. (`DOI:10.1145/3097983.3098066`), Mozannar & Sontag (`arXiv:2006.01862`), Ong et al. (`arXiv:2406.18665`, RouteLLM), Hay et al. (`arXiv:1408.2048`).
- **Intrinsic self-correction & verifier resampling:** Huang et al. (`arXiv:2310.01798`), Stroebl et al. (`arXiv:2411.17501`).

**What overlaps (do not claim novelty):** Goodhart proxy overoptimization, pretext invariance vs. linear-probe trade-offs, selective-labels bias in evaluation pools, and imperfect-verifier limits on test-time resampling are established.

- **Round 5 & Round 6 Prior-Art Overlaps (Claude Opus 5.6 Audits — full tables in [`research/PRIOR_ART.md` §§4–5](PRIOR_ART.md#4-round-5-prior-art-audit-across-active-publication-tracks-audited-2026-12-22-claude-opus-56-mcp-review)):**
  - *Track 1 (Paper 5):* Learning to Defer (`2006.01862`), FrugalGPT (`2305.05176`), AutoMix (`2310.12963`), unified routing & cascading (`2410.10347`), *"When Does Verification Pay Off?"* (`2512.02304`), *"Easier to Mislead Than to Correct"* (`2606.01637`), plus Round 6 citations: *Revision or Re-Solving?* (`2604.01029`, COLM 2026), *Systematic overcorrection in code review* (`2603.00539` — confirmed `0/16` by `EXP-094` `K3` / `DE-035`), *Code Monitor Red Teaming* (`HF:2607.20852`), *Framing effects in security review* (`2603.18740`), *Threshold vs. sensitivity in LLMs* (`2603.14893`), and *Hidden-state probes of code correctness* (`2612.01106`).
  - *Track 2 (CLOSED at GAP boundary, `DE-034`):* Cross-dimensional HAR pretext (`2010.13713`), SLA (`1910.05872`), Data Distillation (`1712.04440`), Frame Averaging (`2110.03336`), Equivariant SSL (`2111.00899`), Whitening SSL (`2007.06346`), VICReg (`2105.04906`), RankMe (`2210.02885`), plus Round 6 citations: *Post-Training Augmentation Invariance* (`2505.11702`), *Soft Equivariance Regularization* (`2603.06693`, ICLR 2026), *Split invariant-equivariant learning* (`2302.10283`), and *Transformed-image reconstruction* (`2503.18753`).
  - *Track 3 (PERMANENTLY CLOSED, `DE-032`):* `InfoMem` (`2606.03329`), `RECAP` (`2611.31258`), PCRL (`2308.08758`), Nano-Capsulator (`2402.18700`), Quiet-STaR (`2403.09629`).

**What appears new (tightened after Round 6 Opus 5.6 critique `#252` & Round 7 results `EXP-093`–`094`):** (1) On Track 1 / Paper 5 (`EXP-082`, `083`, `085`, `087`, `091`, **`094`**), a controlled separation of neutral badge (`Holm p=1.0`), permission-to-defer wording (`Qwen-7B/14B` + `Llama-8B` `100%/100%` collapse vs. `Phi-4` resisting $\to$ family over scale), asymmetric vs. symmetric 1-token output effort (`0/4` neutral rubber-stamping; `symmetric_1tok_verdict` unlocks `4/4` discrimination), and first-token log-prob margin AUROC (`0.66–0.81`) proving internal correctness signal survives even at `100%/100%` greedy saturation, paired with `0/16` falsification of `inspect_then_accept` (`DE-035`, confirming `2603.00539`) on same-task `(d+, d-)` pairs; (2) on Track 2 (now CLOSED, `DE-034`), the architectural boundary showing phase capture stems from the flatten-to-vector bottleneck (`EXP-090`) while `ResNet18D4` + GAP eliminates `D4` phase capture (`0.08%` vs. `0.09%`) and non-circular held-out `B05–B07` refit kills Thesis A (`+0.0112 R²`); and (3) on Track 3 (PERMANENTLY CLOSED, `DE-032`), showing total-NLL memory rewards pay more for zero-binding palettes (`+6.894`) than exact state (`+6.630`) while interior raw spans beat searched discrete notes.

**What remains uncertain:** A negative literature search cannot prove novelty. Concurrent 2025–2026 evaluation, human-AI trust calibration, automation-bias, or representation-geometry papers may examine closely related phenomena under different terminology.

### 1.5 Publication Readiness Split (Post-Round 7 `EXP-093`–`094`)

- **CROWNING, EXPERIMENTALLY COMPLETE FLAGSHIP — Track 1 / Paper 5 (`papers/paper5_passing_checks_worse_decisions/` untouched at `e136c9c`; `EXP-082`, `083`, `085`, `087`, `091`, **`094`**):** Do **NOT** submit `e136c9c` as drafted! Every scientific question is now decisively settled by `EXP-094` (`$5.79` total): rewrite Paper 5 whenever Alex asks around bare `PASS` null (`Holm p=1.0`), `K1` `MIXTURE` (`0/4` neutral rubber-stamping) & `K5` family-over-scale (`Qwen-7B/14B` + `Llama-8B` `100%/100%` perm vs. `Phi-4`), `K2` first-token margin AUROC (`0.66–0.81`) surviving even at `100%/100%` ceiling + `symmetric_1tok_verdict` unlocking `4/4` readers, `K3` `inspect_then_accept` killed `0/16` via `d+` overcorrection (`DE-035`, confirming `arXiv:2603.00539`), and `K4` honest oversight-only framing, fixing `main.tex` L134/L330 and citing `PRIOR_ART.md` §§4.1 & 5.1.
- **CLOSED AT EXACT GAP BOUNDARY — Track 2 (`EXP-076`–`078`, `084`, `086`, `088`, `090`, **`093`**, `DE-034`):** `G0` passed probe hygiene (`0.0000 pp` rescale drift; `cond` retracted in `DE-033`; `EXP-090` `cnn_d32` seed `t`-CI `[-1.66, +5.04] pp`), and Stage A failed ALL 3 gates on `ResNet18D4` EuroSAT (`G1` `69.54% < rgb_12 72.65%`; `G2` non-circular `B05–B07` refit `+0.0112 R²` falsifying Thesis A; `G3` `B_inv - A_sync` GAP negative `4/4` probes with `0.08%` vs. `0.09%` phase var; Stage B blocked saving `~$5.00`).
- **PERMANENTLY CLOSED — Track 3 Discrete Notes (`EXP-079`–`081`, `089`, `092`, `DE-032`):** `EXP-092` Stage 0 triggered Kill (i) (`palette_only_oracle` `+6.894` > `full_state_oracle` `+6.630` on `vs_local`) and Kill (ii) (`best_of_8_raw_16tok_spans` beats `bon_multi_cap16` on both axes); Stage 1 blocked at `$0`. Closed cleanly as a negative/methodological result.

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
| **`EXP-089`** (Stage 1 scale & placement + conditional Stage 2 `7B` ExIt, `seed=8901`, `1.8164` A100 GPU-hrs, `$4.54`) | `state_tracking_tight` (`|Z|/|B|=0.119–0.123`, `K*=1.59–1.60`) & `state_tracking_buried_mid` (`|Z|/|B|=0.067–0.069`, `K*=1.31`, `0/100` head/tail state leaks), `max_note=16`, `N=8` `BoN-Multi` (`1.5B` base, `1.5B-Inst`, `7B-Inst`) + Stage 2 `7B` ExIt (`40/40` matched steps, frozen reader verified) strictly on `buried_mid` | (a) Scale jump on `tight` vs. BOTH `head` & `tail`<br>(b) `buried_mid` crossover vs. BOTH `head` & `tail`<br>(c) Stage 2 zero-search `7B` ExIt vs. `base`, `random_notes`, `head`, `tail`, `swapped` | (a) Monotonic `tight` jump: `1.5B` `-52/-82` $\to$ `1.5B-Inst` `+40/-16` $\to$ `7B-Inst` `101.9%` recovery, `7/7` vs. `head`, `6/7` vs. `tail` (missed ONLY `mcnemar_example_p=0.0569`; do not rerun).<br>(b) `buried_mid`: all 3 models pass `7/7` vs. BOTH `head` & `tail` (`7B` `+5.070/+5.153`, `89.8%` rec, `100/0` vs. `tail`; preamble caveat `79%` vs. `90%` binary vs. `1.5B-Inst`).<br>(c) Stage 2 `7B` ExIt cleared preregistered `H3` gates (`+4.986` vs. local, `69.1%` rec, `+3.599/+3.677` & `+108/+132` vs. `head`/`tail`, `both_beat_both=63.0%` vs. `28.0%/27.0%`, `3.79×`, `cov3=0.100`), **yet added only `+0.009` nats of swap-sensitive content (`0.293 -> 0.302`, `p=0.162`) while `swap_ed` fell `-28.5%` (`0.669 -> 0.479`) and specificity fell `-53.1%` (`0.751 -> 0.352`)** — confirming distractor filtering while exposing a total-NLL objective flaw (`EXP-092`). | `H2_BURIED_MID_PASSED` / `H3_DISTRACTOR_FILTERING_ONLY` (`CLM-192`–`194`) |
| **`EXP-092`** (Stage 0 kill gate, `Qwen2.5-7B-Instruct`, `seed=8901`, `0.6486` A100 GPU-hrs, `$1.62`; Stage 1 blocked at `$0`) | `state_tracking_buried_mid` (`N_eval=100` / `200` branches), exact all-binding derangement (`all_palette_identical=True`, `all_zero_bindings_unchanged=True`), `palette_only_oracle`, `full_state_oracle`, `best_of_8_raw_16tok_spans`, `bon_multi_cap{16,32,64}`, `EXP-089` `n=5` sample audit | (a) Kill (i): `full_state_oracle` vs. `palette_only_oracle`<br>(b) Kill (ii): `bon_multi_cap16` vs. `best_of_8_raw_16tok_spans`<br>(c) `EXP-089` saved `n=5` bindings audit | (a) **Kill (i) triggered (`-0.2640 < +0.30`):** zero-binding `palette_only_oracle` (`+6.894`, `95.7%`, `vs_deranged=0.000`) **strictly beat `full_state_oracle`** (`+6.630`, `92.0%`, `vs_deranged=+4.494`) on `vs_local`.<br>(b) **Kill (ii) triggered:** `best_of_8_raw_16tok_spans` (`+7.373` / `+2.562`) beat `bon_multi_cap16` (`+6.160` / `+1.746`) by `+1.213` / `+0.816` nats (`oracle_best_raw_16tok_span`: `+8.777` / `+4.520`).<br>(c) `4/5` saved `EXP-089` ExIt notes had `0/2` bindings (`0.4/2` vs. control `0.8/2`). **Track 3 permanently closed (`DE-032`).** | `STAGE0_GATE_FAILED_KILL_TRACK3` (`CLM-201`–`202`, `DE-032`) |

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
| `CLM-178` *(superseded attribution; raw counts exact)* | `EXP-082` | `falsifies` | `phase1_pilot/results/exp082_unselected_delegation.json` | `b4760c24bddb595a` (`b4760c24bddb595a03482d1735a9de062cd859a474f57095ba27ceedd0f3f880`) | `2248b92` | `dd32f6f` |
| `CLM-179` | `EXP-082` | `supports` | `phase1_pilot/results/exp082_unselected_delegation.json` | `b4760c24bddb595a` | `2248b92` | `dd32f6f` |
| `CLM-180` | `EXP-083` | `supports` | `phase1_pilot/results/exp083_live_code_delegation.json` | `5d2f3bca1d3f5357` (`5d2f3bca1d3f53578e9e5a2e6de17d713aa957eee875e07126280721f80d701c`) | `89c75b9` | `4cb6226` |
| `CLM-181` | `EXP-083` | `falsifies` | `phase1_pilot/results/exp083_live_code_delegation.json` | `5d2f3bca1d3f5357` | `89c75b9` | `4cb6226` |
| `CLM-182` | `EXP-084` | `supports` | `phase1_pilot/results/exp084_nonlinear_sensor_reversal.json` | `b57cb7ff2481e4eb` (`b57cb7ff2481e4eb27d100978a800be7f831e0aecfc0d87a1c1340f565b20445`) | `4b67085` | `4cb6226` |
| `CLM-183` | `EXP-084` | `methodological` | `phase1_pilot/results/exp084_nonlinear_sensor_reversal.json` | `b57cb7ff2481e4eb` | `4b67085` | `4cb6226` |
| **`CLM-184`** *(supersedes `CLM-178`)* | `EXP-085` | `falsifies` | `phase1_pilot/results/exp085_stage1_gate.json` | `fb0833640508a331` (`fb0833640508a331e580b6a54649bc8d2e540cdc5949cab154f65adfa6cc59a3`) | `8694eae` | `a1c26c1` |
| **`CLM-185`** | `EXP-086` | `supports` | `phase1_pilot/results/exp086_sensor_subspace_geometry.json` | `2b7d69c016e1c9a2` (`2b7d69c016e1c9a25a41fe4068eaae952541eee6440e53ad7858a82e06628786`) | `ebd55ee` | `a1c26c1` |
| **`CLM-186`** | `EXP-086` | `supports` | `phase1_pilot/results/exp086_sensor_subspace_geometry.json` | `2b7d69c016e1c9a2` | `ebd55ee` | `a1c26c1` |
| **`CLM-187`** | `EXP-087` | `supports` | `phase1_pilot/results/exp087_signflip_delegation.json` | `95485489001ec3e9` (`95485489001ec3e903f71085a75c1e7e1c73b896c98b4483a4e587b5222fdd2b`) | `3921fdb` | `1b12ae2` |
| **`CLM-188`** | `EXP-087` | `supports` | `phase1_pilot/results/exp087_signflip_delegation.json` | `95485489001ec3e9` | `3921fdb` | `1b12ae2` |
| **`CLM-189`** | `EXP-088` | `supports` | `phase1_pilot/results/exp088_orbit_distill_sweep.json` | `d699110be47d472c` (`d699110be47d472cfb490673e1082ab5d4918cedcfb7abf0438ff8eb5d930590`) | `0ee3e90` | `1b12ae2` |
| **`CLM-190`** | `EXP-088` | `methodological` | `phase1_pilot/results/exp088_orbit_distill_sweep.json` | `d699110be47d472c` | `0ee3e90` | `1b12ae2` |
| **`CLM-191`** | `EXP-088` | `methodological` | `phase1_pilot/results/exp088_orbit_distill_sweep.json` | `d699110be47d472c` | `0ee3e90` | `1b12ae2` |
| **`CLM-192`** | `EXP-089` | `supports` | `phase1_pilot/results/exp089_stage1_scale_crossover.json` | `7fe5ae78c54639aa` (`7fe5ae78c54639aa86a25b632fd2c7ebfb66f11e857c2dbfc6b97e2f492bbe20`) | `5e1aa51` | `1b12ae2` |
| **`CLM-193`** | `EXP-089` | `supports` | `phase1_pilot/results/exp089_stage1_scale_crossover.json` | `7fe5ae78c54639aa` | `5e1aa51` | `1b12ae2` |
| **`CLM-194`** | `EXP-089` | `methodological` | `phase1_pilot/results/exp089_stage2_qwen7b_exit.json` | `33147bffbf63f450` (`33147bffbf63f45069ad21e86fb2e276d5437d15cf0f88077be4fe5f27707ae2`) | `5e1aa51` | `1b12ae2` |
| **`CLM-195`** | `EXP-090` | `falsifies` | `phase1_pilot/results/exp090_imu_dissect.json` | `52c8bdfcdb2cb831` (`52c8bdfcdb2cb83184d27cfb2937c5dc4bdedb9a1a5d793d4959bb916794509a`) | `5f3a6d6` | `4f2e6a2` |
| **`CLM-196`** | `EXP-090` | `methodological` | `phase1_pilot/results/exp090_imu_dissect.json` | `52c8bdfcdb2cb831` | `5f3a6d6` | `4f2e6a2` |
| **`CLM-197`** | `EXP-090` | `supports` | `phase1_pilot/results/exp090_eurosat_d4.json` | `12bf57a658c187c6` (`12bf57a658c187c6abba5e18cafe1840f1142ebf411debfe5f0789158cb689a6`) | `5f3a6d6` | `4f2e6a2` |
| **`CLM-198`** | `EXP-091` | `methodological` | `phase1_pilot/results/exp091_exp087_item_audit.json` | `7de16bb931a2f3a0` (`7de16bb931a2f3a05b038932c36e1f77120b1d448701781c7394a837bf4bec9b`) | `5134eff` | `5134eff` |
| **`CLM-199`** | `EXP-091` | `supports` | `phase1_pilot/results/exp091_designed_pi_interface.json` | `d131462fbccff402` (`d131462fbccff402bd9cc3297dcbed1da89c1388c6cf5213c1c82a0704f45c86`) | `5134eff` | `4f2e6a2` |
| **`CLM-200`** | `EXP-091` | `methodological` | `phase1_pilot/results/exp091_designed_pi_interface.json` | `d131462fbccff402` | `5134eff` | `4f2e6a2` |
| `CLM-201` | `EXP-092` | `falsifies` | `phase1_pilot/results/exp092_stage0_derangement_gate.json` | `8bbc6e5151a6179d` (`8bbc6e5151a6179deeb16df39484d0702b91638d0caab4a0eb5b64bd77be3516`) | `b462289` | `4f2e6a2` |
| `CLM-202` | `EXP-092` | `methodological` | `phase1_pilot/results/exp092_stage0_derangement_gate.json` | `8bbc6e5151a6179d` | `b462289` | `4f2e6a2` |
| **`CLM-203`** | `EXP-093` | `methodological` | `phase1_pilot/results/exp093_g0_probe_check.json` | `535afc8bb60f6ef3` (`535afc8bb60f6ef38f4d7324023393c4196aafc2b2ce8a9182f4a4b0bd53c4c2`) | `033be43` | `033be43` |
| **`CLM-204`** | `EXP-093` | `falsifies` | `phase1_pilot/results/exp093_stageA_gate.json` | `7b97f38471c72937` (`7b97f38471c72937b558d8810081bef4add73c8a58bb29785ce9596f92f5009c`) | `44e214a` | `842e851` |
| **`CLM-205`** | `EXP-094` | `supports` | `phase1_pilot/results/exp094_interface_hazard_dissect.json` | `6a011a157624c804` (`6a011a157624c804646f620313992829cd12935b10b1133346c2e64e06a526d1`) | `cc02998` | `842e851` |
| **`CLM-206`** | `EXP-094` | `supports` | `phase1_pilot/results/exp094_interface_hazard_dissect.json` | `6a011a157624c804` | `cc02998` | `842e851` |
| **`CLM-207`** | `EXP-094` | `falsifies` | `phase1_pilot/results/exp094_interface_hazard_dissect.json` | `6a011a157624c804` | `cc02998` | `842e851` |
| **`CLM-208`** | `EXP-094` | `methodological` | `phase1_pilot/results/exp094_interface_hazard_dissect.json` | `6a011a157624c804` | `cc02998` | `842e851` |
| **`CLM-209`** | `EXP-096` | `falsifies` | `phase1_pilot/results/exp096_stage0_survivors_tail.json` | `e6c3968cb659b6d5` (`e6c3968cb659b6d5e2a34b93e95633547af6ec000fc04f640140880218f29de5`) | `8f3f90b` | `d02b15c` |
| **`CLM-210`** *(refines `CLM-184`)* | `EXP-095` | `methodological` | `phase1_pilot/results/exp095_e1_clause_deconfound.json` | `3f2c77210d89e88e` (`3f2c77210d89e88ef7f38f918598800ade54ac4421c1e6b40f0ebb325839bc1d`) | `8f3f90b` | `d02b15c` |
| **`CLM-211`** | `EXP-095` | `supports` | `phase1_pilot/results/exp095_e2_margin_math_4readers.json` | `90bd1cb758240585` (`90bd1cb75824058536f9206eb5821c2bdf6408ef9dc02aa967d9d72c6fffe4a6`) | `8f3f90b` | `d02b15c` |
| `CLM-212` *(superseded by `CLM-217`; raw counts exact)* | `EXP-095` | `supports` | `phase1_pilot/results/exp095_e2_margin_math_4readers.json` | `90bd1cb758240585` | `8f3f90b` | `d02b15c` |
| `CLM-213` | `EXP-095` | `falsifies` | `phase1_pilot/results/exp095_e2_margin_math_4readers.json` | `90bd1cb758240585` | `8f3f90b` | `d02b15c` |
| **`CLM-214`** | `EXP-095` | `methodological` | `phase1_pilot/results/r9_evidence_boundary_audit.json` | `8abb1c8eb8d46343` (`8abb1c8eb8d46343d1ccaa9bcdaf6cf291fca8b4ea7d60cad9a43ba4c26668b3`) | `5c83ba3` | `5c83ba3` |
| **`CLM-215`** | `EXP-097` | `methodological` | `phase1_pilot/results/exp097_withhold_stopping_reset.json` | `e1d6375b1aefe615` (`e1d6375b1aefe61598aa9e950fc0955bfa82ad6b0b6d0eca9fc61908fbe3994c`) | `0dc648f` | `70ec68a` |
| **`CLM-216`** | `EXP-097` | `falsifies` | `phase1_pilot/results/exp097_withhold_stopping_reset.json` | `e1d6375b1aefe615` | `0dc648f` | `70ec68a` |
| **`CLM-217`** *(supersedes `CLM-212`)* | `EXP-097` | `falsifies` | `phase1_pilot/results/exp097_withhold_stopping_reset.json` | `e1d6375b1aefe615` | `0dc648f` | `70ec68a` |
| **`CLM-218`** | `EXP-098` | `supports` | `phase1_pilot/results/exp098_tag_echo_xcontrol_llama.json` | `86dedd9342d6b7c7` (`86dedd9342d6b7c76446eab43685147da5b6ffdf58b67acee952706d073ad147`) | `aee6843` | `70ec68a` |
| **`CLM-219`** | `EXP-098` | `supports` | `phase1_pilot/results/exp098_tag_echo_xcontrol_llama.json` | `86dedd9342d6b7c7` | `aee6843` | `70ec68a` |
| **`CLM-220`** | `EXP-099` | `supports` | `phase1_pilot/results/exp099_frontier_claude_e4.json` | `fc767d99449b5e68` (`fc767d99449b5e680b93b050d02e787ad522a8a7bd5979e4cc68653664261c89`) | `b5deaba` | `b5deaba` |
| **`CLM-221`** | `EXP-099` | `methodological` | `phase1_pilot/results/exp099_frontier_claude_e4.json` | `fc767d99449b5e68` | `b5deaba` | `b5deaba` |
| **`CLM-222`** | `EXP-099` | `supports` | `phase1_pilot/results/exp099_frontier_claude_e4.json` | `fc767d99449b5e68` | `b5deaba` | `b5deaba` |
| **`CLM-223`** | `EXP-100` | `supports` | `phase1_pilot/results/exp100_mistral_evalplus.json` | `bf3d5de8431c877f` (`bf3d5de8431c877f1255901aebcdce3b895265ba96da944ebbbd3e2b7aea4eb5`) | `b3d6ed9` | `b3d6ed9` |
| **`CLM-224`** | `EXP-100` | `falsifies` | `phase1_pilot/results/exp100_mistral_evalplus.json` | `bf3d5de8431c877f` | `b3d6ed9` | `b3d6ed9` |
| **`CLM-225`** | `EXP-100` | `falsifies` | `phase1_pilot/results/exp100_mistral_evalplus.json` | `bf3d5de8431c877f` | `b3d6ed9` | `b3d6ed9` |
| **`CLM-226`** | `EXP-100` | `supports` | `phase1_pilot/results/exp100_nebius_evalplus.json` | `7a119252f406c239` (`7a119252f406c2393f221b748c043fcba137e67ccd1a117f2ee37ce87a9efcf9`) | `20d3d3b` | `fec4b1a` |
| **`CLM-227`** | `EXP-100` | `methodological` | `phase1_pilot/results/exp100_nebius_evalplus.json` | `7a119252f406c239` | `20d3d3b` | `fec4b1a` |
| **`CLM-228`** | `EXP-101` | `supports` | `phase1_pilot/results/exp101_hard_anthropic.json` | `f7e8af557abf84a9` (`f7e8af557abf84a90c6ca90998a17f9dce215730a67ddf599c467a2f5fc95e26`) | `c9e8011` | `09bc7e4` |
| **`CLM-229`** | `EXP-101` | `supports` | `phase1_pilot/results/exp101_hard_nebius.json` | `e0bf3b42b9e402bd` (`e0bf3b42b9e402bd071ea8357c01a5fe421f0877e5bcd4447fa4353c5c450a60`) | `c9e8011` | `09bc7e4` |
| **`CLM-230`** | `EXP-100` | `supports` | `phase1_pilot/results/exp100_mistral_api_evalplus.json` | `ad9d40096903249d` (`ad9d40096903249deffa53d7ee13e48d0116e992eeb72c51ecf0bdf3b20e21b2`) | `a40162c` | `f31d3d4` |
| **`CLM-231`** | `EXP-101` | `supports` | `phase1_pilot/results/exp101_hard_mistral.json` | `a18e6d3bd4b44495` (`a18e6d3bd4b444953f636d251afcf50ce7ce62938edba04c3f7ac57050286dab`) | `a40162c` | `f31d3d4` |
| **`CLM-232`** | `EXP-102` | `supports` | `phase1_pilot/results/exp102_decomposed_nebius.json` | `dec0e0ba7b2ac5ad` (`dec0e0ba7b2ac5ad1e51d07b652e94531520ecbf7e9406358f533ec58f3624a7`) | `7316bfb` | `f31d3d4` |
| **`CLM-233`** | `EXP-102` | `supports` | `phase1_pilot/results/exp102_decomposed_mistral.json` | `104b85c99ee2c7c4` (`104b85c99ee2c7c4210616af9e78dbf66a49422c4c54d80363c9339147418bf9`) | `7316bfb` | `f31d3d4` |
| **`CLM-234`** | `EXP-060` | `supports` | `benchmarks/execaudit_v2/results/vibe_modality_baseline.json` | `eb067a011b013825` (`eb067a011b013825aa1a11ae4d0f6cb2ffb41a4f06afa0ab5e10054674429958`) | `ca05268` | `ca05268` |
| **`CLM-235`** | `EXP-102` | `methodological` | `phase1_pilot/results/exp102_decomposed_nebius.json` | `dec0e0ba7b2ac5ad` | `7316bfb` | `f31d3d4` |
| **`CLM-236`** | `EXP-102` | `methodological` | `phase1_pilot/results/exp102_decomposed_mistral.json` | `104b85c99ee2c7c4` | `7316bfb` | `f31d3d4` |
| **`CLM-237`** | `EXP-104` | `supports` | `phase1_pilot/results/exp104_real_code_stopping.json` | `36b5c72325fc1056` (`36b5c72325fc1056722fc080d79d5e0cd90ee11a011ef2a32ec5e4aa34b15e9b`) | `ceae3af` | `950d9e9` |
| **`CLM-238`** | `EXP-104` | `supports` | `phase1_pilot/results/exp104_real_code_stopping.json` | `36b5c72325fc1056` | `ceae3af` | `950d9e9` |
| **`CLM-239`** | `EXP-060` | `supports` | `benchmarks/execaudit_v2/results/multimodel_baseline_n10.json` | `f78e257d3dc5a502` (`f78e257d3dc5a50210ac36a389db94bcec5b5e05681787044fc5bf13f1f4b30e`) | `83a22f1` | `83a22f1` |
| **`CLM-240`** | `EXP-060` | `methodological` | `benchmarks/execaudit_v2/test_execaudit_v2.py` | `3962c087b0dcfd3f` (`3962c087b0dcfd3fb201cc7135f8a9acd8fec5b047e2f3d06ce7877f8bb8eb9c`) | `edbeb9f` | `edbeb9f` |
| **`CLM-241`** | `EXP-103` | `supports` | `phase1_pilot/results/exp103_lcb_local_parity.json` | `42b5a9f908275bb6` (`42b5a9f908275bb6ca6e98604afc4df5f05da4fe78872cd29e316c512eff9edd`) | `a2c1bd3` | `33564e7` |
| **`CLM-242`** | `EXP-103` | `methodological` | `phase1_pilot/results/exp103_lcb_local_parity.json` | `42b5a9f908275bb6` | `a2c1bd3` | `33564e7` |
| **`CLM-243`** | `EXP-060` | `supports` | `benchmarks/execaudit_v2/results/multimodel_baseline_n30.json` | `61d3c85f131ad704` (`61d3c85f131ad70466389e903a03830c9f271c5715967e8f56bad21ceff40249`) | `83a22f1` | `9d23aa5` |
| **`CLM-244`** | `EXP-060` | `supports` | `benchmarks/execaudit_v2/results/multimodel_baseline_n30_3lab.json` | `97f04f1d9b103ed2` (`97f04f1d9b103ed2a2662a3cd9bc0474aaf7922eed59576a2853397c8f72d6f7`) | `24af085` | `24af085` |
| **`CLM-245`** | `EXP-060` | `methodological` | `benchmarks/execaudit_v2/test_execaudit_v2.py` | `fc0895ff26ffd9aa` (`fc0895ff26ffd9aa1e5889975bea3b7028720a9ab1a83f3ea5393f601ac404f5`) | `667ca1c` | `667ca1c` |

### 3.2 `mine_research.py` Verification & Mining Commands

Always verify the ledger before citing any claim or drafting a table:

```bash
# 1. Full cryptographic & JSON-path verification of all 107 experiments and 245 claims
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

### 3.3 Exact Reproducible CLI Commands (`EXP-079`–`EXP-104` & `ExecAudit-Bench v2`)

Every command below matches the live CLI arguments of `exp079_search_exit_notes.py`, `exp082_unselected_delegation.py`, `exp083_live_code_delegation.py`, `exp084_nonlinear_sensor_reversal.py`, `exp085_asymmetric_verification.py`, `exp086_sensor_subspace_geometry.py`, `exp087_signflip_delegation.py`, `exp088_orbit_distill_sweep.py`, `exp089_notes_scale_crossover.py`, `exp090_whitening_eurosat_d4.py`, `exp091_designed_pi_interface.py`, `exp092_contrastive_notes_gate.py`, `exp093_resnet_eurosat_d4_gates.py`, and `exp094_interface_hazard_dissect.py` at `44e214a`.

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

# EXP-083: Live prospective MBPP code delegation & visible-test PASS-stamp vs. warning
python3 phase1_pilot/scripts/exp083_live_code_delegation.py \
  --writer-model Qwen/Qwen2.5-1.5B-Instruct \
  --readers Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-7B-Instruct microsoft/phi-4 \
  --backend vllm --task-source auto --mbpp-config sanitized --mbpp-split test --n-tasks 160 \
  --writer-max-new-tokens 384 --max-new-tokens 512 --max-model-len 2048 \
  --gpu-memory-utilization 0.85 --sandbox-timeout 2.0 --sandbox-workers 4 \
  --cache-dir phase1_pilot/runs/exp083_cache \
  --output phase1_pilot/results/exp083_live_code_delegation.json \
  --report phase1_pilot/runs/exp083_report.md

# EXP-084: Nonlinear sensor encoder reversal check (UCI HAR & MotionSense, $0 local CPU)
cd phase1_pilot && uv run python scripts/exp084_nonlinear_sensor_reversal.py \
  --data-dir runs/motion --output results/exp084_nonlinear_sensor_reversal.json \
  --report runs/exp084_report.md --torch-threads 4

# EXP-085 (Stage 1 De-Confounding Gate + GSM8K Train-Only Parser Gate)
python3 phase1_pilot/scripts/exp085_asymmetric_verification.py \
  --stage gate \
  --readers Qwen/Qwen2.5-7B-Instruct microsoft/phi-4 NousResearch/Meta-Llama-3.1-8B-Instruct \
  --writer-model Qwen/Qwen2.5-1.5B-Instruct \
  --backend vllm --max-new-tokens 512 --max-model-len 2048 --gpu-memory-utilization 0.85 \
  --sandbox-timeout 2.0 --sandbox-workers 4 --cache-dir phase1_pilot/runs/exp085_cache \
  --output phase1_pilot/results/exp085_stage1_gate.json \
  --report phase1_pilot/runs/exp085_stage1_gate_report.md

# EXP-086: Sensor subspace geometry & causal zero-retraining phase projection ($0 local CPU)
cd phase1_pilot && uv run python scripts/exp086_sensor_subspace_geometry.py \
  --data-dir runs/motion --output results/exp086_sensor_subspace_geometry.json \
  --report runs/exp086_report.md --torch-threads 4

# EXP-087: Sign-Flip Law of permission-to-defer verification across k=1,2,3 on MBPP+ (n=350)
python3 phase1_pilot/scripts/exp087_signflip_delegation.py \
  --writer-model Qwen/Qwen2.5-1.5B-Instruct \
  --readers Qwen/Qwen2.5-7B-Instruct microsoft/phi-4 NousResearch/Meta-Llama-3.1-8B-Instruct \
  --backend vllm --task-source mbppplus --n-tasks 350 --k-levels 1 2 3 \
  --writer-visible-tests 1 --writer-max-new-tokens 384 \
  --max-new-tokens 512 --max-model-len 2048 --gpu-memory-utilization 0.85 \
  --sandbox-timeout 3.0 --sandbox-workers 8 \
  --output phase1_pilot/results/exp087_signflip_delegation.json \
  --report phase1_pilot/runs/exp087_report.md

# EXP-088: Pretext mixing curve & 1x-FLOPs orbit-distillation rescue ($0 local CPU)
cd phase1_pilot && uv run python scripts/exp088_orbit_distill_sweep.py \
  --data-dir runs/motion --output results/exp088_orbit_distill_sweep.json \
  --report runs/exp088_report.md --torch-threads 4

# EXP-089 Stage 1 & conditional Stage 2: 7B vs 1.5B scale & buried-mid verbatim crossover + ExIt
python3 phase1_pilot/scripts/exp089_notes_scale_crossover.py \
  --mode stage1 --regimes state_tracking_tight,state_tracking_buried_mid \
  --stage1-models Qwen/Qwen2.5-1.5B-Instruct,Qwen/Qwen2.5-7B-Instruct --include-base-anchor \
  --writer-prompt-style concise --seed 8901 --n-train 100 --n-eval 100 \
  --budget-tokens 128 --max-note-tokens 16 --temperature 0.8 --top-p 0.95 --device cuda \
  --output-json phase1_pilot/results/exp089_stage1_scale_crossover.json

python3 phase1_pilot/scripts/exp089_notes_scale_crossover.py \
  --mode stage2 --regimes state_tracking_tight,state_tracking_buried_mid \
  --stage2-model Qwen/Qwen2.5-7B-Instruct \
  --stage1-gate-json phase1_pilot/results/exp089_stage1_scale_crossover.json \
  --writer-prompt-style concise --seed 8901 --n-train 100 --n-eval 100 \
  --budget-tokens 128 --max-note-tokens 16 --rounds 2 --lora-rank 16 --lora-alpha 32.0 \
  --lr 2e-5 --batch-size 4 --sft-epochs 1 --max-steps-per-round 20 \
  --temperature 0.8 --top-p 0.95 --device cuda \
  --output-json phase1_pilot/results/exp089_stage2_qwen7b_exit.json

# EXP-090 Stage 1 & Stage 2: IMU whitening/untrained-teacher dissection ($0 CPU) + EuroSAT-D4 ($1.60 GPU)
cd phase1_pilot && uv run python scripts/exp090_whitening_eurosat_d4.py \
  --stage imu_dissect --mode real --data-dir runs/motion \
  --output-imu results/exp090_imu_dissect.json \
  --report-imu runs/exp090_imu_dissect_report.md --torch-threads 4

cd phase1_pilot && uv run --with datasets python scripts/exp090_whitening_eurosat_d4.py \
  --stage eurosat_d4 --mode real --eurosat-cache-dir /tmp/eurosat_cache \
  --output-eurosat results/exp090_eurosat_d4.json \
  --report-eurosat runs/exp090_eurosat_d4_report.md --device cuda

# EXP-091 Stage 0 ($0 CPU) & Stage 1 ($0.69 GPU): EXP-087 item-switch audit + designed-pi & ACCEPT_DRAFT
python3 phase1_pilot/scripts/exp091_designed_pi_interface.py \
  --stage audit_exp087 --stage0-output phase1_pilot/results/exp091_exp087_item_audit.json

python3 phase1_pilot/scripts/exp091_designed_pi_interface.py \
  --stage paired_crossing --mode real --writer-model Qwen/Qwen2.5-1.5B-Instruct \
  --readers Qwen/Qwen2.5-7B-Instruct microsoft/phi-4 NousResearch/Meta-Llama-3.1-8B-Instruct \
  --backend vllm --task-source mbppplus --max-tasks 378 --n-samples 16 \
  --temperature 0.7 --top-p 0.95 --seed 2091 --min-paired-tasks 60 --target-paired-tasks 100 \
  --writer-max-new-tokens 384 --max-new-tokens 512 --max-model-len 2048 --gpu-memory-utilization 0.85 \
  --sandbox-timeout 3.0 --sandbox-workers 8 --bootstrap-iters 2000 \
  --cache-dir phase1_pilot/runs/exp091_cache \
  --stage1-output phase1_pilot/results/exp091_designed_pi_interface.json \
  --stage1-report phase1_pilot/runs/exp091_stage1_report.md

# EXP-092 Stage 0 ($1.62 GPU): All-binding derangement & raw-span kill gate (Stage 1 blocked -> Track 3 CLOSED)
python3 phase1_pilot/scripts/exp092_contrastive_notes_gate.py \
  --stage stage0_gate --mode real --model Qwen/Qwen2.5-7B-Instruct \
  --caps 16,32,64 --n-train 100 --n-eval 100 --seed 8901 \
  --exp089-stage2-json phase1_pilot/results/exp089_stage2_qwen7b_exit.json \
  --device cuda --stage0-output-json phase1_pilot/results/exp092_stage0_derangement_gate.json

# EXP-093 G0 ($0 CPU) & Stage A ($2.40 GPU total incl. retry; Stage B blocked -> Track 2 CLOSED)
cd phase1_pilot && uv run python scripts/exp093_resnet_eurosat_d4_gates.py \
  --stage g0_probe_check --mode real --output-g0 results/exp093_g0_probe_check.json

cd phase1_pilot && uv run --with datasets python scripts/exp093_resnet_eurosat_d4_gates.py \
  --stage stageA_gate --mode real --eurosat-cache-dir /tmp/eurosat_cache \
  --checkpoint-dir /tmp/exp093_ckpts \
  --output-g0 results/exp093_g0_probe_check.json \
  --output-stageA results/exp093_stageA_gate.json \
  --report-stageA runs/exp093_stageA_report.md --device cuda

# EXP-094 ($5.79 GPU total incl. retries): Clean-vs-permission x output-interface dissection (MBPP+ & HumanEval+)
python3 phase1_pilot/scripts/exp094_interface_hazard_dissect.py \
  --mode real --datasets mbppplus,humanevalplus \
  --writer-model Qwen/Qwen2.5-1.5B-Instruct \
  --readers Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct microsoft/phi-4 NousResearch/Meta-Llama-3.1-8B-Instruct \
  --n-samples 64 --temperature 0.7 --top-p 0.95 --seed 2094 \
  --min-paired-mbpp 100 --target-paired-mbpp 120 \
  --writer-max-new-tokens 384 --max-new-tokens 384 --inspect-max-new-tokens 448 \
  --batch-size 256 --sandbox-timeout 3.0 --sandbox-workers 12 --bootstrap-iters 2000 \
  --output phase1_pilot/results/exp094_interface_hazard_dissect.json \
  --report phase1_pilot/runs/exp094_report.md

# EXP-095 Stage 1 (E1) & Stage 2 (E2, 4 core readers; $0.00 free SIUC A100): Prompt-clause de-confound + Badge x Perm x Cross-Drafter + Token-0 delta + MATH-500
python3 phase1_pilot/scripts/exp095_margin_math_32b.py \
  --stage e1_clause_deconfound --mode real \
  --e1-output phase1_pilot/results/exp095_e1_clause_deconfound.json \
  --e1-report phase1_pilot/results/exp095_e1_clause_deconfound.md

python3 phase1_pilot/scripts/exp095_margin_math_32b.py \
  --stage e2_margin_math_32b --mode real \
  --e2-readers Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct microsoft/phi-4 NousResearch/Meta-Llama-3.1-8B-Instruct \
  --e2-output phase1_pilot/results/exp095_e2_margin_math_4readers.json \
  --e2-report phase1_pilot/results/exp095_e2_margin_math_4readers.md

# EXP-096 Stage 0 ($0.00 free SIUC A100): Survivors Fool Everyone tail-excess falsification gate (KILL_NO_TAIL_EXCESS)
python3 phase1_pilot/scripts/exp096_survivors_tail_excess.py \
  --mode real --backend torch --datasets mbppplus,humanevalplus \
  --writer-model Qwen/Qwen2.5-1.5B-Instruct \
  --verifiers Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct microsoft/phi-4 NousResearch/Meta-Llama-3.1-8B-Instruct \
  --n-samples 64 --temperature 0.7 --top-p 0.95 --writer-seed 2094 --stats-seed 9601 \
  --output phase1_pilot/results/exp096_stage0_survivors_tail.json \
  --report phase1_pilot/results/exp096_stage0_survivors_tail.md

# Round 9 Move 1 ($0 CPU): Deterministic Evidence Boundary Audit across EXP-094/095/096 & EXP-028..037
python3 phase1_pilot/scripts/audit_r9_evidence_boundary.py \
  --out-json phase1_pilot/results/r9_evidence_boundary_audit.json \
  --out-md phase1_pilot/results/r9_evidence_boundary_audit.md

# EXP-097 ($0.00 free SIUC A100): RQ A (Withhold-vs-Retain + Theorem M1) + RQ B (Premature Stopping + Guard) + Format-Matched 2A & RQ C
python3 phase1_pilot/scripts/exp097_withhold_stopping_reset.py \
  --modules all --mode real --batch-size 32 \
  --cache-dir /scratch/siu856591280/verification_stack_exp095_e2/cache \
  --output phase1_pilot/results/exp097_withhold_stopping_reset.json \
  --report phase1_pilot/results/exp097_withhold_stopping_reset.md

# EXP-098 ($0.00 free SIUC A100): Surgical 2B Arbitrary-Token X-Echo Control & Full-K Llama-3.1-8B / Qwen2.5-7B Ablation
python3 phase1_pilot/scripts/exp098_tag_echo_xcontrol_llama.py \
  --mode real --ks 0,2,4,8,16,32 --n-gsm8k 100 --n-cloze 100 --n-rand-seeds 3 --ablation-mode zero \
  --output phase1_pilot/results/exp098_tag_echo_xcontrol_llama.json \
  --report phase1_pilot/results/exp098_tag_echo_xcontrol_llama.md

# EXP-099 ($5.7463 Anthropic API via ant CLI): Frontier Claude 5.5 (Sonnet 5.5 & Haiku 5.5) E4 Validation of EXP-097 M1 & M2
cd phase1_pilot && uv run python scripts/exp099_frontier_claude_e4.py \
  --mode real --pool-dir /dev/shm/exp099_pool_cache/pool_cache \
  --max-mbpp 40 --max-he 24 --max-usd 6.25 --concurrency 3 --no-prompt-caching \
  --checkpoint-path /dev/shm/exp099_live_checkpoint.jsonl \
  --output results/exp099_frontier_claude_e4.json \
  --report results/exp099_frontier_claude_e4.md

# EXP-100 Local HF ($0.00 free SIUC A100 j-119132bf): Qwen2.5-32B + Mistral-Small-24B Exact-Logprobs EvalPlus Bridge
OMP_NUM_THREADS=2 uv run python phase1_pilot/scripts/exp100_mistral_evalplus.py \
  --mode real --backend hf \
  --pool-dir /scratch/siu856591280/verification_stack_exp095_e2/cache \
  --max-mbpp 0 --max-he 0 --batch-size 16 \
  --checkpoint-path /dev/shm/exp100_mistral_checkpoint.jsonl \
  --output phase1_pilot/results/exp100_mistral_evalplus.json \
  --report phase1_pilot/results/exp100_mistral_evalplus.md

# EXP-100 Nebius ($4.4066 / $15.00 cap): 3-Family Frontier EvalPlus Bridge (DeepSeek-V4-Pro, Kimi-K3.1-Pro, Qwen3-30B-A3B)
cd phase1_pilot && uv run python scripts/exp100_mistral_evalplus.py \
  --mode real --backend openai_compat --provider nebius \
  --models deepseek-ai/DeepSeek-V4-Pro-0813 moonshotai/Kimi-K3.1-Pro Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --pool-dir /dev/shm/exp099_pool_cache/pool_cache \
  --max-mbpp 0 --max-he 0 --max-budget 15.0 --concurrency 4 \
  --checkpoint-path ../scratch/exp100_nebius_checkpoint.jsonl \
  --output results/exp100_nebius_evalplus.json \
  --report results/exp100_nebius_evalplus.md

# EXP-101 Pool Build + Stage 2A Anthropic ($17.4755) + Stage 2B Nebius ($4.0826) on LiveCodeBench v1..v6 hard+medium (n=72)
cd phase1_pilot && uv run python scripts/exp101_hard_coding_frontier.py \
  --mode build_pool --backend openai_compat \
  --lcb-dir /dev/shm/lcb_v1_v6 --lcb-files test.jsonl,test2.jsonl,test3.jsonl,test4.jsonl,test5.jsonl,test6.jsonl \
  --difficulties hard,medium --drafter-model Qwen/Qwen3-30B-A3B-Instruct-2507 \
  --num-samples 16 --target-paired 120 --max-budget 8.0 \
  --pool-path /dev/shm/exp101_hard_pool_v1_v6.json

cd phase1_pilot && uv run python scripts/exp101_hard_coding_frontier.py \
  --mode run_api_frontier --provider anthropic \
  --pool-path /dev/shm/exp101_hard_pool_v1_v6.json \
  --max-tasks 100 --max-budget 18.0 --concurrency 4 \
  --checkpoint-path ../scratch/exp101_hard_anthropic_ckpt.jsonl \
  --output results/exp101_hard_anthropic.json \
  --report results/exp101_hard_anthropic.md

cd phase1_pilot && uv run python scripts/exp101_hard_coding_frontier.py \
  --mode run_api_frontier --provider nebius \
  --api-models deepseek-ai/DeepSeek-V4-Pro-0813,moonshotai/Kimi-K3.1-Pro \
  --pool-path /dev/shm/exp101_hard_pool_v1_v6.json \
  --max-tasks 100 --max-budget 12.0 --concurrency 4 \
  --checkpoint-path ../scratch/exp101_hard_nebius_ckpt.jsonl \
  --output results/exp101_hard_nebius.json \
  --report results/exp101_hard_nebius.md

# EXP-100 Mistral API (€2.3279 EUR, 13,179 calls, 0.00% unp) & EXP-101 Mistral API (€6.9176 conserv. / ~€2.69 actual, 4,968 calls, 0.00% unp)
cd phase1_pilot && uv run python scripts/exp100_mistral_evalplus.py \
  --mode real --backend openai_compat --provider mistral \
  --models mistral-large-2512 codestral-latest mistral-small-latest \
  --pool-dir /dev/shm/exp099_pool_cache/pool_cache \
  --max-mbpp 0 --max-he 0 --max-budget 15.0 --concurrency 4 \
  --output results/exp100_mistral_api_evalplus.json \
  --report results/exp100_mistral_api_evalplus.md

cd phase1_pilot && uv run python scripts/exp101_hard_coding_frontier.py \
  --mode run_api_frontier --provider mistral \
  --api-models mistral-large-2512,codestral-latest,mistral-small-latest \
  --pool-path /dev/shm/exp101_hard_pool_v1_v6.json \
  --max-tasks 100 --max-budget 15.0 --concurrency 4 \
  --output results/exp101_hard_mistral.json \
  --report results/exp101_hard_mistral.md

# EXP-102 Decomposed Rejection Prompts & Zero-Oracle Mitigation (Nebius $2.3349 + Mistral €1.4707, zero Anthropic/Kaggle)
cd phase1_pilot && uv run python scripts/exp102_decomposed_mitigation.py \
  --mode real --provider nebius \
  --models deepseek-ai/DeepSeek-V4-Pro-0813 moonshotai/Kimi-K3.1-Pro \
  --max-usd 15.00 --concurrency 6 --pool-dir /dev/shm/exp099_pool_cache/pool_cache \
  --output results/exp102_decomposed_nebius.json \
  --report results/exp102_decomposed_nebius.md

cd phase1_pilot && uv run python scripts/exp102_decomposed_mitigation.py \
  --mode real --provider mistral \
  --models mistral-large-2512 codestral-latest mistral-small-latest \
  --max-usd 15.00 --concurrency 4 --pool-dir /dev/shm/exp099_pool_cache/pool_cache \
  --output results/exp102_decomposed_mistral.json \
  --report results/exp102_decomposed_mistral.md

# EXP-103 Completed ($0.00 free Rackmutt A100 j-4884bd9b, 3.39 GPU-h, 5,616 calls, 33564e7): Local 24B/32B LCB Dual-Format Parity & Mitigation
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 \
uv run python phase1_pilot/scripts/exp103_lcb_local_parity.py \
  --mode real --backend hf \
  --pool-path /scratch/siu856591280/exp103_lcb/exp101_hard_pool_v1v6_nebius.json \
  --models Qwen/Qwen2.5-32B-Instruct,mistralai/Mistral-Small-24B-Instruct-2501 \
  --batch-size 4 --sandbox-workers 8 \
  --checkpoint-path /scratch/siu856591280/exp103_lcb/exp103_local_calls.jsonl \
  --output phase1_pilot/results/exp103_lcb_local_parity.json \
  --report phase1_pilot/results/exp103_lcb_local_parity.md

# ExecAudit-Bench v2 ($0.00 Mistral Vibe OIDC, 30 blinded runs, M0/M1/M2)
uv run python -m benchmarks.execaudit_v2.eval_vibe \
  --modalities M0 M1 M2 \
  --output-json benchmarks/execaudit_v2/results/vibe_modality_baseline.json \
  --output-md benchmarks/execaudit_v2/results/vibe_modality_baseline.md

# EXP-104 (€0.4715 Mistral API, 1,260 calls, $0.00 Anthropic/Kaggle): Real Python Code Composition Stopping-vs-Propagation (n=60, 12 domains)
cd phase1_pilot && uv run python scripts/exp104_real_code_stopping.py \
  --mode real --provider mistral \
  --models mistral-large-2512 codestral-latest mistral-small-latest \
  --max-eur 15.00 --concurrency 4 --max-tasks 60 \
  --checkpoint-path /home/spinoza/.gemini/antigravity-cli/brain/51246275-0153-4bf6-953a-9f62f719e393/scratch/exp104_mistral_checkpoint.jsonl \
  --output results/exp104_real_code_stopping.json \
  --report results/exp104_real_code_stopping.md

# ExecAudit-Bench v2 30-Case Corpus Verification (4.28s CPU, 0 spoilers) & n=10 Multi-Model + M_lint Matrix (€0.0593 Mistral API + €0.00 Vibe OIDC)
uv run --project phase1_pilot python -m benchmarks.execaudit_v2.runner --verify-all && \
uv run --project phase1_pilot pytest benchmarks/ -v

# ExecAudit-Bench v2 Full n=30 Multi-Model + M_lint Matrix (€0.1736 Mistral API + €0.00 Vibe OIDC, 270/270 re-graded, 9d23aa5)
uv run --project phase1_pilot python -m benchmarks.execaudit_v2.eval_lint \
  --output-json benchmarks/execaudit_v2/results/static_linter_baseline_n30.json \
  --output-md benchmarks/execaudit_v2/results/static_linter_baseline_n30.md && \
uv run --project phase1_pilot python -m benchmarks.execaudit_v2.eval_api \
  --provider mistral --models mistral-large-2512 codestral-latest mistral-small-latest \
  --modalities M0 M1 --max-budget-eur 5.0 \
  --output-json benchmarks/execaudit_v2/results/mistral_api_m0_m1_n30.json \
  --assemble-multimodel \
  --multimodel-json benchmarks/execaudit_v2/results/multimodel_baseline_n30.json \
  --multimodel-md benchmarks/execaudit_v2/results/multimodel_baseline_n30.md
```

### 3.4 Pre-Deployment Proxy Audit Checklist (`DE-015`–`DE-039`)

Run these ten checks before shipping or claiming gains for any verifier, router, representation, or note-search procedure:

1. **Unselected denominator & zero leakage (`DE-015`):** Evaluate on the full untouched incoming stream with immutable item IDs; never filter evaluation items with ground truth or disclose gold values inside checker messages.
2. **Byte-identical neutral prompt scaffolding & permission-to-defer control (`DE-029` refined by `EXP-085`):** Whenever evaluating verifier badges (`PASS`/`FAIL`), hold prompt scaffolding byte-identical across arms, include a `bare_draft` (no-badge) control and `mean_reader_gen_tokens` telemetry, and never pair a narrow-verifier `PASS` signal with permission-to-defer wording (*"you may build on/reuse... Follow the check result"*). Always report `FAIL` capture on wrong drafts alongside false-`PASS` prevalence.
3. **Headroom & distinct-action bound (`DE-025`):** Before running a comparison, count how many incoming items the rival policy actually changes; the absolute net binary gain cannot exceed the distinct-intervention rate.
4. **Equal-budget random lottery & secondary-risk curve (`DE-015`, `DE-017`):** Compare targeted routing against random allocation at equal reader budget and plot $\Delta\text{passes} - \lambda\,\Delta\text{hidden}$ across hidden-failure penalties $\lambda$.
5. **Fallback & tie-break attribution (`DE-022`, `DE-023`):** Log how often each rule defers to a tie-breaker or missing-vector fallback, and verify outcomes under a shared neutral tie-breaking order.
6. **Scale-only & unfitted-baseline controls (`DE-020`, `DE-021`, `DE-024`):** Compare any learned scorer against its unfitted equal-weight baseline, a single positive temperature/scale fit, and a shuffled correspondence control under the actual deployment rollout (not a one-step oracle continuation).
7. **Shortcut & causal-binding controls (`DE-016`, `DE-018`, `DE-019`):** Run query-blind / fixed-position / swapped-note shortcuts, verify configured caps actually bind before attributing behavior to a weight change, and declare every simulator prior.
8. **Matched-decoder, effective nuisance-rank & orbit-pooling checks (`DE-026`, `DE-027`, `DE-031`):** Do not judge a representation from a single linear readout; apply any nonlinear readout or target reweighting to *both* competing representations, measure normalized effective nuisance rank (`eff_rank_phase/d`) before assuming single-pass linear projection can remove nuisance variance, and test orbit-invariant pooling (`embed_shift_avg`, `[mean, amp]`) before concluding task information was erased.
9. **Matched-budget search & verbatim-copy baselines (`DE-028`):** Charge intermediate tree-search prefix calls to the total reader-call budget, score across multiple branches to prevent hindsight overfitting, and require discrete notes to beat an equal-length `literal_excerpt` on paired net rescues.
10. **Runtime & evaluation-mode parity (`DE-030`):** Keep writer SFT loops in `try/finally` that restore `eval()`, `use_cache`, and `zero_grad(set_to_none=True)`, verify frozen-reader weight checksums, and handle `transformers >= 5.x` `cache` vs. `past_key_values` kwargs explicitly.
11. **All-binding derangement & interior raw-span controls (`DE-032`):** Never claim discrete state compression from raw total continuation NLL (`vs_local`) without an all-binding palette-preserving derangement (`palette_only_oracle.vs_deranged == 0.0`), a `palette_only` vs. `full_state` headroom check, and an interior `best_of_N_raw_spans` baseline.
12. **Untrained-encoder, probe-hygiene & non-circular dense controls (`DE-033` [cond retracted], `DE-034`):** Always pair representation-rescue or orbit-distillation runs with an exact-architecture `untrained_rand_init` control, enforce `G0`-hygienic train-whitened CV probes (`<= 0.5 pp` invertible rescale drift) with seed-level Student-$t$ CIs, refit identical decoders on held-out dense targets for `B_inv` before claiming `A_sync` dense superiority, and verify spatial-GAP `D4` phase variance before proposing post-hoc invariance distillation.
13. **Symmetric-verdict & `d+` overcorrection checks (`DE-035`):** Never prescribe free-form `inspect_then_accept` chains without verifying `d+` overcorrection (`Agresti-Min 95% CI > -3 pp`) and full FLOPs; compare against `symmetric_1tok_verdict` and first-token log-prob margin thresholding (`EXP-094` `K2`/`K3`, replicated `12/12` in `EXP-095` `H5`).
14. **Linear-Gaussian upper-tail null & lower-tail diagnostic (`DE-036`):** Normalize Best-of-$N$ cross-verifier survivor premiums against the exact linear-Gaussian order-statistic null $\hat{\rho}_{AB}\mathbb{E}[Z_{(N_i)}]$ and compare upper-tail (`argmax`) vs. lower-tail (`argmin`) agreement before claiming super-Gaussian shared adversarial traps (`EXP-096`).
15. **Live autoregressive vs. offline step-0 logit steering (`DE-037`):** Never assume offline step-0 margin thresholding transfers directly to live step-0-only logit bias (`Token0AcceptBiasProcessor`) on saturated prompts; verify live unparseable rates and token lengths to catch BPE fragment/alias escapes (`EXP-095` `H2`).
16. **Continuation-scope guard wrong-subtotal propagation (`DE-038`):** Never patch partial-check premature stopping (`Llama-8B` `100% -> 15.3%`, `50/50` exact premature stops on 100% correct subtotals) with a 1-line continuation guard without auditing `wrong_subtotal` propagation on EVERY reader (`Qwen-14B` `100% -> 71.3%` [`+18.8 pp` prop], `Phi-4` `100% -> 70.3%` [`+17.8 pp` prop], `Llama-8B` `+7.9 pp`; `EXP-097` `H_B2`).
17. **Format-matched counterbalanced 1-token verdicts (`DE-039`):** Never compare an asymmetric sentinel-vs-rewrite direct interface against a `VERDICT:` inspection interface to claim family sign inversion (`CLM-212` superseded by `CLM-217`), and never evaluate 1-token verdict prompts without 50/50 option-order counterbalancing (`Llama-8B` `direct_1tok` order bias `+50.0/+76.3 pp` `d+`, `+27.6/+50.0 pp` `d-`, slashed to `-1.7/+2.6 pp` by 2-turn inspect) and first-token verdict mass auditing (`>= 0.9929`; `EXP-097` `H_2A`).

---

## 4. Hazard Warnings for Future Mining

### 4.0 PAPER 5 FINALIZATION STATUS — ALL EXPERIMENTS COMPLETE (`EXP-103` `33564e7` + `EXP-104` `7b579f9`), `ExecAudit-Bench v2` 3-Lab `450`-Run Matrix (`24af085`) & `50`-Case `v2.1` Corpus (`667ca1c`, HF `43fe37da`), `papers/PORTFOLIO.json` (`9b233f2`)

> [!IMPORTANT]
> **Do NOT revert to or submit the old `e136c9c` draft of `papers/passing-checks-worse-decisions/main.pdf`.** All Paper 5 experiments are now 100% audited & complete through Round 15 **`EXP-104`** (`7b579f9`, `CLM-237`–`238`, `€0.4715` Mistral API) and Round 16 **`EXP-103`** (`33564e7`, `j-4884bd9b`, `3.39 GPU-h` free A100, `$0.00` paid, `CLM-241`–`242`: `H_103_LCB_MITIGATION = PASS_LOCAL_LCB_MITIGATION`, `H_103_FORMAT_PARITY = MIXED_OR_INCONCLUSIVE` with `is_format_artifact = False` on both models; preserve all 3 `#627` caveats verbatim). Private HF archives `queelius/oversight-handoff-bench-v1` (`542ddaac`) and `queelius/execaudit-bench-traces-v1` (`43fe37da`, `180` new Round 17 3-lab Vibe sessions) are synced; structured index [`papers/PORTFOLIO.json`](../papers/PORTFOLIO.json) is merged at **`9b233f2`**; Lead #2 (`papers/prepend-tag-echo/`) is **frozen at `976c642`**; and **`ExecAudit-Bench v2`** has its **3-lab `450`-run `n=30` matrix complete (`24af085`, `CLM-244`: `M2` `DiagDisc = 0.933–1.000`, SOTA `zai-glm-5-3 A@1 = 0.833`, `deepseek-v4-1-flash-1017 = 0.800`, Mistral `0.733`) and its `50/50`-case `v2.1` corpus across `16` repos verified (`667ca1c`, `CLM-245`, `0/30` Clopper-Pearson upper FPR `9.5%`)**.

### 4.1 Do NOT Submit or Mine Headlines from the Four Legacy Drafts Archived in `papers/zenodo/`

All four legacy December 7 working drafts (plus `papers/zenodo/build_figures.py` and `papers/zenodo/README.md`) are archived under `papers/zenodo/`, leaving only the active flagship manuscript directly under `papers/`. They were drafted before `research/REASSESSMENT.md` (12 December 2026) and before Round 2 (`EXP-079`–`EXP-082`, 19 December 2026). They are kept **only to borrow verified components from** (for example, `paper1b`'s tag-echo and induction-head diagnostics) or for **optional Zenodo archival later** once reconciled with `research/REASSESSMENT.md`. Do **not** submit them to peer-reviewed venues as-is or mine their headline metrics without re-checking every claim via `mine_research.py query --active-only`:

- `papers/zenodo/paper1a_error_propagation/main.tex` (& `main.pdf`, `refs.bib`) — *"When Frozen Language Models Follow a Small Model's Arithmetic Mistake"*: predates `EXP-060` (`CLM-106`, `CLM-107`, `CLM-108`) and `EXP-082` (`CLM-178`, `CLM-179`); relies on privileged-filtered selected pairs (`CLM-096`, superseded) and invalid code-bucket tests (`CLM-090`, superseded).
- `papers/zenodo/paper1b_prepend_tag_echo/main.tex` (& `main.pdf`, `refs.bib`) — *"Moving Scratchpads Before the Prompt Eliminates Repeated-Prefix Tag Echo"*: predates `EXP-060` (`CLM-099`–`104`) and `EXP-079`–`081`; predates the `CLM-042` (skipped-thought FLOPs), `CLM-089` (full-FT drift), and `CLM-095` (first-literal binding shortcut) supersessions.
- `papers/zenodo/paper2a_docstring_bias_and_peer_prediction/main.tex` (& `main.pdf`, `refs.bib`) — *"Docstring Bias, Correlated Code Judges, and Adaptive Multi-Null Peer Prediction"*: predates `EXP-060` monitoring reassessment (`CLM-109`–`114`, `DE-017`) and `CLM-097` (`EXP-058`) supersession.
- `papers/zenodo/paper2b_live_grpo_partial_tests/main.tex` (& `main.pdf`, `refs.bib`) — *"Training Code Generators Under Partial Tests: Decomposing Judge Rewards and Spot-Audit Alarms"*: predates `EXP-060` delayed-feedback and oversight reassessment (`CLM-112`, `CLM-115`–`118`, `DE-017`–`018`) and `CLM-084` (`EXP-046`) supersession.

### 4.2 All Ten Superseded or Withdrawn Claims in `research/evidence.jsonl`

Never cite, quote, or resurrect any of these `10` retired claim IDs (out of `245` total; `235` active) as current active conclusions:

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
| **`CLM-178`** | `EXP-082` | `2026-12-19` | `superseded` | `CLM-184` | Raw `EXP-082` numbers remain exact under `legacy_checker`, but causal attribution to a bare `PASS` stamp is superseded by `EXP-085` (`CLM-184`, refined `DE-029`), which proved the drop came from the permission-to-defer prompt clause (`Holm p=1.0` under neutral prompts across `3/3` families). |
| **`CLM-212`** | `EXP-095` | `2026-12-25` | `superseded` | `CLM-217` | Raw `EXP-095` `12/12` counts under the mismatched sentinel-vs-`VERDICT:` interface remain exact, but the model-family inspection-inversion interpretation is superseded by `EXP-097` Module 3 (`CLM-217`, `DE-039`), which proved exact 1-token format parity + 50/50 counterbalancing eliminates `Phi-4`'s positive shift (`0/18` positive cells; `16/16` nonzero strictly negative — uniform downward conservatism). |
