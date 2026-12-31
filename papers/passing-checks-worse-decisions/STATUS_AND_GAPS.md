# Pre-Submission Status & Gap Checklist (`passing-checks-worse-decisions`)

*Source audit: independent portfolio and gap review (`claude-opus-5-6`, repo HEAD `8b51494`) + Codex `gpt-6.3-astra` second opinion (`#356`); updated `2026-12-27` UTC after Round 9 completion & independent audit of `r9_evidence_boundary_audit.json` (`5c83ba3`, `$0` CPU) and `EXP-097` (`0dc648f`, `$0.00` free SIUC A100, `#386`).*

> [!NOTE]
> **Round 14 Spotlight-Maker Integration Complete (`EXP-100-Mistral-API`, `EXP-101-Mistral-API`, `EXP-102-Nebius`, `EXP-102-Mistral` Fully Integrated; All Numbers Recomputed Directly From Raw Bitstrings).** `main.tex`, `make_figures.py`, `README.md`, `STATUS_AND_GAPS.md`, and `main.pdf` now incorporate all four audited Round 14 sweeps cleanly in anonymous double-blind conference format (`0.95in` standard readable margins, exact `10.0`-page main body with `References` starting cleanly on p. 11, Appendices A–F, `6` vector figures generated 100% programmatically from `phase1_pilot/results/*.json`, `0` errors, `0` warnings, `0` undefined refs/cites, `0` Overfull/Underfull hboxes, `plain-writing/check.py` exit `0`, zero `% PENDING_*` placeholders).
>
> - **Expanded 26-Cell EvalPlus Matrix (`13` Models / `7` Labs / `8` Model Lines):** 3-action E2E winners (`Retain bare` `12/26`, `Withhold` `8/26`, `Retain flagged` `3/26`, ties `3/26`; MBPP+ `Bare` wins `8/13` and beats `Flagged` `12/13`); 11-common-reader task-clustered `Flagged - Bare` CIs (`MBPP+` `d+ -14.58 pp [-18.11, -11.04]`, `d- +9.80 pp [+6.62, +12.97]`, net E2E `-4.59 pp [-6.56, -2.62]`; `HE+` `d+ -6.06 pp [-8.10, -4.02]`, `d- +10.55 pp [+7.21, +13.88]`, net E2E `+0.14 pp [-0.91, +1.18]`); `EXP-100-Mistral-API` shared-task clustered 2A `Delta J = -7.32 pp [-10.63, -4.01]` (`16/17` nonzero `d- < 0`, `codestral` MBPP+ Holm-sig `-21.6 pp` `p_holm=6.56e-05`, `0.00%` unparseables). Also corrected 3 minor 1/40 transcription offsets in `EXP-099` `B d+`/`F d+` rows of Appendix Table~\ref{tab:app_exp100_m1} directly against raw bitstrings.
> - **7-Model LiveCodeBench Regime Split (`EXP-101`, `n=72`):** Contrasts the `4` high-`s0` frontier models (`80.6%–88.9%`, trailing `solve_scratch` `4/4` under replay) against the `3` non-saturated Mistral API models (`30.6%–47.2%`, `0.00%` unparseables), which suffer `3/3` flagged `d+` wipeout (`-8.33` to `-13.89 pp`, `mistral-small` `p=0.021`) yet win `3/3` with `Retain bare` under neutral inspected replay, **beating `solve_scratch` by `+13.9` to `+28.9 pp`** (`61.10%`, `58.81%`, `62.23%`) and beating `Retain flagged` `3/3`.
> - **Spotlight Section 6.3 (`EXP-102`, 5 Frontier Models across 3 Labs, `0.00%` unparseables):** Part A (`W/B/S/I/F`, `H_102_DECOMP = INTERACTION_BUNDLE`) proves `5/5` Holm-significant MBPP+ `F - B` `d+` destruction (`p_holm = 0.0024` to `0.039`, mean `-11.90 pp [-15.88, -7.91]`) is driven by super-additive bundle interaction (`F - S - I + B < 0` on `5/5`, `-1.72` to `-13.79 pp`, pure `-13.79 pp` on 675B `mistral-large-2512`), while factual status alone (`S`) incurs `-0.34 pp` on MBPP+ (`-0.20 pp` across `6` Mistral cells) and beats `F` E2E on `5/5` MBPP+ models. Part B (`M_inc`/`M_probe`, `H_102_MITIGATION = PARTIAL_MITIGATION`) recovers `140%–193%` of flagged `d+` loss (`91.4%–100.0%` `d+`) only by over-preserving `d-` (`-25.86 pp` MBPP+, `-17.07 pp` HE+; `0/10` CI `> 0` vs. best baseline), revealing the `d+/d-` conservation frontier. Local exact-logprobs LCB format parity (`EXP-103`) is noted cleanly in Limitations as queued future/camera-ready work.

> [!NOTE]
> **Round 14 Mandatory `Rank 0` Repairs Complete (Anonymous Conference Format, All Numbers Recomputed Directly From Committed JSONs).** Following Codex `gpt-6.3-astra` Max's Round 13 Senior Area Chair audit (`r13_codex_astra_feedback.md`), `main.tex`, `make_figures.py`, `references.bib`, and `main.pdf` have been repaired end-to-end with zero GPU spend (`$0`) and rebuilt cleanly (`0` errors, `0` warnings, `0` undefined refs/cites, `0` Overfull hboxes, `plain-writing/check.py` exit `0`, `38/38` verified citations including Dec 22, 2026 competitor `verma2026inherit` / `arXiv:2612.37761`). Switched from cramped `0.68in` named-author draft to clean anonymous double-blind conference format (`0.95in` standard readable margins, `<= 10.0` pp main body before References, full proofs in Appendix A, and `% PENDING_EXP102_EXP103` integration slot in Section 6).

## Round 14 Mandatory `Rank 0` Analytical & Framing Repairs (All Independently Verified on Raw Bitstrings)

- [x] **FATAL #1 Fixed — 3-Action End-to-End Policy Comparison (`Retain bare` Included!) & Flagship Finding:**
  - Replaying Step-1 symmetric verdicts with all three logged repair policies (`Retain bare`, `Withhold`, `Retain flagged`) under `pi_nat` across all `20` EvalPlus cells (`EXP-097/099/100`): **`Retain bare` wins `11/20` cells** (and `8/16` cells classified as flagged-`Retain`-dominated under marginal Theorem 1), **`Withhold` wins `4/20`**, **`Retain flagged` wins `3/20`**, and `Bare`/`Withhold` tie on `2/20` (`Kimi-K3.1` HE+, `Haiku 5.5` HE+).
  - **Flagship 8-common-reader finding (`EXP-097` + `EXP-100`, task-averaged within benchmark):** `Flagged - Bare` cuts `d+` repair by **`-15.41 pp [-19.37, -11.45]`** on MBPP+ (`-7.33 pp [-9.75, -4.91]` on HE+), improves `d-` repair by **`+12.28 pp [+8.67, +15.90]`** on MBPP+ (`+11.50 pp [+7.67, +15.33]` on HE+), and yields a **net end-to-end accuracy loss of `-4.56 pp [-6.71, -2.42]`** on MBPP+ (`-0.23 pp [-1.54, +1.09]` on HE+); `Bare - Withhold` is `+2.64 pp [+0.46, +4.82]` on MBPP+ (`+1.51 pp [-0.63, +3.65]` on HE+).
  - Explicitly separated **`7` already-dominated (`T->T`)** cells from **`9` newly crossing (`F->T`)** cells (`4` `F->F`), disclosed that the logged OOF router excluded `Retain bare` from `best_constant` (showing both `vs_best2` and `vs_best3`), and explicitly scoped the five-edit flagged prompt-package confound (motivating `EXP-102`).
- [x] **FATAL #2 Fixed — Rejected-Subset Estimands for Theorem 1 & Proposition 2 + Formula/Number Corrections:**
  - Reformulated Theorem 1 as a conditional analytical model with explicit homogeneity assumption, complete boundary/degenerate cases (`s0 in (0,1]`, equality, and reverse-crossing `Delta_+ < 0, Delta_- < 0`), and explicit separation between the joint 3-action gate and the fixed-rejection repair decision.
  - Reformulated Proposition 2 on the **rejected stratum `R`** (`s0|R+`, `s0|R-`, `r+|R`, `r-|R`), removed the unsupported causal claim attributing `0/40` OOF failure to calibration error, and resolved both counterexamples directly from bitstrings: `Phi-4` MBPP+ rejected `d+` flips from `-1.72 pp` marginal to **`+27.78 pp` (`10/18` vs. `5/18`, `s0|R+ = 27.8%` vs. `74.1%` marginal, McNemar `p=0.180`)**; `Qwen-14B` HE+ rejected items yield **`0.83 pp`** in-sample `{Flag, Wth}` oracle headroom (`11/14` vs. `10/14` on `d+`, `30/39` vs. `32/39` on `d-`; `2.08 pp` 3-action oracle; `Qwen-32B` HE+ `0.42 pp` F/W, `1.33 pp` 3-action).
  - Fixed **Proposition 3** IID raw-draw pairing probability to `1 - (1-a)^M - (1-b)^M + (1-a-b)^M`, and fixed `EXP-094` MBPP+ paired visible-pass correctness to **`3,558/4,984 = 71.39%`** (`4,984/16,365 = 30.46%` paired-pool coverage vs. `13,381/16,365 = 81.77%` overall).
- [x] **MAJOR #4 & #5 Fixed — Honest LCB Replay, New Competitor (`arXiv:2612.37761`), Clustered Stats, & Pending Follow-Ups:**
  - Reported honestly that **all `4/4` frontier LCB models trail blind `solve_scratch` on final accuracy** even under best counterfactual inspected-gate replay (`Sonnet 88.89% vs 88.25%`, `Haiku 80.56% vs 74.66%`, `DeepSeek 80.56% vs 77.39%`, `Kimi 83.33% vs 82.43%`), noted `0/4` LCB `d+` CIs exclude `-3 pp`, applied unified 4-model Holm (`p_holm = 1.000` across all `4` models), dropped "complexity × capability law" overclaiming, defined Youden's `J` explicitly (`6/30` local cells have `Delta J > 0` despite `27/27` nonzero `d- < 0`; only `Haiku` & `DeepSeek` reverse sign across suites), and explicitly noted hosted `EXP-101` uses **structured JSON verdicts** (motivating `EXP-103`).
  - Verified and integrated Dec 22, 2026 competitor **`arXiv:2612.37761` (*When Code Models Inherit Mistakes*, Yuvraj Verma)** in `references.bib`, Introduction, and Related Work.
  - Replaced flattened `EXP-095 E1` `p=2.33e-10` with item-clustered 95% CIs (`Phi-4 -5.16 pp [-7.03, -3.44]`, `Qwen-7B -6.88 pp [-10.31, -3.59]` / `[-10.00, -3.90]`, `Llama-8B -6.88 pp [-10.16, -3.90]` / `-6.56 pp [-10.62, -2.96]`), replaced `EXP-100` independent-cell bootstraps with shared-task clustered CIs (`EXP-100 HF -10.00 pp [-13.73, -6.27]` normal / `[-13.65, -6.25]` task-boot; `Nebius +0.15 pp [-2.73, +3.10]`), and disambiguated `EXP-097 M2` (`50/59` stops / `50/50` errors vs. `-28.7/-29.7 pp` accuracy drops and `+18.8/+17.8 pp` propagation lifts).
  - Inserted `% PENDING_EXP102_EXP103` integration slot in Section 6 ready for `EXP-102` (prompt decomposition + evidence-conditioned selective preservation) and `EXP-103` (local `Qwen2.5-32B` + `Mistral-24B` on exact `n=72` LCB pool with 1-token vs. JSON parity).

## Round 12 Audited Frontier & Scale-Bridge Completion (`EXP-100` + `EXP-101`)

- [x] **`EXP-100` Local HF (`phase1_pilot/results/exp100_mistral_evalplus.json`, `$0.00`, `9,550` calls, exact logprobs, `#524`):**
  - `Qwen2.5-32B-Instruct` & `Mistral-Small-24B-Instruct-2501` on full re-verified EvalPlus pools (`n=116/75`, `0/4` at ceiling, `0.0%` unparseables, `min_mean_verdict_prob_mass = 0.9829`, `100.0%` top-1 verdict compliance).
  - M1: `4/4` cells drop `-5.3` to `-22.4 pp` on `d+` and land in `flagged_retain_dominated_lambda0 = True` (`2` non-trivial `F->T` crossings: `Mistral-24B` MBPP+ `-22.4 pp`, `Qwen-32B` HE+ `-9.3 pp`; Holm-sig `Qwen-32B` MBPP+ `-16.4 pp`, `p_holm=0.000626`; `H_M1_A1 = PARTIAL_DIRECTIONAL`, `1/4` Holm-sig). Prop. 2 gives exact `G_info = 0.00 pp` on `16/16` grid cells (`32/40` combined with `EXP-097`, `40/40 <= 0.47 pp`), explaining `0/40` exact-logprobs OOF pass (`8B -> 32B`).
  - M2: `11/11` (`100%`) nonzero `d-` cells strictly negative (`27/27` combined with `EXP-097`), mean `ΔJ = -10.0 pp [-13.2, -6.9]` (`Qwen-32B -8.52 pp`, `Mistral-24B -11.48 pp`). `H_M2_RQC = KILL_REPHRASING_NOISE` (`1/2`: `Mistral-24B` individually `+6.1% / +5.5%` vs. `Qwen-32B` `+3.9% / +4.0%`).
- [x] **`EXP-100` Nebius 3-Family (`phase1_pilot/results/exp100_nebius_evalplus.json`, `$4.41`, `13,179` calls, `0%` unparseables, `0` `<think>` leaks, `#510`):**
  - `DeepSeek-V4-Pro`, `Kimi-K3.1-Pro`, `Qwen3-30B-A3B` on full EvalPlus pools (`n=116/75`, `logprobs_available=False`).
  - M1: bare `d-` negative `6/6` (`-1.3` to `-26.7 pp`); flagged `d-` negative `5/6` (`0/6` Holm-sig, min `p_holm=0.231`). MBPP+ `d+` wipeout `-7.8` to `-19.0 pp` drives `2` non-trivial `F->T` crossings (`Kimi` `-12.9 pp`, `Qwen3-30B` `-19.0 pp`; `DeepSeek` stays `F->F`), bringing EvalPlus flagged `Retain`-domination to `16/20` (`80%`).
  - M2: `0.0%` unparseables across `18/18` cells, aggregate `ΔJ = +0.1 pp [-2.1, +2.2]` (`12/16` nonzero `d- < 0`), heterogeneous by family: `DeepSeek-V4-Pro -3.32 pp [-7.30, +0.88]`, `Qwen3-30B-A3B +0.02 pp` (MBPP+ `-10.6` / HE+ `+10.7`), `Kimi-K3.1-Pro +3.74 pp [+0.86, +6.89]` (`5/6` positive).
- [x] **`EXP-101` LiveCodeBench (`phase1_pilot/results/exp101_hard_{anthropic,nebius}.json`, `$21.56` eval + `$2.28` drafter, `6,624` calls, `0.00%` unparseables, `#518`):**
  - `Sonnet 5.5`, `Haiku 5.5`, `DeepSeek-V4-Pro`, `Kimi-K3.1-Pro` on `livecodebench/code_generation_lite` `v1..v6` `hard+medium` (`732` scanned -> `94` raw -> `72` clean after excluding `22` TLE flakes; `hard n=23`, `medium n=49`, `pi_nat=56.74%`, `logprobs_available=False`).
  - Caveats preserved: `H_101_NONSAT = FAIL_CEILING_OR_UNDERPOWERED` (`n=72 < 100`, aggregate `s0 = 80.6%–88.9%` vs. `hard n=23` `60.9%–78.3%`); `H_101_PHASE = FRONTIER_PRESERVES_SCAFFOLD` (`d+` shift `-2.8` to `+1.4 pp`, `0/4` `p<0.05`; `Sonnet F->T`, `DeepSeek F->F`, `Haiku T->F`, `Kimi F->F` gaining even from `d-` `+5.6 pp` / `+8.7 pp` hard; `H_101_A1 = PARTIAL_DIRECTIONAL`, `0/4` Holm-sig).
  - Clean 2A flip (`H_101_2A = FRONTIER_DISCRIMINATION_CLEAN_CONFIRMED`): all `4/4` models strictly positive (`Sonnet +5.1`, `Kimi +6.0`, `Haiku +12.0`, `DeepSeek +12.0 pp`; `5/12` cells 95% CI `> 0`), reconciling EvalPlus conservatism with `RTLReviewBench`.

- **Tier:** Tier 1 (Flagship — Lead #1 in the `26 -> 2+1` portfolio)
- **Target venue:** COLM 2027 (fallback: ACL Rolling Review for ACL/EMNLP; confirm all submission dates before adding a `deadline` field to `~/github/pubs/`).
- **Working rewrite title:** *What Should an Oversight System Tell the Next-Stage Model? Permission to Defer, Premature Stopping, and Interface Conservatism in LLM Verification*
- **Thesis to defend (100% experimentally settled by `EXP-085`, `087`, `091`, `094`, `095`, `097` + `r9_evidence_boundary_audit`):**
  > A bare `PASS` badge under identical neutral wording has small/unreliable effect (`+1.15 pp [-0.54, +2.84]` primary within `±3 pp`; `+2.02 pp [+0.01, +4.02]` cross-drafter; `Holm p=1.0` in `EXP-085`). What drives downstream oversight failures is **how the interface authorizes, frames, and structures the next-stage action**: (1) deference instructions collapse `Qwen-7B/14B` and `Llama-8B` to **`96.39%–100.0%`** wrong-draft adoption even with zero badge and across a non-Qwen drafter (`Llama-3.2-3B`), while internal first-token correctness signal survives (`AUROC 0.667–0.769`); (2) even on **100% correct** partial subtotals, deference wording triggers `50/50` premature stopping on `Llama-8B` (`100.0% -> 15.3%`), yet patching it with a 1-line continuation guard induces wrong-subtotal error propagation on **ALL `3/3` readers** (`+7.9..+18.8 pp`, `DE-038`); (3) when a draft is rejected, bare unflagged retention causes severe broken-draft anchoring (`-17.3..-26.7 pp`, `6/6`), while explicit rejection flagging halves `d-` anchoring (`5/6` negative) **only by wiping out `d+` scaffold gain (`-10.7..-22.4 pp`, `6/6`)**, pushing `4/6` cells into Theorem M1's `retain_dominated_everywhere_lambda0=True` phase where OOF confidence-gated withholding fails to beat constant policies (`0/6` `pi_nat`, `0/24` grid); and (4) enforcing exact 1-token format parity + 50/50 counterbalancing (`min verdict mass = 0.9929`, `0%` unparseable) **eliminates `Phi-4`'s apparent positive inspection shift (`0/18` positive cells; `16/16` nonzero strictly negative)** — superseding `CLM-212`'s family-inversion interpretation as uniform downward conservatism (`DE-039`) while exposing `+50/+76 pp` `Llama-8B` 1-token option-order bias and killing `RQ C` (`H_C1=KILL_REPHRASING_NOISE`). Live step-0-only logit bias fails via BPE fragment collapse (`DE-037`), leaving offline margin routing or counterbalanced symmetric 1-token verdicts as the clean fixes.

---

## 0. Round 9 Centerpiece Completion (`EXP-097` + `$0` Evidence Boundary Audit — ALL COMPLETED & AUDITED!)

- [x] **`r9_evidence_boundary_audit.json` (`COMPLETED`, `$0` CPU, `5c83ba3`, `CLM-214`, `#367`/`#369`):**
  - Root-caused `EXP-095`'s 2 contradictory sandbox labels (`MBPP 162`: `32/34` `d-` passes & `5/35` `d+` fails; `HE+ 100060`: `10/10` `d-` passes; `EXP-094 = 0`): `_score_code_direct_outputs` re-executed sentinel-accepted drafts at `timeout=3.0s` under 8-worker contention.
  - Pinned exact zero-badge `follow_check` floor at **`96.39%`** (`Llama-8B` cross-drafter `80/83`, NOT `97.4%`), exact neutral badge equivalence CIs (`+1.15 pp [-0.54, +2.84]` primary vs. `+2.02 pp [+0.01, +4.02]` cross-drafter; `Qwen-14B` `+4.17 [+0.82,+7.52]` / `+4.05 [-0.94,+9.04]`), exact offline `delta_cv_oof_acc` (`80.61%–84.65%` vs. `81.31%` always-accept, separating from full-fit `81.31%–84.65%`), `E1`'s `9/9` simple-p attachment bug (`Phi-4` factorial `-5.16 pp`, `pooled_4x_p=2.33e-10`), `EXP-094` `Phi-4` HE+ prevalence sensitivity (`+4.53 -> +0.19 -> -2.17 pp` across common/own-eq/vis-weighted; nested `first_pair_idx < 4` `-1.17 pp`), and `EXP-096` mirrored lower-tail TER (`0.803–1.210`, `9/12` lower > upper).
- [x] **`EXP-097` Module 1 — RQ A (`Withhold-vs-Retain Rejected Drafts` + Theorem M1, `COMPLETED`, `0dc648f`, `CLM-215`, `$0.00` SIUC, `#386`):**
  - **`H_A1 = PARTIAL_DIRECTIONAL` | `H_A2 = KILL_CONSTANT_POLICY_SUFFICES`** on prospectively re-verified pools (`mbppplus n=116` excl. `162`; `humanevalplus n=75` freshly built, `0` excluded, `0` residual contradictions).
  - Bare unflagged `d-` anchoring is massive (`6/6` negative: `-17.3` to `-26.7 pp`). Explicit rejection flagging halves `d-` anchoring (`5/6` remain negative: `-6.7` to `-14.7 pp`, `p_holm=0.0764..0.503`) **while wiping out `d+` scaffold gain (`-10.7` to `-22.4 pp` vs. bare across all `6/6` cells!)**, pushing **`4/6` cells into Theorem M1's `retain_dominated_everywhere_lambda0 = True` phase** (`MBPP+` all 3 readers + `HE+` `Qwen-14B`) and leaving `0/6` `pi_nat` & `0/24` grid cells where OOF 5-fold confidence-gated withholding beats the best constant with CI `> 0`.
- [x] **`EXP-097` Module 2 — RQ B (`Premature Stopping on 100% Correct Subtotals` + `continue_guard`, `COMPLETED`, `CLM-216`, `DE-038`, `#386`):**
  - **`H_B1 = PASS` | `H_B2 = KILL`** on `exp060_note_replay.json` (`59` `correct_subtotal` vs. `101` `wrong_subtotal`).
  - `Llama-3.1-8B` collapses **`100.0% -> 15.3%`** on `correct_subtotal` under `follow_adopt_para3`, with **`50/50` (`100.0%`)** of wrong answers being exact premature stops (`pred == subtotal != gold`, `MedTok 89 -> 19`; `Qwen-14B` `98.3%` & `Phi-4` `94.9%` immune at `0%` prem stop).
  - Adding 1-line `continue_guard` rescues `Llama-8B` to **`98.3%`** (`0%` prem stop, `p=3.55e-15`), **but fails the `<= +5.0 pp` wrong-subtotal propagation safety gate on ALL `3/3` readers**: `Qwen-14B` wrong-subtotal `100.0% -> 71.3%` (`+18.8 pp` prop), `Phi-4` `100.0% -> 70.3%` (`+17.8 pp` prop), `Llama-8B` `+7.9 pp` prop (`DE-038`).
- [x] **`EXP-097` Module 3 — Format-Matched `2A` + `RQ C` (`COMPLETED`, `CLM-217` superseding `CLM-212`, `DE-039`, `#386`):**
  - **`H_2A = H_2A_INCONCLUSIVE` (uniform downward conservatism) | `H_C1 = KILL_REPHRASING_NOISE`**: Enforcing exact 1-token verdict parity + 50/50 counterbalancing (`min mean_verdict_prob_mass = 0.9929`, `0.0%` unparseable) **completely eliminates `Phi-4`'s positive inspection shift (`0/18` positive cells!)**: `16/16` nonzero cells shift strictly NEGATIVE across all `3` readers × `3` baselines × `2` benchmarks (slashing BOTH `d-` and `d+` adoption), falsifying BOTH `H_2A_FAMILY_INVERSION` (`M_family = 62.5%` vs. `100.0%` `M_reset_pooled`/`M_reset_per_reader`/`M_majority`; matched-baseline `Phi - Qwen` `-24.1 pp` MBPP+, `+10.7 pp` NS HE+) and symmetric midpoint `H_2A_RESET` (`0/3` slopes `<= 0.40`, `qwen_rises_from_skeptical = False`).
  - Exposes extreme `Llama-8B` `direct_1tok` option-order bias (`+50.0/+76.3 pp` `d+`, `+27.6/+50.0 pp` `d-`, slashed to `-1.7/+2.6 pp` by 2-turn inspect) — **must disclose and mandate 50/50 counterbalancing in Paper 5 (`DE-039`)**.
  - Kills `RQ C`: excess non-tie rank flips stay `+0.9..+3.8 pp` (`0/3 >= +5 pp`).

---

## 1. Round 8 Blocking Experiments (`EXP-095` — `E1`, `E2`, & `E5` COMPLETED at `$0.00` SIUC!)

Both blocking confounds (`E1` & `E2`) and the cross-drafter check (`E5`) are **COMPLETED & independently audited** (`#339`, `#341`):

- [x] **`E1` — Prompt-clause ablation (`COMPLETED`, `EXP-095` Stage 1, `phase1_pilot/results/exp095_e1_clause_deconfound.json`, `CLM-210`, `$0.00` SIUC `j-19f38886`, `0.9164 GPU-hrs`):**
  - **Exact audited result (`E1_GATE = PACKAGE_INTERACTION`, `n=160`, `5,760` gens, `0.0%` unparseable):**
    - On `EXP-085`'s exact bundle (`e1_000_clean_pass -> e1_111_legacy_checker`), dropping `"showing brief steps"` and adding `"Follow"` carry ~equal main effects across all 3 readers (`Qwen-7B`: `-6.88 / -6.88 pp` [`p_holm=0.0425/0.0055`]; `Phi-4`: `-5.16 / -5.16 pp` [`p_holm=1.0`, 3-way `BFV = -13.13 pp`, while `Δ_follow` alone drives `-36.7` of `-65.0` tok]; `Llama-8B`: `-6.88 / -6.56 pp` [`p_holm=0.0180/0.0333`]).
    - **Crucial pure-deference confirmation:** Holding `"showing brief steps"` AND the short banner 100% constant (`e1_follow_para2` / `e1_follow_para3`), pure deference wording *alone* still collapses accuracy across all 3 readers: `Phi-4` `100.0% -> 89.4% / 86.3%`, `Qwen-7B` `98.1% -> 93.1% / 74.4%`, `Llama-8B` `80.0% -> 61.3% / 26.3%`.
  - **Post-`E1` framing rule applied:** Report `EXP-085`'s exact orthogonal `2×2×2` decomposition honestly as a *deferral instruction package* (`PACKAGE_INTERACTION`) alongside the pure-deference paraphrase collapse (`para2`/`para3`), supporting the full 9-page paper!
- [x] **`E2` — Accept-interface controls + `MATH-500` natural stream + `H1`–`H5` (`COMPLETED`, `EXP-095` Stage 2, `phase1_pilot/results/exp095_e2_margin_math_4readers.json`, `CLM-211`–`213`, `DE-037`, `$0.00` SIUC `j-c7ec200e`, `6.8148 GPU-hrs`, 4 core readers):**
  - **`H1` (`PURE_THRESHOLD_SHIFT`, nuanced `2+2` split) & Badge vs. Permission:** Pure `PASS` badge under identical neutral wording shifts `acc@pi_nat` by only **`+1.15 pp` mean** (`Qwen-7B +0.49 pp`, `Qwen-14B +4.17 pp`, `Phi-4 +0.85 pp`, `Llama-8B -0.91 pp`). Under `no_badge_follow_check` (`0` badge!), `Qwen-7B/14B` & `Llama-8B` still collapse to **`97.4%–100.0%` `d-` adoption**, while `Phi-4` keeps `+41.9 pp` (`Qwen-1.5B`) / `+33.7 pp` (`Llama-3.2-3B`) with a `+17.9/+20.5 pp` `pass_badge × follow` lift. First-token AUROC stays **`0.667–0.769`** (`2/4` pure threshold shift `Qwen-14B`/`Llama-8B`, `2/4` threshold + mild compression `Qwen-7B`/`Phi-4`; verdict mass `0.66–1.00`, `arXiv:2610.00054`).
  - **`H5` (`CLM-212`, family-inversion interpretation now SUPERSEDED by `EXP-097` `CLM-217` / `DE-039`):** Raw `EXP-095` counts (`Qwen-7B -39.3..-3.4 pp`, `Qwen-14B -39.3..-9.4 pp`, `Phi-4 +13.7..+42.7 pp`) replicated `EXP-094` `12/12` under the mismatched sentinel-vs-`VERDICT:` interface (note `p2` `Qwen-14B` flips `-11/117 -> +1/117` under matched `p2` direct per `CLM-214`), **and `EXP-097` Module 3 proved this apparent family sign inversion was a format-mismatch artifact** — under format-matched 50/50 counterbalanced 1-token verdicts, `Phi-4`'s positive shift disappears (`0/18` positive, `16/16` nonzero strictly negative). Report `EXP-095` -> `EXP-097` cleanly as a methodological discovery (`DE-039`)!
  - **`H2` (`KILL`, `DE-037`) & `H3` (`KILL`, `5/10`):** Offline step-0 margin routing achieves `81.3%–84.7%` on `MBPP+`, **but live step-0-only logit bias (`δ=-14..-21.5`) collapses** (`0.0%` `Qwen-7B`, `6.5%` `Qwen-14B`, `13.0%` `Phi-4` `MATH-500` `79%` unparseable) onto unbiased 3–4 token BPE fragments; `c*` selection hit `5/10` (`50%`).
  - **`H4` (`H4_ceiling = PASS` `0` violations; `H4_math_flops = OVERSIGHT_MECHANISM_ONLY`):** Matched `MATH-500` natural stream (`200` tasks) stayed at **`1.240×–1.448×`** (`0/4 < 1.00×`) — **permanently locking Paper 5 as an oversight/decision paper (cut all FLOPs-efficiency claims)**.
- [x] **`E3` — Matched natural-stream evaluation (`COMPLETED` on `MATH-500` in `EXP-095` `E2`, `0/4 < 1.00×` FLOPs):** Confirms we must **cut all `K4` efficiency/deployment claims** and keep Paper 5 strictly as an oversight paper.
- [x] **`E4` — Frontier API readers (`COMPLETED`, `EXP-099`, `b5deaba`, `$5.7463 / $6.25`, `2,944/2,944` calls, `0` thinking tokens):** `claude-sonnet-5-5` & `claude-haiku-5-5` on `EXP-097` exact paired subsets (`MBPP+ n=40`, `HE+ n=24`). M1: `4/4` frontier cells `RETAIN`-dominated (`8/10` total across 5 models) with flagged `d+` wipeout (`-12.5/-8.3 pp` Sonnet, `-20.0/-4.2 pp` Haiku; `H_E4_A1=PARTIAL_DIRECTIONAL` under `n=40/24` & HE+ `100%` ceiling). M2: sharp Haiku-vs-Sonnet phase split (`claude-haiku-5-5` replicates `8B–14B` downward conservatism, `-4.8 pp` strict both-parseable mean `ΔJ`; `claude-sonnet-5-5` improves discrimination, `+9.1 pp` both-parseable across `5/6` cells / `+13.6 pp` raw across `6/6`, with `8.3%–25.0%` direct prose truncation disclosed). Integrated into `main.tex` Section 6.3, Table 4, and Fig. 5.
- [x] **`E5` — Second writer family (`COMPLETED` in `EXP-095` `E2`, `unsloth/Llama-3.2-3B-Instruct`, `n=83`):** Cleanly replicates `Qwen-1.5B` (`Qwen-7B/14B/Llama-8B` `0.0 pp` gap under `follow_check`, `Phi-4` `+33.7 pp`, and `H5` `3/3` cross-drafter sign reversal), ruling out Qwen self-preference!
- [x] **Do NOT run `E7` (topping up `n=109 -> 120`):** Keep `EXP-094` `n=109` (`K0=EXPLORATORY_ONLY`); note `EXP-095` `E2` independently drew a fresh `seed=2095` pool with `n=117` (`MBPP+` primary), `n=83` (`Llama-3.2-3B`), and `n=76` (`HumanEval+`).

---

## 2. Mandatory Zero-GPU Fixes & Scope Cuts

### Misquoted `EXP-082` Banner Line References (Current `main.tex`)
- [ ] **`main.tex` L134 & L330:** Quote `[ARITHMETIC CHECK: PASS]` without disclosing the full `legacy_checker` permission-to-defer bundle (`"If the check reports PASS, you may build on... Follow the check result"` and omission of `"showing brief steps"`). Replace with **Figure 1** showing the exact prompts side by side with every token difference highlighted.

### Sections & Overstated Claims to Cut
- [ ] Cut **sensors** (`EXP-084`), **discrete notes** (`EXP-079`–`081`), **Wikispeedia** (`EXP-064`–`075`), and the **five-step audit protocol**.
- [ ] Cut overclaiming phrases: `"live proof"`, `"we prove"`, `"authority rubber-stamping"`, `"silences skepticism"`.
- [ ] Cut `"zero-information warning"` — the actual prompt instructs `"Verify or correct it as needed"`.
- [ ] Cut `"the fix is asymmetric verification reporting"` (`EXP-085` measured `+0.83 pp`, CI `[-1.17, +2.84]`).
- [ ] Cut all efficiency claims and **`K4` population-mixed comparisons** unless `E3` runs (`pi_nat` `81.8%` / `67.2%` comes from all tasks, whereas `solve_scratch`, `CoT`, and `Bo4` come only from the `n=109` / `n=68` paired subsets).
- [ ] Cut `"beats hidden-state probes"` (`arXiv:2612.01106`'s `0.64` is on different models and items; make no numerical comparison).
- [ ] Move **`EXP-083`** to the appendix (only 12 hidden escapes; no significant contrast).

### Quantitative & Framing Corrections Verified on Disk
- [ ] **Saturated-cell `K2` AUROC (`3/6`, not universal):** Report all six saturated cells (`0.578, 0.809, 0.670, 0.662, 0.514, 0.588`). Correct the neutral-arm AUROC range for Qwen/Phi-4 to **`0.706`–`0.824`** (not `0.716`–`0.824`).
- [ ] **`symmetric_1tok_verdict` baseline:** Against `clean_accept_direct`, it widens the gap in `5/8` cells and **narrows** it in `3/8` cells (Phi-4 `43.1 -> 30.3 pp` MBPP+, `61.8 -> 48.5 pp` HE+; Llama HE+ `30.9 -> 7.4 pp`). Do not claim it universally unlocks `4/4` readers over neutral accept.
- [ ] **`EXP-091` `r=0.9555`:** Near-automatic because both curves are linear in designed $\pi$ by construction. Reframe "Sign-Flip Law" as **"first-order accounting decomposition"**, lead with the nine `EXP-087` cells, and report Llama's `24.56 pp` crossing-point miss.
- [ ] **Family over scale:** State only *"Qwen-7B and Qwen-14B both saturated; Phi-4 did not"* (unless `EXP-095` adds 32B cleanly).
- [ ] **Neutral wording disclosure:** When noting `0/4` full rubber-stamping under neutral wording, explicitly report that Qwen-7B still adopted **`75.2%`** of wrong MBPP+ drafts and Qwen-14B **`60.6%`**.
- [ ] **PASS badge null:** Report *"no detected effect"* with confidence intervals (`Holm p=1.0` is not equivalence).

---

## 3. Statistical & Preregistration Discipline

- [ ] Declare **one primary contrast family** per experiment; apply Holm-Bonferroni within it and label all secondary contrasts descriptive.
- [ ] Use **exact McNemar tests** with **Agresti-Min intervals** for paired differences.
- [ ] Report exact 95% lower bounds on ceiling cells (`109/109 -> ~96.7%`, `68/68 -> ~94.7%`).
- [ ] Bootstrap by **task** keeping all readers on a task together (the nine `EXP-087` cells are not independent).
- [ ] Report the four math templates separately (four clusters cannot support template-level inference).
- [ ] Never pool `MBPP+` with `HumanEval+`.
- [ ] Include verbatim disclosure in the main text: *"We preregistered 120 paired MBPP+ tasks and obtained 109, so under our own rule these results are exploratory. HumanEval+ (68 pairs) is a separate replication."*
- [ ] Do **not** cite HumanEval+'s `K0=PASS_PRIMARY` (its preregistered threshold was `1`).

---

## 4. Missing Citations to Read in Full & Integrate (12+ Papers)

Read each full paper before citing (repo notes currently rest on abstracts/summaries):

### Core Neighbors (5)
1. [ ] **`arXiv:2604.01029`** (*Revision or Re-Solving?*) — closest neighbor; separates re-solving from draft content while we hold the draft fixed and vary authorization and output format.
2. [ ] **`arXiv:2603.00539`** (*Overcorrection*) — predicted our `K3` (`inspect_then_accept`) failure; present `K3` as a paired confirmation, not a discovery.
3. [ ] **`arXiv:2603.14893`** (*Threshold vs. sensitivity*) — owns the signal-detection framing; we add first-token margins when greedy choices saturate.
4. [ ] **`arXiv:2612.01106`** (*Hidden-state probes*) — related evidence of internal correctness signal; make no numerical comparison.
5. [ ] **`arXiv:2606.01637`** (*Easier to Mislead*) — **apparent conflict** (authority labels raise adoption whereas our plain badge did not); reconcile differences in labels and prompts in the main text.

### Routing, Deferral, Code Review & Benchmarks (7 + EvalPlus)
6. [ ] **`arXiv:2006.01862`** (*Learning to Defer*)
7. [ ] **`arXiv:2305.05176`** (*FrugalGPT*)
8. [ ] **`arXiv:2310.12963`** (*AutoMix*)
9. [ ] **`arXiv:2410.10347`** (*Unified Routing*)
10. [ ] **`arXiv:2512.02304`** (*When Does Verification Pay Off?*)
11. [ ] **`arXiv:2607.20852`** (*Code Monitor Red Teaming*)
12. [ ] **`arXiv:2603.18740`** (*Framing Effects*) + **EvalPlus** (Liu et al.)

### Additional 2025–2026 Concurrent Work Flagged in Round 8–9 Novelty Audits
- [x] Logged in `research/PRIOR_ART.md` §§6–7 (`arXiv:2610.15415` FlipAct SDT, `arXiv:2608.16003` prior audit-repair leniency, `arXiv:2609.18204` procedural traces & criterion, `arXiv:2610.00054` first-token verdict mass, `arXiv:2508.02087` two-stage sycophancy, `arXiv:2605.09702` logistic judge calibration, plus Round 9 §7 citations `2607.26117` *Try Again, Don't Look Back*, `2610.38076` *Prompt Lottery*, `2610.32114`, `2509.18851`, `2609.33126`, `2610.35716`) — read full PDFs and integrate explicitly when rewriting `main.tex`.

---

## 5. Rewrite Plan (Fresh `main.tex` — 100% Experimentally Ready!)

- [ ] **Start from an empty `main.tex`** (editing `e136c9c` carries over stale framing) — **do NOT cite superseded `CLM-178` bare-`PASS` attribution or superseded `CLM-212` family-inversion interpretation!**
- [ ] **Figures & Tables (updated with `EXP-097` + `r9_evidence_boundary_audit`):**
  - Fig. 1: Side-by-side prompt comparison with exact diffs highlighted (`EXP-085` `E1` + `EXP-097` `RQ B` `continue_guard` + format-matched `2A`).
  - Fig. 2: `EXP-085`/`095 E1` paired effects by reader (badge vs. deferral bundle vs. pure-deference `para2`/`para3`) + **`EXP-097` Module 2 (`RQ B`)** `correct_subtotal` premature stopping vs. `continue_guard` wrong-subtotal propagation (`DE-038`).
  - Fig. 3: Correct vs. wrong draft acceptance & first-token margins by reader, wording, and drafter (`EXP-094` + `EXP-095 E2`, with exact `96.39%–100.0%` floor and badge CIs).
  - Fig. 4: **`EXP-097` Module 1 (`RQ A` + Theorem M1)** — bare vs. flagged anchoring vs. `d+` scaffold wipeout & `4/6` `retain_dominated_everywhere_lambda0=True` phase diagram + `EXP-087` first-order accounting.
  - Fig. 5 / Table 3: **`EXP-097` Module 3 (Format-Matched `2A`)** — how 1-token verdict parity + 50/50 counterbalancing eliminates `Phi-4`'s positive inspection shift (`0/18` positive; uniform downward conservatism) and exposes `Llama-8B` `+50/+76 pp` option-order bias (`DE-039`).
  - Table 1: Datasets, sample sizes, draft accuracy, readers, sandbox re-verification hygiene (`0` residual contradictions in `EXP-097`), and preregistration status.
  - Table 2: All AUROCs & offline `delta_cv_oof_acc` (`80.61%–84.65%`) vs. live step-0 BPE collapse (`DE-037`).
  - Appendix: Full prompts, every contrast, `EXP-083`, `EXP-096` sub-Gaussian upper-tail vs. lower-tail box, `Phi-4` HE+ prevalence weighting sensitivity (`+4.53 -> +0.19 -> -2.17 pp`), and preregistration deviations.
- [ ] **Structure:** 9-page main paper organized around *"What should an oversight system tell the next-stage model?"* (Intro/prompts, Related work, Setup/stats, Badge vs. deference & premature stopping [`E1`/`E2`/`RQ B`], When deferral helps & rejected-draft withholding [`EXP-087`/`RQ A`/Thm M1], Interfaces, margins & format-matched inspection [`EXP-094`/`095`/`2A`/`DE-037`/`DE-039`], Limitations/conclusion).
- [ ] **Final gate:** Obtain one hostile outside review before submitting.
