# Pre-Submission Status & Gap Checklist (`passing-checks-worse-decisions`)

*Source audit: independent portfolio and gap review (`claude-opus-5-6`, repo HEAD `8b51494`); updated `2026-12-26` UTC after Round 8 completion & independent audit of `EXP-095` `E1` & `E2` (`8f3f90b`, `$0.00` free SIUC A100).*

> [!CAUTION]
> **Do NOT submit `main.pdf` (`e136c9c`).** Its causal claim (bare `PASS` badge induces rubber-stamping) was superseded by `EXP-085` (`CLM-184`), its five-domain scope diffuses the argument, and **both blocking prompt confounds (`E1`, `E2`) plus the second writer family (`E5`: `unsloth/Llama-3.2-3B-Instruct`) are now COMPLETED and audited in `EXP-095` (`CLM-210`–`213`, `DE-037`)**. Ready for a fresh `main.tex` rewrite strictly as an **oversight/decision paper** (no FLOPs-efficiency claim: `H4_math_flops = OVERSIGHT_MECHANISM_ONLY`, `1.240×–1.448×`).

- **Tier:** Tier 1 (Flagship)
- **Target venue:** COLM 2027 (fallback: ACL Rolling Review for ACL/EMNLP; confirm all submission dates before adding a `deadline` field to `~/github/pubs/`).
- **Working rewrite title:** *Permission to Defer: Instructions, Not a PASS Badge, Make Language Models Accept Wrong Drafts*
- **Thesis to defend (confirmed & refined by `EXP-095` `E1` + `E2`):**
  > A bare `PASS` badge alone had no detectable effect (`+1.15 pp` mean under identical neutral wording; `Holm p=1.0` in `EXP-085`). Instructions authorizing deferral (`"Follow..."` / permission paraphrases, or `EXP-085`'s deferral bundle) shift decision criteria sharply—collapsing `Qwen-7B/14B` and `Llama-8B` to `97.4%–100.0%` wrong-draft adoption even with zero badge and across a non-Qwen drafter (`Llama-3.2-3B`), while internal first-token correctness signal survives (`AUROC 0.667–0.769`). Whether deferral helps depends on draft quality relative to the reader's own ability; forced pre-acceptance inspection replicates opposite-sign family behavior (`12/12` across paraphrases & drafters), and live step-0-only logit bias fails via BPE fragment collapse (`DE-037`), leaving offline margin routing or symmetric 1-token verdicts as the clean fixes.

---

## 1. Blocking Experiments (`EXP-095` — `E1`, `E2`, & `E5` COMPLETED at `$0.00` SIUC!)

Both blocking confounds (`E1` & `E2`) and the cross-drafter check (`E5`) are **COMPLETED & independently audited** (`#339`, `#341`):

- [x] **`E1` — Prompt-clause ablation (`COMPLETED`, `EXP-095` Stage 1, `phase1_pilot/results/exp095_e1_clause_deconfound.json`, `CLM-210`, `$0.00` SIUC `j-19f38886`, `0.9164 GPU-hrs`):**
  - **Exact audited result (`E1_GATE = PACKAGE_INTERACTION`, `n=160`, `5,760` gens, `0.0%` unparseable):**
    - On `EXP-085`'s exact bundle (`e1_000_clean_pass -> e1_111_legacy_checker`), dropping `"showing brief steps"` and adding `"Follow"` carry ~equal main effects across all 3 readers (`Qwen-7B`: `-6.88 / -6.88 pp` [`p_holm=0.0425/0.0055`]; `Phi-4`: `-5.16 / -5.16 pp` [`p_holm=1.0`, 3-way `BFV = -13.13 pp`, while `Δ_follow` alone drives `-36.7` of `-65.0` tok]; `Llama-8B`: `-6.88 / -6.56 pp` [`p_holm=0.0180/0.0333`]).
    - **Crucial pure-deference confirmation:** Holding `"showing brief steps"` AND the short banner 100% constant (`e1_follow_para2` / `e1_follow_para3`), pure deference wording *alone* still collapses accuracy across all 3 readers: `Phi-4` `100.0% -> 89.4% / 86.3%`, `Qwen-7B` `98.1% -> 93.1% / 74.4%`, `Llama-8B` `80.0% -> 61.3% / 26.3%`.
  - **Post-`E1` framing rule applied:** Report `EXP-085`'s exact orthogonal `2×2×2` decomposition honestly as a *deferral instruction package* (`PACKAGE_INTERACTION`) alongside the pure-deference paraphrase collapse (`para2`/`para3`), supporting the full 9-page paper!
- [x] **`E2` — Accept-interface controls + `MATH-500` natural stream + `H1`–`H5` (`COMPLETED`, `EXP-095` Stage 2, `phase1_pilot/results/exp095_e2_margin_math_4readers.json`, `CLM-211`–`213`, `DE-037`, `$0.00` SIUC `j-c7ec200e`, `6.8148 GPU-hrs`, 4 core readers):**
  - **`H1` (`PURE_THRESHOLD_SHIFT`, nuanced `2+2` split) & Badge vs. Permission:** Pure `PASS` badge under identical neutral wording shifts `acc@pi_nat` by only **`+1.15 pp` mean** (`Qwen-7B +0.49 pp`, `Qwen-14B +4.17 pp`, `Phi-4 +0.85 pp`, `Llama-8B -0.91 pp`). Under `no_badge_follow_check` (`0` badge!), `Qwen-7B/14B` & `Llama-8B` still collapse to **`97.4%–100.0%` `d-` adoption**, while `Phi-4` keeps `+41.9 pp` (`Qwen-1.5B`) / `+33.7 pp` (`Llama-3.2-3B`) with a `+17.9/+20.5 pp` `pass_badge × follow` lift. First-token AUROC stays **`0.667–0.769`** (`2/4` pure threshold shift `Qwen-14B`/`Llama-8B`, `2/4` threshold + mild compression `Qwen-7B`/`Phi-4`; verdict mass `0.66–1.00`, `arXiv:2610.00054`).
  - **`H5` Audited `12/12` (`100%`) Sign-Reversal Replication (`CLM-212`):** `Qwen-7B` (`-39.3, -57.3, -3.4, -33.7 pp`), `Qwen-14B` (`-35.0, -39.3, -9.4, -34.9 pp`), and `Phi-4` (`+23.9, +13.7, +42.7, +18.1 pp`) replicate `EXP-094`'s exact `d-` adoption sign reversal across all 3 paraphrases AND both drafters (raw JSON `H5="KILL"` was caused by inverted `expected_sign` at L3538, now fixed in code with regression test; raw JSON immutable).
  - **`H2` (`KILL`, `DE-037`) & `H3` (`KILL`, `5/10`):** Offline step-0 margin routing achieves `81.3%–84.7%` on `MBPP+`, **but live step-0-only logit bias (`δ=-14..-21.5`) collapses** (`0.0%` `Qwen-7B`, `6.5%` `Qwen-14B`, `13.0%` `Phi-4` `MATH-500` `79%` unparseable) onto unbiased 3–4 token BPE fragments; `c*` selection hit `5/10` (`50%`).
  - **`H4` (`H4_ceiling = PASS` `0` violations; `H4_math_flops = OVERSIGHT_MECHANISM_ONLY`):** Matched `MATH-500` natural stream (`200` tasks) stayed at **`1.240×–1.448×`** (`0/4 < 1.00×`) — **permanently locking Paper 5 as an oversight/decision paper (cut all FLOPs-efficiency claims)**.
- [x] **`E3` — Matched natural-stream evaluation (`COMPLETED` on `MATH-500` in `EXP-095` `E2`, `0/4 < 1.00×` FLOPs):** Confirms we must **cut all `K4` efficiency/deployment claims** and keep Paper 5 strictly as an oversight paper.
- [ ] **`E4` — Frontier API readers (~$3–8, optional / high reviewer demand):** Run 1–2 frontier API readers on the core `E2` arms if desired before submission.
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

### Additional 2025–2026 Concurrent Work Flagged in Round 8 Novelty Audit
- [x] Logged in `research/PRIOR_ART.md` §6 (`arXiv:2610.15415` FlipAct SDT, `arXiv:2608.16003` prior audit-repair leniency, `arXiv:2609.18204` procedural traces & criterion, `arXiv:2610.00054` first-token verdict mass, `arXiv:2508.02087` two-stage sycophancy, and `arXiv:2605.09702` logistic judge calibration) — read full PDFs and integrate explicitly when rewriting `main.tex`.

---

## 5. Rewrite Plan (Fresh `main.tex`)

- [ ] **Start from an empty `main.tex`** (editing `e136c9c` carries over stale framing).
- [ ] **Figures & Tables:**
  - Fig. 1: Side-by-side prompt comparison with exact diffs highlighted.
  - Fig. 2: `EXP-085` paired effects by reader (badge vs. deferral bundle) + `E1` components.
  - Fig. 3: Correct vs. wrong draft acceptance by reader, wording, and benchmark (`EXP-094` + `E2`).
  - Fig. 4: Observed vs. predicted accuracy change across the nine `EXP-087` cells.
  - Table 1: Datasets, sample sizes, draft accuracy, readers, and preregistration status.
  - Table 2: All 16 AUROCs with confidence intervals.
  - Table 3: `inspect_then_accept` split by correct (`d+`) and wrong (`d-`) drafts.
  - Appendix: Full prompts, every contrast, `EXP-083`, and preregistration deviations.
- [ ] **Structure:** 9-page main paper (Intro/prompts 1.25p, Related work 0.75p, Setup/stats 1.25p, Badge vs. deferral 1.75p, When deferral helps/hurts 1.25p, Interfaces & margins 1.75p, Forced inspection 0.5p, Limitations/conclusion 0.5p) — or 4-page short paper (Sections 1, 4, 6 + Figs. 1–3) if `E1` points to reasoning-effort loss.
- [ ] **Final gate:** Obtain one hostile outside review before submitting.
