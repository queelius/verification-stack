# Pre-Submission Status & Gap Checklist (`passing-checks-worse-decisions`)

*Source audit: independent portfolio and gap review (`claude-opus-5-6`, repo HEAD `8b51494`).*

> [!CAUTION]
> **Do NOT submit `main.pdf` (`e136c9c`).** Its causal claim (bare `PASS` badge induces rubber-stamping) was superseded by `EXP-085` (`CLM-184`), its five-domain scope diffuses the argument, and two prompt confounds (`E1`, `E2`) must be closed in `EXP-095` before rewriting from an empty `main.tex`.

- **Tier:** Tier 1 (Flagship)
- **Target venue:** COLM 2027 (fallback: ACL Rolling Review for ACL/EMNLP; confirm all submission dates before adding a `deadline` field to `~/github/pubs/`).
- **Working rewrite title:** *Permission to Defer: Instructions, Not a PASS Badge, Make Language Models Accept Wrong Drafts*
- **Thesis to defend (pending `E1`):**
  > A PASS badge alone had no detectable effect. Instructions that authorize deferral changed what readers accepted, sometimes completely. Whether that helps depends on draft quality relative to the reader's own ability.

---

## 1. Blocking Experiments (`EXP-095`)

Run and audit `E1` and `E2` before touching `main.tex`:

- [ ] **`E1` — Prompt-clause ablation (~$1, FATAL if missing):**
  - **Why:** `EXP-085` changed a bundle, not a single clause (`exp085_asymmetric_verification.py` L242 vs. L988–1022). Compared with clean math prompts, `legacy_checker` changed the banner length, added a checker preamble, added `FAIL` rules, added `"Follow the check result"`, and **dropped `"showing brief steps"`** (which alone could explain Phi-4 dropping from `198.7` to `134.8` tokens).
  - **Design:** Cross permission clause, `"Follow the check result"`, and `"showing brief steps"` (8 cells) plus 3 paraphrases on saved math drafts across 3 readers.
  - **Post-`E1` decision rule:**
    - Permission clause drives it -> write the full 9-page paper under the working title above.
    - Dropping `"showing brief steps"` drives it -> retitle around lost reasoning effort and use the 4-page short format.
    - Only the combination works -> claim a *"deferral instruction package"* and state so plainly.
- [ ] **`E2` — Accept-interface controls (~$1–2, NEAR-FATAL if missing):**
  - **Why:** In `EXP-094`, `clean_accept_direct` asked whether the draft is `"completely correct"`, whereas `perm_accept_direct` instructed `"follow the check result: output ONLY ACCEPT_DRAFT to adopt"` alongside an always-`PASS` badge — reviewers will call `100%/100%` simple obedience.
  - **Design:** Cross `{PASS, FAIL, no badge}` with `{"is it correct?" / "you may adopt" / "follow check result"}` on the saved 177 pairs (`MBPP+` + `HumanEval+`), plus first-token verdict-mass reporting (`arXiv:2610.00054`).
- [ ] **`E3` — Matched natural-stream run (~$2–3, ONLY if keeping a value/efficiency claim):** One draft per task on all visible-pass tasks with matched `solve_scratch` baselines (otherwise cut all `K4` efficiency/deployment claims).
- [ ] **`E4` — Frontier API readers (~$3–8, high reviewer demand):** Run 1–2 frontier API readers on the core arms.
- [ ] **`E5` — Second writer family (~$4–6, optional if budget remains):** Rule out single-family writer effects.
- [x] **Do NOT run `E7` (topping up `n=109 -> 120`):** Topping up after inspecting results looks like optional stopping. Keep `n=109` and disclose `K0=EXPLORATORY_ONLY`.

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
- [ ] Check and position against `arXiv:2610.15415` (FlipAct SDT), `arXiv:2608.16003` (prior audit-repair leniency), `arXiv:2609.18204` (procedural traces & criterion), `arXiv:2610.00054` (first-token verdict mass), and `arXiv:2508.02087` (two-stage sycophancy).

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
