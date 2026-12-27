# Workshop-Readiness Status & Gap Checklist (`prepend-tag-echo`)

*Source audit: independent portfolio and gap review (`claude-opus-5-6`, repo HEAD `8b51494`); updated `2026-12-27` UTC after Round 9 **`EXP-098` (`2B`)** completion & independent audit (`aee6843`, `$0.00` free SIUC A100, `#383`).*

- **Tier:** Tier 2 (Lead #2 in the `26 -> 2+1` portfolio) — Mechanistic interpretability workshop (or Zenodo technical note if workshop submission is declined/skipped). **Experimentally READY for a clean workshop draft after `EXP-098` (`2B` COMPLETED)!**
- **Release timing:** **Hold until flagship [`passing-checks-worse-decisions/`](../passing-checks-worse-decisions/) is submitted.**
- **Claim hygiene:** **ZERO superseded claims.** Note that `research/FINDINGS_DOSSIER.md` previously warned that legacy drafts predated `CLM-042/089/095` supersessions; inspection of `main.tex` confirmed this draft uses **none** of those superseded claims.
- **What holds cleanly (`EXP-024`, `EXP-037`, **`EXP-098`** `CLM-218`–`219`):**
  1. Repeated-prompt `<` tag echo runs at `55%`–`100%` across four model families (`1.5B`–`14.7B`) and drops to `0%` when the thought is placed before the prompt (`EXP-024`).
  2. **`EXP-098` Test 1 (`T1 = PASS_GENERAL_PREFIX_COPYING`, `CLM-218`):** Replacing `<think>` with arbitrary non-semantic single tokens `X` (`mean_p_direct = 2.05e-8..3.01e-7 << 0.01`, `100%` exact position match, `prepend_x < 0.02%`) produces massive repeated-vs-non-repeated probability lifts across BOTH 7B–8B families and BOTH suites: `Qwen2.5-7B` GSM8K **`+28.6 pp [+23.0, +34.3]`** (Top-1 `+40.0 pp`, `0.65×` tag lift) & Cloze **`+26.7 pp [+19.8, +33.7]`** (Top-1 `+30.0 pp`, `4.43×` tag lift); `Llama-3.1-8B` GSM8K **`+59.5 pp [+54.5, +64.4]`** (Top-1 `+84.0 pp`, `1.40×` tag lift) & Cloze **`+29.4 pp [+25.2, +33.7]`** (Top-1 `+38.0 pp`, `3.92×` tag lift), alongside `+31.5..+53.9 pp` `neutral_word_w` lift — proving inline tag echo reflects general contextual prefix-copying induction rather than `<think>`-tag semantics alone.
  3. **`EXP-098` Test 2 (`T2 = PASS_8B_CAUSAL_ABLATION`, `CLM-219`):** Zero-ablating disjointly localized induction heads across the full `K ∈ {0, 2, 4, 8, 16, 32}` curve cleanly scales causal control to `7B–8B`: on `Llama-3.1-8B`, `K=4/8` crushes Inline Tag Echo **`69.0% -> 17.0%/7.0%`** (peak **`-63.7 pp`** vs. rand `70.7%` at `K=8`) and Cloze X-Echo **`+29.4 -> +4.4/+3.2 pp`** (`-25.9 pp` vs. rand), **doubles Inline GSM8K (`22.0% -> 44.0%/43.0%`)** with zero Prepend collateral (`46% -> 48%/47%` GSM8K, `88% -> 87%` Cloze), and incurs **`-14.0 pp` intact / `-11.3 pp` vs. rand** Prepend GSM8K collateral at `K=32` (`46.0% -> 32.0%`); on `Qwen2.5-7B`, ablation suppresses tag echo `54.0% -> 15.0% (K=8,16) -> 2.0% (K=32, -41.0 pp vs. rand)` and Cloze X-Echo `+26.7 -> +6.4 pp` without selective `K=32` Prepend collateral (`27.0% -> 25.0%`, `+5.0 pp` vs. rand `20.0%`).

---

## Completed Round 9 Mechanistic Upgrade (`2B` — `EXP-098`)

- [x] **`2B` Arbitrary-token `X`-echo control & 7B/8B full-`K` causal induction-head ablation (`COMPLETED`, `EXP-098`, `phase1_pilot/results/exp098_tag_echo_xcontrol_llama.{json,md}`, `CLM-218`–`219`, `$0.00` SIUC `j-bef6c04a`, `1.0153 GPU-hrs`, `#383`).**

---

## Required Revisions Before Release (Writing Only — Zero Further GPU Needed)

- [ ] **Integrate `EXP-098` (`CLM-218`–`219`) transparently, preserving all 5 `@round9-verifier-2` caveats (`#383`):**
  1. *Asymmetric `K=32` collateral:* Sharp selective `K=32` Prepend GSM8K damage holds on `Llama-3.1-8B` (`-14.0 pp` intact / `-11.3 pp` rand, echoing `EXP-037` `Qwen-1.5B`) but **not** on `Qwen2.5-7B` (`-2.0 pp` intact / `+5.0 pp` rand) or Llama Cloze (`0.0 pp`). Frame the takeaway accurately: optimal `K` is model-dependent (`K=4–8` on Llama nears `prepend` without collateral, but over-ablating to `K=32` degrades GSM8K by `-14 pp`), whereas `prepend` eliminates echo with zero circuit localization or `K`-tuning.
  2. *Llama `K=16/32` non-monotonic rebound:* Report the full `K ∈ {0, 2, 4, 8, 16, 32}` curve including the slight rebound at `K=16/32` (`14%/11%` tag echo, `+9.0/+10.1 pp` X-echo after troughing at `K=8` `7.0%` / `+3.2 pp`).
  3. *Qwen `K=4` random-control spike & 3-seed means:* Disclose that at Qwen `K=4`, random ablation raises tag echo (`54.0% -> 70.3%`), inflating the `-28.3 pp` vs-rand gap (vs. `-12.0 pp` intact), while `K=8/16/32` beat both intact (`-39/-39/-52 pp`) and random (`-27/-34/-41 pp`), and note 3-seed means are reported without per-seed std.
  4. *Cloze `3.9–4.4×` X/tag ratio context:* Cite GSM8K (`ratio=0.65×` Qwen, `1.40×` Llama with `+28.6/+59.5 pp` lift) alongside Cloze so readers see `T1` is not a small-denominator artifact from Cloze's small `tag_ref` lift (`+6.0/+7.5 pp`).
  5. *Scope bounds:* State clearly that `EXP-098` used `ablation_mode=zero` (no `mean`-ablation run), Test 2 X-echo sweep ran on Cloze-100 only, and on intact `Qwen-7B`, `prepend_clean` beats `inline_stem_restored` on GSM8K (`27%` vs. `13%`) while trailing on Cloze (`67%` vs. `78%`).
- [ ] **Report the full `K` ablation curve for `EXP-037` (`K ∈ {0, 4, 8, 16, 32}`) alongside `EXP-098` (`K ∈ {0, 2, 4, 8, 16, 32}`):**
  - The current abstract/headline drops of `-62.3 pp` (`Qwen2.5-1.5B`) and `-88.0 pp` (`SmolLM2-1.7B`) pick a different `K` for each model.
  - Report the full sweep transparently: at `K=8`, echo drops are `-62.3 pp` (Qwen) and `-32.0 pp` (SmolLM2); at `K=32`, echo drops are `-15.7 pp` (Qwen) and `-88.0 pp` (SmolLM2).
- [ ] **Discuss `Qwen2.5-1.5B` (`EXP-037`) & `Llama-3.1-8B` (`EXP-098`) `K=32` collateral accuracy collapse:**
  - At `K=32` on `Qwen2.5-1.5B`, ablating top induction heads drops GSM8K accuracy to **`1.0%`** vs. **`9.0%`** for layer-matched random heads; at `K=32` on `Llama-3.1-8B`, Prepend GSM8K drops `46.0% -> 32.0%` (`-14.0 pp` intact / `-11.3 pp` rand). Discuss both alongside `Qwen2.5-7B`'s asymmetry as evidence of why layout placement beats surgical head ablation.
- [ ] **State design-by-construction vs. mechanistic contribution plainly:**
  - Acknowledge that moving the thought before the prompt removes the repeated-prefix copy source by design; the general prefix-copying `X`-echo control, causal induction-head mechanism across `1.5B–8B`, and ablation collateral-damage tradeoff are the empirical contributions.
- [ ] **Demote the `EXP-022` RL section to one appendix paragraph:**
  - Its `+9.0 pp` gain has Bonferroni-adjusted `p = 0.136` (12 tests) and is the primary surface of overlap with `TRIP`. Keeping the main body focused on placement, `X`-echo, and induction heads makes the paper sharper and cleaner.
- [ ] **Add confidence intervals** on main placement and ablation metrics.
- [ ] **Add one sentence on the negative `EXP-057` raw-code result:**
  - Note candidly that in subsequent raw-code RL (`EXP-057`), a model's own prepended note hurt relative to both no note and a swapped note across `3/3` seeds — bounding the scope of placement gains.
- [ ] **Add `TRIP` (`arXiv:2612.05253`) & Dual-Route Induction (`arXiv:2504.03022`) citations with neutral provenance wording:**
  - Include this exact neutral wording once (in Related Work or a footnote); leave GitHub push IDs and event hashes out of the paper (those live in [`research/PREPEND_HISTORY.md`](../../research/PREPEND_HISTORY.md)):
    > Our public repository contains prepended-thought experiments dated 30 November to 2 December 2026. TRIP (posted 3 December 2026) studies a related layout at much larger scale. Earlier work already rewarded thoughts using future text. We make no priority claim, and the dates do not establish influence in either direction.
- [ ] **Update legacy repository URLs in `main.tex`:**
  - Replace `https://github.com/queelius/big-probs` / `queelius/big-probs` (`main.tex` L253, L283) with `https://github.com/queelius/verification-stack` / `queelius/verification-stack`.
