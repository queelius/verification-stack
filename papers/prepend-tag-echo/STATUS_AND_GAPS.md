# Workshop-Readiness Status & Gap Checklist (`prepend-tag-echo`)

*Source audit: independent portfolio and gap review (`claude-opus-5-6`, repo HEAD `8b51494`).*

- **Tier:** Tier 2 — Mechanistic interpretability workshop (or Zenodo technical note if workshop submission is declined/skipped).
- **Release timing:** **Hold until flagship [`passing-checks-worse-decisions/`](../passing-checks-worse-decisions/) is submitted.**
- **Claim hygiene:** **ZERO superseded claims.** Note that `research/FINDINGS_DOSSIER.md` previously warned that legacy drafts predated `CLM-042/089/095` supersessions; inspection of `main.tex` confirmed this draft uses **none** of those superseded claims.
- **What holds cleanly:** Repeated-prompt `<` tag echo runs at `55%`–`100%` across four model families (`1.5B`–`14.7B`) and drops to `0%` when the thought is placed before the prompt; zero-ablating induction heads found on disjoint random-token sequences sharply suppresses echo relative to layer-matched random heads.

---

## Required Revisions Before Release

- [ ] **Report the full `K` ablation curve (`K ∈ {0, 4, 8, 16, 32}`):**
  - The current abstract/headline drops of `-62.3 pp` (`Qwen2.5-1.5B`) and `-88.0 pp` (`SmolLM2-1.7B`) pick a different `K` for each model.
  - Report the full sweep transparently: at `K=8`, echo drops are `-62.3 pp` (Qwen) and `-32.0 pp` (SmolLM2); at `K=32`, echo drops are `-15.7 pp` (Qwen) and `-88.0 pp` (SmolLM2).
- [ ] **Discuss `Qwen2.5-1.5B` `K=32` collateral accuracy collapse:**
  - At `K=32` on Qwen, ablating top induction heads drops GSM8K accuracy to **`1.0%`** versus **`9.0%`** for layer-matched random heads. Discuss this explicitly as evidence of why layout changes beat surgical head ablation.
- [ ] **State design-by-construction vs. mechanistic contribution plainly:**
  - Acknowledge that moving the thought before the prompt removes the repeated-prefix copy source by design; the causal induction-head mechanism and ablation collateral-damage tradeoff are the empirical contributions.
- [ ] **Demote the `EXP-022` RL section to one appendix paragraph:**
  - Its `+9.0 pp` gain has Bonferroni-adjusted `p = 0.136` (12 tests) and is the primary surface of overlap with `TRIP`. Keeping the main body focused on placement and induction heads makes the paper sharper and cleaner.
- [ ] **Add confidence intervals** on main placement and ablation metrics.
- [ ] **Add one sentence on the negative `EXP-057` raw-code result:**
  - Note candidly that in subsequent raw-code RL (`EXP-057`), a model's own prepended note hurt relative to both no note and a swapped note across `3/3` seeds — bounding the scope of placement gains.
- [ ] **Add `TRIP` (`arXiv:2612.05253`) citation with neutral provenance wording:**
  - Include this exact neutral wording once (in Related Work or a footnote); leave GitHub push IDs and event hashes out of the paper (those live in [`research/PREPEND_HISTORY.md`](../../research/PREPEND_HISTORY.md)):
    > Our public repository contains prepended-thought experiments dated 30 November to 2 December 2026. TRIP (posted 3 December 2026) studies a related layout at much larger scale. Earlier work already rewarded thoughts using future text. We make no priority claim, and the dates do not establish influence in either direction.
- [ ] **Update legacy repository URLs in `main.tex`:**
  - Replace `https://github.com/queelius/big-probs` / `queelius/big-probs` (`main.tex` L253, L283) with `https://github.com/queelius/verification-stack` / `queelius/verification-stack`.

---

## Optional (Not Required for a Workshop)

- [ ] 8B-scale causal induction-head ablation (helpful if compute is spare, not blocking for a workshop paper).
