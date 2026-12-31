# Workshop & arXiv Readiness Status & Gap Checklist (`prepend-tag-echo`)

*Source audit: independent portfolio and gap review (`claude-opus-5-6`, repo HEAD `8b51494`); updated `2026-12-27` UTC after Round 9 `EXP-098` (`2B`) completion (`aee6843`, `$0.00` free SIUC A100, `#383`), Round 10 manuscript rewrite & verification (`#395`), Round 12 `$0` Workshop/arXiv polish (`EXP-055` `32B` behavioral persistence + verified prior-art citations from `#433`/`#434`), and Round 14 Codex `gpt-6.3-astra` Max audit cleanup (`#546`/`#548`, `2026-12-31` UTC).*

- **Status:** **Frozen — Workshop / arXiv Submission-Ready (Zero Open Blockers).**
- **Tier:** Tier 2 (Lead #2 in the `26 -> 2+1` portfolio) — Mechanistic interpretability Workshop / arXiv submission candidate. Experiments frozen; all experimental, citation, and prose gaps closed.
- **Release timing:** **Hold until flagship [`passing-checks-worse-decisions/`](../passing-checks-worse-decisions/) is submitted.**
- **Claim hygiene:** **ZERO superseded claims.** All numbers, confidence intervals, and vector PDF figures (`figs/fig1`–`fig4`) trace programmatically to committed JSONs (`EXP-014`, `EXP-022`, `EXP-024`, `EXP-037`, `EXP-055`, `EXP-057`, `EXP-098`) via [`make_figures.py`](make_figures.py).
- **What holds cleanly (`EXP-024`, `EXP-037`, `EXP-055`, `EXP-098` `CLM-218`–`219`):**
  1. Repeated-prompt `<` tag echo runs at `55.0%`–`100.0%` across four model families (`1.5B`–`14.7B`, `EXP-024`) and drops to `0.0%` (`[0.0, 3.7]%`) when the thought is placed before the prompt; on native `bfloat16` `Qwen2.5-32B` (`EXP-055`, single-step behavioral persistence probe), repeated-prompt `<` echo persists at `66.0%` (`[56.3, 74.5]%`) vs. `0.0%` (`[0.0, 3.7]%`) under thought-first (`31.0% -> 67.0%` first-token GSM8K accuracy, McNemar `37` vs. `1`, `p = 2.84e-10`), extending behavioral scale coverage to `1.5B`–`32B` across four families while causal head ablation covers `1.5B`–`8B`.
  2. **`EXP-098` Test 1 (`T1 = PASS_GENERAL_PREFIX_COPYING`, `CLM-218`):** Replacing `<think>` with arbitrary non-semantic single tokens `X` (`mean_p_direct = 2.05e-8..3.01e-7 << 0.01`, `100%` exact position match, `prepend_x < 0.02%`) produces large repeated-vs-non-repeated probability lifts across both 7B–8B families and both suites: `Qwen2.5-7B` GSM8K **`+28.6 pp [+23.0, +34.3]`** (Top-1 `+40.0 pp`, `0.65×` tag lift) & Cloze **`+26.7 pp [+19.8, +33.7]`** (Top-1 `+30.0 pp`, `4.43×` tag lift); `Llama-3.1-8B` GSM8K **`+59.5 pp [+54.5, +64.4]`** (Top-1 `+84.0 pp`, `1.40×` tag lift) & Cloze **`+29.4 pp [+25.2, +33.7]`** (Top-1 `+38.0 pp`, `3.92×` tag lift), alongside `+31.5..+53.9 pp` `neutral_word_w` lift.
  3. **`EXP-098` Test 2 (`T2 = PASS_8B_CAUSAL_ABLATION`, `CLM-219`):** Zero-ablating disjointly localized induction heads across the full `K ∈ {0, 2, 4, 8, 16, 32}` curve cleanly scales causal control to `7B–8B`: on `Llama-3.1-8B`, `K=4/8` crushes Inline Tag Echo **`69.0% -> 17.0%/7.0%`** (peak **`-63.7 pp`** vs. rand `70.7%` at `K=8`) and Cloze X-Echo **`+29.4 -> +4.4/+3.2 pp`** (`-25.9 pp` vs. rand), **doubles Inline GSM8K (`22.0% -> 44.0%/43.0%`)** with zero Prepend collateral (`46% -> 48%/47%` GSM8K, `88% -> 87%` Cloze), and incurs **`-14.0 pp` intact / `-11.3 pp` vs. rand** Prepend GSM8K collateral at `K=32` (`46.0% -> 32.0%`); on `Qwen2.5-7B`, ablation suppresses tag echo `54.0% -> 15.0% (K=8,16) -> 2.0% (K=32, -41.0 pp vs. rand)` and Cloze X-Echo `+26.7 -> +6.4 pp` without selective `K=32` Prepend collateral (`27.0% -> 25.0%`, `+5.0 pp` vs. rand `20.0%`).

---

## Completed Round 9 Mechanistic Upgrade (`2B` — `EXP-098`)

- [x] **`2B` Arbitrary-token `X`-echo control & 7B/8B full-`K` causal induction-head ablation (`COMPLETED`, `EXP-098`, `phase1_pilot/results/exp098_tag_echo_xcontrol_llama.{json,md}`, `CLM-218`–`219`, `$0.00` SIUC `j-bef6c04a`, `1.0153 GPU-hrs`, `#383`).**

---

## Completed Round 10 Workshop Rewrite Checklist (`#395`)

- [x] **Integrated `EXP-098` (`CLM-218`–`219`) transparently, preserving all 5 `@round9-verifier-2` caveats (`#383`):**
  1. Asymmetric `K=32` collateral (`Llama-3.1-8B` `-14.0 pp` intact / `-11.3 pp` rand & `Qwen2.5-1.5B` `1.0%` vs `9.0%` rand / `-19.0 pp` prepend vs. `Qwen2.5-7B` `-2.0 pp` intact / `+5.0 pp` rand & Llama Cloze `0.0 pp`).
  2. Full `K ∈ {0, 2, 4, 8, 16, 32}` curve including Llama `K=16/32` slight rebound (`14%/11%` tag echo, `+9.0/+10.1 pp` X-echo after `K=8` trough).
  3. Qwen `K=4` random-control spike (`54.0% -> 70.3%`) disclosed alongside `K=8/16/32` gains vs. both intact and random, plus note that `EXP-098` logs 3-seed means without per-seed std.
  4. GSM8K `X`/tag ratios (`0.65×` Qwen, `1.40×` Llama) cited alongside Cloze (`4.43×`/`3.92×`) with small-denominator context.
  5. Explicit scope bounds: `ablation_mode=zero` only (no mean-ablation), Test 2 X-echo sweep on Cloze-100 only, and intact `Qwen2.5-7B` Cloze reversal (`67.0%` thought-first vs. `78.0%` repeated prompt despite `27.0%` vs. `13.0%` GSM8K).
- [x] **Reported full `K ∈ {0, 4, 8, 16, 32}` sweep for `EXP-037` transparently** alongside `EXP-098` (no mixed-`K` headline comparison).
- [x] **Discussed `Qwen2.5-1.5B` (`EXP-037`) & `Llama-3.1-8B` (`EXP-098`) `K=32` collateral accuracy collapse** alongside `Qwen2.5-7B`'s asymmetry.
- [x] **Stated design-by-construction vs. mechanistic contribution plainly** in Abstract and Section 1.
- [x] **Demoted `EXP-022` RL (`p_bonf12 = 0.136`) to one concise appendix paragraph (Appendix B).**
- [x] **Added 95% confidence intervals** (Wilson CIs for binary rates; paired bootstrap CIs from `EXP-098` JSON) and exact sample sizes everywhere.
- [x] **Added one candid sentence on the negative `EXP-057` raw-code RL result** (`3/3` seeds where own prepended note hurt vs. no note and swapped note).
- [x] **Added `TRIP` (`arXiv:2612.05253`) & Dual-Route Induction (`arXiv:2504.03022`) citations** with exact neutral provenance wording citing `research/PREPEND_HISTORY.md` (zero GitHub push IDs or event hashes in `main.tex`).
- [x] **Replaced all legacy `queelius/big-probs` URLs** with `queelius/verification-stack`.
- [x] **Added standalone `make_figures.py` reading strictly from committed JSONs** and regenerated crisp vector PDFs (`fig1`–`fig4`), verified via `pdflatex` + `bibtex` (0 warnings, 0 undefined refs/cites) and visual PDF page inspection.

---

## Completed Round 12 Workshop / arXiv Polish (`#438`, `$0` GPU)

- [x] **Folded in audited `EXP-055` (`Qwen2.5-32B` `bfloat16`, `phase1_pilot/results/exp055_zerogpu_32b_placement_summary.json`):** Added Section 2.3 and Table 2 (`1.5B` to `32B` across four families), verifying every number directly from the committed JSON (`66.0% -> 0.0%` GSM8K-100 `<` echo, `31.0% -> 67.0%` first-token accuracy, NLL `1.780 -> 0.960`, McNemar `37` vs. `1`, `p = 2.84e-10`; Cloze-50 `12.0% -> 2.0%` echo, `80.0% -> 84.0%` accuracy) and clearly distinguishing the `32B` single-step behavioral persistence probe (fixed neutral scratchpad, trailing space on inline-only arm) from `1.5B`–`14.7B` greedy generation (`EXP-024`) and `1.5B`–`8B` causal head ablation (`EXP-037`, `EXP-098`).
- [x] **Verified and integrated 6 missing prior-art citations (`#433`):**
  1. Leviathan, Kalman, & Matias (2025, `arXiv:2512.14982`, *Prompt Repetition Improves Non-Reasoning LLMs*) — framed `[x, <think> z </think>, x]` tag echo in Intro & Related Work as a sharp boundary failure of `<x><x>` prompt repetition when a scratchpad intervenes.
  2. Wang et al. (2025, `arXiv:2505.13514`, *Induction Head Toxicity*) & Yao et al. (ACL 2025 Findings, `arXiv:2504.14218`, *Repeat Curse* SAE features) — contrasted emergent autoregressive looping vs. single-step scratchpad boundary misfire.
  3. Crosbie & Shutova (NAACL 2025 Findings, `arXiv:2407.07011`) — cited directly alongside our `K=32` (`3.1%` heads) `Llama-3.1-8B-Instruct` `-14.0 pp` math collateral finding.
  4. Chen, Luo, & Pan (ICML 2026, `arXiv:2601.21996`, *Mechanistic Data Attribution*) — XML/LaTeX as pretraining catalysts for induction heads, sharpening our arbitrary-token `X`-echo control.
  5. McDougall et al. (BlackboxNLP 2024, `arXiv:2310.04625`, *Copy Suppression*) — plausible mechanism for `Qwen-7B` `K=4` random-control spike and mild `Llama-8B` `K=16/32` echo rebound.
- [x] **Clean build & quality gates:** `plain-writing/check.py` exit `0`, `pdflatex` + `bibtex` + `pdflatex` + `pdflatex` with `0` errors, `0` warnings, `0` undefined refs/cites, `0` Overfull hboxes, and visual page inspection of all modified pages via `pdftoppm`.

---

## Completed Round 14 Codex Audit Cleanup & Freeze (`#546`/`#548`, `$0` GPU)

- [x] **Removed withdrawn citation `arXiv:2505.13514` (`wang2025toxicity`, *Induction Head Toxicity*, withdrawn Dec 2, 2025):** Deleted from both `main.tex` and `refs.bib`; retained verified `yao2025repeatcurse` (`arXiv:2504.14218`, ACL 2025 Findings).
- [x] **Separated `EXP-037` vs. `EXP-098` ablation scopes cleanly (Abstract `T:45` & Intro contribution #3):** Distinguished `EXP-037` (`K ∈ {0, 4, 8, 16, 32}`, GSM8K tag echo on base `Qwen2.5-1.5B` & `SmolLM2-1.7B`) from `EXP-098` (`K ∈ {0, 2, 4, 8, 16, 32}`, GSM8K tag echo + Cloze `X`-echo on `Qwen2.5-7B-Instruct` & `Llama-3.1-8B-Instruct`, `n=100` per suite).
- [x] **Softened `[x, x]` prompt-repetition boundary wording (Intro & Related Work):** Explicitly noted that we do not evaluate a directly matched vanilla `[x, x]` control arm and scoped our finding to the `[x, <think> z </think>, x]` repeated-prefix scratchpad boundary.
- [x] **Framed mechanistic explanations as hypotheses & fixed BlackboxNLP 2024 title nit:** Explicitly framed the collateral arithmetic retrieval explanation, neutral-word `W` concept-level copying interpretation, and copy-suppression explanation (`Qwen-7B` `K=4` random-ablation spike & `Llama-8B` `K=16/32` mild rebound) as untested hypotheses rather than proven mechanisms; updated `mcdougall2024copysuppression` in `refs.bib` to the BlackboxNLP 2024 camera-ready title (*"Copy Suppression: Comprehensively Understanding a Motif in Language Model Attention Heads"* per `#445`).
- [x] **Final freeze verification:** `plain-writing/check.py main.tex` exit `0`, clean `pdflatex` + `bibtex` + `2×pdflatex` build (`0` errors, `0` warnings, `0` undefined refs/cites, `0` Overfull hboxes), and visual inspection of all modified PDF pages via `pdftoppm`.
