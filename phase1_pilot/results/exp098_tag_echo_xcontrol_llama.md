# EXP-098 — Arbitrary-Token X-Echo Control & Full-K Induction-Head Ablation

- **Mode:** `real`
- **Ablation mode:** `zero`
- **K grid:** `[0, 2, 4, 8, 16, 32]`
- **Test 1 Verdict:** `PASS_GENERAL_PREFIX_COPYING`
- **Test 2 Verdict:** `PASS_8B_CAUSAL_ABLATION` (primary: `llama31_8b_inst`)
- **Total Runtime:** `3655.13s` (`1.0153` GPU-hrs)

## Test 1 — Repeated-Prefix X-Echo Lift vs. Non-Repeated Control

| Model | Suite | Control | p(Rep) | p(NonRep) | Prob Lift [95% CI] | p(Prepend) | Top-1 Lift | Pos Match |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen25_7b_inst` | `cloze` | `arbitrary_x` | 26.7% | 0.0% | +26.7 pp [+19.8, +33.7] | 0.0% | +30.0 pp | 100% |
| `qwen25_7b_inst` | `cloze` | `neutral_word_w` | 47.8% | 1.8% | +46.0 pp [+38.7, +53.3] | 0.3% | +57.0 pp | 100% |
| `qwen25_7b_inst` | `cloze` | `tag_ref` | 7.4% | 1.4% | +6.0 pp [+3.2, +8.9] | 1.4% | +7.0 pp | 100% |
| `qwen25_7b_inst` | `gsm8k` | `arbitrary_x` | 28.6% | 0.0% | +28.6 pp [+23.0, +34.3] | 0.0% | +40.0 pp | 100% |
| `qwen25_7b_inst` | `gsm8k` | `neutral_word_w` | 31.5% | 0.0% | +31.5 pp [+24.9, +38.7] | 0.0% | +36.0 pp | 100% |
| `qwen25_7b_inst` | `gsm8k` | `tag_ref` | 44.9% | 0.7% | +44.2 pp [+38.1, +50.7] | 0.0% | +53.0 pp | 100% |
| `llama31_8b_inst` | `cloze` | `arbitrary_x` | 29.4% | 0.1% | +29.4 pp [+25.2, +33.7] | 0.0% | +38.0 pp | 100% |
| `llama31_8b_inst` | `cloze` | `neutral_word_w` | 43.7% | 1.3% | +42.4 pp [+37.5, +47.0] | 0.1% | +57.0 pp | 100% |
| `llama31_8b_inst` | `cloze` | `tag_ref` | 11.5% | 4.1% | +7.5 pp [+5.7, +9.3] | 2.0% | +3.0 pp | 100% |
| `llama31_8b_inst` | `gsm8k` | `arbitrary_x` | 59.5% | 0.0% | +59.5 pp [+54.5, +64.4] | 0.0% | +84.0 pp | 100% |
| `llama31_8b_inst` | `gsm8k` | `neutral_word_w` | 53.9% | 0.0% | +53.9 pp [+48.6, +58.9] | 0.0% | +81.0 pp | 100% |
| `llama31_8b_inst` | `gsm8k` | `tag_ref` | 42.5% | 0.1% | +42.4 pp [+37.4, +47.5] | 0.1% | +69.0 pp | 100% |

## Test 2 — Full-K Causal Induction-Head Ablation Curve

| Model | K | Inline Tag Echo (Top-K / Rand) | X-Echo Lift Cloze (Top-K / Rand) | Inline GSM8K (Top-K / Rand) | Prepend GSM8K (Top-K / Rand) | Prepend Cloze (Top-K / Rand) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen25_7b_inst` | 0 | 54.0% / 54.0% | +26.7 / +26.7 pp | 13.0% / 13.0% | 27.0% / 27.0% | 67.0% / 67.0% |
| `qwen25_7b_inst` | 2 | 49.0% / 47.0% | +20.1 / +26.4 pp | 17.0% / 15.7% | 25.0% / 24.3% | 68.0% / 67.0% |
| `qwen25_7b_inst` | 4 | 42.0% / 70.3% | +13.0 / +28.5 pp | 15.0% / 14.3% | 26.0% / 25.7% | 65.0% / 68.7% |
| `qwen25_7b_inst` | 8 | 15.0% / 41.7% | +12.2 / +24.9 pp | 22.0% / 16.0% | 26.0% / 24.7% | 69.0% / 69.0% |
| `qwen25_7b_inst` | 16 | 15.0% / 48.7% | +10.0 / +25.4 pp | 21.0% / 17.0% | 27.0% / 25.3% | 73.0% / 70.0% |
| `qwen25_7b_inst` | 32 | 2.0% / 43.0% | +6.4 / +23.3 pp | 18.0% / 12.3% | 25.0% / 20.0% | 73.0% / 64.7% |
| `llama31_8b_inst` | 0 | 69.0% / 69.0% | +29.4 / +29.4 pp | 22.0% / 22.0% | 46.0% / 46.0% | 88.0% / 88.0% |
| `llama31_8b_inst` | 2 | 56.0% / 67.0% | +21.6 / +29.7 pp | 27.0% / 24.0% | 45.0% / 46.0% | 87.0% / 87.3% |
| `llama31_8b_inst` | 4 | 17.0% / 67.7% | +4.4 / +28.6 pp | 44.0% / 22.3% | 48.0% / 44.3% | 87.0% / 87.7% |
| `llama31_8b_inst` | 8 | 7.0% / 70.7% | +3.2 / +29.1 pp | 43.0% / 20.7% | 47.0% / 45.0% | 87.0% / 87.3% |
| `llama31_8b_inst` | 16 | 14.0% / 71.7% | +9.0 / +27.0 pp | 41.0% / 21.0% | 44.0% / 42.0% | 87.0% / 87.0% |
| `llama31_8b_inst` | 32 | 11.0% / 66.3% | +10.1 / +27.9 pp | 36.0% / 16.7% | 32.0% / 43.3% | 88.0% / 85.7% |

## Explicit K=32 Collateral Damage Audit

- **`qwen25_7b_inst` (K=32):** Prepend GSM8K `27.0% -> 25.0%` (`-2.0 pp` vs intact, `+5.0 pp` vs rand `20.0%`); Prepend Cloze `67.0% -> 73.0%` (`+6.0 pp` vs intact, `+8.3 pp` vs rand).
- **`llama31_8b_inst` (K=32):** Prepend GSM8K `46.0% -> 32.0%` (`-14.0 pp` vs intact, `-11.3 pp` vs rand `43.3%`); Prepend Cloze `88.0% -> 88.0%` (`+0.0 pp` vs intact, `+2.3 pp` vs rand).
