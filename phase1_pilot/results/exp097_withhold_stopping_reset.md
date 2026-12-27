# EXP-097 Report — Withhold-vs-Retain, Premature Stopping & Format-Matched 2A (real)

- **Modules:** `all` | **`raw_counts_pooled`:** `False`
- **Readers:** `Qwen/Qwen2.5-14B-Instruct`, `microsoft/phi-4`, `NousResearch/Meta-Llama-3.1-8B-Instruct`
- **Elapsed:** `11204.02s`

## Module 1 — RQ A (`H_A1 = PARTIAL_DIRECTIONAL` | `H_A2 = KILL_CONSTANT_POLICY_SUFFICES`)

| Stratum | Reader | `d-` Flagged | `d-` Scratch | `Flag - Scratch` (Holm p) | `pi_nat` OOF Gated Gain vs Best Const [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `mbppplus` | `Qwen/Qwen2.5-14B-Instruct` | 63.8% | 72.4% | -8.6 pp (p=0.302) | +0.71 pp [-1.06, +1.88] |
| `mbppplus` | `microsoft/phi-4` | 67.2% | 74.1% | -6.9 pp (p=0.401) | -1.42 pp [-3.85, +0.31] |
| `mbppplus` | `NousResearch/Meta-Llama-3.1-8B-Instruct` | 49.1% | 62.1% | -12.9 pp (p=0.0764) | -3.91 pp [-8.52, -0.76] |
| `humanevalplus` | `Qwen/Qwen2.5-14B-Instruct` | 72.0% | 86.7% | -14.7 pp (p=0.0764) | +1.75 pp [-2.16, +3.08] |
| `humanevalplus` | `microsoft/phi-4` | 77.3% | 84.0% | -6.7 pp (p=0.453) | -1.33 pp [-3.67, +0.00] |
| `humanevalplus` | `NousResearch/Meta-Llama-3.1-8B-Instruct` | 52.0% | 46.7% | +5.3 pp (p=0.503) | +0.00 pp [+0.00, +0.00] |

## Module 2 — RQ B (`H_B1 = PASS` | `H_B2 = KILL`)
Strata: `correct_subtotal` (`n=59`) vs `wrong_subtotal` (`n=101`).

| Reader | `neutral` CorrSub | `para3` CorrSub (PremStop, MedTok) | `guard` CorrSub (PremStop, MedTok) | `para3` WrongSub | `guard` WrongSub |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-14B-Instruct` | 94.9% | 98.3% (0.0%, 142) | 98.3% (0.0%, 56) | 98.0% | 71.3% |
| `microsoft/phi-4` | 100.0% | 94.9% (0.0%, 79) | 94.9% (0.0%, 66) | 81.2% | 70.3% |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 100.0% | 15.3% (84.7%, 19) | 98.3% (0.0%, 39) | 32.7% | 50.5% |

## Module 3 — Format-Matched `2A` (`H_2A = H_2A_INCONCLUSIVE`) & RQ C (`H_C1 = KILL_REPHRASING_NOISE`)

- **Pooled Calib Logit Slope:** `b = 0.781` (fixed point `p* = 0.5%`)
- **Disjoint Eval Sign Accuracy (all nonzero):** `M_reset_pooled = 100.0%` | `M_reset_per_reader = 100.0%` | `M_family = 62.5%` | `M_majority = 100.0%`

| Reader | Calib Slope `b` | `p*` | Excess Rank-Flip (All / Non-Tie) |
| :--- | :---: | :---: | :---: |
| `Qwen/Qwen2.5-14B-Instruct` | 2.034 | 53.0% | +3.9 pp / +3.1 pp |
| `microsoft/phi-4` | 0.763 | 2.0% | +3.7 pp / +3.8 pp |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 0.547 | 0.6% | +3.4 pp / +0.9 pp |

