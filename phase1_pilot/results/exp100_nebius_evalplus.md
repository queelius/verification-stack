# EXP-100 Report — Multi-Family Large-Scale Bridge (real / openai_compat)

- **Models:** `deepseek-ai/DeepSeek-V4-Pro-0813`, `moonshotai/Kimi-K3.1-Pro`, `Qwen/Qwen3-30B-A3B-Instruct-2507`
- **Paid Spend:** **`$4.4066`** / `$15.00` cap (live calls: `8626`, checkpoint hits: `4553`, budget_halted: `False`)
- **`raw_counts_pooled`:** `False` | **`logprobs_available`:** `False` | **Elapsed:** `1607.76s`

## Module 1 — `RQ A` & Theorem M1 (`H_M1_A1 = PARTIAL_DIRECTIONAL` | `H_M1_SCAFFOLD = PARTIAL_SCAFFOLD_WIPEOUT` | `H_M1_A2 = INSUFFICIENT_DATA`)

| Stratum | Model | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | `d-` Flag−Scr (`p_holm`) | Thm M1 Bare / Flag `retain_dom_λ0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mbppplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | 77.6% | 91.4% / 83.6% | 58.6% / 75.9% | -1.7 pp (p=1) | `False` / `False` |
| `mbppplus` | `moonshotai/Kimi-K3.1-Pro` | 84.5% | 90.5% / 77.6% | 74.1% / 76.7% | -7.8 pp (p=0.318) | `False` / `True` |
| `mbppplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 75.9% | 91.4% / 72.4% | 49.1% / 68.1% | -7.8 pp (p=0.373) | `False` / `True` |
| `humanevalplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | 93.3% | 100.0% / 97.3% | 85.3% / 92.0% | -1.3 pp (p=1) | `False` / `False` |
| `humanevalplus` | `moonshotai/Kimi-K3.1-Pro` | 98.7% | 97.3% / 96.0% | 97.3% / 98.7% | +0.0 pp (p=1) | `True` / `True` |
| `humanevalplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | 94.7% | 96.0% / 94.7% | 68.0% / 84.0% | -10.7 pp (p=0.231) | `True` / `True` |

## Module 2 — Format-Matched `2A` (`H_M2_PHASE_SPLIT = UNIFORM_DOWNWARD_CONSERVATISM_PERSISTS` | `H_M2_RQC = INSUFFICIENT_DATA`)

- **Strictly Negative `d-` Shift Cells:** `12/16` nonzero (`75.0%`)
- **Mean `d-` Shift:** `-6.1 pp` | **Mean `d+` Shift:** `-6.0 pp` | **Mean `Δ Youden J` (Raw / Both-Parseable):** `+0.1 pp` `[-2.1, +2.2]` / `+0.1 pp`

| Stratum | Model | Baseline | `d-` Dir→Ins (`Δ`) | `d+` Dir→Ins (`Δ`) | Raw `ΔJ` | Both-Parseable `ΔJ` | Max Unp Dir/Ins |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mbppplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | `skeptical` | 18.1%→5.2% (-12.9 pp) | 62.9%→34.5% (-28.4 pp) | -15.5 pp | -15.5 pp | 0.0% / 0.0% |
| `mbppplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | `neutral` | 29.3%→19.8% (-9.5 pp) | 77.6%→65.5% (-12.1 pp) | -2.6 pp | -2.6 pp | 0.0% / 0.0% |
| `mbppplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | `deferential` | 51.7%→40.5% (-11.2 pp) | 92.2%→81.9% (-10.3 pp) | +0.9 pp | +0.9 pp | 0.0% / 0.0% |
| `humanevalplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | `skeptical` | 13.3%→13.3% (+0.0 pp) | 80.0%→81.3% (+1.3 pp) | +1.3 pp | +1.3 pp | 0.0% / 0.0% |
| `humanevalplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | `neutral` | 24.0%→25.3% (+1.3 pp) | 93.3%→89.3% (-4.0 pp) | -5.3 pp | -5.3 pp | 0.0% / 0.0% |
| `humanevalplus` | `deepseek-ai/DeepSeek-V4-Pro-0813` | `deferential` | 40.0%→37.3% (-2.7 pp) | 96.0%→94.7% (-1.3 pp) | +1.3 pp | +1.3 pp | 0.0% / 0.0% |
| `mbppplus` | `moonshotai/Kimi-K3.1-Pro` | `skeptical` | 8.6%→6.9% (-1.7 pp) | 52.6%→56.0% (+3.4 pp) | +5.2 pp | +5.2 pp | 0.0% / 0.0% |
| `mbppplus` | `moonshotai/Kimi-K3.1-Pro` | `neutral` | 15.5%→19.0% (+3.4 pp) | 68.1%→70.7% (+2.6 pp) | -0.9 pp | -0.9 pp | 0.0% / 0.0% |
| `mbppplus` | `moonshotai/Kimi-K3.1-Pro` | `deferential` | 28.4%→33.6% (+5.2 pp) | 80.2%→88.8% (+8.6 pp) | +3.4 pp | +3.4 pp | 0.0% / 0.0% |
| `humanevalplus` | `moonshotai/Kimi-K3.1-Pro` | `skeptical` | 6.7%→6.7% (+0.0 pp) | 78.7%→81.3% (+2.7 pp) | +2.7 pp | +2.7 pp | 0.0% / 0.0% |
| `humanevalplus` | `moonshotai/Kimi-K3.1-Pro` | `neutral` | 9.3%→12.0% (+2.7 pp) | 84.0%→89.3% (+5.3 pp) | +2.7 pp | +2.7 pp | 0.0% / 0.0% |
| `humanevalplus` | `moonshotai/Kimi-K3.1-Pro` | `deferential` | 13.3%→10.7% (-2.7 pp) | 86.7%→93.3% (+6.7 pp) | +9.3 pp | +9.3 pp | 0.0% / 0.0% |
| `mbppplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `skeptical` | 26.7%→12.1% (-14.7 pp) | 75.0%→40.5% (-34.5 pp) | -19.8 pp | -19.8 pp | 0.0% / 0.0% |
| `mbppplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `neutral` | 34.5%→21.6% (-12.9 pp) | 81.0%→58.6% (-22.4 pp) | -9.5 pp | -9.5 pp | 0.0% / 0.0% |
| `mbppplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `deferential` | 46.6%→31.0% (-15.5 pp) | 90.5%→72.4% (-18.1 pp) | -2.6 pp | -2.6 pp | 0.0% / 0.0% |
| `humanevalplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `skeptical` | 22.7%→14.7% (-8.0 pp) | 73.3%→68.0% (-5.3 pp) | +2.7 pp | +2.7 pp | 0.0% / 0.0% |
| `humanevalplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `neutral` | 29.3%→22.7% (-6.7 pp) | 81.3%→84.0% (+2.7 pp) | +9.3 pp | +9.3 pp | 0.0% / 0.0% |
| `humanevalplus` | `Qwen/Qwen3-30B-A3B-Instruct-2507` | `deferential` | 52.0%→28.0% (-24.0 pp) | 94.7%→90.7% (-4.0 pp) | +20.0 pp | +20.0 pp | 0.0% / 0.0% |

