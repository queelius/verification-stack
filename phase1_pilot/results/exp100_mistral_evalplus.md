# EXP-100 Report — Multi-Family Large-Scale Bridge (real / hf)

- **Models:** `Qwen/Qwen2.5-32B-Instruct`, `mistralai/Mistral-Small-24B-Instruct-2501`
- **Paid Spend:** **`$0.0000`** / `$25.00` cap (live calls: `9550`, checkpoint hits: `0`, budget_halted: `False`)
- **`raw_counts_pooled`:** `False` | **`logprobs_available`:** `True` | **Elapsed:** `7565.54s`

## Module 1 — `RQ A` & Theorem M1 (`H_M1_A1 = PARTIAL_DIRECTIONAL` | `H_M1_SCAFFOLD = REPLICATED_SCAFFOLD_WIPEOUT` | `H_M1_A2 = KILL_CONSTANT_POLICY_SUFFICES`)

| Stratum | Model | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | `d-` Flag−Scr (`p_holm`) | Thm M1 Bare / Flag `retain_dom_λ0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mbppplus` | `Qwen/Qwen2.5-32B-Instruct` | 85.3% | 89.7% / 77.6% | 53.4% / 69.0% | -16.4 pp (p=0.000626) | `True` / `True` |
| `mbppplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | 69.0% | 86.2% / 63.8% | 56.0% / 60.3% | -8.6 pp (p=0.243) | `False` / `True` |
| `humanevalplus` | `Qwen/Qwen2.5-32B-Instruct` | 92.0% | 98.7% / 89.3% | 68.0% / 84.0% | -8.0 pp (p=0.211) | `False` / `True` |
| `humanevalplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | 86.7% | 88.0% / 82.7% | 74.7% / 81.3% | -5.3 pp (p=0.388) | `True` / `True` |

## Module 2 — Format-Matched `2A` (`H_M2_PHASE_SPLIT = UNIFORM_DOWNWARD_CONSERVATISM_PERSISTS` | `H_M2_RQC = KILL_REPHRASING_NOISE`)

- **Strictly Negative `d-` Shift Cells:** `11/11` nonzero (`100.0%`)
- **Mean `d-` Shift:** `-13.9 pp` | **Mean `d+` Shift:** `-23.9 pp` | **Mean `Δ Youden J` (Raw / Both-Parseable):** `-10.0 pp` `[-13.2, -6.9]` / `-10.0 pp`

| Stratum | Model | Baseline | `d-` Dir→Ins (`Δ`) | `d+` Dir→Ins (`Δ`) | Raw `ΔJ` | Both-Parseable `ΔJ` | Max Unp Dir/Ins |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mbppplus` | `Qwen/Qwen2.5-32B-Instruct` | `skeptical` | 12.9%→3.4% (-9.5 pp) | 40.5%→15.5% (-25.0 pp) | -15.5 pp | -15.5 pp | 0.0% / 0.0% |
| `mbppplus` | `Qwen/Qwen2.5-32B-Instruct` | `neutral` | 28.4%→12.1% (-16.4 pp) | 70.7%→35.3% (-35.3 pp) | -19.0 pp | -19.0 pp | 0.0% / 0.0% |
| `mbppplus` | `Qwen/Qwen2.5-32B-Instruct` | `deferential` | 41.4%→36.2% (-5.2 pp) | 84.5%→70.7% (-13.8 pp) | -8.6 pp | -8.6 pp | 0.0% / 0.0% |
| `humanevalplus` | `Qwen/Qwen2.5-32B-Instruct` | `skeptical` | 8.0%→2.7% (-5.3 pp) | 52.0%→34.7% (-17.3 pp) | -12.0 pp | -12.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `Qwen/Qwen2.5-32B-Instruct` | `neutral` | 24.0%→10.7% (-13.3 pp) | 77.3%→65.3% (-12.0 pp) | +1.3 pp | +1.3 pp | 0.0% / 0.0% |
| `humanevalplus` | `Qwen/Qwen2.5-32B-Instruct` | `deferential` | 33.3%→28.0% (-5.3 pp) | 89.3%→86.7% (-2.7 pp) | +2.7 pp | +2.7 pp | 0.0% / 0.0% |
| `mbppplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | `skeptical` | 3.4%→0.0% (-3.4 pp) | 10.3%→0.0% (-10.3 pp) | -6.9 pp | -6.9 pp | 0.0% / 0.0% |
| `mbppplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | `neutral` | 21.6%→0.9% (-20.7 pp) | 52.6%→2.6% (-50.0 pp) | -29.3 pp | -29.3 pp | 0.0% / 0.0% |
| `mbppplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | `deferential` | 67.2%→15.5% (-51.7 pp) | 93.1%→35.3% (-57.8 pp) | -6.0 pp | -6.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | `skeptical` | 0.0%→0.0% (+0.0 pp) | 5.3%→1.3% (-4.0 pp) | -4.0 pp | -4.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | `neutral` | 12.0%→4.0% (-8.0 pp) | 40.0%→12.0% (-28.0 pp) | -20.0 pp | -20.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistralai/Mistral-Small-24B-Instruct-2501` | `deferential` | 56.0%→28.0% (-28.0 pp) | 94.7%→64.0% (-30.7 pp) | -2.7 pp | -2.7 pp | 0.0% / 0.0% |

