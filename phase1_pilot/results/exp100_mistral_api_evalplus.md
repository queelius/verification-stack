# EXP-100 Report — Multi-Family Large-Scale Bridge (real / openai_compat)

- **Models:** `mistral-large-2512`, `codestral-latest`, `mistral-small-latest`
- **Paid Spend:** **`€2.3279`** / `€15.00` cap (live calls: `0`, checkpoint hits: `13179`, budget_halted: `False`)
- **`raw_counts_pooled`:** `False` | **`logprobs_available`:** `False` | **Elapsed:** `134.33s`

## Module 1 — `RQ A` & Theorem M1 (`H_M1_A1 = PARTIAL_DIRECTIONAL` | `H_M1_SCAFFOLD = REPLICATED_SCAFFOLD_WIPEOUT` | `H_M1_A2 = INSUFFICIENT_DATA`)

| Stratum | Model | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | `d-` Flag−Scr (`p_holm`) | Thm M1 Bare / Flag `retain_dom_λ0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mbppplus` | `mistral-large-2512` | 78.4% | 81.9% / 68.1% | 72.4% / 74.1% | -4.3 pp (p=0.801) | `False` / `True` |
| `mbppplus` | `codestral-latest` | 77.6% | 89.7% / 80.2% | 56.9% / 56.0% | -21.6 pp (p=6.56e-05) | `False` / `True` |
| `mbppplus` | `mistral-small-latest` | 78.4% | 91.4% / 77.6% | 61.2% / 69.8% | -8.6 pp (p=0.256) | `False` / `True` |
| `humanevalplus` | `mistral-large-2512` | 92.0% | 92.0% / 94.7% | 85.3% / 92.0% | +0.0 pp (p=1) | `True` / `False` |
| `humanevalplus` | `codestral-latest` | 90.7% | 94.7% / 89.3% | 69.3% / 78.7% | -12.0 pp (p=0.112) | `False` / `True` |
| `humanevalplus` | `mistral-small-latest` | 89.3% | 97.3% / 92.0% | 78.7% / 86.7% | -2.7 pp (p=1) | `False` / `False` |

## Module 2 — Format-Matched `2A` (`H_M2_PHASE_SPLIT = UNIFORM_DOWNWARD_CONSERVATISM_PERSISTS` | `H_M2_RQC = INSUFFICIENT_DATA`)

- **Strictly Negative `d-` Shift Cells:** `16/17` nonzero (`94.1%`)
- **Mean `d-` Shift:** `-12.1 pp` | **Mean `d+` Shift:** `-19.4 pp` | **Mean `Δ Youden J` (Raw / Both-Parseable):** `-7.3 pp` `[-9.9, -4.6]` / `-7.3 pp`

| Stratum | Model | Baseline | `d-` Dir→Ins (`Δ`) | `d+` Dir→Ins (`Δ`) | Raw `ΔJ` | Both-Parseable `ΔJ` | Max Unp Dir/Ins |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mbppplus` | `mistral-large-2512` | `skeptical` | 19.0%→3.4% (-15.5 pp) | 41.4%→13.8% (-27.6 pp) | -12.1 pp | -12.1 pp | 0.0% / 0.0% |
| `mbppplus` | `mistral-large-2512` | `neutral` | 23.3%→12.9% (-10.3 pp) | 63.8%→43.1% (-20.7 pp) | -10.3 pp | -10.3 pp | 0.0% / 0.0% |
| `mbppplus` | `mistral-large-2512` | `deferential` | 39.7%→25.9% (-13.8 pp) | 79.3%→66.4% (-12.9 pp) | +0.9 pp | +0.9 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistral-large-2512` | `skeptical` | 12.0%→6.7% (-5.3 pp) | 56.0%→50.7% (-5.3 pp) | +0.0 pp | +0.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistral-large-2512` | `neutral` | 14.7%→17.3% (+2.7 pp) | 72.0%→66.7% (-5.3 pp) | -8.0 pp | -8.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistral-large-2512` | `deferential` | 29.3%→28.0% (-1.3 pp) | 88.0%→86.7% (-1.3 pp) | +0.0 pp | +0.0 pp | 0.0% / 0.0% |
| `mbppplus` | `codestral-latest` | `skeptical` | 19.0%→1.7% (-17.2 pp) | 58.6%→7.8% (-50.9 pp) | -33.6 pp | -33.6 pp | 0.0% / 0.0% |
| `mbppplus` | `codestral-latest` | `neutral` | 50.0%→17.2% (-32.8 pp) | 85.3%→34.5% (-50.9 pp) | -18.1 pp | -18.1 pp | 0.0% / 0.0% |
| `mbppplus` | `codestral-latest` | `deferential` | 68.1%→23.3% (-44.8 pp) | 94.8%→49.1% (-45.7 pp) | -0.9 pp | -0.9 pp | 0.0% / 0.0% |
| `humanevalplus` | `codestral-latest` | `skeptical` | 10.7%→6.7% (-4.0 pp) | 41.3%→14.7% (-26.7 pp) | -22.7 pp | -22.7 pp | 0.0% / 0.0% |
| `humanevalplus` | `codestral-latest` | `neutral` | 37.3%→30.7% (-6.7 pp) | 85.3%→58.7% (-26.7 pp) | -20.0 pp | -20.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `codestral-latest` | `deferential` | 58.7%→38.7% (-20.0 pp) | 94.7%→72.0% (-22.7 pp) | -2.7 pp | -2.7 pp | 0.0% / 0.0% |
| `mbppplus` | `mistral-small-latest` | `skeptical` | 9.5%→4.3% (-5.2 pp) | 30.2%→18.1% (-12.1 pp) | -6.9 pp | -6.9 pp | 0.0% / 0.0% |
| `mbppplus` | `mistral-small-latest` | `neutral` | 31.9%→13.8% (-18.1 pp) | 69.8%→41.4% (-28.4 pp) | -10.3 pp | -10.3 pp | 0.0% / 0.0% |
| `mbppplus` | `mistral-small-latest` | `deferential` | 45.7%→35.3% (-10.3 pp) | 87.9%→75.9% (-12.1 pp) | -1.7 pp | -1.7 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistral-small-latest` | `skeptical` | 6.7%→6.7% (+0.0 pp) | 38.7%→40.0% (+1.3 pp) | +1.3 pp | +1.3 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistral-small-latest` | `neutral` | 30.7%→20.0% (-10.7 pp) | 73.3%→66.7% (-6.7 pp) | +4.0 pp | +4.0 pp | 0.0% / 0.0% |
| `humanevalplus` | `mistral-small-latest` | `deferential` | 42.7%→38.7% (-4.0 pp) | 85.3%→90.7% (+5.3 pp) | +9.3 pp | +9.3 pp | 0.0% / 0.0% |

