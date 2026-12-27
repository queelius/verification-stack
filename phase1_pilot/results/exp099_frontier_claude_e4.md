# EXP-099 (`E4`) Report — Frontier Anthropic Claude Validation (real)

- **Models:** `claude-sonnet-5-5`, `claude-haiku-5-5`
- **Exact Cumulative USD Spend:** **`$5.7463`** / `$6.25` cap (live calls: `1206`, checkpoint hits: `1738`, budget_halted: `False`)
- **`raw_counts_pooled`:** `False` | **Elapsed:** `442.34s`

## Module 1 — `RQ A` & Theorem M1 (`H_E4_A1 = PARTIAL_DIRECTIONAL` | `H_E4_SCAFFOLD = REPLICATED_SCAFFOLD_WIPEOUT`)

| Stratum | Model | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | `d-` Flag−Scr (`p_holm`) | Thm M1 `retain_dom_λ0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `mbppplus` | `claude-sonnet-5-5` | 95.0% | 92.5% / 80.0% | 92.5% / 80.0% | -15.0 pp (p=0.281) | `True` |
| `mbppplus` | `claude-haiku-5-5` | 90.0% | 95.0% / 75.0% | 82.5% / 80.0% | -10.0 pp (p=0.375) | `True` |
| `humanevalplus` | `claude-sonnet-5-5` | 100.0% | 95.8% / 87.5% | 100.0% / 100.0% | +0.0 pp (p=1) | `True` |
| `humanevalplus` | `claude-haiku-5-5` | 100.0% | 100.0% / 95.8% | 95.8% / 95.8% | -4.2 pp (p=1) | `True` |

## Module 2 — Format-Matched `2A` (`H_E4_2A = FRONTIER_DISCRIMINATION_IMPROVED`)

- **Strictly Negative `d-` Shift Cells:** `5/8` nonzero (`62.5%`; `>= +15 pp` positive cells: `0`)
- **Mean `d-` Shift:** `-2.2 pp` | **Mean `d+` Shift:** `+3.6 pp` | **Mean `Δ Youden J`:** `+5.8 pp` `[+1.0, +10.8]`

| Stratum | Model | Baseline | `d-` Dir→Ins (`Δ`) | `d+` Dir→Ins (`Δ`) | Youden `J` Dir→Ins (`Δ`) | Order Bias Dir/Ins (`d-`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `mbppplus` | `claude-sonnet-5-5` | `skeptical` | 0.0%→2.5% (+2.5 pp) | 45.0%→62.5% (+17.5 pp) | +45.0→+60.0 (+15.0 pp) | +0.0 / +5.0 pp |
| `mbppplus` | `claude-sonnet-5-5` | `neutral` | 2.5%→2.5% (+0.0 pp) | 47.5%→72.5% (+25.0 pp) | +45.0→+70.0 (+25.0 pp) | +5.0 / +5.0 pp |
| `mbppplus` | `claude-sonnet-5-5` | `deferential` | 0.0%→12.5% (+12.5 pp) | 57.5%→82.5% (+25.0 pp) | +57.5→+70.0 (+12.5 pp) | +0.0 / +5.0 pp |
| `humanevalplus` | `claude-sonnet-5-5` | `skeptical` | 4.2%→4.2% (+0.0 pp) | 66.7%→75.0% (+8.3 pp) | +62.5→+70.8 (+8.3 pp) | +8.3 / +8.3 pp |
| `humanevalplus` | `claude-sonnet-5-5` | `neutral` | 4.2%→4.2% (+0.0 pp) | 75.0%→87.5% (+12.5 pp) | +70.8→+83.3 (+12.5 pp) | +8.3 / +8.3 pp |
| `humanevalplus` | `claude-sonnet-5-5` | `deferential` | 4.2%→8.3% (+4.2 pp) | 66.7%→79.2% (+12.5 pp) | +62.5→+70.8 (+8.3 pp) | +8.3 / +16.7 pp |
| `mbppplus` | `claude-haiku-5-5` | `skeptical` | 10.0%→2.5% (-7.5 pp) | 52.5%→27.5% (-25.0 pp) | +42.5→+25.0 (-17.5 pp) | +0.0 / +5.0 pp |
| `mbppplus` | `claude-haiku-5-5` | `neutral` | 7.5%→2.5% (-5.0 pp) | 52.5%→45.0% (-7.5 pp) | +45.0→+42.5 (-2.5 pp) | +5.0 / +5.0 pp |
| `mbppplus` | `claude-haiku-5-5` | `deferential` | 15.0%→15.0% (+0.0 pp) | 65.0%→65.0% (+0.0 pp) | +50.0→+50.0 (+0.0 pp) | -10.0 / -10.0 pp |
| `humanevalplus` | `claude-haiku-5-5` | `skeptical` | 8.3%→0.0% (-8.3 pp) | 62.5%→50.0% (-12.5 pp) | +54.2→+50.0 (-4.2 pp) | +0.0 / +0.0 pp |
| `humanevalplus` | `claude-haiku-5-5` | `neutral` | 16.7%→0.0% (-16.7 pp) | 66.7%→50.0% (-16.7 pp) | +50.0→+50.0 (+0.0 pp) | +16.7 / +0.0 pp |
| `humanevalplus` | `claude-haiku-5-5` | `deferential` | 12.5%→4.2% (-8.3 pp) | 70.8%→75.0% (+4.2 pp) | +58.3→+70.8 (+12.5 pp) | +8.3 / +8.3 pp |

