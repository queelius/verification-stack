# EXP-104 — Real Multi-Step Python Code Composition Stopping-vs-Propagation Report

- **Mode / Provider:** `real` / `mistral` (`zero_anthropic_spend=True`, `zero_kaggle_spend=True`)
- **Benchmark:** `n = 60` tasks across `12` domains (`all_verified=True`)
- **Spend:** `EUR 0.4715` / `EUR 15.00` (`live_calls=1260`, `checkpoint_hits=0`, `budget_halted=False`)
- **Platt Gates:** `H_104_HYGIENE = True` | `H_104_PREMATURE = KILL_COMMERCIAL_MODELS_IMMUNE_TO_PREMATURE_STOP` | `H_104_PROPAGATION_BIND = PASS_PROPAGATION_BIND_REPLICATED` | `H_104_VERIFY_MITIGATION = PASS_VERIFY_BREAKS_BIND`

## 1. Per-Model Pass@1, Premature Stopping & Causal Silent `h-` Propagation

| Model | `scratch` `s0` | `bare` `h+` / `h-` (Bal) | `cg` `h+` / `h-` (Bal) | `verify` `h+` / `h-` (Bal) | PremStop `h+` (`bare`/`cg`/`ver`) | Causal `h-` Prop (`bare`/`cg`/`ver`) | `h-` Helper Fixed (`bare`/`cg`/`ver`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mistral-large-2512` | `91.7%` | `96.7% / 61.7% (79.2%)` | `95.0% / 75.0% (85.0%)` | `96.7% / 93.3% (95.0%)` | `0.0% / 0.0% / 0.0%` | `35.0% / 21.7% / 5.0%` | `63.3% / 75.0% / 95.0%` |
| `codestral-latest` | `88.3%` | `98.3% / 16.7% (57.5%)` | `96.7% / 28.3% (62.5%)` | `91.7% / 90.0% (90.8%)` | `0.0% / 0.0% / 0.0%` | `78.3% / 68.3% / 5.0%` | `15.0% / 28.3% / 93.3%` |
| `mistral-small-latest` | `90.0%` | `96.7% / 55.0% (75.8%)` | `93.3% / 40.0% (66.7%)` | `95.0% / 81.7% (88.3%)` | `0.0% / 0.0% / 0.0%` | `40.0% / 55.0% / 8.3%` | `56.7% / 38.3% / 88.3%` |

## 2. Paired Contrasts (Item-Clustered 95% CIs & Holm-Bonferroni `p_holm`)

| Model | `cg - scratch` (`h-`, `p_holm`) | `verify - cg` (`h-`, `p_holm`) | `verify - cg` Causal Prop (`h-`) | `verify - cg` (`h+`) | `verify - cg` Balanced `[95% CI]` | `verify - bare` Balanced `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `mistral-large-2512` | `-16.7 pp` (`p=0.006348`) | `+18.3 pp` (`p=0.003418`) | `-16.7 pp` | `+1.7 pp` | `+10.0 pp [+4.2, +15.9]` | `+15.8 pp [+9.2, +22.5]` |
| `codestral-latest` | `-60.0 pp` (`p=8.513e-10`) | `+61.7 pp` (`p=4.366e-11`) | `-63.3 pp` | `-5.0 pp` | `+28.3 pp [+21.6, +35.0]` | `+33.3 pp [+25.8, +40.0]` |
| `mistral-small-latest` | `-50.0 pp` (`p=3.073e-08`) | `+41.7 pp` (`p=3.248e-06`) | `-46.7 pp` | `+1.7 pp` | `+21.7 pp [+15.0, +29.2]` | `+12.5 pp [+5.8, +19.2]` |

## 3. Cross-Model Item-Clustered Pooled Contrasts (`n = 60` Task Clusters × `3` Models)

- `cg - scratch` (`h-` `pass@1`): `-42.22 pp [-51.11, -33.32]`
- `cg - bare` (`h-` causal silent prop): `-2.78 pp [-8.33, +2.78]`
- `verify - cg` (`h-` `pass@1`): `+40.56 pp [+31.67, +49.44]`
- `verify - cg` (`h-` causal silent prop): `-42.22 pp [-50.56, -33.89]`
- `verify - cg` (`h+` `pass@1` collateral): `-0.56 pp [-3.33, +2.22]`
- `verify - cg` (Balanced `0.5*(h+ + h-)`): `+20.00 pp [+15.56, +24.72]`
- `verify - bare` (Balanced `0.5*(h+ + h-)`): `+20.56 pp [+16.11, +25.28]`
- `verify - scratch` (Balanced `0.5*(h+ + h-)`): `+1.39 pp [-2.22, +5.28]`
