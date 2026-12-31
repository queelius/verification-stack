# EXP-102 Report — Decomposed Rejection Prompts + Non-Oracle Selective Preservation Mitigation

- **Mode:** `real` | **Provider:** `nebius` | **Models:** `deepseek-ai/DeepSeek-V4-Pro-0813, moonshotai/Kimi-K3.1-Pro`
- **Raw counts pooled:** `False` (strictly separate MBPP+ & HumanEval+ strata)
- **Zero Anthropic / Kaggle spend:** `True`

## Cost & Probe Summary (`dry_run_estimate`)

- **Unique calls:** `5018` (logical `5730`, deduped inconclusive `M_noisy_probe` calls)
- **Expected cost:** `3.5833 USD` (`1.25x`: `4.4791`, worst-case max-tokens: `5.6880`, hard cap: `15.00`)

| Stratum | `n` | `d+` Probe Hits | `d-` Probe Hits | Probe Precision | Unique Calls / Model |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `mbppplus` | 116 | 0 (0.0%) | 6 (5.2%) | 100.0% | 1514 |
| `humanevalplus` | 75 | 1 (1.3%) | 19 (25.3%) | 95.0% | 995 |

## Programmatic Gates

- **`H_102_DECOMP`:** `INTERACTION_BUNDLE`
- **`H_102_MITIGATION`:** `PARTIAL_MITIGATION`
- **`H_102_HYGIENE`:** `passed=True`

## Stratum `mbppplus` (`n=116`, `pi_nat=0.8229`)

| Model | W `s0` | B `d+/d-` | S `d+/d-` | I `d+/d-` | F `d+/d-` | `M_inc` `d+/d-` | `M_probe` `d+/d-` | E2E Best Base | E2E `M_inc` | E2E `M_probe` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | 78.4% | 90.5/57.8 | 90.5/61.2 | 88.8/72.4 | 81.9/75.9 | 99.1/19.0 | 99.1/21.6 | `W` (85.02%) | 84.94% | 85.24% |
| `moonshotai/Kimi-K3.1-Pro` | 85.3% | 89.7/74.1 | 93.1/72.4 | 81.9/75.9 | 77.6/76.7 | 100.0/35.3 | 100.0/37.9 | `B` (87.41%) | 88.55% | 89.01% |

## Stratum `humanevalplus` (`n=75`, `pi_nat=0.6887`)

| Model | W `s0` | B `d+/d-` | S `d+/d-` | I `d+/d-` | F `d+/d-` | `M_inc` `d+/d-` | `M_probe` `d+/d-` | E2E Best Base | E2E `M_inc` | E2E `M_probe` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | 93.3% | 100.0/85.3 | 89.3/80.0 | 98.7/86.7 | 97.3/93.3 | 100.0/34.7 | 100.0/48.0 | `B` (91.28%) | 79.25% | 82.15% |
| `moonshotai/Kimi-K3.1-Pro` | 98.7% | 98.7/96.0 | 97.3/96.0 | 98.7/97.3 | 100.0/98.7 | 100.0/68.0 | 100.0/77.3 | `B` (97.09%) | 90.04% | 91.70% |

