# EXP-102 Report — Decomposed Rejection Prompts + Non-Oracle Selective Preservation Mitigation

- **Mode:** `real` | **Provider:** `mistral` | **Models:** `mistral-large-2512, codestral-latest, mistral-small-latest`
- **Raw counts pooled:** `False` (strictly separate MBPP+ & HumanEval+ strata)
- **Zero Anthropic / Kaggle spend:** `True`

## Cost & Probe Summary (`dry_run_estimate`)

- **Unique calls:** `7527` (logical `8595`, deduped inconclusive `M_noisy_probe` calls)
- **Expected cost:** `2.1857 EUR` (`1.25x`: `2.7321`, worst-case max-tokens: `3.5012`, hard cap: `15.00`)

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
| `mistral-large-2512` | 79.3% | 81.9/72.4 | 81.9/75.9 | 81.9/65.5 | 68.1/72.4 | 91.4/41.4 | 91.4/42.2 | `W` (86.09%) | 83.23% | 83.39% |
| `codestral-latest` | 79.3% | 88.8/57.8 | 87.9/61.2 | 79.3/60.3 | 76.7/54.3 | 93.1/37.1 | 92.2/37.1 | `W` (86.93%) | 83.88% | 83.88% |
| `mistral-small-latest` | 78.4% | 90.5/60.3 | 86.2/69.0 | 85.3/69.0 | 77.6/69.0 | 92.2/54.3 | 93.1/54.3 | `B` (86.18%) | 84.86% | 84.86% |

## Stratum `humanevalplus` (`n=75`, `pi_nat=0.6887`)

| Model | W `s0` | B `d+/d-` | S `d+/d-` | I `d+/d-` | F `d+/d-` | `M_inc` `d+/d-` | `M_probe` `d+/d-` | E2E Best Base | E2E `M_inc` | E2E `M_probe` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `mistral-large-2512` | 92.0% | 92.0/86.7 | 93.3/90.7 | 94.7/90.7 | 94.7/94.7 | 96.0/64.0 | 96.0/69.3 | `F` (92.44%) | 85.30% | 86.13% |
| `codestral-latest` | 93.3% | 94.7/68.0 | 98.7/73.3 | 92.0/78.7 | 89.3/77.3 | 97.3/68.0 | 97.3/69.3 | `W` (87.13%) | 84.23% | 84.64% |
| `mistral-small-latest` | 89.3% | 96.0/77.3 | 94.7/85.3 | 96.0/86.7 | 92.0/88.0 | 97.3/65.3 | 97.3/64.0 | `F` (88.20%) | 82.80% | 82.80% |

