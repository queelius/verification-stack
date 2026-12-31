# EXP-101 Report — `run_api_frontier`

- **Schema:** `exp101_api_frontier_v1`
- **Pool:** `n = 72` paired LiveCodeBench tasks (`pi_nat = 0.5674`)

## Preregistered Gate Verdicts
- **`H_101_NONSAT`:** `PARTIAL_NON_SATURATED`
- **`H_101_PHASE`:** `SCAFFOLD_WIPEOUT_CONFIRMED`
- **`H_101_A1`:** `PARTIAL_DIRECTIONAL`
- **`H_101_2A`:** `SCALE_CAPABILITY_SPLIT_CONFIRMED`
- **`H_101_HYGIENE`:** `passed=True` (max unparseable `0.00%`, thinking tokens `0`)

## Module 1 (`RQ A` + Theorem 1) Summary

| Model | `n` | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | Bare `RetDom` -> Flag `RetDom` | Max Unp |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `mistral-large-2512` | 72 | `47.2%` | `76.4% / 68.1%` | `47.2% / 45.8%` | `False -> False` | `0.00%` |
| `codestral-latest` | 72 | `30.6%` | `90.3% / 80.6%` | `23.6% / 25.0%` | `False -> False` | `0.00%` |
| `mistral-small-latest` | 72 | `33.3%` | `84.7% / 70.8%` | `30.6% / 43.1%` | `False -> False` | `0.00%` |

