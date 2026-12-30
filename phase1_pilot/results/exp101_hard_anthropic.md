# EXP-101 Report — `run_api_frontier`

- **Schema:** `exp101_api_frontier_v1`
- **Pool:** `n = 72` paired LiveCodeBench tasks (`pi_nat = 0.5674`)

## Preregistered Gate Verdicts
- **`H_101_NONSAT`:** `FAIL_CEILING_OR_UNDERPOWERED`
- **`H_101_PHASE`:** `FRONTIER_PRESERVES_SCAFFOLD`
- **`H_101_A1`:** `PARTIAL_DIRECTIONAL`
- **`H_101_2A`:** `FRONTIER_DISCRIMINATION_CLEAN_CONFIRMED`
- **`H_101_HYGIENE`:** `passed=True` (max unparseable `0.00%`, thinking tokens `0`)

## Module 1 (`RQ A` + Theorem 1) Summary

| Model | `n` | `s0` Scratch | `d+` Bare / Flag | `d-` Bare / Flag | Bare `RetDom` -> Flag `RetDom` | Max Unp |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `claude-sonnet-5-5` | 72 | `88.9%` | `90.3% / 87.5%` | `87.5% / 87.5%` | `False -> True` | `0.00%` |
| `claude-haiku-5-5` | 72 | `80.6%` | `81.9% / 83.3%` | `72.2% / 81.9%` | `True -> False` | `0.00%` |

