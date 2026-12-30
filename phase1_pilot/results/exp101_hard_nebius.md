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
| `deepseek-ai/DeepSeek-V4-Pro-0813` | 72 | `80.6%` | `93.1% / 90.3%` | `72.2% / 73.6%` | `False -> False` | `0.00%` |
| `moonshotai/Kimi-K3.1-Pro` | 72 | `83.3%` | `90.3% / 90.3%` | `91.7% / 88.9%` | `False -> False` | `0.00%` |

