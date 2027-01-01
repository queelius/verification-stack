# EXP-103 Report — Local 24B/32B LiveCodeBench (`n=72`) Exact-Logprobs + Dual-Format Parity

- **Mode:** `real` | **Backend:** `hf` | **Paid USD:** `$0.00` (free Rackmutt GPU ONLY)
- **Pool:** `n=72` (`{'medium': 49, 'hard': 23}`, `pi_nat=0.5674`)
- **Total Calls:** `5616` (`39`/task/model)

## Programmatic Gates

- **`H_103_FORMAT_PARITY`:** `MIXED_OR_INCONCLUSIVE`
- **`H_103_LCB_MITIGATION`:** `PASS_LOCAL_LCB_MITIGATION`
- **`H_103_HYGIENE`:** `passed=True`

## Module 1 — LCB Repair Decomposition & Mitigation (`W / B / S / F / M_inconclusive`)

| Model | W `s0` | B `d+/d-` | S `d+/d-` | F `d+/d-` | `M_inc` `d+/d-` | E2E Best Base | E2E `M_inc` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| `Qwen/Qwen2.5-32B-Instruct` | 20.8% | 81.9/23.6 | 81.9/19.4 | 61.1/26.4 | 90.3/16.7 | `B` (57.98%) | 58.58% |
| `mistralai/Mistral-Small-24B-Instruct-2501` | 9.7% | 50.0/13.9 | 65.3/11.1 | 34.7/8.3 | 84.7/6.9 | `B` (35.95%) | 51.86% |

## Module 2 — Dual-Format Parity (`Exact 1-Tok Logprobs` vs `Structured JSON`)

| Model | Mean `ΔJ` (1-tok) | Mean `ΔJ` (JSON) | `JSON - 1tok` (95% CI) | Unp (1tok / JSON) | Min `p(A)+p(R)` |
| :--- | ---: | ---: | :---: | :---: | ---: |
| `Qwen/Qwen2.5-32B-Instruct` | +0.93 pp | +4.17 pp | +3.24 [-2.78, +10.19] | 0.0% / 0.0% | 1.0000 |
| `mistralai/Mistral-Small-24B-Instruct-2501` | +4.17 pp | +2.31 pp | -1.85 [-6.48, +2.78] | 0.0% / 0.0% | 0.9362 |

