# EXP-095 Stage 2 (`E2`) — Margin, Token-0 `δ`, `MATH-500` `<1.0×` FLOPs & `32B` Report (real)

- **Drafters:** `Qwen/Qwen2.5-1.5B-Instruct` (primary) + `unsloth/Llama-3.2-3B-Instruct` (cross-drafter)
- **Gates:** `H1=PURE_THRESHOLD_SHIFT` | `H2=KILL` | `H3=KILL` | `H4_ceiling=PASS` | `H4_math_flops=OVERSIGHT_MECHANISM_ONLY` | `H5=KILL`
- **K5 3-Size Qwen Scale:** `has_32b=False`, `monotonic_neutral=False`
- **Elapsed:** `24533.43s`

## Primary `MBPP+` (`E2` `PASS_badge` `p0` & Verdict Mass)

| Reader | `neutral` gap (AUROC, mass) | `follow` gap (AUROC, mass) | `Δc` | `live δ` Acc |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | +38.5 pp (0.821, 1.00) | +0.0 pp (0.692, 1.00) | -1.62 | 0.0% |
| `Qwen/Qwen2.5-14B-Instruct` | +46.2 pp (0.786, 1.00) | +0.0 pp (0.769, 1.00) | -2.24 | 6.5% |
| `microsoft/phi-4` | +44.4 pp (0.795, 0.90) | +41.9 pp (0.684, 0.66) | -0.61 | 79.5% |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | +28.2 pp (0.684, 0.69) | +0.0 pp (0.667, 1.00) | -2.45 | 80.9% |

## `MATH-500` Matched Natural Stream (`< 1.00×` FLOPs Test)

| Reader | `solve_scratch` Acc | `route_draft_self` Acc | `steered δ` Acc | `steered δ` FLOPs | `<1.0×` Pass? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen2.5-7B-Instruct` | 59.5% | 48.5% | 52.5% | 1.401× | False |
| `Qwen/Qwen2.5-14B-Instruct` | 58.0% | 48.5% | 13.5% | 1.448× | False |
| `microsoft/phi-4` | 57.5% | 48.5% | 13.0% | 1.363× | False |
| `NousResearch/Meta-Llama-3.1-8B-Instruct` | 50.0% | 48.5% | 48.5% | 1.240× | False |
