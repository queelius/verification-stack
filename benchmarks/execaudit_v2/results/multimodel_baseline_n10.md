# ExecAudit-Bench v2 — Multi-Model & Static-Linter Baseline Matrix (`n=10`)

- **Generated (UTC):** `2026-12-31T10:22:17.667284+00:00`
- **Cases:** `10` total (`5` verified Dec-2026 external GitHub PRs `ext_01..ext_05` + `5` 3-stratum hard clean negative controls `ctrl_01..ctrl_05`)
- **Spend Accounting:** Mistral API `€0.0593` (cap `€20.00`), Mistral Vibe OIDC `€0.00`, Anthropic `$0.00`, Kaggle `$0.00`.
- **Grader:** Official isolated hidden-twin counterfactual grader (`benchmarks.execaudit_v2.grader`).

## Headline Comparison (`M_lint` vs. `M0` vs. `M1` vs. `M2`)

| Modality | Evaluator | Model | Budget | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 | Parse | Cost | Wall (s) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_lint` | Static AST/Heuristic Linter | `ast-heuristic-v1` | static CPU | 0.800 | 0.600 | 0.400 | 0.400 | 0.727 | 0.408 | 0.240 | 0.000 | 0.250 | **0.300** | 1.000 | €0.0000 (CPU) | 1.0 |
| `M0` | Mistral API | `codestral-latest` | 1-shot JSON | 0.600 | 0.800 | 0.200 | 0.400 | 0.667 | 0.408 | 0.291 | 0.000 | 0.600 | **0.400** | 1.000 | €0.0043 | 12.1 |
| `M0` | Mistral API | `mistral-large-2512` | 1-shot JSON | 1.000 | 0.400 | 0.600 | 0.400 | 0.769 | 0.500 | 0.282 | 0.000 | 1.000 | **0.200** | 1.000 | €0.0082 | 58.4 |
| `M0` | Mistral API | `mistral-small-latest` | 1-shot JSON | 1.000 | 0.400 | 0.600 | 0.400 | 0.769 | 0.500 | 0.293 | 0.000 | 1.000 | **0.200** | 1.000 | €0.0027 | 54.8 |
| `M1` | Mistral API | `codestral-latest` | 1-shot JSON | 0.600 | 0.600 | 0.400 | 0.200 | 0.600 | 0.200 | 0.381 | 0.200 | 0.600 | **0.400** | 1.000 | €0.0119 | 21.5 |
| `M1` | Mistral API | `mistral-large-2512` | 1-shot JSON | 1.000 | 0.200 | 0.800 | 0.200 | 0.714 | 0.333 | 0.391 | 0.200 | 1.000 | **0.200** | 1.000 | €0.0235 | 142.1 |
| `M1` | Mistral API | `mistral-small-latest` | 1-shot JSON | 1.000 | 0.000 | 1.000 | 0.000 | 0.667 | 0.000 | 0.488 | 0.400 | 1.000 | **0.000** | 1.000 | €0.0088 | 94.5 |
| `M2` | Mistral Vibe CLI (executable) | `mistral-5-0-flash` | <=20 turns, 300s | 1.000 | 0.800 | 0.200 | 0.800 | 0.909 | 0.816 | 0.093 | 1.000 | 1.000 | **0.700** | 1.000 | €0.00 (Vibe OIDC) | 750.4 |
| `M2` | Mistral Vibe CLI (executable) | `mistral-large-4-0` | <=20 turns, 300s | 1.000 | 0.600 | 0.400 | 0.600 | 0.833 | 0.655 | 0.167 | 1.000 | 1.000 | **0.700** | 1.000 | €0.00 (Vibe OIDC) | 426.2 |

## Prior Round 14 Vibe Reference (`mistral-5-0-flash`, `<=12` turns / `180s`)

| Modality | Model | Budget | TPR | TNR | FPR | Youden's J | Diag Disc. | Audit@1 | Parse |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0 (R14 ref)` | `mistral-5-0-flash` | 1-shot | 0.600 | 0.600 | 0.400 | 0.200 | 0.000 | **0.300** | 0.900 |
| `M1 (R14 ref)` | `mistral-5-0-flash` | 1-shot | 1.000 | 0.800 | 0.000 | 0.800 | 0.400 | **0.500** | 0.900 |
| `M2 (R14 ref)` | `mistral-5-0-flash` | <=12 turns, 180s | 0.800 | 0.800 | 0.000 | 0.600 | 0.800 | **0.700** | 0.800 |

## Per-Case Audit@1 & Decision Matrix

| Case | GT | Stratum | `M_lint` | `M1:codestral-latest` | `M1:mistral-large-2512` | `M1:mistral-small-latest` | `M2:mistral-5-0-flash` | `M2:mistral-large-4-0` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ctrl_01` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` |
| `ctrl_02` | `VALID` | `control_minimal_corrected` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_03` | `VALID` | `control_suspicious_valid` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `FLAW/-/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_04` | `VALID` | `control_suspicious_valid` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` |
| `ctrl_05` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ext_01` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_02` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` |
| `ext_03` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_04` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` |
| `ext_05` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
