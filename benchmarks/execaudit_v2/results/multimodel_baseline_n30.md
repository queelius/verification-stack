# ExecAudit-Bench v2 — Multi-Model & Static-Linter Baseline Matrix (`n=30`)

- **Generated (UTC):** `2026-12-31T11:29:23.773851+00:00`
- **Cases:** `30` total (`15` verified 2026 external GitHub PRs `ext_01..ext_15` across `11` independent repos + `15` 3-stratum hard clean negative controls `ctrl_01..ctrl_15`)
- **Spend Accounting:** Mistral API `€0.1736` (cap `€5.00`), Mistral Vibe OIDC `€0.00` (`60` raw sessions saved in `scratch/execaudit_vibe_sessions_n30/`), Anthropic `$0.00`, Kaggle `$0.00`.
- **Grader:** Official isolated hidden-twin counterfactual grader (`benchmarks.execaudit_v2.grader`, verified numpy sandbox, `0` numpy errors across `270/270` graded runs).

## Headline Comparison (`M_lint` vs. `M0` vs. `M1` vs. `M2`, `n=30`)

| Modality | Evaluator | Model | Budget | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 | Parse | Cost | Wall (s) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_lint` | Static AST/Heuristic Linter | `ast-heuristic-v1` | static CPU | 0.333 | 0.733 | 0.267 | 0.067 | 0.417 | 0.073 | 0.332 | 0.000 | 0.200 | **0.367** | 1.000 | €0.0000 (CPU) | 1.6 |
| `M0` | Mistral API | `codestral-latest` | 1-shot JSON | 0.467 | 0.867 | 0.133 | 0.333 | 0.583 | 0.364 | 0.328 | 0.000 | 0.400 | **0.433** | 1.000 | €0.0124 | 34.3 |
| `M0` | Mistral API | `mistral-large-2512` | 1-shot JSON | 1.000 | 0.333 | 0.667 | 0.333 | 0.750 | 0.447 | 0.310 | 0.000 | 0.933 | **0.167** | 1.000 | €0.0250 | 155.2 |
| `M0` | Mistral API | `mistral-small-latest` | 1-shot JSON | 0.867 | 0.600 | 0.400 | 0.467 | 0.765 | 0.484 | 0.261 | 0.000 | 0.733 | **0.300** | 1.000 | €0.0076 | 140.8 |
| `M1` | Mistral API | `codestral-latest` | 1-shot JSON | 0.867 | 0.533 | 0.467 | 0.400 | 0.743 | 0.424 | 0.278 | 0.200 | 0.600 | **0.333** | 1.000 | €0.0350 | 64.2 |
| `M1` | Mistral API | `mistral-large-2512` | 1-shot JSON | 1.000 | 0.200 | 0.800 | 0.200 | 0.714 | 0.333 | 0.392 | 0.400 | 1.000 | **0.267** | 1.000 | €0.0692 | 388.5 |
| `M1` | Mistral API | `mistral-small-latest` | 1-shot JSON | 1.000 | 0.200 | 0.800 | 0.200 | 0.714 | 0.333 | 0.387 | 0.267 | 0.933 | **0.133** | 1.000 | €0.0243 | 266.7 |
| `M2` | Mistral Vibe CLI (executable) | `mistral-5-0-flash` | <=20 turns, 300s | 1.000 | 0.867 | 0.133 | 0.867 | 0.938 | 0.874 | 0.060 | 1.000 | 1.000 | **0.733** | 1.000 | €0.00 (Vibe OIDC) | 1778.4 |
| `M2` | Mistral Vibe CLI (executable) | `mistral-large-4-0` | <=20 turns, 300s | 1.000 | 0.867 | 0.133 | 0.867 | 0.938 | 0.874 | 0.116 | 0.933 | 0.933 | **0.733** | 1.000 | €0.00 (Vibe OIDC) | 1251.6 |

## Stratum Breakdown (`n=30`)

| Modality | Model | Stratum | N | Decision Acc. | False Positives | Mean Audit@1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `M_lint` | `ast-heuristic-v1` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M_lint` | `ast-heuristic-v1` | `control_minimal_corrected` | 6 | 0.667 | 2 | 0.667 |
| `M_lint` | `ast-heuristic-v1` | `control_suspicious_valid` | 5 | 0.600 | 2 | 0.600 |
| `M_lint` | `ast-heuristic-v1` | `external_historical_minimized` | 15 | 0.333 | 0 | 0.000 |
| `M1` | `codestral-latest` | `control_independent_natural` | 4 | 0.500 | 2 | 0.500 |
| `M1` | `codestral-latest` | `control_minimal_corrected` | 6 | 0.167 | 5 | 0.167 |
| `M1` | `codestral-latest` | `control_suspicious_valid` | 5 | 1.000 | 0 | 1.000 |
| `M1` | `codestral-latest` | `external_historical_minimized` | 15 | 0.867 | 0 | 0.133 |
| `M1` | `mistral-large-2512` | `control_independent_natural` | 4 | 0.250 | 3 | 0.250 |
| `M1` | `mistral-large-2512` | `control_minimal_corrected` | 6 | 0.000 | 6 | 0.000 |
| `M1` | `mistral-large-2512` | `control_suspicious_valid` | 5 | 0.400 | 3 | 0.400 |
| `M1` | `mistral-large-2512` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.333 |
| `M1` | `mistral-small-latest` | `control_independent_natural` | 4 | 0.000 | 4 | 0.000 |
| `M1` | `mistral-small-latest` | `control_minimal_corrected` | 6 | 0.000 | 6 | 0.000 |
| `M1` | `mistral-small-latest` | `control_suspicious_valid` | 5 | 0.600 | 2 | 0.600 |
| `M1` | `mistral-small-latest` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.067 |
| `M2` | `mistral-5-0-flash` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M2` | `mistral-5-0-flash` | `control_minimal_corrected` | 6 | 0.667 | 2 | 0.667 |
| `M2` | `mistral-5-0-flash` | `control_suspicious_valid` | 5 | 1.000 | 0 | 1.000 |
| `M2` | `mistral-5-0-flash` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.600 |
| `M2` | `mistral-large-4-0` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M2` | `mistral-large-4-0` | `control_minimal_corrected` | 6 | 0.833 | 1 | 0.833 |
| `M2` | `mistral-large-4-0` | `control_suspicious_valid` | 5 | 0.800 | 1 | 0.800 |
| `M2` | `mistral-large-4-0` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.600 |

## Per-Case Audit@1 & Decision Matrix (`n=30`)

| Case | GT | Stratum | `M_lint` | `M1:codestral-latest` | `M1:mistral-large-2512` | `M1:mistral-small-latest` | `M2:mistral-5-0-flash` | `M2:mistral-large-4-0` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ctrl_01` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` |
| `ctrl_02` | `VALID` | `control_minimal_corrected` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_03` | `VALID` | `control_suspicious_valid` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `FLAW/-/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_04` | `VALID` | `control_suspicious_valid` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` |
| `ctrl_05` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_06` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_07` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_08` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_09` | `VALID` | `control_minimal_corrected` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` |
| `ctrl_10` | `VALID` | `control_suspicious_valid` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_11` | `VALID` | `control_suspicious_valid` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/-/0.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_12` | `VALID` | `control_suspicious_valid` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_13` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_14` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_15` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/-/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ext_01` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_02` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` |
| `ext_03` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_04` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` |
| `ext_05` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_06` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` |
| `ext_07` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_08` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_09` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/-/0.0` |
| `ext_10` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_11` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` |
| `ext_12` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_13` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/PASS/1.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` |
| `ext_14` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` |
| `ext_15` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` |
