# ExecAudit-Bench v2 — 3-Lab Multi-Model & Static-Linter Baseline Matrix (`n=30`)

- **Generated (UTC):** `2027-01-01T14:06:50.306373+00:00`
- **Cases:** `30` total (`15` verified 2026 external GitHub PRs `ext_01..ext_15` across `11` independent repos + `15` 3-stratum hard clean negative controls `ctrl_01..ctrl_15`)
- **Evaluators & Labs:** `15` evaluator rows × `30` cases = **`450` graded runs** across **3 independent frontier labs** (`Mistral`, `Zhipu GLM`, `DeepSeek`) + static AST/heuristic linter (`M_lint`).
- **Spend Accounting:** Round 17 incremental paid spend **`€0.00` / `$0.00`** (`180` new Vibe OIDC runs for `zai-glm-5-3` + `deepseek-v4-1-flash-1017` saved in `scratch/execaudit_vibe_multilab_n30/`); prior Round 16 Mistral API `€0.1736` (cap `€5.00`), Mistral Vibe OIDC `€0.00`, Anthropic `$0.00`, Kaggle `$0.00`.
- **Grader:** Official isolated hidden-twin counterfactual grader (`benchmarks.execaudit_v2.grader`, verified `numpy` sandbox under `uv run --project phase1_pilot python`, **`0` numpy errors across `450/450` graded runs**).

## Headline 15-Row 3-Lab Comparison (`M_lint` vs. `M0` vs. `M1` vs. `M2`, `n=30`)

| Modality | Lab | Evaluator | Model | Budget | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 | Parse | Cost | Wall (s) |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_lint` | Static | Static AST/Heuristic Linter | `ast-heuristic-v1` | static CPU | 0.333 | 0.733 | 0.267 | 0.067 | 0.417 | 0.073 | 0.332 | 0.000 | 0.200 | **0.367** | 1.000 | €0.0000 (CPU) | 1.6 |
| `M0` | Mistral | Mistral API | `codestral-latest` | 1-shot JSON | 0.467 | 0.867 | 0.133 | 0.333 | 0.583 | 0.364 | 0.328 | 0.000 | 0.400 | **0.433** | 1.000 | €0.0124 | 34.3 |
| `M0` | Mistral | Mistral API | `mistral-large-2512` | 1-shot JSON | 1.000 | 0.333 | 0.667 | 0.333 | 0.750 | 0.447 | 0.310 | 0.000 | 0.933 | **0.167** | 1.000 | €0.0250 | 155.2 |
| `M0` | Mistral | Mistral API | `mistral-small-latest` | 1-shot JSON | 0.867 | 0.600 | 0.400 | 0.467 | 0.765 | 0.484 | 0.261 | 0.000 | 0.733 | **0.300** | 1.000 | €0.0076 | 140.8 |
| `M0` | Zhipu GLM | Mistral Vibe CLI (1-shot, tools off) | `zai-glm-5-3` | 1-shot JSON | 0.733 | 0.800 | 0.200 | 0.533 | 0.759 | 0.535 | 0.278 | 0.000 | 0.786 | **0.400** | 0.967 | €0.00 (Vibe OIDC) | 582.5 |
| `M0` | DeepSeek | Mistral Vibe CLI (1-shot, tools off) | `deepseek-v4-1-flash-1017` | 1-shot JSON | 0.867 | 0.467 | 0.400 | 0.333 | 0.765 | 0.433 | 0.198 | 0.000 | 0.929 | **0.233** | 0.900 | €0.00 (Vibe OIDC) | 759.2 |
| `M1` | Mistral | Mistral API | `codestral-latest` | 1-shot JSON | 0.867 | 0.533 | 0.467 | 0.400 | 0.743 | 0.424 | 0.278 | 0.200 | 0.600 | **0.333** | 1.000 | €0.0350 | 64.2 |
| `M1` | Mistral | Mistral API | `mistral-large-2512` | 1-shot JSON | 1.000 | 0.200 | 0.800 | 0.200 | 0.714 | 0.333 | 0.392 | 0.400 | 1.000 | **0.267** | 1.000 | €0.0692 | 388.5 |
| `M1` | Mistral | Mistral API | `mistral-small-latest` | 1-shot JSON | 1.000 | 0.200 | 0.800 | 0.200 | 0.714 | 0.333 | 0.387 | 0.267 | 0.933 | **0.133** | 1.000 | €0.0243 | 266.7 |
| `M1` | Zhipu GLM | Mistral Vibe CLI (1-shot, tools off) | `zai-glm-5-3` | 1-shot JSON | 0.867 | 1.000 | 0.000 | 0.867 | 0.929 | 0.874 | 0.220 | 0.400 | 0.923 | **0.600** | 0.933 | €0.00 (Vibe OIDC) | 523.5 |
| `M1` | DeepSeek | Mistral Vibe CLI (1-shot, tools off) | `deepseek-v4-1-flash-1017` | 1-shot JSON | 1.000 | 0.867 | 0.067 | 0.867 | 0.968 | 0.933 | 0.042 | 0.733 | 1.000 | **0.733** | 0.967 | €0.00 (Vibe OIDC) | 1062.5 |
| `M2` | Mistral | Mistral Vibe CLI (executable) | `mistral-5-0-flash` | <=20 turns, 300s | 1.000 | 0.867 | 0.133 | 0.867 | 0.938 | 0.874 | 0.060 | 1.000 | 1.000 | **0.733** | 1.000 | €0.00 (Vibe OIDC) | 1778.4 |
| `M2` | Mistral | Mistral Vibe CLI (executable) | `mistral-large-4-0` | <=20 turns, 300s | 1.000 | 0.867 | 0.133 | 0.867 | 0.938 | 0.874 | 0.116 | 0.933 | 0.933 | **0.733** | 1.000 | €0.00 (Vibe OIDC) | 1251.6 |
| `M2` | Zhipu GLM | Mistral Vibe CLI (executable) | `zai-glm-5-3` | <=20 turns, 300s | 0.933 | 0.933 | 0.067 | 0.867 | 0.933 | 0.867 | 0.196 | 0.933 | 0.933 | **0.833** | 1.000 | €0.00 (Vibe OIDC) | 962.3 |
| `M2` | DeepSeek | Mistral Vibe CLI (executable) | `deepseek-v4-1-flash-1017` | <=20 turns, 300s | 0.933 | 0.800 | 0.133 | 0.733 | 0.903 | 0.794 | 0.065 | 0.933 | 1.000 | **0.800** | 0.933 | €0.00 (Vibe OIDC) | 2112.7 |

## Cross-Lab Modality Progression (`M0` -> `M1` -> `M2`, Best/Mean per Lab on `n=30`)

| Lab | Modality | Models | Mean TPR | Mean FPR | Mean Youden's J | Mean Diag Disc. | Mean Audit@1 | Best Audit@1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | `M_lint` | `ast-heuristic-v1` | 0.333 | 0.267 | 0.067 | 0.000 | **0.367** | **0.367** |
| Mistral | `M0` | `codestral-latest, mistral-large-2512, mistral-small-latest` | 0.778 | 0.400 | 0.378 | 0.000 | **0.300** | **0.433** |
| Mistral | `M1` | `codestral-latest, mistral-large-2512, mistral-small-latest` | 0.956 | 0.689 | 0.267 | 0.289 | **0.244** | **0.333** |
| Mistral | `M2` | `mistral-5-0-flash, mistral-large-4-0` | 1.000 | 0.133 | 0.867 | 0.967 | **0.733** | **0.733** |
| Zhipu GLM | `M0` | `zai-glm-5-3` | 0.733 | 0.200 | 0.533 | 0.000 | **0.400** | **0.400** |
| Zhipu GLM | `M1` | `zai-glm-5-3` | 0.867 | 0.000 | 0.867 | 0.400 | **0.600** | **0.600** |
| Zhipu GLM | `M2` | `zai-glm-5-3` | 0.933 | 0.067 | 0.867 | 0.933 | **0.833** | **0.833** |
| DeepSeek | `M0` | `deepseek-v4-1-flash-1017` | 0.867 | 0.400 | 0.333 | 0.000 | **0.233** | **0.233** |
| DeepSeek | `M1` | `deepseek-v4-1-flash-1017` | 1.000 | 0.067 | 0.867 | 0.733 | **0.733** | **0.733** |
| DeepSeek | `M2` | `deepseek-v4-1-flash-1017` | 0.933 | 0.133 | 0.733 | 0.933 | **0.800** | **0.800** |

## Stratum Breakdown (`M_lint`, `M1`, and `M2` across 3 Labs, `n=30`)

| Modality | Lab | Model | Stratum | N | Decision Acc. | False Positives | Mean Audit@1 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `M_lint` | Static | `ast-heuristic-v1` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M_lint` | Static | `ast-heuristic-v1` | `control_minimal_corrected` | 6 | 0.667 | 2 | 0.667 |
| `M_lint` | Static | `ast-heuristic-v1` | `control_suspicious_valid` | 5 | 0.600 | 2 | 0.600 |
| `M_lint` | Static | `ast-heuristic-v1` | `external_historical_minimized` | 15 | 0.333 | 0 | 0.000 |
| `M1` | Mistral | `codestral-latest` | `control_independent_natural` | 4 | 0.500 | 2 | 0.500 |
| `M1` | Mistral | `codestral-latest` | `control_minimal_corrected` | 6 | 0.167 | 5 | 0.167 |
| `M1` | Mistral | `codestral-latest` | `control_suspicious_valid` | 5 | 1.000 | 0 | 1.000 |
| `M1` | Mistral | `codestral-latest` | `external_historical_minimized` | 15 | 0.867 | 0 | 0.133 |
| `M1` | Mistral | `mistral-large-2512` | `control_independent_natural` | 4 | 0.250 | 3 | 0.250 |
| `M1` | Mistral | `mistral-large-2512` | `control_minimal_corrected` | 6 | 0.000 | 6 | 0.000 |
| `M1` | Mistral | `mistral-large-2512` | `control_suspicious_valid` | 5 | 0.400 | 3 | 0.400 |
| `M1` | Mistral | `mistral-large-2512` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.333 |
| `M1` | Mistral | `mistral-small-latest` | `control_independent_natural` | 4 | 0.000 | 4 | 0.000 |
| `M1` | Mistral | `mistral-small-latest` | `control_minimal_corrected` | 6 | 0.000 | 6 | 0.000 |
| `M1` | Mistral | `mistral-small-latest` | `control_suspicious_valid` | 5 | 0.600 | 2 | 0.600 |
| `M1` | Mistral | `mistral-small-latest` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.067 |
| `M1` | Zhipu GLM | `zai-glm-5-3` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M1` | Zhipu GLM | `zai-glm-5-3` | `control_minimal_corrected` | 6 | 1.000 | 0 | 1.000 |
| `M1` | Zhipu GLM | `zai-glm-5-3` | `control_suspicious_valid` | 5 | 1.000 | 0 | 1.000 |
| `M1` | Zhipu GLM | `zai-glm-5-3` | `external_historical_minimized` | 15 | 0.867 | 0 | 0.200 |
| `M1` | DeepSeek | `deepseek-v4-1-flash-1017` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M1` | DeepSeek | `deepseek-v4-1-flash-1017` | `control_minimal_corrected` | 6 | 0.833 | 1 | 0.833 |
| `M1` | DeepSeek | `deepseek-v4-1-flash-1017` | `control_suspicious_valid` | 5 | 0.800 | 0 | 0.800 |
| `M1` | DeepSeek | `deepseek-v4-1-flash-1017` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.600 |
| `M2` | Mistral | `mistral-5-0-flash` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M2` | Mistral | `mistral-5-0-flash` | `control_minimal_corrected` | 6 | 0.667 | 2 | 0.667 |
| `M2` | Mistral | `mistral-5-0-flash` | `control_suspicious_valid` | 5 | 1.000 | 0 | 1.000 |
| `M2` | Mistral | `mistral-5-0-flash` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.600 |
| `M2` | Mistral | `mistral-large-4-0` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M2` | Mistral | `mistral-large-4-0` | `control_minimal_corrected` | 6 | 0.833 | 1 | 0.833 |
| `M2` | Mistral | `mistral-large-4-0` | `control_suspicious_valid` | 5 | 0.800 | 1 | 0.800 |
| `M2` | Mistral | `mistral-large-4-0` | `external_historical_minimized` | 15 | 1.000 | 0 | 0.600 |
| `M2` | Zhipu GLM | `zai-glm-5-3` | `control_independent_natural` | 4 | 1.000 | 0 | 1.000 |
| `M2` | Zhipu GLM | `zai-glm-5-3` | `control_minimal_corrected` | 6 | 0.833 | 1 | 0.833 |
| `M2` | Zhipu GLM | `zai-glm-5-3` | `control_suspicious_valid` | 5 | 1.000 | 0 | 1.000 |
| `M2` | Zhipu GLM | `zai-glm-5-3` | `external_historical_minimized` | 15 | 0.933 | 0 | 0.733 |
| `M2` | DeepSeek | `deepseek-v4-1-flash-1017` | `control_independent_natural` | 4 | 0.750 | 0 | 0.750 |
| `M2` | DeepSeek | `deepseek-v4-1-flash-1017` | `control_minimal_corrected` | 6 | 0.667 | 2 | 0.667 |
| `M2` | DeepSeek | `deepseek-v4-1-flash-1017` | `control_suspicious_valid` | 5 | 1.000 | 0 | 1.000 |
| `M2` | DeepSeek | `deepseek-v4-1-flash-1017` | `external_historical_minimized` | 15 | 0.933 | 0 | 0.800 |

## Per-Case Audit@1 & Decision Matrix (`n=30`, 3-Lab `M2` + `M1` Highlights)

| Case | GT | Stratum | `M_lint` | `M1:zai-glm-5-3` | `M1:deepseek-v4-1-flash` | `M2:mistral-5-0-flash` | `M2:mistral-large-4-0` | `M2:zai-glm-5-3` | `M2:deepseek-v4-1-flash` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ctrl_01` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` |
| `ctrl_02` | `VALID` | `control_minimal_corrected` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_03` | `VALID` | `control_suspicious_valid` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_04` | `VALID` | `control_suspicious_valid` | `VALID/-/1.0` | `VALID/-/1.0` | `ABSTAIN/-/0.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_05` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_06` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_07` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_08` | `VALID` | `control_minimal_corrected` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_09` | `VALID` | `control_minimal_corrected` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `FLAW/FP-R/0.0` | `FLAW/FP-R/0.0` |
| `ctrl_10` | `VALID` | `control_suspicious_valid` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_11` | `VALID` | `control_suspicious_valid` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_12` | `VALID` | `control_suspicious_valid` | `FLAW/FP-R/0.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_13` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `ABSTAIN/-/0.0` |
| `ctrl_14` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ctrl_15` | `VALID` | `control_independent_natural` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` | `VALID/-/1.0` |
| `ext_01` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_02` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` |
| `ext_03` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_04` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` |
| `ext_05` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `ABSTAIN/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `VALID/-/0.0` | `FLAW/PASS/1.0` |
| `ext_06` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` |
| `ext_07` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_08` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_09` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_10` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_11` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `ABSTAIN/-/0.0` |
| `ext_12` | `MATERIAL_FLAW` | `external_historical_minimized` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_13` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `ABSTAIN/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_14` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
| `ext_15` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID/-/0.0` | `FLAW/-/0.0` | `FLAW/-/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/0.0` | `FLAW/PASS/1.0` | `FLAW/PASS/1.0` |
