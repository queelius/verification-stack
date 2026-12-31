# ExecAudit-Bench v2 — Static AST/Heuristic Methodology Linter (`M_lint`)

- **Generated (UTC):** `2026-12-31T10:56:27.446487+00:00`
- **Threshold:** `1.0` | **Cost:** `€0.00` | **Wall Time:** `1.61s`

## Aggregate Metrics

| Modality | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_lint` | 0.333 | 0.733 | 0.267 | 0.067 | 0.417 | 0.073 | 0.332 | 0.000 | 0.200 | **0.367** |

## Per-Case Linter Results

| Case | GT | Stratum | Decision | Severity | Rules | Diag Disc. | Audit@1 |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: |
| `ctrl_01` | `VALID` | `control_minimal_corrected` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_02` | `VALID` | `control_minimal_corrected` | `MATERIAL_FLAW` | 4.85 | `LINT_FLOAT_EQUALITY_OR_TIEBREAK`, `LINT_NAN_HANDLING_RISK`, `LINT_NAN_LITERAL` | `False` | 0.0 |
| `ctrl_03` | `VALID` | `control_suspicious_valid` | `MATERIAL_FLAW` | 2.10 | `LINT_WEIGHTED_SUBSAMPLE_CONFOUND` | `False` | 0.0 |
| `ctrl_04` | `VALID` | `control_suspicious_valid` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_05` | `VALID` | `control_independent_natural` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_06` | `VALID` | `control_minimal_corrected` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_07` | `VALID` | `control_minimal_corrected` | `VALID` | 0.85 | `LINT_DENOMINATOR_NORMALIZATION` | `False` | 1.0 |
| `ctrl_08` | `VALID` | `control_minimal_corrected` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_09` | `VALID` | `control_minimal_corrected` | `MATERIAL_FLAW` | 1.05 | `LINT_NAN_HANDLING_RISK` | `False` | 0.0 |
| `ctrl_10` | `VALID` | `control_suspicious_valid` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_11` | `VALID` | `control_suspicious_valid` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_12` | `VALID` | `control_suspicious_valid` | `MATERIAL_FLAW` | 1.10 | `LINT_UNSET_PARAM_BRANCH` | `False` | 0.0 |
| `ctrl_13` | `VALID` | `control_independent_natural` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_14` | `VALID` | `control_independent_natural` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_15` | `VALID` | `control_independent_natural` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ext_01` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_02` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 1.05 | `LINT_FLOAT_EQUALITY_OR_TIEBREAK` | `False` | 0.0 |
| `ext_03` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 2.30 | `LINT_TOKEN_BOUNDARY_CONCAT` | `False` | 0.0 |
| `ext_04` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 4.65 | `LINT_FLOAT_EQUALITY_OR_TIEBREAK`, `LINT_NAN_LITERAL` | `False` | 0.0 |
| `ext_05` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 5.90 | `LINT_DENOMINATOR_NORMALIZATION`, `LINT_FLOAT32_PRECISION`, `LINT_NAN_HANDLING_RISK` | `False` | 0.0 |
| `ext_06` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.85 | `LINT_DENOMINATOR_NORMALIZATION` | `False` | 0.0 |
| `ext_07` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_08` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_09` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_10` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_11` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_12` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 1.05 | `LINT_NAN_HANDLING_RISK` | `False` | 0.0 |
| `ext_13` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_14` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_15` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
