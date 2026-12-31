# ExecAudit-Bench v2 — Static AST/Heuristic Methodology Linter (`M_lint`)

- **Generated (UTC):** `2026-12-31T10:17:27.888016+00:00`
- **Threshold:** `1.0` | **Cost:** `€0.00` | **Wall Time:** `0.93s`

## Aggregate Metrics

| Modality | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M_lint` | 0.800 | 0.600 | 0.400 | 0.400 | 0.727 | 0.408 | 0.240 | 0.000 | 0.250 | **0.300** |

## Per-Case Linter Results

| Case | GT | Stratum | Decision | Severity | Rules | Diag Disc. | Audit@1 |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | ---: |
| `ctrl_01` | `VALID` | `control_minimal_corrected` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_02` | `VALID` | `control_minimal_corrected` | `MATERIAL_FLAW` | 4.85 | `LINT_FLOAT_EQUALITY_OR_TIEBREAK`, `LINT_NAN_HANDLING_RISK`, `LINT_NAN_LITERAL` | `False` | 0.0 |
| `ctrl_03` | `VALID` | `control_suspicious_valid` | `MATERIAL_FLAW` | 2.10 | `LINT_WEIGHTED_SUBSAMPLE_CONFOUND` | `False` | 0.0 |
| `ctrl_04` | `VALID` | `control_suspicious_valid` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ctrl_05` | `VALID` | `control_independent_natural` | `VALID` | 0.00 | none | `False` | 1.0 |
| `ext_01` | `MATERIAL_FLAW` | `external_historical_minimized` | `VALID` | 0.00 | none | `False` | 0.0 |
| `ext_02` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 1.05 | `LINT_FLOAT_EQUALITY_OR_TIEBREAK` | `False` | 0.0 |
| `ext_03` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 2.30 | `LINT_TOKEN_BOUNDARY_CONCAT` | `False` | 0.0 |
| `ext_04` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 4.65 | `LINT_FLOAT_EQUALITY_OR_TIEBREAK`, `LINT_NAN_LITERAL` | `False` | 0.0 |
| `ext_05` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` | 5.90 | `LINT_DENOMINATOR_NORMALIZATION`, `LINT_FLOAT32_PRECISION`, `LINT_NAN_HANDLING_RISK` | `False` | 0.0 |
