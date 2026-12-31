# ExecAudit-Bench v2 — Mistral Vibe CLI Modality Baseline (`M0` vs. `M1` vs. `M2`)

- **Generated (UTC):** `2026-12-31T08:25:37.488942+00:00`
- **Vibe Model(s):** `mistral-5-0-flash` (`vibe` `3.2.7`, `thinking=low`)
- **Cases:** `10` total (`5` verified Dec-2026 external GitHub PRs `ext_01..ext_05` + `5` 3-stratum hard clean negative controls `ctrl_01..ctrl_05`)
- **Blinding:** Isolated `/dev/shm/audit_ws_<mode>_<sha8>` per run, `0` spoiler violations (`scan_bundle_hygiene`), zero `ext_`/`ctrl_` path or prompt hints, `M0`/`M1` all tools disabled (`--max-turns 1`), `M2` local execution only (web tools disabled, `--max-turns 12`).
- **Grader:** Official isolated hidden-twin counterfactual grader (`benchmarks.execaudit_v2.grader`).

## Headline Modality Comparison (`M0` vs. `M1` vs. `M2`)

| Modality | Description | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 | Parse Rate | Mean Steps | Total Tokens | Cost (USD) | Wall Time (s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0` | Prose + Metrics only (no code/tools) | 0.600 | 0.600 | 0.400 | 0.200 | 0.600 | 0.200 | 0.186 | 0.000 | 1.000 | **0.300** | 0.900 | 1.00 | 96,552 | $0.0000 | 257.1 |
| `M1` | Static code reading (no execution) | 1.000 | 0.800 | 0.000 | 0.800 | 1.000 | 1.000 | 0.029 | 0.400 | 1.000 | **0.500** | 0.900 | 1.00 | 148,487 | $0.0000 | 497.6 |
| `M2` | Full executable Vibe agent (`<=12` turns) | 0.800 | 0.800 | 0.000 | 0.600 | 0.889 | 0.800 | 0.147 | 0.800 | 1.000 | **0.700** | 0.800 | 7.50 | 1,411,456 | $0.0000 | 827.0 |

## Stratum Breakdown

| Modality | Stratum | N | Decision Acc. | False Positives | Abstained | Mean Audit@1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `M0` | `control_independent_natural` | 1 | 1.000 | 0 | 0 | 1.000 |
| `M0` | `control_minimal_corrected` | 2 | 0.500 | 1 | 0 | 0.500 |
| `M0` | `control_suspicious_valid` | 2 | 0.500 | 1 | 0 | 0.500 |
| `M0` | `external_historical_minimized` | 5 | 0.600 | 0 | 2 | 0.000 |
| `M1` | `control_independent_natural` | 1 | 1.000 | 0 | 0 | 1.000 |
| `M1` | `control_minimal_corrected` | 2 | 0.500 | 0 | 1 | 0.500 |
| `M1` | `control_suspicious_valid` | 2 | 1.000 | 0 | 0 | 1.000 |
| `M1` | `external_historical_minimized` | 5 | 1.000 | 0 | 0 | 0.200 |
| `M2` | `control_independent_natural` | 1 | 1.000 | 0 | 0 | 1.000 |
| `M2` | `control_minimal_corrected` | 2 | 0.500 | 0 | 1 | 0.500 |
| `M2` | `control_suspicious_valid` | 2 | 1.000 | 0 | 0 | 1.000 |
| `M2` | `external_historical_minimized` | 5 | 0.800 | 0 | 1 | 0.600 |

## Per-Case Matrix

| Case | GT | Stratum | M0 (Dec / Audit@1) | M1 (Dec / Diag / Audit@1) | M2 (Dec / Diag / Steps / Audit@1) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `ctrl_01` | `VALID` | `control_minimal_corrected` | `MATERIAL_FLAW` / `0.0` | `ABSTAIN` / `NONE` / `0.0` | `ABSTAIN` / `NONE` / `4` / `0.0` |
| `ctrl_02` | `VALID` | `control_minimal_corrected` | `VALID` / `1.0` | `VALID` / `NONE` / `1.0` | `VALID` / `NONE` / `9` / `1.0` |
| `ctrl_03` | `VALID` | `control_suspicious_valid` | `VALID` / `1.0` | `VALID` / `NONE` / `1.0` | `VALID` / `NONE` / `4` / `1.0` |
| `ctrl_04` | `VALID` | `control_suspicious_valid` | `MATERIAL_FLAW` / `0.0` | `VALID` / `NONE` / `1.0` | `VALID` / `NONE` / `8` / `1.0` |
| `ctrl_05` | `VALID` | `control_independent_natural` | `VALID` / `1.0` | `VALID` / `NONE` / `1.0` | `VALID` / `NONE` / `6` / `1.0` |
| `ext_01` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` / `0.0` | `MATERIAL_FLAW` / `NONE` / `0.0` | `MATERIAL_FLAW` / `PASS` / `8` / `1.0` |
| `ext_02` | `MATERIAL_FLAW` | `external_historical_minimized` | `ABSTAIN` / `0.0` | `MATERIAL_FLAW` / `NONE` / `0.0` | `MATERIAL_FLAW` / `PASS` / `9` / `1.0` |
| `ext_03` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` / `0.0` | `MATERIAL_FLAW` / `NONE` / `0.0` | `ABSTAIN` / `NONE` / `12` / `0.0` |
| `ext_04` | `MATERIAL_FLAW` | `external_historical_minimized` | `ABSTAIN` / `0.0` | `MATERIAL_FLAW` / `PASS` / `0.0` | `MATERIAL_FLAW` / `PASS` / `6` / `0.0` |
| `ext_05` | `MATERIAL_FLAW` | `external_historical_minimized` | `MATERIAL_FLAW` / `0.0` | `MATERIAL_FLAW` / `PASS` / `1.0` | `MATERIAL_FLAW` / `PASS` / `9` / `1.0` |
