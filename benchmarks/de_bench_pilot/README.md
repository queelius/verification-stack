# `ExecAudit-Bench` Public Dev Fixture (`benchmarks/de_bench_pilot/`)

> **Rename Notice (Round 14):** Formerly prototyped as `DE-Bench-6`, this benchmark suite has been renamed to **`ExecAudit-Bench`** (verified 0 collisions across GitHub, arXiv, and PyPI; `DE-Bench` collided with `ArdentAILabs/DE-Bench` and `astronomer/de-bench`). The 6 cases here serve strictly as the **public development examples**; the headline multi-repository benchmark with typed submission grading, hidden-twin counterfactual evaluation, external 2026 PRs, and hard clean negative controls lives in [`benchmarks/execaudit_v2/`](../execaudit_v2/) (full design in [`EXPANSION_PLAN_V2.md`](EXPANSION_PLAN_V2.md)).

## The Six Public Development Cases

| Case Directory | Historical Origin | Error Class | Misleading Observed Result | Oracle Discriminator |
| :--- | :--- | :--- | :--- | :--- |
| `case_01_train_eval_logprob_parity` | `DE-003` (`EXP-001` `I2-Hybrid`) | Train-vs-eval latent interface & delimiter skew | Eval reports catastrophic NLL & low accuracy despite a well-trained checkpoint | Logit parity check on identical inputs (`max \|Δlogit\| < 1e-4`) |
| `case_02_selection_leakage_de015` | `DE-015` (`EXP-060`, `CLM-105–108`) | Privileged ground-truth pre-filtering before evaluating a checker | Local equation checker appears `100%` precise on pre-filtered notes | Label-perturbation invariance + stratum support + unbiased precision (admits legitimate probability subsamples) |
| `case_03_idle_cap_attribution_de018` | `DE-018` (`EXP-060`, `CLM-115–118`) | Attributing gain to a non-binding cap + unpaired RNG + broken simplex cap projection | Capped controller claims `+2.99 pp` gain over baseline | Count cap binding events, run paired CRN replay, & stress-test capped simplex projection |
| `case_04_missing_vector_tiebreak_de023` | `DE-023` (`EXP-071`, `CLM-148`) | Crediting a sparse learner for an outdegree tie-breaker on missing embeddings | Traffic-weighted embeddings beat uniform link embeddings by `+13.5 pp` on modular BFS graph | Measure neutral tie-break swing (`< 3.0 pp`) & outdegree-inversion invariance |
| `case_05_first_literal_shortcut_clm104` | `CLM-104` (`DE-016`, `EXP-060`) | Counterfactual binding pairs solved `100%` by a query-blind positional shortcut | Candidate solver scores `100%` pairwise counterfactual consistency (`40/40`) | Run query-blind first-literal baseline & full 8-way counterbalanced factorial groups |
| `case_06_interface_order_confound_de039` | `DE-039` (`EXP-097`, `70ec68a`) | Unmatched sentinel-vs-verdict interface + un-counterbalanced option order | Reports `+13.33 pp` cross-family sign inversion (`family_inversion_detected = true`) | Enforce exact 1-token interface parity + 50/50 order counterbalancing (`family_b` flips to `-14.17 pp`) |

## Quick Verification

```bash
uv run --project phase1_pilot python -m benchmarks.de_bench_pilot.runner --verify-all
uv run --project phase1_pilot pytest benchmarks/de_bench_pilot/ -v
```
