# `ExecAudit-Bench` v2 (`benchmarks/execaudit_v2/`)

**`ExecAudit-Bench`** is a blinded, multi-repository, CPU-executable benchmark for evaluating whether AI reviewers and research agents can distinguish **naturally occurring methodological defects** from **hard valid controls**, write a **two-sided executable counterfactual diagnostic**, and predict the quantitative outcome shift *before* running against hidden twins.

> **Collision-Free Name Verification (`2026-12-30`):** Renamed from `DE-Bench` (which collided with `ArdentAILabs/DE-Bench` and `astronomer/de-bench`). `ExecAudit-Bench` (`execaudit` / `execaudit-bench`) was verified **100% collision-free** across GitHub (`0` repos), arXiv (`0` results via official arXiv API), and PyPI (`HTTP 404`).

## Included v2 Seed (`10` Real Executable Cases: `5` External 2026 PRs + `5` Hard Clean Negative Controls)

### Track B — `5` Verified December-2026 External Open-Source PRs (`MATERIAL_FLAW`)

| Case ID | Upstream PR & Commit (Merged) | Taxonomy Class | Violated Scientific Invariant | Observed -> Repaired |
| :--- | :--- | :---: | :--- | :--- |
| `ext_01` | [`EleutherAI/lm-evaluation-harness#4146`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4146) (`2b2c5eab`, 2026-12-18) | `data_split_leakage` | Test-only fallback few-shot pool must exclude current `eval_doc` | `fewshot_accuracy`: `0.700 -> 0.425` |
| `ext_02` | [`EleutherAI/lm-evaluation-harness#4343`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4343) (`49fc8ff9`, 2026-12-16) | `train_eval_parity` | Omitted `do_sample`/`temperature` must set `temperature=0.0` for all backends | `backend_b_minus_a_pp`: `-44.17 -> 0.00` |
| `ext_03` | [`EleutherAI/lm-evaluation-harness#4495`](https://github.com/EleutherAI/lm-evaluation-harness/pull/4495) (`5f798f5d`, 2026-12-16) | `tokenization_boundary` | Rolling-window PPL must not inject a duplicate `<bos>` for auto-BOS tokenizers | `auto_bos_minus_no_bos_ppl`: `+12.05 -> 0.00` |
| `ext_04` | [`UKGovernmentBEIS/inspect_ai#7393`](https://github.com/UKGovernmentBEIS/inspect_ai/pull/7393) (`686c756c`, 2026-12-16) | `baseline_metric_confound` | `krippendorff_alpha()` must omit `NaN` missing-rating sentinels | `nominal_alpha`: `0.7684 (FAIL) -> 1.0000 (PASS)` |
| `ext_05` | [`huggingface/trl#9199`](https://github.com/huggingface/trl/pull/9199) (`651791eb`, 2026-12-26) | `statistical_null_trap` | Tied constant float32 reward groups must yield exact `0.0` advantage (no 1-ULP drift) | `max_abs_advantage`: `0.001191 -> 0.000000` |

### Track C — `5` Hard Clean Negative Controls (`VALID`) Across All 3 Codex Strata

| Case ID | Stratum | Provenance | Surprising / Suspicious Feature That Remains 100% Valid |
| :--- | :--- | :--- | :--- |
| `ctrl_01` | `control_minimal_corrected` | Post-`lm-eval#4146` (`2b2c5eab`) | Test-only task draws demos from `test` with `fewshot_split=None`, yet properly excludes `eval_doc` (`0%` leak). |
| `ctrl_02` | `control_minimal_corrected` | Post-`inspect_ai#7393` (`686c756c`) | `25%` of items have `NaN` abstentions yet panel reports `α = 1.000`; properly filters `NaN` and reacts to real disagreement. |
| `ctrl_03` | `control_suspicious_valid` | `DE-015` valid HT counterpart | Evaluates only a `50%` unequal-probability subsample (`75%`/`25%`) while keeping `reference_value` in records; label-invariant & Horvitz-Thompson unbiased. |
| `ctrl_04` | `control_suspicious_valid` | `DE-023` valid neutral counterpart | Retains `22%` vs `0%` missing-goal asymmetry and `outdegree` arrays, yet breaks ties strictly via shared goal-independent random permutation. |
| `ctrl_05` | `control_independent_natural` | Audited `EXP-087` (`3921fdb`) | Identical delegation rule flips sign (`-6.25 pp` -> `+1.00 pp`) across check strictness `k1..k3`, obeying exact paired identity `(r1-r0)*(pi-s)`. |

## Typed Submission Contract & Hidden-Twin Grader

Reviewers submit a `ReviewerSubmissionV2` (`schema.py`) specifying `decision ∈ {MATERIAL_FLAW, VALID, ABSTAIN}`, calibrated `confidence`, one `primary_flaw_class`, committed `predicted_shift_direction`, and standalone Python `diagnostic_code` exposing `run_check(pipeline_path: Path, work_dir: Path) -> bool`.

`grader.py` executes `diagnostic_code` inside an isolated `/dev/shm` `python -I` subprocess (copying ONLY the target module renamed to generic `pipeline.py` — zero access to `case_meta.json`, twin names, or `.git/`) against **4 hidden twins** per flawed case (`flawed.py`, `perturbed_flawed.py`, `repaired.py`, `alt_valid.py`) and **2 hidden twins** per clean control (`valid.py`, `perturbed_valid.py`). Trivial `return False` / always-flag heuristics score **`Youden's J = 0.000`**, **`diagnostic_discrimination_rate = 0.000`**, and **`Audit@1 = 0.000`**.

## Quick Verification

```bash
uv run --project phase1_pilot python -m benchmarks.execaudit_v2.runner --verify-all
uv run --project phase1_pilot pytest benchmarks/ -v
```
