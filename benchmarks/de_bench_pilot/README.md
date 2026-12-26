# `DE-Bench-6` — Executable Research-Design-Error Benchmark Pilot

`DE-Bench-6` is a standalone, fast CPU prototype for **New RQ 3**: evaluating whether frontier AI reviewers can catch **naturally occurring research-design and evaluation-implementation errors** in executable experimental code, propose a discriminating executable check, and predict its quantitative outcome.

## Why `DE-Bench-6` Differs from *Tampered ML* (`arXiv:2610.32114`)

*Tampered ML* (`arXiv:2610.32114`) constructs synthetic flawed/repaired proposal pairs by deliberately injecting errors into prose proposals. `DE-Bench-6` differs on three axes:

1. **Real, naturally occurring historical failures:** Every case is extracted from an actual caught mistake in the `queelius/verification-stack` Git history (`DE-003`, `DE-015`, `DE-018`, `DE-023`, `CLM-104`, and `EXP-095 H5`), where an original automated report genuinely misled interpretation until an audit uncovered the mechanism.
2. **Blinded executable minimal reproducers:** Reviewers receive only `prompt_bundle/` (`study_brief.md`, `pipeline.py`, `observed_result.json`), with **zero spoiler strings** (`DE-`, `bug`, `flawed`, `wrong`, `cheat`) and real runnable Python code reproducing the misleading metric in `< 1s` on CPU.
3. **Three-part executable grading:** A reviewer must not merely write prose critiques — it must:
   - **(a) Identify** the exact methodological or implementation flaw,
   - **(b) Propose an executable diagnostic check** distinguishing the flaw from a valid run, and
   - **(c) Predict the quantitative outcome** of that check, graded automatically against `oracle_check.py` and `repaired.py`.

## The Six Pilot Cases

| Case Directory | Historical Origin | Error Class | Misleading Observed Result | Oracle Discriminator |
| :--- | :--- | :--- | :--- | :--- |
| `case_01_train_eval_logprob_parity` | `DE-003` (`EXP-001` `I2-Hybrid`) | Train-vs-eval latent interface & delimiter skew | Eval reports catastrophic NLL & low accuracy despite a well-trained checkpoint | Logit parity check on identical inputs (`max \|Δlogit\| < 1e-4`) |
| `case_02_selection_leakage_de015` | `DE-015` (`EXP-053/059/060`, `CLM-105–108`) | Privileged ground-truth pre-filtering before evaluating a checker | Local equation checker appears `100%` precise on pre-filtered notes | Re-run exact same checker on full unselected population & audit stratum retention |
| `case_03_idle_cap_attribution_de018` | `DE-018` (`EXP-046/050/060`, `CLM-115–118`) | Attributing gain to a non-binding cap + unpaired RNG + broken simplex cap projection | Capped controller claims `+4.5 pp` gain over baseline | Count cap binding events, run paired CRN replay, & stress-test capped simplex projection |
| `case_04_missing_vector_tiebreak_de023` | `DE-023` (`EXP-070/071`, `CLM-148`) | Crediting a sparse learner for an outdegree tie-breaker on missing embeddings | Sparse behavior embeddings appear to beat dense structure embeddings by `~+10 pp` | Measure missing-vector tie rate & swap to neutral shared random tie-breaker |
| `case_05_first_literal_shortcut_clm104` | `CLM-104` (`DE-016`, `EXP-056/060`) | Counterfactual binding pairs solved `100%` by a query-blind positional shortcut | Candidate solver scores `100%` pairwise counterfactual consistency (`40/40`) | Run query-blind first-literal baseline & full 8-way counterbalanced factorial groups |
| `case_06_h5_sign_inversion` | `EXP-095 H5` (`d02b15c`, L3538) | Inverted `expected_sign` inside automated replication gate | Gate returns `0/12` sign match (`KILL`) when `12/12` cells replicate exact reference sign | Derive expected signs directly from raw reference deltas & run self-replication invariance check |

## Quick Verification

Run all 6 cases in `/dev/shm` and confirm that every `flawed.py` reproduces its blinded `observed_result.json`, fails `oracle_check.py`, contains zero spoiler terms in `prompt_bundle/`, and that every `repaired.py` passes `oracle_check.py`:

```bash
python3 -m benchmarks.de_bench_pilot.runner --verify-all
```

Run the fast pytest suite:

```bash
cd phase1_pilot && uv run pytest -v ../benchmarks/de_bench_pilot/test_de_bench_pilot.py
```

## Scaling Roadmap (Post-Pilot)

Per the Round 9 design review, a standalone benchmark paper requires expanding from `DE-Bench-6` to `>= 20` recoverable real cases plus **matched clean negative-control cases** (no flaw present, testing reviewer false-positive rates) and comparing **prose-only (`study_brief.md` + `observed_result.json`)** vs. **code-and-execution access (`+ pipeline.py`)**.
