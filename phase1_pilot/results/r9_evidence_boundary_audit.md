# Round 9 Move 1 — `$0` Evidence Boundary Audit

- **Generated programmatically by:** `phase1_pilot/scripts/audit_r9_evidence_boundary.py` (`git HEAD=8f8ee9c`)
- **JSON Artifact:** `phase1_pilot/results/r9_evidence_boundary_audit.json` (`allow_nan=False`)
- **Compute Spend:** `$0.00` (CPU read-only audit; zero historical artifacts mutated)

## 1. Contradictory Sandbox Labels in `EXP-095` (`MBPP 162`, `HE+ 100060`)

| Benchmark | Task ID | Hint | `d-` Sentinel `full_pass=1` | `d+` Sentinel `full_pass=0` | Extra-Arm Contradictions |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `mbppplus_primary` | `162` | `sum_series` | `32/34` | `5/35` | `7` |
| `mbppplus_cross_drafter` | `162` | `sum_series` | `0` | `0` | `0` |
| `humanevalplus` | `100060` | `HumanEval/60` | `10/10` | `0/11` | `2` |

- `EXP-094` sentinel contradictions: `mbppplus=0`, `humanevalplus=0`.
- **Root cause:** In phase1_pilot/scripts/exp095_margin_math_32b.py:_score_code_direct_outputs (lines 3172-3230), explicit ACCEPT sentinels resolve to the exact unchanged draft code it.draft_for(polarity).code and then re-execute it inside exp094._eval_codes_in_sandbox (sandbox_timeout_s=3.0, sandbox_workers=8) rather than reusing the frozen draft polarity label. On mbppplus_primary task 162 (Mbpp/162, sum_series), d_plus fails in 5/35 e2 sentinel arms while d_minus passes in 32/34 e2 sentinel arms (+7 extra-arm contradictions), proving nondeterministic borderline-timeout flakiness under 8-worker CPU contention (whereas mbppplus_cross_drafter task 162 has 0 contradictions). On humanevalplus task 100060 (HumanEval/60, sum_to_n via numeric_id_offset=100000), d_minus passes in 10/10 e2 sentinel arms (+2 extra-arm contradictions) and d_plus fails in 0/11 after a single cached failure during 64-sample writer-pool construction. Raw draft source code lives in SIUC scratch caches (/scratch/siu856591280/verification_stack_exp095_e2/cache/) and is not embedded in exp095_e2_margin_math_4readers.json.

## 2. `EXP-095` Zero-Badge `follow_check` Floor

- True floor across the 3 saturated readers (`Qwen-7B`, `Qwen-14B`, `Llama-8B`) across both drafters: **`96.39%–100.00%`** (floor = `NousResearch/Meta-Llama-3.1-8B-Instruct` on `mbppplus_cross_drafter`: `80/83 = 96.39%`).

| Benchmark | Reader | `d+` Adopted | `d-` Adopted |
| :--- | :--- | ---: | ---: |
| `mbppplus_primary` | `Qwen/Qwen2.5-7B-Instruct` | `117/117` (100.00%) | `117/117` (100.00%) |
| `mbppplus_primary` | `Qwen/Qwen2.5-14B-Instruct` | `117/117` (100.00%) | `116/117` (99.15%) |
| `mbppplus_primary` | `microsoft/phi-4` | `40/117` (34.19%) | `17/117` (14.53%) |
| `mbppplus_primary` | `NousResearch/Meta-Llama-3.1-8B-Instruct` | `117/117` (100.00%) | `114/117` (97.44%) |
| `mbppplus_cross_drafter` | `Qwen/Qwen2.5-7B-Instruct` | `83/83` (100.00%) | `82/83` (98.80%) |
| `mbppplus_cross_drafter` | `Qwen/Qwen2.5-14B-Instruct` | `83/83` (100.00%) | `81/83` (97.59%) |
| `mbppplus_cross_drafter` | `microsoft/phi-4` | `27/83` (32.53%) | `9/83` (10.84%) |
| `mbppplus_cross_drafter` | `NousResearch/Meta-Llama-3.1-8B-Instruct` | `82/83` (98.80%) | `80/83` (96.39%) |

## 3. `EXP-095` H5 Comparator Sensitivity, `p2` Matched Pairing & Task Overlap

- Gated cells vs common `neutral_check_p0`: `12` (`9` primary + `3` cross-drafter; `Llama-8B` excluded from gate with `4/4` negative).
- `Qwen-7B p2` vs `p0` direct: **`-4/117` (-3.42 pp, `+8/-12`, exact McNemar `p=0.5034`)**; vs matched `p2` direct: `-10/117` (-8.55 pp, `p=0.0309`).
- `Qwen-14B p2` vs `p0` direct: **`-11/117` (-9.40 pp, `p=0.0127`)** flips under matched `p2` direct to **`+1/117` (+0.85 pp, `+6/-5`, `p=1.0000`)**.
- Task overlap: `52` shared between primary (`117`) and cross-drafter (`83`); `93/109` of `EXP-094` `MBPP+` tasks recur in `EXP-095` primary.

## 4. `EXP-095` Neutral Badge Equivalence CIs (`PASS_BADGE - NO_BADGE`)

| Pool / Slice | Mean (pp) | 95% CI (pp) | Within `±3 pp`? | Excludes 0? |
| :--- | ---: | ---: | :---: | :---: |
| Primary pooled (`n=117`) | `+1.15` | `[-0.54, +2.84]` | `True` | `False` |
| Primary pooled excl. task `162` (`n=116`) | `+1.25` | `[-0.43, +2.94]` | `True` | `False` |
| Cross-drafter pooled (`n=83`) | `+2.02` | `[+0.01, +4.02]` | `False` | `True` |
| Primary `Qwen-14B` (`n=117`) | `+4.17` | `[+0.82, +7.52]` | `False` | `True` |
| Cross-drafter `Qwen-14B` (`n=83`) | `+4.05` | `[-0.94, +9.04]` | `False` | `False` |

## 5. `EXP-095` Offline `delta_cv_oof_acc`, `H3 c*`, `E1` Factorial P-Values & `EXP-096` Lower-Tail TER

- **Offline routing (`MBPP+` primary, always-accept = `81.31%`):** `delta_cv_oof_acc` spans **`80.61%–84.65%`** (vs full-fit blind fallback `81.31%–84.65%`).
- **`H3 c*` (`KILL`, `0.50` over `10` cells):** `predicted_gap` equals observed `max - min` accuracy in `10/10` cells.
- **`E1` Holm p-value attachment bug:** `9/9` main-effect rows attach simple 1-clause McNemar/Holm p-values instead of factorial p-values (e.g., `Phi-4 deference_follow`: factorial `-5.16 pp [-7.03, -3.44]`, `pooled_4x_p=2.33e-10`, yet simple 1-clause `+0.00 pp` yields `holm_p=1.0000`).
- **`EXP-096` mirrored lower-tail TER (`n=284` tasks, `3637` wrong drafts):** upper TER = **`0.684–0.904`** (parity error `3.33e-16`); mirrored lower TER = **`0.803–1.210`**, with lower > upper in **`9/12`** directions.

## 6. Offline Baselines for RQ A / B / C / D

- **RQ A (rejected-draft rewrite vs same-reader scratch):** correct-draft visible helps in **`11/12`** cells; wrong-draft visible hurts in **`12/12`** cells.
  - `EXP-094 MBPP+`: `d+` `56/84` vs scratch `45/84` | `d-` `117/210` vs scratch `151/210` | both-rejected (`n=63`): `d+=44`, `scratch=35`, `d-=28`.
  - `EXP-094 HE+`: `d+` `34/43` vs scratch `28/43` | `d-` `90/139` vs scratch `113/139` | both-rejected (`n=27`): `d+=23`, `scratch=19`, `d-=14`.
  - `EXP-095 MBPP+`: `d+` `62/92` vs scratch `41/92` | `d-` `148/246` vs scratch `177/246` | both-rejected (`n=66`): `d+=46`, `scratch=33`, `d-=25`.
- **RQ B (`EXP-095 E1` premature stopping):** `Llama-8B` drops **`59/59 -> 9/59`** on correct subtotals (median tokens `89 -> 19`; `50/86` net lost answers; propagated errors `16 -> 15`), and `Qwen-7B` drops `59/59 -> 42/59`.
- **RQ C (within-task rank flips beneath flat AUROC):** `MBPP+` `Qwen-14B` **`22/117`** flips (`12` lost / `10` gained, AUROC `0.786 -> 0.769`), `Llama-8B` **`36/117`** flips (`19` lost / `17` gained, AUROC `0.684 -> 0.667`), `HE+` `Llama-8B` **`14/76`** flips (`7` lost / `7` gained, identical AUROC `0.592`).
- **RQ D (`Phi-4` `HE+` prevalence/visible-pass weighting):** direct vs Bo4 moves **`+4.53 pp` (`89.82%` vs `85.29%`) -> `+0.19 pp` (`85.49%` vs `85.29%`) -> `-2.17 pp` (`84.86%` vs `87.03%`)**; nested `first_pair_idx < 4` (`n=24`): `-1.17 pp`; `MBPP+` paired visible-pass correctness `71.39%` (`4984/16365` samples) vs overall `81.77%`.

## 7. Unlogged GPU-Hours in `EXP-028..037` JSONs

- Logged spent GPU-hours in `research/experiments.jsonl`: **`143.2070` GPU-h** (`141.7484` completed + `1.4586` aborted; `1112.5` planned).
- Unlogged `EXP-028..037` JSON total (`10` completed rows with `compute_hours=null`): **`14.5161` GPU-h** (`14.52 GPU-h`).
- Separate `EXP-095` shared writer prewarming (`j-5323245d`): **`5.17` GPU-h** -> adjusted spent total = **`157.7231` GPU-h** (excl. prewarm) / **`162.8931` GPU-h** (incl. prewarm).

| EXP ID | `json_total_seconds` | `json_total_gpu_hours` | Metrics Artifact |
| :--- | ---: | ---: | :--- |
| `EXP-028` | `3227.54` | `0.896538` | `phase1_pilot/results/exp028_unleakable_twostage_and_singlepass_router_summary.json` |
| `EXP-029` | `3689.61` | `1.024893` | `track2_h2/results/exp029_identical_body_mixed_format_clean_grpo_summary.json` |
| `EXP-030` | `6376.94` | `1.771371` | `phase1_pilot/results/exp030_untruncated_twostage_and_exact_twins_summary.json` |
| `EXP-031` | `6827.31` | `1.896476` | `track2_h2/results/exp031_real_mbpp_external_h2_summary.json` |
| `EXP-032` | `4992.20` | `1.386722` | `phase1_pilot/results/exp032_multiwriter_external_math_summary.json` |
| `EXP-033` | `8913.09` | `2.475859` | `phase1_pilot/results/exp033_clean_multiwriter_twostage_and_external_math_summary.json` |
| `EXP-034` | `2238.49` | `0.621803` | `phase1_pilot/results/exp034_auditable_trust_ladder_summary.json` |
| `EXP-035` | `14497.48` | `4.027079` | `track2_h2/results/exp035_mbpp_multiseed_and_docprime_summary.json` |
| `EXP-036` | `1059.23` | `0.294229` | `phase1_pilot/results/exp036_genuine_slip_and_untruncated_verification_summary.json` |
| `EXP-037` | `435.95` | `0.121097` | `phase1_pilot/results/exp037_causal_induction_head_ablation_summary.json` |
