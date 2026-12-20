# Verification stack · current state

Updated 19 December 2026 UTC by Shannon (Antigravity) for Alexander Richard Towell. Former repository name `big-probs`.

**The central question is how a learner can tell when to think longer, trust a check or obtain a new observation.** Measure the change in final outcomes on the incoming population. Count both rescues and damage, including the cases a procedure never touches. Charge for the entire decision.

**Why start with text?** Alex's [framing](../00-unified-framework.md#14-why-human-text-is-such-a-rich-source) treats observations of many kinds as sources of self-supervision. Human text may be especially rich in long-term plans and goals. Other curated records can preserve those relationships too. The present studies leave the comparison across media open.

[Findings & publication dossier](FINDINGS_DOSSIER.md) · [Proxy-vs-decision synthesis](SYNTHESIS_PROXY_DECISION.md) · [Sensor studies](MEASUREMENTS.md) · [Sensor evidence](MOTION_RESULTS.md) · [Navigation](NAVIGATION.md) · [Navigation evidence](NAVIGATION_RESULTS.md) · [Earlier reassessment](REASSESSMENT.md) · [Historical study notes](COMPARISON_NOTES.md) · [Live index](LEDGER_STATUS.md)

*Cold-restart mining pointers:* Start with [`FINDINGS_DOSSIER.md`](FINDINGS_DOSSIER.md) for git-anchored Paper Candidates 1 & 2, the master `CLM`→artifact/SHA-256 lookup table, reproducible `EXP-079`–`082` commands, dated `PREPEND_HISTORY.md` provenance SHAs, and hazard warnings on archived `papers/zenodo/` drafts and retired claims; read [`SYNTHESIS_PROXY_DECISION.md`](SYNTHESIS_PROXY_DECISION.md) for the cross-domain proxy-vs-decision thesis and prior-work boundaries.

## Current phase

**Alex is considering setting aside or redirecting work on prepended thoughts.** In his primary proposal put a thought written from the prefix before the intact text. Score only the subsequent observed words. Removing earlier text is a second, compression proposal. [The comparison with TRIP](../01-ssl-as-rl-latent-cot.md#what-has-been-tried) and [the dated public record](PREPEND_HISTORY.md) distinguish the early pilots from corpus pretraining. The decision is open.

The [index](LEDGER_STATUS.md) lists 78 completed studies, four plans, three aborted runs and 179 claims (`125.86` GPU-hours + `19.18` CPU-hours logged). Round 2 executed three L2 GPU studies (`EXP-080`, `EXP-081`, `EXP-082` plus aborted `EXP-080a`; `$0` Rackmutt + `~$4.79` HF Jobs `l40sx1`, `0` active jobs). No checkpoint promotion, release or manuscript change was executed. The papers, Zenodo and Colab remain paused. See [the cross-domain proxy-vs-decision synthesis](SYNTHESIS_PROXY_DECISION.md).

* **Headline Round 2 result — `EXP-082` unselected natural-error math delegation (`CLM-178`–`CLM-179`, `DE-029`, [`exp082_unselected_delegation.json`](../phase1_pilot/results/exp082_unselected_delegation.json)):** Across all `160` unselected small-model drafts (`59` right, `101` wrong; linked AST `PASS=155` with `96` wrong) and `3` readers (`1.5B`, `7B`, `Phi-4`; `2,880` vLLM completions, `0.0%` unparseable/truncation, `~$0.33`), non-leaking `draft_checker` caused severe net damage vs. `solve_scratch` (`-121`, `-32` `p=4.07e-9`, `-28` `p=7.45e-9`) at `1.13×–1.82×` FLOPs. A zero-information 1-sentence `draft_warning` with **no checker** beat `draft_checker` unanimously (`+106` `1.5B`, `+33/-0` `p=2.33e-10` `7B`, `+28/-0` `p=7.45e-9` `Phi-4`, hitting `100.0%` on `7B` & `Phi-4`), proving narrow-scope `PASS` stamps induce authority rubber-stamping (`DE-029`). `draft_spec_check` beat `draft_checker` on all 3 readers (`+74`, `+18`, `+28`; `CONDITIONAL` split confirmed), `full_recompute` falsified `H3_anchoring_damage` (`0/101` propagated errors), and **zero delegation arms beat `solve_scratch` on the Pareto frontier** for capable readers (`7B`, `Phi-4`).
* **Discrete background-deletion notes closed out (`EXP-079`–`EXP-081`, `CLM-172`–`CLM-177`, `DE-028`, `DE-030`):** After `EXP-079` Stage 1 falsified short-note tree search (`DE-028`), confirmed `H_hindsight_trap`, and hit the `literal_excerpt` stop-loss, both follow-up forks completed:
  * **`EXP-080` exploratory Stage 2 `BoN-Multi` ExIt (`PARTIAL / CONDITIONAL`, [`state_tracking`](../phase1_pilot/results/exp080_stage2_qwen15b_s8001_state_tracking.json) `$0` + [`python_bg`](../phase1_pilot/results/exp080_stage2_qwen15b_s8001_python_bg.json) `~$1.83` after `EXP-080a` `DE-030` fix `f2ad714f`):** Zero-search ExIt beat `base_writer` and matched-step `random_notes` SFT on both domains (`state_tracking`: `+6.665` vs. local, `+3.413` vs. base `p=1.19e-7`, `+3.941` vs. ctrl `p=1.49e-8`, `4.07×` symmetric swap specificity, dead heat `-0.140` / `-2/200` vs. `literal_excerpt`, `Δcov3=+0.1508` boundary flag while `4g` dropped & `LCS` flat; `python_bg`: `+0.551` vs. base, `+0.705` / `+30` net rescues vs. ctrl, zero copy shortcut, still `-2.392 nats` / `-108/200` behind `literal_excerpt` and `-0.083` intact-prefix).
  * **`EXP-081` Stage 1 tight-compression stop-loss (`FALSIFIED`, [`exp081_stage1_qwen15b_s8101.json`](../phase1_pilot/results/exp081_stage1_qwen15b_s8101.json), `$0`):** At verified `|Z|/|B|=0.1218` (`K*=1.42`, `bg_dep=+7.260`), `BoN-Multi` lost decisively to equal-length `literal_excerpt` (`-0.529 nats`, `20%` both-branch, `-32/200` net rescues); Stage 2 withheld.
* **Prior CPU sequence and sensor studies (`EXP-064`–`EXP-078`):** Eleven encyclopedia navigation studies, one citation-graph transfer test, and three physical-sensor studies ([EXP-076–078](MEASUREMENTS.md)) ran on CPU with no GPU spend.

* **What did timing buy?** [Clock alignment](MOTION_RESULTS.md#paired-differences) helped predict the other sensor and hurt the activity judgment with a linear classifier. A [quadratic classifier](MOTION_RESULTS.md#changing-the-reader) recovered more from the same six numbers. Reweighting the two target groups left much of the loss intact. The follow-up uses the same people. [MotionSense](MOTION_RESULTS.md#a-second-phone-archive) replicated the activity reversal and partial recovery with new participants.
* **What is in the observation?** [Pairs of unfinished trips](NAVIGATION_RESULTS.md#destinations-revealed-by-detours) revealed the goal even when either first click would lose a shortest route to either destination. Evidence about five or more steps was sparse. No inference about internal planning depth.
* **What did fitting add?** [Learning from detours](NAVIGATION_RESULTS.md#learning-from-unfinished-trips) improved probability estimates over chance. A scale-only fit recovered most of the gain. Giving the fitted vocabulary weights control of the route hurt completion relative to adding the scores equally. The [loss arose late](NAVIGATION_RESULTS.md#switching-guides-and-checking-disagreements) on the recorded missions.
* **Who actually chose?** The [fallback replay](NAVIGATION_RESULTS.md#how-ties-change-action-choices) reproduced 25 fits. A preference for busy pages when the destination lacked a vector explained the entire swing between two tie rules. Data coverage and the deployment rule interacted.
* **What transferred?** [Cora](NAVIGATION_RESULTS.md#following-references-between-papers) favored outdegree over word matching. Several apparent comparisons had little room to change decisions. The separate panel of previously unrecorded encyclopedia goals and the CiteSeer primary panel were below their registered sample gates. Keep both inconclusive.

The [earlier review](REASSESSMENT.md) covered all 55 completed entries through EXP-059. EXP-061 varied the causal simulation. EXP-062 replayed code decisions. EXP-063 compared targeted and random review. All four review studies used local CPU.

The [hypothesis registry](QUESTIONS.md) governs the original decision rules. H1, H1b, H1c, H2 and H3 remain open at their full scope. H1a has a small-scale signal check. The [seven-arm pilot](../phase1_pilot/results/micro_pilot_metrics.json) exercised the pipeline. All arms lagged the [prompt-blind marginal](REPLAY_RESULTS.md#reading-and-routing). There is **no new verified matched-compute frontier**. The early Pareto table describes one pilot only.

## What changed in the earlier review

* **Delegation.** [95 of 151 original checker passes](REPLAY_RESULTS.md#arithmetic) had a wrong subtotal. The planted edit result survives on selected pairs and the message often supplies the correction. The old code bucket tests are invalid. [Asking a reader to solve visibly failing drafts from scratch](REPLAY_RESULTS.md#draft-routing) saved reader calls and let more hidden failures through. Against [random allocation at the same reader budget](REPLAY_RESULTS.md#equal-review-budgets), it increased both full passes and hidden failures.
* **Computation.** [Raw code notes](REPLAY_RESULTS.md#raw-code) hurt at inference on all training seeds, even compared with swapped notes. The [binding control](REPLAY_RESULTS.md#loop-controls) admits a fixed-position solution. EXP-058 has battery A only. The [transfer result](REPLAY_RESULTS.md#transfer) is specific to task and interface.
* **Oversight.** [Ranking regret and hidden failures](REPLAY_RESULTS.md#monitoring) can move in opposite directions. Different audit denominators and intervention packages make blanket defense claims unreliable.
* **Delayed outcomes.** [The EXP-046 cap never bound](REPLAY_RESULTS.md#delayed-feedback). EXP-050 misses both original conjunctions. [Changing the prior information](REPLAY_RESULTS.md#causal-replay) changed the first qualifying pilot budget. That is a property of this simulator.

Seven prior interpretations were superseded in [the evidence ledger](evidence.jsonl). Use active claims and read their scopes. A passing audit checks links, hashes and numbers. It cannot validate a causal interpretation. The [previous handoff](HANDOFF_CODEX.md) and [earlier synthesis](SYNTHESIS_AND_LEADS.md) preserve operating notes and historical claims. For the previous full state see `git show efe8214:research/STATE.md`.

## First three decisions on resume

1. **Close the final paper-critical gap for the cross-domain proxy-vs-decision study ([`SYNTHESIS_PROXY_DECISION.md`](SYNTHESIS_PROXY_DECISION.md)):** With `EXP-082` now providing the headline live LLM math delegation proof (`draft_warning > draft_checker` unanimously, `DE-029`), the #1 remaining gap is a **prospective end-to-end LLM code-routing study** (live follow-up to `EXP-062`/`EXP-063` with fresh held-out tasks, unified sandbox harness, full writer+gate+reader FLOPs, and hidden-failure penalty curves).
2. **Test nonlinear encoders on the sensor clock-alignment reversal (`EXP-076`–`EXP-078` follow-up):** Check whether the synchrony-vs-activity reversal persists beyond 6-D linear bottlenecks when a small nonlinear encoder is trained end-to-end on UCI HAR and MotionSense.
3. **Retire frozen-reader `1.5B` discrete background-deletion scaling (`EXP-079`–`EXP-081`) unless a structural variable changes:** Both Stage 1 (`EXP-079`, `EXP-081`) and Stage 2 ExIt (`EXP-080`) failed to beat equal-length `literal_excerpt` on frozen `Qwen/Qwen2.5-1.5B`. Only reopen if changing capacity, context regime (zero prefix signal), or jointly adapting the reader.

See [the priority queue](BACKLOG.md) and DE-020 through DE-030. Next identifiers here are EXP-083 and CLM-180. Check the ledgers before allocation.

## Outstanding questions from the historical review

1. **Keep the original failures.** Compare the same reader on natural drafts, separately planted errors and unseen templates. Separate a warning, a correction, a specification check and always recomputing. Include the cost of producing the draft.
2. **Test the cheap alternative first.** For loops, vary the requested variable and alias mapping before training on binding. For raw code, compare training losses with and without the note update and evaluate both readers directly.
3. **Choose what an audit should estimate.** Separate detection from response, match label cost and false alarms, and make controller comparisons share the same starting state and draws. Decide what fresh data could overturn the simulator's assumptions.

See DE-015 through DE-019 for the earlier cautions. The older BL entries are historical options.

## Operating notes

Read [PROCEDURE](PROCEDURE.md), [QUESTIONS](QUESTIONS.md), [EXPERIMENTS](EXPERIMENTS.md), [the JSONL ledger](experiments.jsonl) and [BACKLOG](BACKLOG.md). Follow [AGENTS](../AGENTS.md) for cold start, preregistration, tests, scale and storage. The local CPU environment uses `uv` and CPU PyTorch. The original host had 12 logical CPUs and 62 GiB of RAM. Recheck live capacity before remote work. The [handoff](HANDOFF_CODEX.md) reserves Colab and leaves papers and Zenodo untouched unless Alex asks.

~~~bash
git log -n 5 --oneline && git status
python3 phase1_pilot/scripts/mine_research.py audit
cd phase1_pilot && uv run pytest -q
~~~

[Instrument checks](MEASUREMENTS.md#reproduction) cover clock shifts, regressions and activity classifiers. [Navigation checks](NAVIGATION.md#how-to-check-the-work) include independent rollouts and detour pairing. The [earlier checks](COMPARISON_NOTES.md#how-to-check-this-review) reproduce the four saved diagnostics. Include both solvers and tokenizer checks with `uv run --with scipy==1.18.1 --with ortools==9.15.6755 --with transformers==5.24.1 pytest -v`. Preserve historical input files and log new trials separately.

[GitHub](https://github.com/queelius/verification-stack) holds implementation, plans and small results. [Models](https://huggingface.co/queelius/verification-stack-models) and [datasets](https://huggingface.co/datasets/queelius/verification-stack-data) hold promoted artifacts. The [December 11 inventory](HANDOFF_CODEX.md#4-artifacts) records their revisions. A promoted checkpoint records a particular run. Its name does not establish the proposed mechanism.
