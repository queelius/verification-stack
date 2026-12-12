# Verification stack · current state

Updated 12 December 2026 UTC by Shannon (Codex) for Alexander Richard Towell. Former repository name `big-probs`.

**The central question is how a learner can tell when to think longer, trust a check or obtain a new observation.** Measure the change in final outcomes on the incoming population. Count both rescues and damage, including the cases a procedure never touches. Charge for the entire decision.

**Why start with text?** Alex's [framing](../00-unified-framework.md#14-why-human-text-is-such-a-rich-source) treats observations of many kinds as sources of self-supervision. Human text may be especially rich in long-term plans and goals. Other curated records can preserve those relationships too. The present studies leave the comparison across media open.

[Motivation and findings](REASSESSMENT.md) · [Evidence by study](COMPARISON_NOTES.md) · [Generated comparisons](REPLAY_RESULTS.md) · [Live index](LEDGER_STATUS.md)

## Current phase

The retrospective is complete and awaits independent review. The [index](LEDGER_STATUS.md) lists 59 completed records, four plans and 126 claims. EXP-060 reviewed all 55 completed entries through EXP-059, with shared data across studies. EXP-061 varied the causal simulation. EXP-062 replayed code decisions. EXP-063 compared targeted and random review. All four used local CPU. No new language-model inference, training, checkpoint promotion, release, or manuscript changes. The four paper drafts remain paused. No compute job from this review is outstanding.

The [hypothesis registry](QUESTIONS.md) governs the original decision rules. H1, H1b, H1c, H2 and H3 remain open at their full scope. H1a has a small-scale signal check. The [seven-arm pilot](../phase1_pilot/results/micro_pilot_metrics.json) exercised the pipeline. All arms lagged the [prompt-blind marginal](REPLAY_RESULTS.md#reading-and-routing). There is **no new verified matched-compute frontier**. The early Pareto table describes one pilot only.

## What changed

* **Delegation.** [95 of 151 original checker passes](REPLAY_RESULTS.md#arithmetic) had a wrong subtotal. The planted edit result survives on selected pairs and the message often supplies the correction. The old code bucket tests are invalid. [Asking a reader to solve visibly failing drafts from scratch](REPLAY_RESULTS.md#draft-routing) saved reader calls and let more hidden failures through. Against [random allocation at the same reader budget](REPLAY_RESULTS.md#equal-review-budgets), it increased both full passes and hidden failures.
* **Computation.** [Raw code notes](REPLAY_RESULTS.md#raw-code) hurt at inference on all training seeds, even compared with swapped notes. The [binding control](REPLAY_RESULTS.md#loop-controls) admits a fixed-position solution. EXP-058 has battery A only. The [transfer result](REPLAY_RESULTS.md#transfer) is specific to task and interface.
* **Oversight.** [Ranking regret and hidden failures](REPLAY_RESULTS.md#monitoring) can move in opposite directions. Different audit denominators and intervention packages make blanket defense claims unreliable.
* **Delayed outcomes.** [The EXP-046 cap never bound](REPLAY_RESULTS.md#delayed-feedback). EXP-050 misses both original conjunctions. [Changing the prior information](REPLAY_RESULTS.md#causal-replay) changed the first qualifying pilot budget. That is a property of this simulator.

Seven prior interpretations were superseded in [the evidence ledger](evidence.jsonl). Use active claims and read their scopes. A passing audit checks links, hashes and numbers. It cannot validate a causal interpretation. The [previous handoff](HANDOFF_CODEX.md) and [earlier synthesis](SYNTHESIS_AND_LEADS.md) preserve operating notes and historical claims. For the previous full state see `git show efe8214:research/STATE.md`.

## First three decisions on resume

1. **Keep the original failures.** Compare the same reader on natural drafts, separately planted errors and unseen templates. Separate a warning, a correction, a specification check and always recomputing. Include the cost of producing the draft.
2. **Test the cheap alternative first.** For loops, vary the requested variable and alias mapping before training on binding. For raw code, compare training losses with and without the note update and evaluate both readers directly.
3. **Choose what an audit should estimate.** Separate detection from response, match label cost and false alarms, and make controller comparisons share the same starting state and draws. Decide what fresh data could overturn the simulator's assumptions.

See [the priority queue](BACKLOG.md) and DE-015–019. The older BL entries are historical options. Next available IDs at this snapshot are EXP-064 and CLM-127. Check the ledger before using them.

## Operating notes

Read [PROCEDURE](PROCEDURE.md), [QUESTIONS](QUESTIONS.md), [EXPERIMENTS](EXPERIMENTS.md), [the JSONL ledger](experiments.jsonl) and [BACKLOG](BACKLOG.md). Follow [AGENTS](../AGENTS.md) for cold start, preregistration, tests, scale and storage. The local CPU environment uses `uv` and CPU PyTorch. The original host had 12 logical CPUs and 62 GiB of RAM. Recheck live capacity before remote work. The [handoff](HANDOFF_CODEX.md) reserves Colab and leaves papers and Zenodo untouched unless Alex asks.

~~~bash
git log -n 5 --oneline && git status
python3 phase1_pilot/scripts/mine_research.py audit
cd phase1_pilot && uv run pytest -q
~~~

[Reproduction commands](COMPARISON_NOTES.md#how-to-check-this-review) check the four saved diagnostics. The optional solver test runs with `uv run --with scipy==1.18.1 pytest -v`. Preserve the historical input files and log new trials separately.

[GitHub](https://github.com/queelius/verification-stack) holds implementation, plans and small results. [Models](https://huggingface.co/queelius/verification-stack-models) and [datasets](https://huggingface.co/datasets/queelius/verification-stack-data) hold promoted artifacts. The [December 11 inventory](HANDOFF_CODEX.md#4-artifacts) records their revisions. A promoted checkpoint records a particular run. Its name does not establish the proposed mechanism.
