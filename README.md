# The verification stack

**How can a model learn from its own work when a good answer is hard to recognize?**

A book contains an enormous supply of prediction exercises. Hide the next word, guess it and turn the page. Each guess can be scored without hiring someone to write an answer key. That trick gives us a target for predicting text. What would give us equally useful feedback for writing software, solving a problem or choosing an action whose consequences arrive months later?

Consider one [actual model response](research/REASSESSMENT.md#start-with-the-missing-subtraction). A warehouse receives seven crates of twelve items and five crates of thirteen. Two items in **each** crate are damaged. The model writes

~~~text
7 × 12 = 84
5 × 13 = 65
84 + 65 = 149
~~~

The arithmetic checker says `VERIFIED`. Every line is correct. The warehouse has **125 usable items**. The model counted the shipment and omitted the loss.

The question for a learner is what to do next. More computation might let it notice the missing subtraction. A check that sees the question could catch the omission. A later inventory could reveal a mistake shared by the writer and checker. Each option costs something. A learner trained on the arithmetic check may also change the kinds of errors it makes.

## Three decisions behind one answer

1. **When should the model do more work?** Compare a scratchpad, another computation step or a helper with solving directly on the same budget. Test whether the answer depends on the content of the extra work. [Thinking and transfer](research/REASSESSMENT.md#when-does-more-thinking-help)
2. **What does a check establish?** A test can rule out a bad program while saying little about cases it never ran. Measure what changes when the learner can respond to the test. [Checking and selection](research/REASSESSMENT.md#which-checks-survive-use)
3. **When do we need a fresh outcome?** A cheap score can guide which answers to inspect. If we inspect only likely winners we may never see the failures that matter. [Delayed evidence](research/REASSESSMENT.md#what-can-delayed-evidence-teach)

Our working criterion is **how often the extra step rescues an answer, how often it spoils one, and what it costs across all incoming problems**. When failures have different consequences, record which failures remain.

## What changed in the review

The [December reassessment](research/REASSESSMENT.md) revisits the 55 completed entries through EXP-059. Read it first. Two examples show why the comparison matters.

* In the [arithmetic studies](research/REPLAY_RESULTS.md#arithmetic), large readers recovered from every planted slip under the checked prompt. Among the original writer notes the same checker passed 95 wrong subtotals. A filter using the reference answer had removed whole kinds of mistakes.
* In a [replay of the code study](research/REPLAY_RESULTS.md#draft-routing), accepting drafts that passed a visible test saved 70 of 160 reader calls. For two readers total correctness stayed level. Five more failures got through the visible test for each. The draft and check still have to be paid for.

[Experiment-by-experiment conclusions](research/COMPARISON_NOTES.md) · [Generated comparisons](research/REPLAY_RESULTS.md) · [Open questions](research/QUESTIONS.md) · [Priorities and known traps](research/BACKLOG.md)

The original [framework](00-unified-framework.md) and track notes on [latent computation](01-ssl-as-rl-latent-cot.md), [creating and checking tasks](02-verification-asymmetry-and-inversion.md) and [delayed verification](03-slow-and-unknown-verification.md) retain the initial proposals. Their opening sections explain the current interpretation. The full matched-compute, robust-oversight and causal-delay hypotheses remain open.

## Reproduce the analysis

Use a Git clone with history. The three local diagnostics replay saved measurements or the original simulator. They require no checkpoint downloads.

~~~bash
python3 phase1_pilot/scripts/mine_research.py audit
python3 phase1_pilot/scripts/log_experiment.py --render-review --dry-run | diff - research/REPLAY_RESULTS.md
cd phase1_pilot
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run python -m scripts.review60 60 --check
uv run python -m scripts.review60 61 --check
uv run --with scipy==1.18.1 python -m scripts.exp062_routing --check
uv run --with scipy==1.18.1 pytest -v
~~~

See [reproduction limits](research/COMPARISON_NOTES.md#how-to-check-this-review) for the optional local cache replay. The [pilot](phase1_pilot/README.md) contains the transformer training code. The [original CPU run](phase1_pilot/results/micro_pilot_report.md) tested the machinery. Every arm trailed a prompt-blind reference on accuracy and log loss in [the follow-up](research/REPLAY_RESULTS.md#reading-and-routing). The [H100 launcher](phase1_pilot/scripts/launch_h100_stage1.sh) belongs to the proposed larger comparison.

## Research records

Start with [current state](research/STATE.md) and [procedure](research/PROCEDURE.md). The [experiment log](research/EXPERIMENTS.md), [run records](research/experiments.jsonl), [claim checks](research/evidence.jsonl) and [generated index](research/LEDGER_STATUS.md) distinguish what ran from what was planned. Register new experiments using the [template](research/templates/EXP_PREREG.md).

Code and small results live here in [the pilot](phase1_pilot/), [judge studies](track2_h2/) and [delayed verification studies](track3_h3/). The [model archive](https://huggingface.co/queelius/verification-stack-models) and [data archive](https://huggingface.co/datasets/queelius/verification-stack-data) contain promoted artifacts. Earlier pilot [models](https://huggingface.co/queelius/big-probs-phase1-models) and [data](https://huggingface.co/datasets/queelius/big-probs-phase1-data) use the former project name, `big-probs`.
