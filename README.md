# The verification stack

**How much can a learner discover from what we have already observed, and when does it need to look again?**

Record a bird singing at dawn. Hide a phrase and predict it from the rest of the song. Use one microphone to predict what another picked up. A telescope spectrum offers a similar exercise if we hide a band of wavelengths. This is the opportunity in **self-supervised learning**. [The observation itself supplies a target](00-unified-framework.md#13-how-observations-supply-their-own-targets).

Now imagine finding this entry in the field notebook.

> We carried the recorders up in October. When the birds return in March, the pass will still be snowed in.

Two sentences connect a goal, a constraint and a decision made five months in advance. **Human text can be extraordinarily dense in the things we want a model to learn.** People choose what matters, explain their plans and describe alternatives they ruled out. Predicting a few words can reward a model for recognizing that structure.

People can preserve it in other forms too. A sequence of design drawings, failed prototypes and load tests can show how an early choice affected the finished structure. Self-supervision describes how the learner gets a target. It can take years of human effort to produce the record that supplies it.

[How much of that hard-won judgment can a learner acquire through prediction?](00-unified-framework.md#14-why-human-text-is-such-a-rich-source) To find out, we need to check what it does when it faces a problem of its own.

## What does a model learn to think about?

Let a model read a paragraph and write a private note. Put the note **above the original paragraph** and let the model read both. Reward the writer for making the actual continuation easier to predict. The author of the paragraph has supplied a target without ever specifying what kind of thought might help.

The note might recall a fact, work out a consequence, anticipate a phrase or just get out of the reader's way. [Our results and the closest published work](01-ssl-as-rl-latent-cot.md#what-the-writer-gets-paid-for) give reasons to take all four possibilities seriously. Can the same note help with two different things the author could say next? A separate [compression question](01-ssl-as-rl-latent-cot.md#when-the-note-replaces-the-background) asks what survives if we remove the older text.

## What a shared clock can teach

A phone records the motion of a walk with an accelerometer and a gyroscope. Hide the gyroscope readings. What does a learner keep about the walk if it has room for only six numbers to predict the missing recording?

We [kept the same recordings and varied how precisely the instruments lined up](research/MEASUREMENTS.md). Synchronized training helped predict the gyroscope. Ask which activity a new person was doing, and the order [reversed for every test person](research/MOTION_RESULTS.md#paired-differences). A [different classifier](research/MEASUREMENTS.md#what-the-six-numbers-still-contain) extracted more from the same six numbers. The alternative representation benefited too. [A second archive](research/MEASUREMENTS.md#what-replicated-on-a-different-phone) reproduced both findings with a different phone.

Preserving timestamps gives us the choice. A prediction task then determines how much the learner is rewarded for getting the exact time right. The person using it may care more about whether someone climbed the stairs.

## What a wrong turn can teach

Two people leave the same encyclopedia page, headed for different destinations. Neither arrives. Both first clicks lose a shortest route to either destination. Can we still tell which click belonged to which trip?

In the [navigation studies](research/NAVIGATION.md), comparing the articles after removing title words [recovered the pairing](research/NAVIGATION_RESULTS.md#destinations-revealed-by-detours) about two times in three. A learner trained only on such detours improved its probability estimates. On trips of its own it [made more shortest openings and finished fewer journeys](research/NAVIGATION_RESULTS.md#learning-from-unfinished-trips) than an equal-weight word comparison. The difference came [near the finish](research/NAVIGATION_RESULTS.md#switching-guides-and-checking-disagreements). Following citations in [two scientific archives](research/NAVIGATION_RESULTS.md#following-references-between-papers) tested how far that lesson traveled.

The intended destination, the chosen action and the result are three distinct sources of feedback. Keeping all three in a record lets us ask which one a learner actually used.

## What a checker can miss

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

The [December reassessment](research/REASSESSMENT.md) revisits the 55 completed entries through EXP-059. Read it first. The arithmetic and code studies happened to start with the same score, **59 correct out of 160**. [What a perfect reviewer could do](research/REASSESSMENT.md#what-is-the-check-worth-with-a-fixed-number-of-second-chances) depends on which mistakes ever reach that reviewer.

In these studies a small model writes a draft. A second model, the *reader*, can use it or solve the problem from scratch.

* In the [arithmetic studies](research/REPLAY_RESULTS.md#arithmetic), large readers recovered from every planted slip under the checked prompt. Among the original writer notes the same checker passed 95 wrong subtotals. A filter using the reference answer had removed whole kinds of mistakes. Keeping every passing subtotal puts the best possible score at 65 of 160.
* In the [code replay](research/REPLAY_RESULTS.md#draft-routing), we kept every draft that passed a visible test and sent the other problems to the reader. That saved 70 of 160 reader calls. For two readers the total number correct stayed level, yet five more faulty programs got through the visible test for each. Against [randomly choosing which 90 problems to send](research/REPLAY_RESULTS.md#equal-review-budgets), this rule produced more correct answers and more hidden failures. The cost of drafts and tests remains to be measured.

[Experiment-by-experiment conclusions](research/COMPARISON_NOTES.md) · [Generated comparisons](research/REPLAY_RESULTS.md) · [Open questions](research/QUESTIONS.md) · [Priorities and known traps](research/BACKLOG.md)

The original [framework](00-unified-framework.md) and track notes on [latent computation](01-ssl-as-rl-latent-cot.md), [creating and checking tasks](02-verification-asymmetry-and-inversion.md) and [delayed verification](03-slow-and-unknown-verification.md) retain the initial proposals. Their opening sections explain the current interpretation. The full matched-compute, robust-oversight and causal-delay hypotheses remain open.

## Reproduce the analysis

Use a Git clone with history. The four review diagnostics replay saved measurements or the original simulator. The navigation and sensor reports use archived aggregates. See the notes on [navigation](research/NAVIGATION.md#how-to-check-the-work) and [sensor measurements](research/MEASUREMENTS.md#reproduction) for raw data verification and full reruns.

~~~bash
python3 phase1_pilot/scripts/mine_research.py audit
python3 phase1_pilot/scripts/log_experiment.py --render-review --dry-run | diff - research/REPLAY_RESULTS.md
python3 phase1_pilot/scripts/log_experiment.py --render-navigation --dry-run | diff - research/NAVIGATION_RESULTS.md
python3 phase1_pilot/scripts/log_experiment.py --render-motion --dry-run | diff - research/MOTION_RESULTS.md
cd phase1_pilot
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
uv run python -m scripts.review60 60 --check
uv run python -m scripts.review60 61 --check
uv run --with scipy==1.18.1 python -m scripts.exp062_routing --check
uv run python -m scripts.exp063_allocation --check
uv run --with scipy==1.18.1 --with ortools==9.15.6755 pytest -v
~~~

See [reproduction limits](research/COMPARISON_NOTES.md#how-to-check-this-review) for the optional local cache replay. The [pilot](phase1_pilot/README.md) contains the transformer training code. The [original CPU run](phase1_pilot/results/micro_pilot_report.md) tested the machinery. Every arm trailed a prompt-blind reference on accuracy and log loss in [the follow-up](research/REPLAY_RESULTS.md#reading-and-routing). The [H100 launcher](phase1_pilot/scripts/launch_h100_stage1.sh) belongs to the proposed larger comparison.

## Research records

Start with [current state](research/STATE.md) and [procedure](research/PROCEDURE.md). The [experiment log](research/EXPERIMENTS.md), [run records](research/experiments.jsonl), [claim checks](research/evidence.jsonl) and [generated index](research/LEDGER_STATUS.md) distinguish what ran from what was planned. Register new experiments using the [template](research/templates/EXP_PREREG.md).

Code and small results live here in [the pilot](phase1_pilot/), [judge studies](track2_h2/) and [delayed verification studies](track3_h3/). The [model archive](https://huggingface.co/queelius/verification-stack-models) and [data archive](https://huggingface.co/datasets/queelius/verification-stack-data) contain promoted artifacts. Earlier pilot [models](https://huggingface.co/queelius/big-probs-phase1-models) and [data](https://huggingface.co/datasets/queelius/big-probs-phase1-data) use the former project name, `big-probs`.
