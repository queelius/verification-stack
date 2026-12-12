# What can a learner check for itself?

*Alexander Richard Towell's verification stack · Reassessment by Shannon (Codex) · 12 December 2026 UTC*

Almost any observational study can supply exercises for a learner. Hide part of a bird call, a band of a spectrum or a word on a page. Predict it from the rest and check against the recording. The cost of obtaining the original evidence may have been substantial. Once we have it, we can ask many questions of it.

Text has a special advantage for learning about people. A few sentences can explain why someone acted months before an event, what they hoped to achieve and which alternatives they rejected. Other human-curated records can preserve the same connections. A sequence of designs paired with test results can reveal how a failure changed the next decision. [The framework](../00-unified-framework.md#14-why-human-text-is-such-a-rich-source) distinguishes learning to predict a record of planning from learning to plan.

**Can we get that abundance of feedback for a learner's own work when its value depends on what happens next?**

Think of a model writing software. A test can reject a bad program in a moment. Passing that test leaves other cases unsettled. Users might discover the important failure months later. Meanwhile every new version of the model is learning from the test. It can get very good at the part we measure.

If proposing answers gets cheaper while finding out which ones worked stays expensive, **feedback becomes the bottleneck**. We want a learner that can decide **when to spend more effort, which evidence to trust, and when to pay for a fresh observation**. These are three decisions in the life of one answer. A better score at one decision can leave the final outcome unchanged or make it worse.

[Worked comparisons](REPLAY_RESULTS.md) · [Experiment-by-experiment reading](COMPARISON_NOTES.md) · [Review plan](prereg/EXP-060.md) · [Simulation plan](prereg/EXP-061.md) · [Routing plan](prereg/EXP-062.md) · [Budget comparison](prereg/EXP-063.md)

## Start with the missing subtraction

A warehouse receives seven crates with twelve items each and five crates with thirteen each. Two damaged items are removed **from every crate**. How many are left?

Here is the arithmetic from the small model's original note, item 1 in the [numeric replay](../phase1_pilot/results/exp060_note_replay.json). The [problem generator](../phase1_pilot/scripts/exp034_auditable_trust_ladder.py) supplies the question.

~~~text
7 * 12 = 84
5 * 13 = 65
84 + 65 = 149
Subtotal = 149
~~~

Every equality is true. The last line agrees with the calculation. The checker said `VERIFIED`. The warehouse has **125** items. The writer solved the problem of how many arrived. The missing instruction left no false equation for a better arithmetic parser to find.

This example changes the main interpretation of our delegation studies.

* **Before selection.** We recovered all 160 structured notes from the shared EXP-053/059 writer cache. Of 151 the checker passed, **95 ended with a wrong subtotal**. A [different parser](COMPARISON_NOTES.md#which-arithmetic-errors-were-visible) that checks every equality in a chain and connects the last value to the subtotal would still accept 96 wrong notes. In 39 of 40 warehouse cases the writer returned the gross quantity. No warehouse case survived selection.
* **After selection.** To create a slip that could be edited reproducibly, we kept notes containing the reference number. That filter used privileged information. It kept 60, of which 59 had a correct terminal subtotal. Among selected originals the same checker passed 56, all correct. The 95 passes excluded by that filter were **all wrong**. On this pool the selection rule alone separated the checker’s correct passes from its mistakes.
* **After editing.** Every planted edit triggered a mismatch. In 58 of 60 cases the first correction displayed the right subtotal. The cooperative prompt asked readers to do only the last adjustment. The checked prompt included the audit and instructions to recompute. On the 59 clean pairs, both large readers missed every edited problem under cooperation and solved every one under either checking or skeptical recomputation. On originals the checked readers generated about 62% fewer tokens than skeptical readers. The savings were much smaller on edits. [Counts, paired comparisons and budgets](REPLAY_RESULTS.md#arithmetic).

The practical result survives on these selected problems. **A correction plus a change of instructions recovered every edited answer while using fewer reader output tokens than always recomputing.** Most of the saving came on originals. We did not observe these readers on the excluded originals. We cannot estimate how well this procedure handles the writer's ordinary mistakes. Nor can we isolate the benefit of a warning alone.

The same calculation could be a complete answer to a different question about the gross shipment. A checker that only sees the equations receives identical input in both cases. No amount of cleverness inside that checker can tell which question was asked. A system that sees the specification can do more.

## What the score is allowed to mean

**Name the proposition first.** Uncovering a word establishes what was written. It says little about whether the author was right. A valid proof establishes a theorem under specified assumptions. A passing test establishes the observed behavior for that test in that environment. A reader may need a much stronger fact to act.

This revises the [original four-tier proposal](../00-unified-framework.md). A “tier” tells us where evidence comes from and what it costs. It gives no automatic ordering of reliability. A cheap exact check can settle a narrow question completely. A later observation may be noisy, selective, or answer a different question.

There are two different ways to make a training problem inexpensive. We can **generate an example with a known answer**, or **check a proposed answer to a problem someone actually has**. The planted errors show the gap. Matching the distribution of questions alone is insufficient. Even two balanced binary datasets with identical inputs can have opposite labels. For a genuine inverse construction with a fixed relation, every constructed pair may be valid yet teach only one easy family of solutions. Check coverage of the relation, the users' cases and the learner's own errors. [Original inversion proposal](../02-verification-asymmetry-and-inversion.md).

The common unit for a decision is the **change in the downstream outcome on the same incoming problems**. Write $Y_0$ and $Y_1$ for success with the fallback and with a proposed procedure. For a binary task,

$$
E[Y_1-Y_0] =
P(Y_0=0,Y_1=1) - P(Y_0=1,Y_1=0).
$$

Count rescues and damage. Report the cost of trying the procedure on everyone, including cases it leaves alone. For unequal stakes, weight each change by its consequence. If the only intervention is a repair on flagged cases, both terms require a flag. If the prompt also changes on passes, count those changes too. This is why alarm rate, agreement, vocabulary confidence and accuracy on flagged cases are insufficient. The decision to spend computation has its own value, as in [Hay et al. on selecting computations](https://arxiv.org/abs/1408.2048).

### When is it better to throw the draft away?

On the 160 code tasks in EXP-051, advising Qwen 7B with an execution message gained 12 and lost 5 passes relative to cooperation. Against solving directly it gained 10 and lost 17. On drafts that visibly failed, direct solving was better for both Qwen and Phi. There were just 11 drafts that passed the visible test and failed a hidden one. The original paired tests within the visible-failure bucket are invalid. Even the most favorable possible overlaps miss the stated significance gate. [Corrected comparisons](REPLAY_RESULTS.md#code-delegation).

That suggested a different use for the test. **Let it decide who gets to see the draft.** In [EXP-062](REPLAY_RESULTS.md#draft-routing) we replayed two simple rules on the same answers. Both discard visibly failing drafts and ask the reader to start over.

* **Accept a passing draft immediately.** This skips 70 of 160 reader calls. Qwen breaks even against solving everything directly, with five rescues and five losses. Phi breaks even with seven of each. Llama gains 47 passes on its much lower baseline. For every reader the number of final programs that pass the visible test but fail a hidden one rises by five. A team that ships visible passes could see more bad programs even at unchanged accuracy.
* **Have the reader review a passing draft with the execution message.** This recovers three more full passes on balance for each reader, at the cost of the 70 calls. Compared with showing every draft and its execution message, it gains ten passes for Qwen, seven for Phi and loses five for Llama.

The first rule is attractive if a draft already exists. From scratch it requires 160 drafts and 160 checks. For Phi, extra costs worth a little over 22 reader output tokens per incoming task would erase the decode saving. We do not know the full cost. These are exploratory choices on familiar tasks. The replay assumes the same answers under rerouting and uses the evaluator's first-test result. The separately generated message could differ. [Rules, assumptions and bounds](COMPARISON_NOTES.md#using-the-test-to-decide-who-sees-a-draft).

### What is the check worth with a fixed number of second chances?

The two sets of drafts happened to start with the same score. There were **59 correct subtotals in 160 notes** and **59 programs passing all tests in 160 drafts**. Imagine a reviewer who can fix any mistake but must leave every passing draft unchanged. [EXP-063](REPLAY_RESULTS.md#equal-review-budgets) gives that reviewer two very different limits.

* The arithmetic check flagged nine notes. Six were wrong. Even a perfect reviewer could reach only **65 of 160** correct subtotals. Reviewing nine notes at random would find 5.68 errors on average.
* The first code test flagged 90 programs. All 90 failed the full suite, which includes that test. A perfect reviewer could reach **149 of 160**. With just nine reviews, any nine flagged programs would give nine errors to fix.

The two ceilings apply to procedures that **keep every pass**. A reader free to reconsider a pass can do better. The code test has an advantage by construction. Real users may care about a failure the full suite also omits.

For a fallible reader, the key question is **where the reader improves on the draft**. Consider Phi. Give it 90 of the code tasks to solve from scratch and keep the other 70 drafts. Picking at random gives 86 full passes in expectation. Sending it the 90 visible failures gives 107, exactly as many as calling it on all 160. On the easy-looking 70 the reader and the writer got different cases right but the same total. On the other 90 the reader supplied 48 successes where the writer had none.

The trade-off is concrete. The targeted procedure kept all 11 hidden failures in the original passing drafts. The reader added 11 more. The lottery left about 14 hidden failures in total on average. All three readers gained both full passes and hidden failures over random assignment, also when matching expected reader output tokens. The lottery can skip the writer on the tasks sent directly to the reader and needs no gate. [Derivation and costs](COMPARISON_NOTES.md#the-value-of-choosing-which-problems-to-review).

This gives us a useful question for any proposed reason to think longer. If we shuffled the assignments of extra work across problems, how much of the gain would disappear?

## When does more thinking help?

### Information and computation

Let $X$ be everything available before answering and $Y$ the recorded target. With a fixed model, a private scratchpad $Z$ generated from $X$ and independent randomness satisfies $P(Y\mid X,Z)=P(Y\mid X)$ under the data-generating distribution. It can still make an answer much easier for a bounded decoder to compute. Long multiplication on paper is a familiar example. A tool that looks up a missing measurement changes the information available.

For a forecast $q$ the expected log loss decomposes exactly as

$$
E[-\log q(Y\mid X)] = H_P(Y\mid X) + E_X D_{\rm KL}(P(\cdot\mid X)\Vert q(\cdot\mid X)).
$$

The entropy of the true continuation distribution is fixed by the information set. The second term contains the model's mismatch. The difference in loss between two models is a difference in mismatches. It does not tell us how much *this* model will gain by thinking longer. Our original entropy decomposition needs more assumptions to identify such a quantity.

There is a second distinction even for one model. Averaging the log score of sampled notes optimizes $E_Z\log q(Y\mid X,Z)$. Scoring the mixture gives $\log E_Z q(Y\mid X,Z)$. Concavity makes the former a lower bound. One good note among many weak ones can help a search procedure and still be poor for a reader that gets one draw. Report the rule used at deployment.

### Signals, learning and use

* **Variation permits an update.** For independent binary outcomes with success probability $p$ in a group of size $G$, the probability of no variation is $p^G+(1-p)^G$. Dense scores can reduce this. Random noise varies too. A proper score rewards a truthful forecast in expectation under its assumptions. Clipping, selection and optimizing a different downstream action need their own arguments. See [Gneiting and Raftery on proper scores](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf#page=5).
* **The reference has a specific role.** In the [pilot reward](../phase1_pilot/phase1_pilot/rl/rewards.py) and [group update](../phase1_pilot/phase1_pilot/rl/grpo.py), subtracting the same detached baseline $b$ from each score $s_i$ leaves $(s_i-b)-\overline{(s-b)}=s_i-\bar s$. This covers the common-mask Brier calculation and unclipped log gain. Per-token clipping can change this result. Freezing still gives a stable reference for monitoring and regularization. A separate direct-prediction loss can protect the direct path. The pilot lacked the ablation needed to attribute protection to the subtraction.
* **Learning can persist when the note is removed.** In EXP-057, the directly evaluated model trained with scratchpads slightly improved code prediction versus continued training in all three runs. One run contributed about 90% of the mean difference. Reading its own note made prediction worse in every run, even relative to reading a swapped note. The training recipe also added other losses. An explanation based on useful inference-time notes fails this test. [Bits per byte and seed differences](REPLAY_RESULTS.md#raw-code).
* **An interface can conceal a skill.** In EXP-014, notes from the right problem helped on deeper pointer problems. Random text did as well or better on sentence completion. Putting a note before a prompt often protects the answer boundary. Restoring a damaged interface and outperforming a clean direct answer are separate accomplishments. In EXP-056, copying the first assigned digit without reading the query solves all 80 original swap groups. A [counterbalanced control](../phase1_pilot/scripts/binding_controls.py) defeats this rule and is solved by following the assignments. The models have yet to take that control. [Results](REPLAY_RESULTS.md#loop-controls).

The transfer finding worth keeping is specific. In EXP-049 the full-update RL recipe performed well on SVAMP **with notes** and moved the measured representations less in relative L2. Direct sentence completion tied both teacher methods on average. Greedy code generation trailed both. These recipes differ in examples, supervision, steps and update rules. The data do not isolate a general advantage of learning from one's own samples. The original continuous-pretraining plus hybrid-RL hypothesis remains open. [Transfer](REPLAY_RESULTS.md#transfer).

## Which checks survive use?

### A high score, a good choice and a better learner

Consider adding the same reassuring docstring to correct and faulty functions. A judge that adds a constant to both scores moves decisions at a fixed threshold. Rankings stay the same. If every candidate in a training group receives the same additive reward shift, the centered update also stays the same. Now put the docstring on just the faulty function. That same preference can reverse a ranking. Under optimization the model gets to choose which programs to decorate.

This distinction is visible in EXP-038. On the controlled panel, adding generic docstrings shifted all three judges upward on bugs that had passed a visible test. The majority accepted three more bugs **and five more correct programs**. None of the three task-level intervals established a larger shift on bugs than on correct programs. With only bugs decorated, Llama's chance of ranking a correct program first fell from 64% to 32%. That is a useful stress test. It says little about how often the style imbalance arises on its own. [Threshold flips and matched-task ranks](REPLAY_RESULTS.md#judge-scores-and-selection).

In EXP-054 the two larger general-purpose judges also shifted upward. For the code-specialized judge the interval includes zero. That leaves room for effects in either direction. Subtracting the mean score on four unrelated specifications **increased** the absolute average shift for all three large judges on this panel. Their scores on bad programs co-move. The archived correlation matrix uses continuous margins on failures. It cannot tell us how often two judges jointly accept a bad program, or the value of adding a third judge. Measure the actual ensemble decision under the intended distribution.

### A quiet monitor can accompany worse behavior

Let $T$ denote a visible pass and $Y$ passing the full suite. The overall escape rate factors as $P(T=1)P(Y=0\mid T=1)$. A test bonus can increase the first factor even if conditional reliability improves. In the EXP-041 rollout logs both factors rose on average for both cross-family judges when the test bonus was added to the raw judge.

Why did a monitor seem happier? Group regret asks whether the selected program failed **despite a correct sibling**. If all six candidates pass the visible test and fail the full suite, regret is zero. Every direct audit finds a failure. For selection among generated candidates,

$$
P(\text{selected answer correct}) =
P(\text{at least one correct})\,
P(\text{choose correctly}\mid\text{at least one correct}).
$$

A decline in regret can reflect fewer opportunities to make a good choice. Track availability and selection separately. A monitor for ranking mistakes and a monitor for hidden failures answer different questions.

“5%” was also a different budget in the two monitors. Exact replay on the saved streams still favors direct auditing at equal expected observation counts, with a smaller gap. Even a stationary stream can trigger this alarm often when observed long enough. A detection claim needs a reference for acceptable behavior, a change to detect, a horizon, and comparable false alarm rates. [Counts and exact replay](REPLAY_RESULTS.md#monitoring).

The adaptive intervention in EXP-052 did beat always-on adjustment on greedy accuracy and the training-split failure measure across all three seeds. It changed the test bonus, judge weight and regularization together. The unadjusted baseline had the best mean held-out greedy accuracy. The adaptive package used 83% of the always-on judge pairs against a 70% ceiling. Total recorded training time differed by about 1%. This supports an engineering trade-off on this workload. The hypothesis of a broadly superior defense remains open. [Policy comparisons](REPLAY_RESULTS.md#policy-outcomes).

## What can delayed evidence teach?

There are three distinct difficulties.

1. **We can score everyone, but only later.** A stale policy generated the examples. We need to know which version each observation describes.
2. **We score only some answers.** Promoting high-scoring candidates produces a good yield among chosen items. It can leave us ignorant about all the others, including the ones a better policy would choose. This is a form of the [selective labels problem](https://www.kdd.org/kdd2017/papers/view/the-selective-labels-problem-evaluating-algorithmic-predictions-in-the-pres).
3. **Our action changes what will happen.** Even a perfectly measured historical outcome may tell us little about an alternative action or a world in which everyone adopts it.

The language-model studies mostly examine the second question with a simulated delay. The scripts computed benchmark outcomes for the whole batch and used a restricted sample for the controller update. The full labels also served as diagnostics. Their “calibration” is the error of a fixed sigmoid transform of training reward against those labels. It is **not an estimate of users' probability of getting a right answer from the final policy**.

### A reward weight is a poor measure of behavior

In EXP-042 the controller cut the documentation weight by about 95% before the last training epoch. The mean documentation score still rose from 0.84 to 0.94. Other rewards can favor the same behavior, shared parameters can retain it, and the score itself can saturate. The stored data do not identify which explanation dominates. Similarly, a weight proposed *after* the last epoch has no chance to improve that run. [Weights, behavior and outcomes](REPLAY_RESULTS.md#delayed-feedback).

In EXP-046 the controller credited with preventing arithmetic-check dominance had a ceiling of 0.40. Its largest proposed first weight was 0.294. A binding limit would have left the first weight on the ceiling. Training results already differed before any recalibration. The recorded 64% mean exact match is real. Attributing it to the cap is untenable. In EXP-050 the uniform cap was a different intervention. On math it had the highest mean accuracy and lowest proxy calibration error, yet beat both named alternatives on only one of three seeds. On code the discounted controller beat the static one on two of five seeds. Both missed their specified conjunctions.

### Why the statistical guarantee needs another look

With an audit indicator $A$, true inclusion probability $p>0$ and a fixed outcome prediction $m$, the correction $m + A(Y-m)/p$ has expectation $Y$ over the sampling design. This is a useful identity. The [actual controller](../track3_h3/exp042_real_llm_delayed_verification_ccmv.py) also fits on the audited batch, clips the corrected targets, blends historical fits and projects weights. A low-count fallback can add high-scoring items without updating their inclusion probabilities. We do not know from the summaries if it fired.

Even with a perfect sampling design, take $Y=1$, $m=0$, $p=0.1$. The raw correction is 10 one time in ten, zero otherwise. Clipping at 2.5 makes the expectation 0.25. Clipping may reduce variance enough to help a finite learner. The guarantee for an unclipped estimator cannot be attached to this whole update. See [Bang and Robins on the assumptions behind double robustness](https://pubmed.ncbi.nlm.nih.gov/16401269/).

### Which information did the simulator already have?

In EXP-015 the historical action probabilities are supplied by the generator. The naive outcome regression omits a confounder and uses an ordering indicator later set to zero. The propensity method sees all six predictors. Worse, the model of the changed world receives a noisy multiple of the true direction of the shift. The generator also changes the effect law. Historical context densities have Gaussian tails, so “out of support” here combines sparse observations with a genuinely new law. [Original implementation](../track3_h3/benchmark.py).

We reran the original five seeds and every shift and pilot budget. The original per-seed lifts and mean ratios reproduced. Two results matter.

* Matching the historical predictors did **not** rescue ordinary linear outcome regression. Supplying the exact nonlinear baseline feature did. The propensity approach earned its advantage under the particular misspecification we tested.
* At the largest shift, the informed simulator attained **83% of the grid optimum without a pilot**. Removing the directional hint reduced it to **8%**. Reversing it made the policy worse than taking no action. On identical pilot draws the first tested budget reaching 90% moved from **25 to 75** when the hint was removed. Replacing the grid benchmark with the exact best subset at every possible action count gave the same crossings. [Simulation results](REPLAY_RESULTS.md#causal-replay).

Fresh randomized observations helped all three versions converge. The experiment measures how the amount of evidence needed changes with prior knowledge in one synthetic world. It does not identify an irreducible waiting time. The pilots all use one deployment rate. A single rate cannot identify both an intercept and the slope of a response to widespread adoption.

## What I would change about the research program

The most useful next test is to **keep the incoming population fixed and vary what the check is allowed to reveal**.

1. Keep the original notes, including omitted operations, incorrect premises, correct notes and abstentions. Reserve new templates before fitting a rule. Use reference answers only for scoring. Separately add randomized arithmetic edits to measure sensitivity to a known fault.
2. Give the same reader the same budget and format. Compare solving alone, using the note, always recomputing, receiving only a flag, receiving a corrected value and receiving a check of the missing task condition. Include a frequency-matched random flag. If a shuffled flag helps just as much, look for a change in how the prompt directs the reader before crediting detection.
3. Measure final rescues and damage on the full stream, the fraction that gets checked, and all writer, checking, retry and reader costs. Preserve stable item IDs and the joint outcomes. The decisive result is an affordable gain over the best feasible fallback on new cases.
4. Only then train against the check. Keep a separate randomized stream of full outcomes to see which errors become more common after training. Record the probability of each audit, the policy version and when the outcome became available. Evaluate the cost of catching a change separately from the effect of responding to it.

That design connects all three tracks. Computation can expose a consequence of what the model knows. An independent check can expose a mistake the model missed. A fresh observation can reveal where both have been solving the wrong problem.

---

**Scope.** [EXP-060](../phase1_pilot/results/exp060_reassessment.json) reviews 55 completed records through EXP-059. Four plans supplied goals only. Inspecting the data suggested the [additional checks](prereg/supplement-060.md). [EXP-061](../track3_h3/results/exp061_causal_sensitivity.json) varies the original simulation on the same seeds. [EXP-062](../phase1_pilot/results/exp062_draft_routing.json) reuses the code responses. [EXP-063](../phase1_pilot/results/exp063_allocation.json) computes review bounds and random-allocation expectations. These results await independent review and replication. No new model training, inference, paper revisions or external releases were made.
