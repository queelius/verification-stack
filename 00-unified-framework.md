> [!NOTE]
> **Historical document (predates Rounds 2–7).** Retained as archival theoretical background; several early hypotheses and tracks have since been revised, bounded, or closed.
> For current empirical state, active claims, and manuscript status, start with [`research/STATE.md`](research/STATE.md) and [`research/FINDINGS_DOSSIER.md`](research/FINDINGS_DOSSIER.md) (see also [`papers/README.md`](papers/README.md)).

# The verification stack

**How much can a learner improve before it needs to look at the world again?**

An observation can be expensive to obtain and cheap to learn from many times. A recording of birdsong, a spectrum from a telescope and a page of text all contain relationships a learner can try to predict. We choose which parts to show, which to withhold and how to score the prediction. That choice determines what a good score can establish.

Human authors have already done much of that choosing. A field journal can put an October decision beside the spring event it anticipates. Those events may be months apart in a sensor log and a sentence apart on the page. This ability to select and explain relationships across time makes text a particularly promising source of feedback about human goals and plans.

A model can check the arithmetic on a warehouse receipt without noticing that the question asked for undamaged goods. A programmer can run a test without learning whether a customer will encounter a different failure. The more we train against a check, the more the distinction matters.

The [December reassessment](research/REASSESSMENT.md) connects these examples to the experiments. [Track 1](01-ssl-as-rl-latent-cot.md) concerns the value of another computation. [Track 2](02-verification-asymmetry-and-inversion.md) asks which propositions a check can establish. [Track 3](03-slow-and-unknown-verification.md) asks what to observe when those checks run out. The original hypotheses and proposed roadmap remain in §§4–5. Consult the [registry](research/QUESTIONS.md) for current judgments.

## 1. Two ways extra work can help

### 1.1 What would a fully informed decision maker do?

Consider a fixed distribution of problems. Let $X$ be the information available before deciding, $S$ an optional signal, $a$ a possible answer or action, and $U(a,W)$ its utility in state $W$. Assume a fixed, finite choice set, integrable utilities and the option to ignore $S$. The signal itself must leave the state and utilities unchanged. We will charge its cost separately.

Define the best expected payoff with information $I$ by

$$
V(I)=E\!\left[\max_a E[U(a,W)\mid I]\right].
$$

For a procedure using only $I$ and independent randomness, let $R(I)$ be the shortfall of its expected payoff from $V(I)$. Then the change from an unaided procedure to an assisted one, with expected extra cost $\Delta C$ in utility units, is

$$
\underbrace{V(X,S)-V(X)}_{\text{value of new information}}
+\underbrace{R_0(X)-R_1(X,S)}_{\text{change from using information better or worse}}
-\Delta C.
$$

The identity follows by adding and subtracting the two optimal values. The first term is the [expected value of sample information](https://www.degruyterbrill.com/document/doi/10.1515/em-2021-0012/html). It is nonnegative because every old decision remains available. The second can have either sign. We rarely know either optimum. We can often estimate the total change by evaluating both procedures on the same cases. When resources lack a common exchange rate, report performance and each resource separately.

* **Private computation.** A scratchpad made from $X$ and independent randomness supplies no information about $W$ conditional on $X$. The first term vanishes. The second can be large. A bounded model may need several steps to multiply two numbers it can already see. See [Hay et al. on choosing computations](https://arxiv.org/abs/1408.2048).
* **A new observation.** A measurement unavailable in $X$ can change the best decision. Even a highly informative measurement can have zero decision value if the same action remains best. A badly prompted reader can also misuse helpful evidence.
* **A changing learner.** If using a test alters the next model's training data, include future consequences in the comparison. If the observation changes the state, compare the corresponding interventions. The static identity alone cannot estimate either effect.

An execution result for fully specified deterministic code may be a computation. A run against hidden inputs or an unknown environment can bring new information. The distinction depends on what is included in $X$.

### 1.2 Does the check tell us where to spend effort?

Suppose we can afford a second attempt on a fraction $p$ of incoming problems, all at the same cost. Let $F$ be the binary choice to try again, with $E[F]=p$. Let $G$ be the change in payoff if we switch to a fixed second procedure on that problem. Assume the choice itself has no other effect. The gain is $E[FG]$. Choosing independently at the same rate gives $pE[G]$. Their difference is

$$\operatorname{Cov}(F,G)=p(1-p)\big(E[G\mid F=1]-E[G\mid F=0]\big),\qquad 0<p<1.$$

So the valuable signal predicts **where the alternative improves the outcome**. A test that perfectly locates errors may still point to tasks no available reader can solve. To isolate the value of allocating the work, use the same reader and hide how the task was selected. Test the effect of revealing a warning separately. If tasks have unequal costs, match the relevant budget too. [EXP-063](research/COMPARISON_NOTES.md#the-value-of-choosing-which-problems-to-review) uses the same direct answers and compares two measures of reader effort.

### 1.3 How observations supply their own targets

Consider two microphones recording the same patch of forest. A single dawn offers several self-supervised tasks.

* **Forecast** the next phrase from the sounds so far.
* **Reconstruct** a missing interval from the sounds on either side.
* **Predict another measurement** by using the first microphone's signal to estimate what the second recorded over the same interval.

Only the first task requires a direction of time. The same idea works on a single spectrum or a row of measurements in an observational study. We can withhold a wavelength band or a measured variable. In every case the target is something that was actually recorded. The model can learn a distribution over plausible values even when the exact reading is unpredictable.

Let a masking rule $M$ specify which parts of a record supply the visible context $X$ and which supply the target $Y$. For a discrete target with finite entropy, the best possible expected log loss given just $M$ is $H(Y\mid M)$. Revealing $X$ reduces that loss by

$$
H(Y\mid M)-H(Y\mid X,M)=I(X;Y\mid M).
$$

This follows by scoring the true conditional distributions in the two cases. It separates the uncertainty in a measurement from the part the context can help predict. Independent microphone noise can add uncertainty without adding predictive information. A steady hum shared by both microphones can be easy to predict while teaching us little about birds. Whether the learned features help identify a bird at a new site is a separate question.

The recording protocol also matters. A recorder that saves sound only when it detects a loud call provides examples of detected calls. Those clips alone cannot tell us how often the forest was quiet. A thousand masks of one recording still describe one dawn.

#### Which part of the observation survives compression?

Suppose a first instrument measures two independent fair signs $u,v$. A second records $(u,v,-v)$. Think of $u$ as the kind of motion and $v$ as which half of a cycle came first. Suppose our encoder can keep one linear combination and the decoder is linear. The prediction target is the second instrument's record under squared error.

Write the retained value as $z=au+bv$ with $a^2+b^2=1$. The best linear decoder predicts $(az,bz,-bz)$. Its reduction in expected summed squared error over predicting zero is $a^2+2b^2$. It therefore keeps $v$. Given only that representation, the best guess of $u$ is right half the time.

Now show the two halves in random order, independently for each training example. The conditional mean becomes $(u,0,0)$. The reduction is $a^2$. The best representation keeps $u$ and we can recover the kind of motion perfectly. Ask for the phase instead and the preferred archive reverses. Give the learner room for both signs and a synchronized archive lets it solve both problems.

The example gives a reason to test what curation changes at a fixed capacity. It also distinguishes two decisions. Preserve the original timing when collecting the data. When training a learner for a particular use, decide how much prediction of that timing should count.

On [two phone sensors](research/MEASUREMENTS.md), predicting the details of the movement helped reconstruct the missing gyroscope signal. Activity recognition suffered. To investigate whether a representation lost a distinction, first ask what a different reader can recover **from exactly the same features**. [The second classifier](research/MOTION_RESULTS.md#changing-the-reader) improved recognition from the six numbers the first one had seen. Only part of the deficit disappeared. This distinction applies equally to a model trying to read a latent note.

### 1.4 Why human text is such a rich source

Our working hypothesis is that **human text is among the densest sources of useful training examples about what people want and how they plan**. A writer can name a goal, explain a constraint, describe an attempt that failed and say why a different choice worked. The reader gains access to alternatives that never appear in the physical sequence of events. An author's account of what might have happened is evidence about their reasoning. Establishing the actual consequences of that alternative is a further problem.

There are two ways prediction can reward learning about plans. A writer can bring distant events together and explain their connection explicitly, as in the [field notebook example](README.md). Or a goal stated early in a long account can help predict a choice much later. These put different demands on a learner.

For the second case, split the visible context into nearby cues $L$ and earlier material $D$. At a fixed mask, the reduction in optimal expected log loss from seeing the earlier material is $I(Y;D\mid L)$. If nearby wording already gives the answer away, that gain is zero even if the author spent years working out the answer. A positive gain can also come from a repeated name. To see whether the learner understood a plan, change a constraint and ask how the decision should change. If the pass stays open all winter, what reason remains to carry the recorders up in October?

Human curation can make these relationships visible in many media. A gallery of finished bridges shows what designers built. Linking each design to earlier drawings, rejected alternatives and load measurements lets a learner predict which feature changed after a failed test. The choice of what to preserve and how to link it can matter as much as the medium. The resulting prediction task can be self-supervised even when creating the archive took considerable expertise.

Here **density** means how much a learner gains on new tasks people care about for a given training budget. Specify the tasks, the learner and the costs before ranking sources. The [navigation studies](research/NAVIGATION.md) compare two records of human choices on one graph. They leave the comparative value of media in general open.

In [Track 1](01-ssl-as-rl-latent-cot.md) we specialize the predictive task to a text prefix and its continuation. The model can differentiate a log score without sampling a token. Rewarding a sampled token for matching the record changes the objective. The same distinction between a forecast and a sampled guess applies to other measurements.

#### When does a decision actually require the goal?

Fix the starting situation. For goal $g$, let $O_g$ be the nonempty set of actions that keep a shortest solution possible. Give one point for choosing any member. Someone who knows every set and sees the goal scores one. Before seeing the goal, the best expected score is

$$
\max_a \sum_g p(g)\,\mathbf{1}\{a\in O_g\}.
$$

An action that works for all possible goals leaves **zero decision value** for revealing the goal, even if people choose differently depending on where they are headed. For two equally likely goals with disjoint sets, revealing the goal is worth exactly half a point to this fully informed decision maker. This gives us a way to design a test. Hold the situation and difficulty fixed and vary which action can succeed.

In [EXP-067](research/NAVIGATION_RESULTS.md#final-links), a page-only rule made almost every opening move correctly in the longest distance group. In [EXP-068](research/NAVIGATION_RESULTS.md#opposed-goals) we required two destinations that disagree about every shortest opening. Most starts admitted such a pair even though relatively few pairs qualified.

There is a second distinction. Suppose we offer two good actions $a,b$ and ask which goes with which goal $g,h$. A scoring rule $f$ compares assignments by the sign of

$$
f(a,g)+f(b,h)-f(a,h)-f(b,g).
$$

Adding an arbitrary action preference $c(a)$ to each score cancels in this difference. It can still change the highest-scoring action on a whole page. A rule could match every offered pair and always choose a popular third option that fails both goals. This is why the experiments measure matching, unaided choices and actual finishes separately.

In [EXP-071](research/NAVIGATION_RESULTS.md#how-ties-change-action-choices), two learners had the same fallback for an unfamiliar destination. One needed it much more often. The fallback accounted for an apparent advantage on unaided choices. An added preference for busy pages left every offered assignment unchanged and made one model less likely to solve both goals.

#### Learning a goal from an unhelpful action

Suppose two people choose different actions. Both actions forfeit the best possible outcome for either goal. A reward of one for preserving that outcome and zero otherwise assigns the same value to every pairing. Yet the pairing itself can still be predictable. The first click might lead to a page about the right subject with no useful route onward.

There are three distinct questions. Can an observer recover the goal from the action? Can a learner forecast the action given the goal? And which action should the learner take when asked to reach the goal? They use the same record. The first two depend on the distribution of human choices. The third depends on the consequences of the available actions and what the learner will do next.

The distinction leads to two simple controls. Multiplying all choice scores by a positive constant can change softmax probabilities and log loss while preserving every greedy action. Compare the original scores, a fitted multiplier and a model that can change the ranking. Then vary which model gets to choose the opening while giving each the same continuation. [Training on unfinished trips](research/NAVIGATION.md#training-only-on-unfinished-detours) let us do both.

#### Can the proposed intervention change enough outcomes?

For two policies on the same cases, let $D$ indicate that they ever take different actions before termination. Couple all common random draws up to that point and assume identical outcomes under identical actions. For payoffs in $[0,1]$,

$$
\left|E[U_1-U_0]\right| \le E[|U_1-U_0|] \le P(D).
$$

Both policies may call a checker on many cases. If they ask it the same question and respond identically, the difference is zero on those cases. In [the Cora comparison](research/NAVIGATION_RESULTS.md#following-references-between-papers), counting genuinely different queries put the largest attainable gain below one of the registered thresholds. Apply this bound on a development sample when designing a comparison. Keep the original decision rule when reporting a test.

### 1.5 Questions that more labels alone may leave open

A test cannot decide how to weigh two people's conflicting goals. A historical record contains one realized action, which leaves outcomes under alternative actions unobserved. A policy can change the distribution it faces. Distinct mechanisms can predict the same observations while disagreeing about what to do next. State the preferences, identifying assumptions and intervention that would distinguish the alternatives before choosing a score.

## 2. The Unified Verification Architecture **[Original Synthesis]**

The tiers describe the sources of evidence we might combine. A single task illustrates their limits.

| Source | What we learn about a proposed program | What remains open |
| --- | --- | --- |
| 0A · Self-supervision from observations | How well we predict a withheld section of code | Whether that code is correct |
| 0B · Execution | Whether a specified test passes in this environment | Behavior on untested inputs |
| 1 · Surrogate or replay | Which past cases a judge would prioritize | Reliability after the policy adapts |
| 2 · Simulation | What happens on workloads we know how to generate | Whether the generator omits an important case |
| 3 · New outcomes | What happened on the sampled deployment cases | What would have happened under other actions |

**The same observation can play different roles over time.** Tomorrow's field recording is fresh evidence for a forecast made today (Tier 3). Once archived, it supplies many prediction targets (Tier 0A). A newly observed software failure can likewise become a regression test (Tier 0B). Reusing the evidence makes feedback cheaper. Testing generalization still requires cases the learner has yet to see.

### 2.1 Tier 0A $\to$ Tier 0B: From Compute-for-Parameter SSL to Structural Gates
A model might trade extra serial work for parameters. Showing this requires the same incoming tasks and total inference budget, with a larger direct model, a pause control and a continuous control. The [earlier comparisons](research/REPLAY_RESULTS.md#reading-and-routing) explain why format recovery alone is insufficient.

A certificate then needs an explicit claim. Arithmetic consistency certifies the printed equalities. Even an ideal arithmetic checker cannot recover an instruction it never sees. [The warehouse example](research/REASSESSMENT.md#start-with-the-missing-subtraction) shows the difference between correctness of a calculation and relevance of the calculation.

### 2.2 Tier 1 $\to$ Tier 3: Compressing Latency & Drawing the Clean Adversarial Boundary
Historical replay can test a forecasting rule if the record is available in the right order. A simulator can compare actions under a specified mechanism. A randomized audit can reveal outcomes the ranking rule rarely selects. Each has a different failure mode. In [EXP-061](research/REPLAY_RESULTS.md#causal-replay), changing only the simulator's prior direction changed the first pilot budget to reach the target.

Use the next table as a set of possible designs. Most domains in it lie beyond the local experiments. The reviews in the track notes retain their original references and have not received a new citation-by-citation audit.

### 2.3 Cross-Domain Instantiation of the Unified Stack **[Original Synthesis]**

The original design sketches below illustrate possible sources of evidence for six other tasks.

| Domain | Tier 0B (Local structural or mechanical check) | Tier 1 (Fast Surrogate / Replay / Rubric) | Tier 2 (Mechanistic Sim / Diverse Search) | Tier 3 (Slow Reality Anchor) | Irreducible Epistemic Remainder |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Medicine & Clinical Care** | Drug-interaction/dose bounds, `MedCalc-R1` formulas, VPRM guideline witnesses (`2601.17223`), red-flag challenger | Masked EHR inversion (stripped of clinician order-leakage), `RaR` clinical rubrics | Compartmental PK/PD ODE titration simulators | Prospective clinical trials & longitudinal patient survival | Novel unmodeled biology; quality-of-life preference weights |
| **Statutory Law & Contracts** | Autoformalized tax/covenant logic (`Law & Order`, `2610.02792`), `IPT` equivariance, executable Legal PoV loophole finder | Grounded contract corruption suites, `PAJAMA` programmatic compliance committees | Multi-scenario counterparty stress testing | Judicial precedent, regulatory enforcement & arbitration | Open-textured standards ("reasonable"); societal norm trade-offs |
| **Physical Eng. & PDEs** | Mesh/DRC/LVS checks, conservation laws & `RLVP` PDE residuals (`2607.10474`), Lean RTL proofs (`Rtl2lean`), CLF/CBF bounds | Fast neural PDE/surrogate scorers + grounded CAD/circuit repair inversions | High-fidelity FEA/CFD, SPICE transient, worst-case PVT/sim-to-real adversary | Physical prototyping, silicon tape-out & wear testing | Unmodeled fatigue/environmental contact dynamics |
| **Economic Systems** | Accounting/flow-of-funds identities, no-arbitrage & constitutional constraints | Chronological forecast replay (`2505.17989`) + quasi-experimental AIPW natural-experiment replay | Co-adaptive multi-agent RL (`The AI Economist`, 2022) across behavioral ensembles | Conditional prediction markets + Debate; staggered regional RCTs | Normative Pareto weights (growth vs. equity); Lucas regime breaks |
| **Scientific Discovery** | Valence/stoichiometry, thermodynamics, synthesizability & PAINS filters | Virtual Cell world models (`rbio1`/RLEMF, RLPK) + UWO uncertainty penalties | DFT/MD/FEP physics + Multi-Fidelity GFlowNets preserving mode diversity | Autonomous closed-loop labs (`Periodic`/`Lila`/`Robin`) + blind orthogonal assay audits | Novel mechanisms outside support; human Phase II/III translational cliff |
| **Novels & Creative Writing** | Continuity/entity/timeline/POV checks (`RLMR`, `2508.18642`) | Non-stationary `RcRL` rubrics (`2611.06244`), pairwise `Writing-Zero`/`Writing-RL`, judge-free `SpyRL` (`2607.23802`) | Persona-diverse reader panels + adversarial literary cross-examination | Serialized reader retention (CCMV auto-decaying) anchored to delayed re-reads & reviews | Plural evolving aesthetic taste; paradigm-breaking novelty (pastiche paradox) |

---

## 3. Four distinctions that change the design

### 3.1 Reward variation and useful learning

For $G$ independent binary trials with the same success probability $p$, a group has no variation with probability $p^G+(1-p)^G$. Dense scores can help a cold start. Random variation alone can also be useless. A [strictly proper score](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf#page=5) elicits a forecast in expectation under its scoring assumptions. That property need not survive clipping or selection. It does not guarantee that the action chosen from the forecast will be good.

### 3.2 What kind of error can the learner exploit?

Let $Y$ denote real success and $T$ a binary test. Suppose the false-positive rate $\alpha$ and false-negative rate $\beta$ are fixed for every policy being compared. By total probability,

$$P_\pi(T=1)=\alpha+(1-\alpha-\beta)P_\pi(Y=1).$$

If $\alpha+\beta<1$, expected pass orders these policies exactly as true success does. This says nothing about sample efficiency or the costs of the errors. A false acceptance can be particularly costly at deployment. The important risk under optimization is that **the channel changes**. A policy can discover a family of failures the test tends to accept. Then $\alpha$ can rise and the ordering can reverse. Inspect both error rates as the candidate population changes. [Code examples](research/REPLAY_RESULTS.md#monitoring).

### 3.3 A training reference and an independent check

In a group-centered update, subtracting a common detached reference from every score and then centering cancels it. A frozen reference remains useful for monitoring drift and can matter for clipping, filtering or regularization. A direct prediction loss adds a separate training signal. The [pilot](research/REASSESSMENT.md#signals-learning-and-use) did not identify which intervention protected direct performance.

Similarly, two judges trained on similar evidence can agree on the wrong answer. The decision of interest is how many failures the next check finds that the current system misses, what the learner does with that finding, and how many correct answers the extra step damages.

### 3.4 Uncertainty and the value of spending more

For data law $P$ the log loss of a forecast $q$ is the sum of conditional entropy and expected mismatch,

$$E[-\log q(Y\mid X)] = H_P(Y\mid X) + E_X D_{\rm KL}(P(\cdot\mid X)\Vert q(\cdot\mid X)).$$

A confident error can be easy to repair. A high-entropy choice can be impossible to predict from available information. A learned router needs evidence about **the difference in outcomes under the available actions**, with routing overhead included. Ground-truth comparisons can train and evaluate that decision but cannot be runtime features. Preserve a randomized audit stream so that the next policy can be evaluated even where the current one rarely spends effort.

---

## 4. Three Deep Open Tensions & Falsifiable Hypotheses **[Original Synthesis / Proposal]**

The following three proposals preserve the original tests. Claims about specific mechanisms and studies in these proposals are historical motivation. The [updated registry](research/QUESTIONS.md) and [reassessment](research/REASSESSMENT.md) give the current scope.

### Tension 1: Cold-Start Support vs. On-Policy Cross-Domain Transfer

A policy that almost never samples a solution gets little help from a binary reward. One option is to show it a teacher’s solution. Another is to train an internal computation before switching to reinforcement learning. How much of the original model's competence survives each route? [EXP-047/049](research/REPLAY_RESULTS.md#transfer) give different answers for sentence completion, arithmetic with notes and direct code generation. The original hypothesis requires a particular training sequence that remains untested.

* **Falsifiable Hypothesis H1 (The Continuous-Pretraining $\to$ On-Policy Hybrid Bridge):** *Pretraining a small model with differentiable continuous latent computation (`PonderLM-2`/`Huginn` style—eliminating discrete REINFORCE cold-start variance) followed by strictly on-policy hybrid RL (`HRPO`, `2505.18454`) on teacher-free compute-elastic tokens (`T2-self`) simultaneously breaks through the cold-start support wall AND preserves cross-domain transfer geometry.*
* **Decisive Test & Kill Criterion:** On matched small backbones (`160M` from-scratch; `Qwen2.5-0.5B/1.5B-Base`), evaluate (a) cold-start discrete RL, (b) off-policy 7B-distilled SFT + RL, and (c) continuous latent pretraining + on-policy hybrid RL (`I2`). **Confirm H1** iff (c) strictly outperforms (a) on OOD algorithmic `pass@64` ($d=6, 8$) *and* strictly outperforms (b) on non-target transfer domains (coding, general QA, PCA latent preservation) at matched inference FLOPs. **Falsify H1** if (c) fails either inequality.

### Tension 2: Correlated Priors Breaking Ensemble Goodhart Defenses

Two judges can reward the same superficial cue. A third judge could agree with both on most inputs yet catch exactly the errors that matter. Conversely a different scoring method can share their worst blind spot. [EXP-038/054](research/REPLAY_RESULTS.md#judge-scores-and-selection) show why we need to measure joint errors on the programs the policy actually produces. The full package below could outperform its comparator without establishing that every component is necessary.

* **Falsifiable Hypothesis H2 (Cross-Modal Structural Decorrelation + Inverse-Scaling Oversight):** *Neutralizing low-KL stealth Goodharting requires orthogonalizing verifier modalities—combining (i) deterministic Track 2 checks (compiled programmatic committees via `PAJAMA`, `2607.22561` + metamorphic `IPT`, `2604.15149`), (ii) pretraining/retrieval-isolated neural surrogates, and (iii) Peer Prediction scores (which exhibit inverse scaling against deception, `2601.20299`) paired with out-of-band randomized ground-truth spot-audits.*
* **Decisive Test & Kill Criterion:** On an open-ended synthesis benchmark with known hidden ground truth and injected decoy traps, run GRPO KL-sweeps (`Gao et al.` protocol) comparing (a) a $K$-model same-corpus LLM WCO/UWO ensemble against (b) the modality-decorrelated composite stack + 2% randomized spot-audits. **Confirm H2** iff (b) reduces stealth-Goodhart FP escape rate by $\ge 50\%$ at matched gold reward and flags drift before gold reward turns negative. **Falsify H2** if (b) matches (a)'s overoptimization collapse curve.

### Tension 3: The Causal Counterfactual Ceiling (Passive Replay vs. Active Intervention)

We can score yesterday’s forecasts today. We generally lack yesterday’s outcomes for the actions we did not take. Logged action probabilities help only under assumptions about assignment, timing and coverage. A simulator can fill in missing cases by assumption. [EXP-061](research/REPLAY_RESULTS.md#causal-replay) shows how the apparent need for new observations changes with those assumptions. We must distinguish learning an effect from supplying it to the simulator.

* **Falsifiable Hypothesis H3 (Quasi-Experimental Replay + Co-Adaptive Simulation Quantifies an Irreducible Causal Latency Floor):** *Replacing naive observational replay with propensity-logged natural-experiment / staggered-rollout replay scored by doubly robust (AIPW) estimators—paired with co-adaptive multi-agent world models (`The AI Economist` style)—eliminates ordering-leakage and confounding collapse inside historical propensity support, while exposing a quantifiable minimum Tier 3 interventional budget required whenever policies push outside support.*
* **Decisive Test & Kill Criterion:** Build a structural causal testbed with known ground-truth dynamics, clinician ordering bias / strategic co-adaptation, and logged propensities. Compare (a) naive masked observational replay, (b) propensity-weighted AIPW quasi-experimental replay, and (c) AIPW replay + co-adaptive Tier 2 simulator + budgeted Tier 3 randomized micro-pilots. **Confirm H3** iff (b) eliminates (a)'s confounding collapse in-support and (c) achieves strictly superior out-of-support interventional lift while tracing a smooth Pareto curve between distributional shift and required Tier 3 sample budget. **Falsify H3** if (b) fails to beat (a) or (c) matches (b) out-of-support.

---

## 5. Concrete Research & Experiment Roadmap **[Original Proposal]**

These were the original design targets, budgets and stopping rules. The experiments followed a different sequence. The [current queue](research/BACKLOG.md) prioritizes tests of simpler explanations using the existing results. The cost estimates below have not been updated.

| Phase | Concrete Deliverable | Compute / Cost | Targets & Hypotheses | Explicit Go / No-Go Gate | Source Protocol |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Small-Model Latent-CoT Pilot** *(Immediate)* | From-scratch `160M` vs. `410M` (`2.5×`) & `1.0B` (`6×`) NTP baselines on 2B tokens stratified across *Algorithmic* (ProsQA DAGs $d\in\{2,4,6,8\}$, Python trace, modular arithmetic), *Natural Web* (OpenWebMath/Stack/FineWeb-Edu), and *Aleatoric Negative Control* (TriviaQA). Runs `B1`–`B4` + core teacher-free RL arm (`T2-self` + frozen-anchor `R2`/`R3`). | **~30–45 H100 GPU-hrs** (1–4× H100 weekend) | Parametric De-Congestion; Knowledge–Algorithm split; Brier (`R3`) vs. Log (`R2`) vs. EM (`R1`); swap & truncation faithfulness | **Go:** `160M` + latent CoT matches/beats `410M` at $\le 1.0\times$ inference FLOPs, beats pause baseline `B3` by $\ge 3$ pp on algorithmic tasks, passes $\Delta\text{NLL}_{\text{swap}} > 0.15$ nats + format-matched $\Delta\text{NLL}_{\text{trunc}} > 0$ + monotonic OOD depth scaling, and raises `pass@64` over base. | [Track 1 §5](01-ssl-as-rl-latent-cot.md#5-concrete-runnable-small-scale-experimental-design-original-proposal) |
| **Phase 2: Factorized Matrix & H1 Transfer Audit** *(Near-Term)* | Continued-pretraining RL on `Qwen2.5-0.5B/1.5B-Base` vs. `3B/7B-Base` (50M–100M filtered tokens, $G=8$, Dr. GRPO + DAPO Clip-Higher $\epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28$, $\lambda_{\text{ntp}}=0.2$). Full factorized ablation (`T0`/`T1`/`T2-self`/`T2-scale` × `R1`–`R3` × `I1` discrete vs. `I2` continuous$\to$hybrid HRPO) + off-policy distillation `B5`. | **~250–400 H100 GPU-hrs** (~2 days on 8× H100) | **Tension 1 / H1** (Cold-start support vs. on-policy transfer geometry); teacher-free vs. cross-scale filter lift | **Go:** Resolves cold-start threshold at 0.5B–1.5B scale and tests whether `I2` strictly dominates both raw discrete RL (on OOD `pass@64`) and off-policy SFT `B5` (on cross-domain transfer & PCA latent preservation). | [Track 1 §4.4 & §5.4](01-ssl-as-rl-latent-cot.md#44-the-continuous-pretraining--discrete-rl-bridge-original-proposal) |
| **Phase 3: Cross-Domain Tier 0B–2 Stack Prototype** *(Medium-Term)* | Build an end-to-end composite verification stack outside math/code—targeting **(a) Scientific PDE Solver Synthesis** (`RLVP` residuals + `IPT` + grounded inversion) or **(b) Executable Contract/Tax PoV Auditing** (autoformalized rules + Legal PoV loophole finder + `RcRL` rubrics)—paired with `PAJAMA` programmatic committees + Peer Prediction + 2% randomized spot-audits. | **~500–1,000 H100 GPU-hrs** *(illustrative estimate; in-silico / sandbox only)* | **Tension 2 / H2** (Cross-modal stealth-Goodhart defense); lexicographic staged gating vs. $\sigma=0$ collapse | **Go:** Sustains rising held-out ground-truth accuracy over $10^3+$ RL steps while cutting stealth-Goodhart FP escape rate $\ge 50\%$ vs. same-corpus LLM WCO ensembles at matched KL. | [Track 2 §4](02-verification-asymmetry-and-inversion.md#4-the-verification-design-playbook-original-proposal); [Track 3 §3 Mech. 2](03-slow-and-unknown-verification.md#mechanism-2-surrogate--amortized-verifiers--world-models--plus-defenses-against-goodhart-collapse) |
| **Phase 4: Latency-Compressed Tier 3 Reality Loop** *(Long-Term)* | Validate H3 on a causal interventional simulator first (AIPW quasi-experimental replay + co-adaptive Tier 2), then couple the Tier 0–2 stack to a live slow anchor: either **contamination-free live forecasting** (`ForecastBench`-style + Debate/Peer Prediction) or an **autonomous lab/assay loop** ($\text{VoI}/(\$\cdot\tau)$ GFlowNet routing + CCMV auto-decaying milestones + blind orthogonal characterization audits). | Domain-specific (live market or lab partner) | **Tension 3 / H3** (Causal latency floor); Anchor-and-Drift TTL; CCMV Prentice-criterion auto-decay | **Go:** Demonstrates compounding real-world lift across $\ge 3$ slow recalibration epochs, automatic CCMV decay of a Goodharted proxy milestone, and higher real hit-rate per dollar-day than naive top-$K$ promotion. | [Track 3 §3–§4](03-slow-and-unknown-verification.md#mechanism-1-historical-replay--chronological-backtesting-elapsed-time-as-a-free-simulator) |

---

## 6. Where to look next

* [Objectives, reward design and the pilot](01-ssl-as-rl-latent-cot.md)
* [Checking arbitrary answers and generating training problems](02-verification-asymmetry-and-inversion.md)
* [Delayed outcomes, selection and counterfactuals](03-slow-and-unknown-verification.md)
* [Evidence for each experimental decision](research/COMPARISON_NOTES.md)
* [Next comparisons in priority order](research/BACKLOG.md)
