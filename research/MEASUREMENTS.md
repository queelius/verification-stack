# What does a shared clock teach?

Alexander Richard Towell · Research and implementation with Shannon (Codex) · 12 December 2026 UTC

**The learner that better predicted a second instrument was much worse at recognizing what the person was doing.** The [test with two sensors](MOTION_RESULTS.md#paired-differences) held the recordings and the size of the representation fixed. Each test person showed the same direction of change. One explanation is that the very part of the recording we wanted for one question got in the way of answering the other.

[The original comparison](#the-cost-of-getting-the-time-right) · [What a different classifier recovered](#what-the-six-numbers-still-contain) · [Numerical results](MOTION_RESULTS.md) · [Reproduction](#reproduction)

## Two instruments on the same walk

An accelerometer and a gyroscope measure different things. When a person walks upstairs, the same step can leave a trace in both. We can hide the second measurement and learn to predict it from the first. We can also ask a separate question. If we keep only what the learner extracts from the accelerometer, can it tell that a new person is going up the stairs?

We used [Reyes-Ortiz and colleagues' smartphone recordings](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones). Volunteers wore a phone at the waist. The researchers used video to label six activities. The two instruments sampled motion 50 times a second. We used their filtered windows, each 2.56 seconds long. Adjacent windows can share half their samples. A thousand windows give us many chances to check a prediction on one person. They cannot tell us how that prediction works for a thousand people.

There is a precedent for using the correspondence as a learning target. [Koo and colleagues](https://doi.org/10.1109/JSEN.2022.3222825) learned from paired accelerometer and gyroscope signals in a two-sensor classifier. Our [registered question](prereg/EXP-076.md) concerns how much of that correspondence to preserve when only the accelerometer will be available for a decision.

## What the archive keeps

Imagine copying a strip of paper with sixteen blocks of gyroscope readings. Join the ends. Start reading at the second block and put the first block at the end. This preserves the average and the strength of each frequency. It moves the peaks relative to the accelerometer. We can average the learning problem over every possible starting block. This keeps the exact same movement on both pieces of paper.

Next, replace the gyroscope strip with one from the same person doing the same activity. We need the activity labels to make this comparison. Finally, keep only the person in common. For both comparisons we average over every possible assignment in the group. All four training sets use the same windows. What changes is how they go together.

We can compute these averages exactly. For a forecast $f(x)$ and a paired target $y$, squared error is

$$
\|f(x)\|^2+\|y\|^2-2 f(x)^\top y.
$$

Reassigning targets leaves the first two sums unchanged. We can therefore fit the regression by averaging the target in the last term. Under the clock rotations, the signed deviations from the mean average to zero. The frequency summaries survive. Every method is tested against the original recording.

## What the learner keeps

The learner can store six numbers about an acceleration window. It learns which six linear combinations of the acceleration features predict the gyroscope best under the chosen pairing. This limit makes the test interesting. A feature useful for recovering the exact time of a step may take space that another feature useful for distinguishing upstairs from downstairs could have used. A [two-variable example](../00-unified-framework.md#which-part-of-the-observation-survives-compression) shows how that can happen even with perfect measurements.

We separated the people who teach the learner the correspondence, those who supply the labeled examples for the activity classifier and those who supply the test. The first two groups rotate through seven fits. The same nine people supply every test. The three comparisons use different information.

* To predict the gyroscope, score all its features against the recording, including the signed deviations.
* To check timing, offer sixteen rotations of the very same measurement and ask which lines up with the acceleration. This checks for timing information under a controlled transformation.
* To recognize activity, discard the gyroscope predictor. Show the six numbers from the accelerometer to a classifier trained on the labeled examples. Compare its answer to the activity label assigned using video.

The classifier only needs to choose between the six recorded activities. It never gets credit for predicting which foot moved first or exactly when. Neither this test nor the [navigation test](NAVIGATION.md) tells us how much planning a person did.

## The cost of getting the time right

With all the timing intact, the learner [explained 27.9% of the squared error](MOTION_RESULTS.md#what-the-accelerometer-predicts) relative to a constant forecast. After averaging over the shifts, it explained 17.4%. The first learner could also identify the original rotation about one time in three, with one chance in sixteen by guessing.

On the separate activity judgment, [the order reversed](MOTION_RESULTS.md#paired-differences). The synchronized learner got 33.3% right. The learner trained with the clock shifts averaged out got 64.2%. Each figure averages equally over activities and people. The synchronized rule rescued some cases but spoiled many more. The loss was especially large for [standing](MOTION_RESULTS.md#recall-by-activity). The sign persisted at the two other registered widths. Only the six-number result determines the verdict.

Pairing the same movement across devices still mattered. Once timing was averaged out, keeping the same person but mixing activities brought accuracy down to 41.1%. Keeping both person and activity and mixing specific windows reached 70.1%. That comparison spends extra labels. The cheap rule using just each acceleration axis's mean and log standard deviation reached 65.0%. It is an important alternative to learning from a second device.

Why such a large gap? The prediction task scores 48 signed temporal coordinates and 15 summary quantities. The activity classifier also has a particular limitation. A linear score can respond to positive or negative movement in a feature. It cannot directly tell that **both** large positive and large negative values indicate motion. We need to test these possibilities before concluding what information the learner lost.

## What the six numbers still contain

Suppose we save the six numbers and erase the recording. What could we still recover? Add the squares of those numbers and their pairwise products as inputs to the classifier. This uses more computation. Every new input can be reconstructed exactly from the six numbers.

We [registered the comparison](prereg/EXP-077.md) after seeing the first result and replayed it on the same people. With the synchronized representation, [accuracy went from 33.3% to 46.0%](MOTION_RESULTS.md#changing-the-reader). The largest change in [recall](MOTION_RESULTS.md#activity-detail-by-reader) was for standing, from 1.1% to 52.4%. Recall fell for sitting and lying down. A classifier that can use magnitudes has recovered useful distinctions. We cannot infer from the original accuracy how much information the six numbers contained.

How much of the gap did this explain? The other learner improved from 64.2% to 69.4% when given the same classifier. The synchronized representation still trailed by over twenty points. Even the simple means and log standard deviations reached 68.5% with the quadratic classifier.

We then went back to the acceleration record. We averaged each encoder over every starting position of the sixteen blocks and refit a linear classifier. The synchronized encoder gained 16.82 points. That looks like more than half the original deficit. Its competitor gained 6.50 points too. The [matched comparison](MOTION_RESULTS.md#registered-recovery-tests) missed our recovery threshold. This remedy requires access to the input before it is compressed.

Finally we asked whether the sheer number of timing coordinates had dictated the result. We [gave the two groups of targets the same total weight](MOTION_RESULTS.md#balancing-the-prediction-targets) and trained again. The activity score barely moved. The original synchronized learner and the one trained with clock shifts contributed nearly the same amount to predicting the summary features of the gyroscope. The extra predictive gain came from getting the timing right.

All four proposed improvements missed at least one registered requirement. The two studies use the same people, one device placement, a prescribed set of activities, handcrafted inputs and small linear encoders. The choice of weighting and the two classifier families cover only a few possibilities. The measurements can support many other questions, including tasks where knowing exactly when something happened might be essential.

## What replicated on a different phone

We kept the learning procedure fixed and refit it on [MotionSense](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4), collected by [Malekzadeh and colleagues](https://doi.org/10.1145/3302505.3310068). These participants carried a different phone in a front pocket. Jogging replaced lying down. Here the activity label tells us what the person was asked to do during the trial. No participant helped train their own test model.

The [reversal replicated](MOTION_RESULTS.md#matched-comparisons-on-motionsense). With the linear reader, activity accuracy rose from 35.4% to 63.2% when we averaged the timing of the training targets. The change favored that learner for all 24 people. Adding squares and products helped the synchronized learner considerably. Its accuracy still trailed by 13.59 points under matched quadratic readers. The relative strength of the simple summary changed across archives. Here the phase-averaged representation beat the summary with both readers. Those comparisons were descriptive.

We added a use where timing might matter. Given two adjacent, nonoverlapping moments from the same trial, pair each acceleration recording with its corresponding gyroscope recording. The person and activity are identical. In [5,331 pairs](MOTION_RESULTS.md#matching-within-each-activity), synchronized training won by 3.28 points on average, short of the five we required. The difference favored synchronized training for walking, stairs and jogging. It went the other way for sitting and standing. Even without precise timing a distinctive change in the strength of a signal can help us tell two moments apart.

The new cohort tests how well a procedure travels. It does not isolate the effect of moving the phone, changing instruments or changing activities. The processed channels can reflect shared device computations.

## A lesson for collecting observations

Keep the timestamps. They let us construct both training problems from the same recordings. For a particular use, choose which relationships to reward and test the choices against an outcome recorded separately. A bird recorder could preserve the timing between microphones even if the first classifier only has to identify a species. A later study of where the caller stood could depend on that very timing.

The [navigation studies](NAVIGATION.md#what-a-detour-gives-away) suggest the same practice for unsuccessful attempts. Keep the intended goal, the attempted action and the outcome separately. The record that tells us where someone was trying to go can be valuable even when we would never recommend their route.

## Reproduction

Use a clone with history. Regenerating the numerical report needs only the tracked JSON. The execution records for [EXP-076](prereg/EXP-076.md#6-execution), [EXP-077](prereg/EXP-077.md#6-execution) and [EXP-078](prereg/EXP-078.md#6-execution) give the code revision and environment for each rerun. [UCI HAR](https://doi.org/10.24432/C54S4K) is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [MotionSense](https://github.com/mmalekzadeh/motion-sense/tree/261cb0d60611a049ab38127738e42cc510ed50f4) provides the second source. The scripts verify the hashes and read only the designated files. The Git history contains derived aggregate results. Independent review is pending.

~~~bash
python3 phase1_pilot/scripts/log_experiment.py --render-motion --dry-run | diff - research/MOTION_RESULTS.md
cd phase1_pilot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run pytest -v tests/test_motion*.py
~~~
