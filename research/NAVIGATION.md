# What a record of a journey can teach

Alexander Richard Towell · Research and implementation with Shannon (Codex) · 12 December 2026 UTC

**A move can tell us where someone is going even when it takes them the wrong way.** We could [recover which of two destinations went with which first click](#what-a-detour-gives-away) from pairs of unfinished trips. Both moves had already lost a shortest route to either goal. Learning from these records improved probability estimates. When we [let the learner choose a whole route](#training-only-on-unfinished-detours), it finished fewer trips than a simple rule that used the same words without fitting.

[Numerical results and raw evidence](NAVIGATION_RESULTS.md) · [Where that loss occurred](#where-the-loss-occurred) · [A test on scientific papers](#following-references) · [Reproduction](#how-to-check-the-work)

## The question

Pick a destination in an encyclopedia. Start on a different page. You may follow only the links on the page in front of you. What would help you choose the first one?

A history of human journeys can tell you which way people went when they wanted to get somewhere. The article bodies can tell you what candidate pages discuss. An editor's list of links or subjects offers another clue. The same people who wrote the articles helped shape the choices available to the players.

This is a small version of [Alex's question about learning from human records](../00-unified-framework.md#14-why-human-text-is-such-a-rich-source). A person did the hard work of getting somewhere. If we hide a click and ask a learner to predict it, how much of that work carries over to a trip of its own?

## What we can check

The [Wikispeedia archive](https://snap.stanford.edu/data/wikispeedia.html) supplies both the paths and a directed link graph. A successful path supplies its own destination and its own prediction targets. For an unfinished trip we use the intended destination recorded separately. The graph lets us check progress independently of what the person clicked.

A first click earns credit if **any** shortest route to the goal starts with that link. Losing the shortest route on the first click can still leave a finish within one extra click. The players could go back. We score a forward-only policy. In the later [test on scientific papers](#following-references), each legal step follows a citation from a paper to one it cites.

[West, Pineau and Precup](https://ijcai.org/proceedings/2009/267) used the game to study semantic distance. [West and Leskovec](https://cs.stanford.edu/people/jure/pubs/wayfinding-www12.pdf) studied human wayfinding and [compared navigation algorithms](https://dlab.epfl.ch/people/west/pub/West-Leskovec_ICWSM-12.pdf), including outdegree and article similarity. [Zaheer and colleagues](https://proceedings.neurips.cc/paper_files/paper/2022/hash/0a245311a23460d1846043d4156445d6-Abstract-Conference.html) learned navigation from random walks on a different Wikipedia graph. Here we ask which recorded relationships make a difference under a specified deadline and which checks substitute for them.

## The first click and the rest of the trip

On the [training records](NAVIGATION_RESULTS.md#first-clicks), suppose we knew exactly which link the person took. On completed journeys needing at least three clicks, that answer rules out a shortest route 44.1% of the time. Allow one extra click and the conflict falls to 1.9%.

There is a catch. Even a uniform random click keeps the looser deadline within reach 93.9% of the time. All three figures grant the traveler a perfect continuation. We need to watch the learner make the rest of the decisions.

Start with a simple forecast from page IDs. Prefer links often clicked on this page. Give a link more weight if people clicked it elsewhere when headed toward this destination. This uses a record of the goal and an observed action. It never asks a human to label a click good or bad. We picked weights on validation click loss, then used the rule greedily. In the control, shuffle the goals among clicks made on the same page. That preserves all destinations sought from the page, every click and every page count. It can preserve some topical signal.

On [unseen missions](NAVIGATION_RESULTS.md#destination-pairing), keeping the pairing helped predict people and get to the destination. The paired rule finished 16.1% within one extra click. Shuffling averaged 4.9%. Choosing the link whose article had the most outgoing links finished 6.7%. The last rule made a shortest-path opening more often than either learned rule.

## What a check replaces

Suppose, before committing, we can check whether any candidate page links right to the destination. Once we find one, we know how to finish. Until then we take exactly the steps we would have taken anyway.

This gives an exact way to split the result. Follow the ordinary guide once. Count the missions where it comes within reach in time, excluding routes through already visited articles. Then count how often it finishes those opportunities on its own. A direct finish always counts. The probability of completing a trip is the product of those two rates.

* The outdegree guide came within reach on 57.1% of missions and converted 11.8% of those opportunities.
* The paired guide came within reach on 49.1% and converted 32.8%.

With the check, the first guide wins. It also visits busier pages. The [recorded work](NAVIGATION_RESULTS.md#destination-pairing) includes roughly twice as many adjacency tests for that guide on the full evaluation horizon.

## What to look up

The [reversal replicated on fresh missions](NAVIGATION_RESULTS.md#two-checks). Now grant just two checks on alternative links. With one extra click allowed, there are only two moments when a two-click finish can change the outcome. Earlier would contradict the shortest distance. Later would miss the deadline. Use one check at each moment. If it fails, continue as before.

With the outdegree guide fixed, checking the most connected alternative finished 8.7% of missions. Subject overlap reached 14.6%, paired clicks 20.3%, article similarity 36.4% and searching candidate bodies for words in the destination title 43.1%. Removing the words of **both** titles from article similarity left 33.6%. These are different ways of ranking a link to check. A title can name exactly what we need to find. The same words can also survive as aliases and related terms.

A plausible combination failed. Following outdegree and checking where people went finished 642 missions. Using the paired model for both jobs finished 670. The observed difference is uncertain. A method that finds more opportunities with exhaustive checks may need many tries to identify the winning link.

## How early did the destination help?

The record itself gives away some final connections. If the next recorded article after a click was the destination and the edge exists, count the click as a witness to that link. We held the page preferences and frequency denominators fixed and changed which goal pairings could add a positive score.

On [constructed journeys](NAVIGATION_RESULTS.md#final-links), those witnesses alone preserved 51.2% of the improvement over a page-only guide. The parts interact. We cannot assign the other 48.8% to earlier decisions. When a two-click check was available, removing every positive association for a direct link preserved every finish outcome. Either a two-click finish is available, or none of those associations can affect the ranking.

Even after that removal, the goal pairing improved completion over the within-page shuffle. It could help from three clicks away. To find out whether it helped earlier, we scored openings separately on journeys of at least four clicks. The difference from shuffling was close to zero. The longest journeys exposed a problem with the test. At five or more clicks the page-only guide already found an optimal opening in 2,764 of 2,817 cases. A long route can begin with an obvious choice.

## When two destinations demand different actions

Hold the starting page fixed and pick two destinations at the same distance. Match their frequency in training. Insist that **no opening works for both goals** on a shortest path. On [one half of the starting pages](NAVIGATION_RESULTS.md#opposed-goals), 5.2% of otherwise matched distant pairs have this property. Nearly every starting page has at least one such pair. These are two different ways to sample a task.

Offer the learner one good move for each destination. Ask it to match them. A link's popularity helps equally with both assignments and cancels. Then take the offered moves away and ask it to choose directly from the page. The difficulty of finding the candidates now counts.

* Using the goal pairing instead of shuffled goals raised matching by 2.19 percentage points. It raised individual optimal openings by 1.54 points, short of the registered two-point margin. The count rule tied on 80.2% of offered assignments.
* Comparing the **links editors put in each article** matched at 71.2%. Comparing article words after masking both titles matched at 69.2%. The order reversed on unaided individual choices. The link rule narrowly missed the required improvement over outdegree there.
* Of 2,271 distant pairs, 2,264 were exactly four clicks away. The test establishes a need to use the goal. It gives little evidence about longer horizons.

A system may know which of two good candidates fits the request and still struggle to produce either candidate. That distinction was hidden by the easier openings and the average finish rate.

## A learner that sees only article identities

We trained the [same small model](NAVIGATION_RESULTS.md#learning-from-pairs) on two kinds of pairs. In the first, take a page a player clicked and the destination they eventually reached. In the second, take a page and another article an editor linked from it. In each case the learner distinguishes an observed partner from alternatives drawn at the observed article frequencies. No shortest paths enter training. Each article has one vector for appearing first and another for appearing second.

We set the main score before training. Compare the vectors of two articles in their first role. If candidates and goals occur with similar partners, they may be related even if we never saw them together.

With five matched seeds, link vectors beat click vectors by 17.83 percentage points on matching and 5.02 on individual choices. Both gains held in every run. Comparing shared links directly was competitive on matching and beat learned link similarity by 6.35 points on individual choices. Comparing the two different vector roles, as in the training loss, changed the result for clicks. It raised matching from 54.1% to 63.8% while lowering individual choice accuracy.

Here the same number of inputs bought very different coverage. In a typical sample of 119,808 observations, clicks supplied about 68,700 distinct pairs. Every sampled link was unique. The click model encountered 3,101 different articles in the first role. The link model encountered 4,587. We need to distinguish what a learner can do with a source as found from what it can extract when both sources cover the same articles.

## Equal article frequencies

We found the [largest pair of collections](NAVIGATION_RESULTS.md#equal-article-frequencies) with no duplicates and exactly equal counts for every article in each role. To see how, draw each article twice, once on the left and once on the right. Draw a click observation from left to right and an editorial observation in the reverse direction. Select as many arrows as possible while balancing incoming and outgoing arrows at each vertex. The balance equations say exactly what we wanted. The [solver and certificate](../phase1_pilot/scripts/navigation/circulation.py) found 32,429 pairs per source, of which 6,003 are common.

On 2,290 new cases, none of the current page's candidate links had been observed with either destination in the click data. Matching the article frequencies left a 2.29-point lead for links on offered moves and 1.08 points on individual decisions. Every training seed favored links, although both differences cleared the registered margins by little. Only the link model cleared both margins against the shared shuffle.

Simply drawing the same number of observations at random instead produced a reversal. Link vectors won on offered moves and **lost by 9.72 points** on individual choices. Matching changed which examples entered training. This alone cannot tell us how much of the difference came from repetitions, article coverage or the particular partners an article retained.

## Who made the decision?

If the destination article never occurred in the first role, its vector was zero. Every candidate received the same score. We had instructed both learners to break ties by picking the article with the most outgoing links. The rule was identical, but it chose for the click model on 74.8% of decisions and for the link model on 6.3%.

We [reconstructed all 25 fits](NAVIGATION_RESULTS.md#how-ties-change-action-choices). The input hashes, training losses and original scores agreed exactly. We then changed only the order for tied candidates. Imagine drawing one random order for each page and keeping that order for both destinations. We calculated the exact average over orders. The apparent advantage of 9.72 points for click vectors became a 0.93-point disadvantage. **The entire swing came from destinations without a vector.** After matching the article frequencies, changing the tie rule left the gap between the two learners intact.

Busy pages really were useful. We gave them a bonus on every choice, selecting its size on separate starting pages. For the matched link vectors, optimal individual choices rose from 26.7% to 35.9%. A policy using only outdegree already scored 35.6%. Worse, the fraction getting both goals right fell from 3.9% to 0.6%. Using the full outgoing lists and scoring their overlap gave a different result. Adding the bonus raised individual accuracy from 39.2% to 44.2% and improved the fraction solving both.

In every case, the scores on offered moves stayed fixed. To see why, try adding ten points to one of two offered moves. Both possible assignments collect that bonus. On an open page the bonus can change which move wins for either goal. The [same distinction applies to a reader given drafts to compare](../00-unified-framework.md#when-does-a-decision-actually-require-the-goal).

## What a detour gives away

The first study counted clicks that made a shortest route impossible. What would we throw away by discarding them?

[West and Leskovec](https://cs.stanford.edu/people/jure/pubs/wayfinding-www12.pdf) predicted a player's target from a path prefix. In one test they supplied an alternative target at the same remaining distance. We can go further by taking two actual trips that started on the same page, toward two equally distant goals. Show the first clicks and the goals in separate random orders. Can we recover who was going where?

Consider only pairs in which the players chose different links. Each choice has to give up a shortest route to **both** goals. It must also leave exactly the same remaining distance to either one. No advantage in shortest-path progress can reveal the pairing. Any preference for popular pages cancels too.

[Comparing the words in the articles](NAVIGATION_RESULTS.md#destinations-revealed-by-detours) after removing the words of both titles recovered the pairing 59.5% of the time at distances of four or more. Chance is 50%. Across distances of three or more, even when **neither trip finished**, it recovered 64.7%. We averaged each starting page equally. Most eligible pairs were three steps out. Just seven starts supplied such a pair at five or more steps.

This separates two learning targets. A shortest-path score treats the two actions as equally bad. A predictor of the recorded destination can still use which action the player took. A player might simply have recognized a related topic. This observation alone cannot tell us how far ahead the player thought, or whether learning from such examples will help a policy finish a trip.

## Training only on unfinished detours

We split word overlap into four parts according to how many articles contain each word. The learner could give a different weight to each part. It saw two detours and their two destinations. Its task was to assign a high probability to the pairing the players had actually made. The graph and completion record determined which examples we showed it. The examples supplied their own pairings.

On [different starting pages](NAVIGATION_RESULTS.md#learning-from-unfinished-trips) it recovered the right assignment 65.0% of the time. Its probability estimates saved 0.075 nats per pairing compared with a fair guess. But a learner allowed to adjust just one number, multiplying all word scores by the same positive factor, saved almost as much. **A better probability estimate can leave every decision unchanged.**

We then asked the learner to navigate. For this test we excluded training starts and training destinations in their respective roles. The other articles, vocabulary and graph were still familiar. Of 11,296 missions the fitted rule finished 47.4% within one extra click. It beat the mean of 24 fits with scrambled assignments by 34.72 points. Some scrambled fits reversed the entire ranking. The simple rule of adding the four parts equally, without fitting anything, finished **49.7%**.

The fitted rule actually found more shortest openings than plain overlap. When we used the fitted rule for just the first click and gave both policies the same continuation, the difference in finishes was small and uncertain. Using the fitted rule throughout rescued 569 trips and spoiled 830. The counts explain why the apparent gain against shuffled training is poor evidence for changing the policy.

## Where the loss occurred

We [exchanged the two rules](NAVIGATION_RESULTS.md#switching-guides-and-checking-disagreements) when three clicks remained. This is the earliest moment a two-click finish can be possible with our deadline. Averaging over both orders of replacement, the late decisions accounted for a loss of 2.33 points. The early decisions gained 0.02 points, with considerable uncertainty about the sign. When allowed to check every possible two-click finish, the two guides reached nearly the same fraction of destinations.

There is a cheaper question. When the two guides first disagree with two or three clicks left, spend one check. Should we look up the other guide's favorite or our own second choice?

For the fitted guide, checking the plain alternative rescued 339 trips, compared with 251 for its own second choice. For the plain guide, checking the fitted alternative rescued 121 trips, compared with 139 for its own second choice. Within each comparison, the checks happen on identical pages and missions. Choosing when to check still costs two rankings.

We also set aside every destination absent from the human attempts. Only 88 offered enough reachable starts. We required 100. That comparison remains inconclusive. Collecting more starts per destination cannot fill this gap.

## Following references

Imagine a reader who has a recent paper and wants to find an earlier one by following citations. We froze the weights from the unfinished encyclopedia trips and [tested them on two other collections](NAVIGATION_RESULTS.md#following-references-between-papers). The [LINQS versions of Cora and CiteSeer](https://linqs.org/datasets/) tell us which words are present in each document, after [stemming and filtering](https://eliassi.org/papers/sen-aimag-fall08.pdf). We ignored the paper topics supplied as class labels. Every start had at least two references to choose from. We followed references in the direction a reader would, from the citing paper to the cited paper.

On Cora, **the ordering reversed**. Following the paper with the most references in the collection finished 24.1% of journeys. Plain word overlap finished 15.3% and the fitted rule 15.1%. The outdegree advantage held across five tie orders. Plain overlap still beat the fixed order alone. The penalty for using fitted scores near the end did not reproduce. Only 11 CiteSeer destinations had enough eligible starting papers for the primary comparison. All four predictions missed on Cora and were inconclusive on CiteSeer.

One failure taught us something about designing a check. On Cora the plain guide disagreed with the fitted guide at a useful moment on 138 journeys. But on 128 of those, the fitted guide proposed the very link that plain overlap already ranked second. That left just ten journeys where the two checks could differ. Even winning all ten would have bought only 0.28 points across 3,552 missions. Our required half-point improvement was impossible. Counting the cases that trigger a check overstates how often we can learn anything by changing it.

## What this changes

The archive can teach several things. The author of a record decides what to preserve. The learner's task determines which of those relationships matter. The user's objective decides whether acting on them was a good idea.

Consider the [field notebook](../README.md). From the decision to carry equipment in October, a reader might infer a spring expedition. Deciding **when to move equipment next year** needs a forecast of access and a cost for delays. A learner could improve at inferring the author's goal and still recommend the wrong departure date. The navigation tests let us measure both directions of this distinction on real choices.

For the next observational archive, preserve the attempted action, the intended outcome, the options that were open and the eventual result separately. Keep the unsuccessful attempts. Ask what a model can infer about the goal, then measure whether its decisions improve with the same resources. Include the simple rule already built into the representation and the fallback used when the record is silent.

These tests do not rank media by training value per byte or compute. The archive is selected, and the graphs restrict what counts as progress. Shortest paths are a scoring convention. The pairing tests offer the two possible goals. People can act on topical associations without planning a route, and the longer journeys gave us few informative controls. The citation test changes the graph, vocabulary, article representation and sampling procedure together. None of these comparisons establishes how far ahead the players thought. The project’s broader hypotheses remain [open](QUESTIONS.md).

## How to check the work

The [numerical appendix](NAVIGATION_RESULTS.md) links the protocol, immutable code revision and aggregate JSON for each study. The [evidence ledger](evidence.jsonl) pins the artifacts and individual checks. All interpretations await independent review. The separate implementations check arithmetic and reproducibility.

Run these from the repository root in a clone with history. The ledger audit and regeneration of the appendix use only tracked files.

~~~bash
python3 phase1_pilot/scripts/mine_research.py audit
python3 phase1_pilot/scripts/log_experiment.py --render-navigation --dry-run | diff - research/NAVIGATION_RESULTS.md
cd phase1_pilot
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv run --with scipy==1.18.1 --with ortools==9.15.6755 pytest -v tests/test_navigation*.py
uv run python -m scripts.navigation.bundle fetch --text
uv run python -m scripts.navigation.verify
uv run --with scipy==1.18.1 python -m scripts.navigation.detours
~~~

The first verification reconstructs the earlier reachability counts and click policies. The second independently enumerates the detour pairs and recomputes word similarities. The scripts read only the named members of the pinned archives. Public inputs stay under the ignored `phase1_pilot/runs/navigation` directory. No individual paths, player identifiers, article text or model checkpoints are included in Git.

For a full rerun, use a fresh worktree at the **code** commit listed in that study's execution record. Follow the commands and environment there. Writers refuse to replace an existing result. The two citation archives use `uv run --with scipy==1.18.1 python -m scripts.navigation.papers fetch` from `phase1_pilot`. The [EXP-075 record](prereg/EXP-075.md#6-execution) includes the verified download procedure used when the host omitted a certificate. Additional source files live in [scripts/navigation](../phase1_pilot/scripts/navigation/) and the summary renderer runs through [log_experiment.py](../phase1_pilot/scripts/log_experiment.py).
