# Navigation evidence

Generated with the navigation option of [log_experiment.py](../phase1_pilot/scripts/log_experiment.py). Each section links to its protocol and raw counts. See [the research note](NAVIGATION.md) for interpretation. EXP-064 through EXP-074 share one [Wikispeedia graph](https://snap.stanford.edu/data/wikispeedia.html). EXP-075 transfers fixed word weights to two [citation archives](https://linqs.org/datasets/).

A mission is a start article and a goal article. A shortest route may have several valid openings. Every one receives credit. +1 and +2 allow extra clicks beyond the shortest route. Brackets give paired 95% percentile intervals. The journey studies resample whole destinations. The opposed-goal studies resample starting pages, holding the learners and sampled goal pairs fixed. Each interval describes variation within one graph.

## First clicks

[EXP-064](prereg/EXP-064.md) · [Metrics](../phase1_pilot/results/exp064_navigation.json) · Code `79589b4b22` · 4.90 s on CPU

Each percentage is the fraction of first choices that already put a finish out of reach, even with perfect play afterward. The budgets add zero, one or two clicks to the shortest route. Training records only. Equal mission averages the records within each start–goal pair first. Uniform draws a legal link at random, weighted by the same records.

| Status · distance | Records | Missions | Shortest | Equal mission | +1 | Uniform +1 | +2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Finished · 2 | 9,145 | 5,889 | 63.2% | 56.7% | 10.2% | 32.1% | 0.1% |
| Finished · 3+ | 27,164 | 13,732 | 44.1% | 37.7% | 1.9% | 6.1% | 0.0% |
| Unfinished · 2 | 1,423 | 1,185 | 91.3% | 90.4% | 28.8% | 41.0% | 0.9% |
| Unfinished · 3+ | 13,007 | 8,771 | 60.0% | 53.2% | 4.8% | 8.4% | 0.0% |

Among 17,971 observations on 4,539 repeated, completed missions at distance three or more, the best fixed choice per mission would match 9,077 clicks in sample. Requiring a shortest route reduces this to 6,505.

## Destination pairing

[EXP-065](prereg/EXP-065.md) · [Metrics](../phase1_pilot/results/exp065_pairing.json) · Code `1ef00fd8ac` · 13.74 s on CPU

The training split supplied 120,243 decisions. Fold 0 includes 3,277 distinct missions at distance three or more. Forecasts use only the 2,046 with valid completed first choices. Average within each mission first. Loss is in nats. Outdegree ranks options with no calibrated probability scale. Shuffle averages five within-page permutations throughout.

| Guide | Loss | Click match | Optimal first | Shortest | +1 | +2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Page only | 2.786 | 17.8% | 45.6% | 1.7% | 3.3% | 5.0% |
| Within-page shuffle | 2.758 | 19.1% | 47.8% | 2.4% | 4.9% | 7.2% |
| Paired clicks | 2.699 | 21.5% | 49.4% | 7.5% | 16.1% | 23.9% |
| Outdegree | — | 22.3% | 64.1% | 4.0% | 6.7% | 7.4% |

With a two-click lookup, the same guides can always finish when an unvisited intermediary links directly to the goal and time permits. Conversion divides the unaided +1 finish rate by the +1 rate with lookup. For shuffles this divides the two averages.

| Guide | Shortest | +1 | +2 | Conversion without help |
| --- | ---: | ---: | ---: | ---: |
| Page only | 29.4% | 42.4% | 49.2% | 7.8% |
| Within-page shuffle | 31.8% | 45.3% | 52.7% | 10.8% |
| Paired clicks | 34.1% | 49.1% | 58.3% | 32.8% |
| Outdegree | 45.4% | 57.1% | 59.9% | 11.8% |

Paired clicks against each comparator. Positive differences favor the paired rule. Loss reduction is in nats. Completion differences are in percentage points.

| Comparator | Loss reduction | +1 | +1 with lookup |
| --- | ---: | ---: | ---: |
| Page only | +0.087 [+0.073, +0.103] | +12.79 [+11.47, +14.09] | +6.71 [+5.49, +7.87] |
| Within-page shuffle | +0.059 [+0.046, +0.073] | +11.22 [+10.03, +12.43] | +3.87 [+2.82, +4.92] |

Switch the goal on 2,253 constructed pairs of tasks, keeping the start, distance and training frequency band. The two sets of optimal first moves are disjoint.

| Guide | Changed move | Both optimal |
| --- | ---: | ---: |
| Page only | 0.0 | 0.0 |
| Within-page shuffle | 789.8 | 47.2 |
| Paired clicks | 681.0 | 75.0 |
| Outdegree | 0.0 | 0.0 |

Mean work per mission for the full +2 rollout. An adjacency test asks whether a candidate links to the destination. Both policies include a forced finish if the goal is visible.

| Guide | Calls | Links ranked | Calls with lookup | Links ranked with lookup | Adjacency tests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Page only | 5.3 | 436.1 | 4.6 | 254.0 | 326.4 |
| Within-page shuffle | 5.3 | 432.2 | 4.6 | 245.5 | 322.0 |
| Paired clicks | 5.1 | 396.2 | 4.5 | 226.1 | 306.1 |
| Outdegree | 5.2 | 963.7 | 4.3 | 487.0 | 619.5 |

## Two checks

[EXP-066](prereg/EXP-066.md) · [Metrics](../phase1_pilot/results/exp066_probes.json) · Code `e455389162` · 36.27 s on CPU

Fold 1 contains 3,166 missions. Each allows one extra click. The unassisted guide chooses a link and follows it. Exhaustive lookup finds any legal two-click finish. The last column gives the mean number of candidates scored along the ordinary route.

| Guide | Unaided | Rate | Exhaustive | Rate | Ranked links |
| --- | ---: | ---: | ---: | ---: | ---: |
| Outdegree | 216 | 6.8% | 1856 | 58.6% | 766.3 |
| Paired clicks | 516 | 16.3% | 1550 | 49.0% | 333.1 |

Reserve one alternative check with three clicks left and one with two left. The first two columns are finish rates. The remaining columns use the outdegree guide. Recovery is the share of possible extra finishes obtained. Probes is actual mean usage. New goal covers 211 missions with no destination events in training.

| Probe choice | Outdegree guide | Paired guide | Recovery | Probes | New goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform alternative | 7.8% | 17.4% | 1.8% | 1.95 | 0.3% |
| Outdegree | 8.7% | 19.6% | 3.6% | 1.94 | 0.9% |
| Page only | 8.7% | 17.2% | 3.7% | 1.95 | 0.0% |
| Within-page shuffle | 10.3% | 17.8% | 6.6% | 1.94 | 0.0% |
| Paired clicks | 20.3% | 21.2% | 26.0% | 1.88 | 0.0% |
| Subject overlap | 14.6% | 23.2% | 15.0% | 1.90 | 2.8% |
| Both titles masked | 33.6% | 32.9% | 51.8% | 1.78 | 8.1% |
| Body similarity | 36.4% | 34.5% | 57.1% | 1.76 | 10.0% |
| Goal title in body | 43.1% | 40.4% | 70.1% | 1.69 | 19.4% |

Article lookup indexed 14,246,852 body tokens from 4,604 articles. The subject index has 5,204 assignments. These comparisons fix check capacity, while data access and preprocessing costs vary.

Paired differences in points for the outdegree guide, except the final row comparing guides with the paired probe rule fixed.

| Comparison | Finish difference |
| --- | ---: |
| Paired clicks minus shuffled | +10.01 [+8.67, +11.31] |
| Subject overlap minus degree | +5.91 [+4.79, +7.01] |
| Masked similarity minus degree | +24.95 [+23.01, +26.89] |
| Body similarity minus degree | +27.70 [+25.69, +29.65] |
| Goal title minus body similarity | +6.73 [+4.79, +8.63] |
| Outdegree guide minus paired guide | -0.88 [-2.71, +0.89] |

## Final links

[EXP-067](prereg/EXP-067.md) · [Metrics](../phase1_pilot/results/exp067_last_link.json) · Code `60f8dbe306` · 36.18 s on CPU

9,430 new start–goal combinations for 3,307 goals. Of 120,243 events, 23,055 were followed by the goal via a real link. The other 97,188 include 5,088 with a direct edge available. Each ablation holds the page scores and denominators fixed. The first two rates are finishes within one extra click. The last three score only the opening move.

| Evidence | Finishes | Rate | With lookup | Optimal at 3 | At 4 | At 5+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Page only | 312.0 | 3.3% | 44.3% | 37.2% | 84.7% | 98.1% |
| Final link witnessed | 973.0 | 10.3% | 44.3% | 37.2% | 84.7% | 98.1% |
| Other events | 675.0 | 7.2% | 52.6% | 45.4% | 85.6% | 98.1% |
| No direct edge | 336.0 | 3.6% | 52.6% | 45.4% | 85.6% | 98.1% |
| All pairings | 1,604.0 | 17.0% | 52.6% | 45.4% | 85.6% | 98.1% |
| Within-page shuffle | 504.0 | 5.3% | 47.2% | 41.0% | 85.7% | 98.2% |
| Outdegree | 1,117.0 | 11.8% | 64.8% | 55.5% | 92.7% | 99.4% |

Final-link witnesses alone retain 51.2% of the improvement over page counts. The interaction is +2.84 [+2.20, +3.51] points. Gains from adding the two sets separately need not sum to the gain from combining them.

First choices on 6,123 missions four or more clicks away. Counts of gains and losses compare the full model with page counts on the same cases.

| Distance | Missions | Moves changed | Optimal gained | Optimal lost | Page only optimal |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three | 3307 | 732 | 312 | 41 | 1230 |
| Four | 3306 | 240 | 51 | 20 | 2800 |
| Five or more | 2817 | 22 | 2 | 2 | 2764 |

| Full pairing minus | Unaided | With lookup | Optimal opening at 4+ |
| --- | ---: | ---: | ---: |
| Page only | +13.70 [+12.94, +14.48] | +8.24 [+7.51, +8.94] | +0.51 [+0.23, +0.79] |
| Within-page shuffle | +11.66 [+10.96, +12.44] | +5.36 [+4.72, +6.00] | -0.07 [-0.31, +0.19] |

## Opposed goals

[EXP-068](prereg/EXP-068.md) · [Metrics](../phase1_pilot/results/exp068_openings.json) · Code `464b1fdc71` · 90.28 s on CPU

Each pair shares a start, distance and training frequency band. Disjoint means no opening is optimal for both destinations. Draw one disjoint pair per qualifying start per panel. The last column gives the fraction of matched pairs that qualify.

| Distance | Starts | With matches | With conflicts | Matched pairs | Disjoint pairs | Share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Three | 2293 | 2282 | 2271 | 942,964,338 | 245,458,264 | 26.0% |
| Four or more | 2293 | 2282 | 2271 | 173,289,562 | 8,959,442 | 5.2% |

The primary panel has 2,271 starts, 772 distinct goals and 2,264 pairs at exactly four clicks. Matching assigns two supplied optimal moves to two goals, giving half credit on ties. Single and Both rank every outgoing link, giving credit per goal or requiring two optimal choices. Changed counts different first moves. Only the last column concerns shorter routes.

| Rule | Matching | Tied | Single | Both | Changed | Matching at 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Page only | 50.0% | 100.0% | 25.5% | 0.0% | 0.0% | 50.0% |
| Outdegree | 50.0% | 100.0% | 37.3% | 0.0% | 0.0% | 50.0% |
| Paired clicks | 55.0% | 80.2% | 29.7% | 3.0% | 23.3% | 57.9% |
| Within-page shuffle | 52.8% | 76.3% | 28.2% | 2.4% | 33.0% | 53.5% |
| Subject overlap | 51.7% | 95.5% | 38.8% | 2.6% | 13.5% | 54.0% |
| Goal title in body | 56.7% | 39.5% | 32.2% | 5.7% | 73.3% | 61.3% |
| Body similarity | 69.5% | 0.0% | 41.4% | 14.8% | 83.8% | 76.5% |
| Both titles masked | 69.2% | 0.0% | 41.1% | 14.5% | 83.4% | 75.7% |
| Common links | 71.2% | 7.9% | 39.1% | 13.9% | 88.3% | 80.8% |

Paired differences in points on distant pairs. Here brackets resample starts. They describe variability conditional on the sampled goals.

| Comparison | Matching | Single | Both |
| --- | ---: | ---: | ---: |
| Paired clicks minus shuffle | +2.19 [+1.52, +2.89] | +1.54 [+0.92, +2.22] | +0.64 [+0.02, +1.32] |
| Masked similarity minus paired clicks | +14.17 [+12.70, +15.56] | +11.34 [+9.71, +12.88] | +11.49 [+9.91, +13.12] |
| Common links minus degree | +21.19 [+19.87, +22.47] | +1.85 [+0.26, +3.48] | +13.87 [+12.51, +15.28] |
| Common links minus masked similarity | +2.00 [+0.41, +3.67] | -1.96 [-3.72, -0.18] | -0.62 [-2.51, +1.28] |

## Learning from pairs

[EXP-069](prereg/EXP-069.md) · [Metrics](../phase1_pilot/results/exp069_embeddings.json) · Code `a93eb450b3` · 99.04 s on CPU

Each of 5 seeds per condition used 119,808 positive observations, 8 negative examples per positive, 10 epochs and 2,340 Adam updates. The 294,656 parameters encode articles in two roles. Each 32-dimensional dot product takes 63 scalar operations after optional normalization. Loss sums the binary logistic losses per positive. Counts and losses below average over seeds.

| Source | Distinct pairs | Source articles | Context articles | First loss | Last loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clicks | 68,687.2 | 3,101.0 | 3,307.0 | 3.599 | 1.604 |
| Clicks shuffled within page | 88,068.0 | 3,101.0 | 3,307.0 | 3.726 | 2.228 |
| Clicks shuffled globally | 98,604.4 | 3,101.0 | 3,307.0 | 3.805 | 2.582 |
| Links | 119,808.0 | 4,587.0 | 4,134.6 | 4.138 | 1.567 |
| Links shuffled globally | 116,037.2 | 4,587.0 | 4,134.6 | 4.149 | 2.307 |

Distant pairs on the reserved 2,291 starts. Cosine compares source vectors. Logit pairs a candidate source vector with the goal context vector. The last three rows give reference scores for these same tasks and involve no embedding readout.

| Source | Cosine match | Single | Both | Logit match | Single | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Clicks | 54.1% | 28.9% | 4.3% | 63.8% | 26.3% | 6.7% |
| Clicks shuffled within page | 52.3% | 28.6% | 3.6% | 57.8% | 22.1% | 4.7% |
| Clicks shuffled globally | 49.9% | 27.7% | 3.3% | 50.3% | 17.0% | 2.4% |
| Links | 71.9% | 34.0% | 11.0% | 70.2% | 38.0% | 12.8% |
| Links shuffled globally | 50.1% | 20.2% | 3.6% | 50.5% | 20.8% | 3.7% |
| Outdegree | 50.0% | 36.8% | 0.0% | — | — | — |
| Click counts | 54.1% | 29.4% | 2.9% | — | — | — |
| Link overlap | 71.7% | 40.3% | 14.4% | — | — | — |

Mean paired differences in points with intervals resampling starts. Positive seeds counts the seeds with a positive difference on matching and on individual optimal moves, in that order.

| Cosine comparison | Matching | Single | Positive seeds |
| --- | ---: | ---: | ---: |
| Clicks minus local shuffle | +1.76 [+0.85, +2.64] | +0.37 [-0.21, +0.93] | 5 / 4 |
| Clicks minus global shuffle | +4.19 [+3.20, +5.17] | +1.24 [+0.60, +1.87] | 5 / 5 |
| Clicks minus count rule | -0.04 [-1.11, +0.97] | -0.42 [-1.79, +1.00] | 2 / 1 |
| Links minus global shuffle | +21.86 [+20.78, +22.99] | +13.80 [+12.80, +14.78] | 5 / 5 |
| Links minus clicks | +17.83 [+16.66, +19.00] | +5.02 [+3.80, +6.26] | 5 / 5 |
| Links minus link overlap | +0.22 [-0.92, +1.39] | -6.35 [-7.59, -5.04] | 3 / 0 |

## Equal article frequencies

[EXP-070](prereg/EXP-070.md) · [Metrics](../phase1_pilot/results/exp070_margins.json) · Code `a7a1abed2b` · 111.90 s on CPU

The maximum selection retained 32,429 unique pairs per source. Of these, 6,003 were present in both selections. The two corpora have identical role counts for 3,068 source articles and 3,300 contexts. The simple random samples have the same size but can differ in repetition and coverage.

2,290 fresh pairs of opposed goals on odd starts. No outgoing candidate had appeared with either goal in the click training records. Both goals were represented in both roles in 531 tasks. The primary panel keeps all tasks. The last four rows are direct references. Tied refers to offered matching, a different event from a tie at the top of a page.

| Source | Cosine match | Tied | Single | Both | Logit match | Single |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sampled clicks | 51.6% | 56.7% | 31.3% | 2.6% | 56.2% | 17.9% |
| Sampled links | 57.1% | 0.3% | 21.6% | 4.4% | 53.2% | 26.3% |
| Matched clicks | 50.7% | 27.4% | 25.6% | 3.2% | 50.6% | 15.6% |
| Matched links | 53.0% | 27.4% | 26.7% | 3.9% | 56.0% | 17.7% |
| Shared shuffle | 50.4% | 27.4% | 25.2% | 3.0% | 50.6% | 16.9% |
| Outdegree | 50.0% | 100.0% | 35.6% | 0.0% | — | — |
| All links, overlap | 70.1% | 10.1% | 39.2% | 14.1% | — | — |
| Matched clicks, overlap | 50.3% | 96.0% | 34.7% | 0.8% | — | — |
| Matched links, overlap | 50.2% | 98.9% | 35.4% | 0.3% | — | — |

Paired differences in points on the primary readout. Intervals resample starts.

| Comparison | Matching | Single | Both |
| --- | ---: | ---: | ---: |
| Sampled links minus clicks | +5.51 [+4.69, +6.30] | -9.72 [-10.73, -8.70] | +1.77 [+1.23, +2.31] |
| Matched links minus clicks | +2.29 [+1.51, +3.07] | +1.08 [+0.58, +1.60] | +0.71 [+0.24, +1.17] |
| Matched links minus shuffle | +2.65 [+1.94, +3.38] | +1.47 [+1.01, +1.95] | +0.94 [+0.52, +1.38] |
| Matched clicks minus shuffle | +0.36 [-0.38, +1.11] | +0.39 [-0.07, +0.88] | +0.24 [-0.17, +0.65] |

## How ties change action choices

[EXP-071](prereg/EXP-071.md) · [Metrics](../phase1_pilot/results/exp071_fallback.json) · Code `ea0e22c5f0` · 184.57 s on CPU

Replay of 25 fits on the same 2,290 pairs as EXP-070. Maximum absolute discrepancies were 0 for training losses and 0 for scores. Top tie counts goals with multiple leading candidates. Missing counts goals with no source vector. The last row uses the graph directly.

The three individual-choice rates use outdegree for exact ties, a random order shared across goals for exact ties, or an additive preference for outdegree on all choices. We selected the strength of that preference on 2,271 other starts. All three rules give identical matching scores.

| Rule | Top tie | Missing | Original | Random | Additive | Match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sampled clicks | 74.8% | 74.8% | 31.3% | 19.7% | 35.7% | 51.6% |
| Sampled links | 6.3% | 6.3% | 21.6% | 20.7% | 36.4% | 57.1% |
| Matched clicks | 52.1% | 52.1% | 25.6% | 18.5% | 35.7% | 50.7% |
| Matched links | 52.1% | 52.1% | 26.7% | 19.6% | 35.9% | 53.0% |
| Shared shuffle | 52.1% | 52.1% | 25.2% | 18.1% | 35.6% | 50.4% |
| Full link overlap | 12.3% | 0.0% | 39.2% | 38.1% | 44.2% | 70.1% |

Click minus link vectors on individual choices, in percentage points. The first two rows use equal sample sizes. The last two also match article frequencies.

| Samples | Tie break | Single | Both |
| --- | ---: | ---: | ---: |
| Sampled | Degree | +9.72 [+8.69, +10.72] | -1.77 [-2.31, -1.24] |
| Sampled | Random | -0.93 [-1.53, -0.35] | -2.19 [-2.58, -1.80] |
| Matched | Degree | -1.08 [-1.61, -0.59] | -0.71 [-1.16, -0.26] |
| Matched | Random | -1.08 [-1.61, -0.59] | -0.42 [-0.73, -0.12] |

On the sampled sets, the change from degree to a random tie break removes 10.66 points from the signed click advantage. Decisions with a missing goal vector account for 10.66 points of that change.

Adding a shared preference for connected pages. The first two columns give changes in individual choice rates in points. Both requires two optimal openings. Gains and losses count starts on which the fraction of fits solving both increased or decreased from the original rule.

| Rule | Vs original | Vs degree | Both original | Both additive | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sampled clicks | +4.41 [+3.90, +4.98] | +0.12 [-0.05, +0.29] | 2.6% | 0.5% | 28 | 190 |
| Sampled links | +14.83 [+13.93, +15.69] | +0.81 [+0.35, +1.28] | 4.4% | 3.4% | 214 | 321 |
| Matched clicks | +10.13 [+9.28, +11.03] | +0.15 [-0.04, +0.35] | 3.2% | 0.3% | 15 | 213 |
| Matched links | +9.23 [+8.37, +10.14] | +0.33 [+0.10, +0.59] | 3.9% | 0.6% | 34 | 259 |
| Shared shuffle | +10.42 [+9.55, +11.31] | +0.05 [-0.13, +0.23] | 3.0% | 0.4% | 23 | 221 |
| Full link overlap | +5.04 [+3.97, +6.20] | +8.67 [+7.29, +10.04] | 14.1% | 15.8% | 129 | 91 |

## Destinations revealed by detours

[EXP-072](prereg/EXP-072.md) · [Metrics](../phase1_pilot/results/exp072_intent.json) · Code `d82088bd19` · 28.68 s on CPU

54,509 attempts with legal first clicks at distances of three or more. Pair actual observations from one start to different goals at equal distance. Each mission pair has equal total weight before restricting to a subset. Average within each qualifying start, then equally across starts. Pair counts include repeats. Some groups overlap. Intervals resample starts.

Match two actual first clicks to the two supplied goals, giving ties half credit. Masked uses the article bodies without either title's words. Links compares outgoing sets. Title searches candidate bodies for goal words. Progress is the gain in shortest openings in points from scoring the real pairing instead of the exchanged one.

| Distance | Clicks | Starts | Pairs | Masked [95%] | Links | Title | Progress |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | All | 3,734 | 532,149 | 67.4% [66.7%, 68.0%] | 64.1% | 56.6% | +13.78 |
| 4+ | All | 2,184 | 42,839 | 62.6% [61.2%, 63.9%] | 58.1% | 54.0% | +7.79 |
| 4+ | Different moves | 2,043 | 32,924 | 64.8% [63.3%, 66.4%] | 59.6% | 54.7% | +8.97 |
| 5+ | All | 137 | 395 | 53.1% [46.4%, 59.5%] | 50.7% | 51.5% | +2.51 |
| 3+ | Detours | 2,193 | 58,881 | 65.2% [63.7%, 66.7%] | 60.3% | 55.2% | +0.00 |
| 3 | Detours | 2,078 | 58,223 | 65.9% [64.4%, 67.4%] | 60.8% | 55.0% | +0.00 |
| 4+ | Detours | 295 | 658 | 59.5% [54.4%, 64.9%] | 53.9% | 58.5% | +0.00 |
| 5+ | Detours | 7 | 8 | 42.9% [14.3%, 85.7%] | 50.0% | 64.3% | +0.00 |
| 3+ | Two finished detours | 1,413 | 22,618 | 68.5% [66.6%, 70.4%] | 61.7% | 55.2% | +0.00 |
| 3+ | Two unfinished detours | 829 | 8,283 | 64.7% [61.9%, 67.8%] | 59.2% | 56.4% | +0.00 |
| 4+ | Two unfinished detours | 140 | 193 | 59.7% [51.5%, 67.3%] | 48.8% | 62.1% | +0.00 |

Detours are distinct moves that each leave the same remaining distance to either goal and rule out both shortest routes. A goal-independent preference always ties. At distance four or more on distinct clicks, masked similarity minus link overlap is +5.27 [+3.36, +7.15] points. Treat groups with fewer than 100 starts as descriptive.

## Learning from unfinished trips

[EXP-073](prereg/EXP-073.md) · [Metrics](../phase1_pilot/results/exp073_transfer.json) · Code `761f78d92a` · 51.58 s on CPU

The two actions in each pair cost a shortest route to either goal. Neither trip finished. Training used 3,770 pairs from 419 starts. The assignment test used 4,513 pairs from 410 other starts, possibly sharing destinations. Loss is in nats. Chance loss is log(2).

| Scorer | Training match | Training loss | Test match | Test loss |
| --- | ---: | ---: | ---: | ---: |
| Fitted word groups | 63.2% | 0.615 | 65.0% | 0.618 |
| Plain word overlap | 64.2% | 0.686 | 65.3% | 0.687 |
| One fitted weight | 64.2% | 0.615 | 65.3% | 0.621 |
| Shuffled assignments | 50.0% | 0.695 | 50.0% | 0.695 |

Loss reduction over chance on test starts was +0.075 [+0.049, +0.102] nats. By document frequency (1–10, 11–100, 101–1,000, above 1,000) the fitted weights were 6.318, 14.587, 30.815, 6.439. The single fitted coefficient was 24.563. The 24 shuffled fits include sign-reversed pairs. Their average assignment accuracy is fixed by symmetry.

The navigation test excluded 4,933 missions with training goals. It retained 11,296 distinct journeys from 2,059 other starts to 2,955 other destinations. Of those, 3,232 were at least four clicks away. First only uses the indicated rule for one step, then plain word overlap, with one extra click allowed. Ties concern the first choice. Scored is the mean number of candidates evaluated on a complete attempt with the +1 budget.

| Rule | Distance | Optimal first | Shortest | +1 | First only | Tied | Scored |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fitted word groups | 3+ | 66.3% | 27.2% | 47.4% | 49.9% | 0.0% | 216.3 |
| Fitted word groups | 4+ | 70.5% | 14.6% | 28.7% | 31.8% | 0.0% | 256.7 |
| Plain word overlap | 3+ | 65.5% | 28.4% | 49.7% | 49.7% | 0.0% | 210.1 |
| Plain word overlap | 4+ | 69.6% | 16.6% | 31.6% | 31.6% | 0.0% | 247.1 |
| One fitted weight | 3+ | 65.5% | 28.4% | 49.7% | 49.7% | 0.0% | 210.1 |
| One fitted weight | 4+ | 69.6% | 16.6% | 31.6% | 31.6% | 0.0% | 247.1 |
| Shuffled assignments | 3+ | 39.5% | 7.2% | 12.7% | 38.0% | 0.0% | 175.4 |
| Shuffled assignments | 4+ | 48.7% | 3.1% | 6.2% | 24.7% | 0.0% | 203.2 |
| Outdegree | 3+ | 67.4% | 6.2% | 9.8% | 47.4% | 1.0% | 745.2 |
| Outdegree | 4+ | 77.7% | 0.5% | 0.8% | 31.4% | 0.9% | 952.7 |
| Fixed order | 3+ | 34.6% | 0.9% | 1.9% | 36.5% | 99.8% | 200.6 |
| Fixed order | 4+ | 46.6% | 0.1% | 0.2% | 25.2% | 99.5% | 237.3 |

Fitted word groups minus each alternative on all journeys, in percentage points. Gains and losses count journeys that changed finish status at +1. Individual shuffles ranged from 0.1% to 49.2% at +1.

| Comparison | Optimal first | +1 | First only | Gains | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shuffle mean | +26.77 [+26.07, +27.50] | +34.72 [+33.47, +35.98] | +11.91 [+11.18, +12.64] | — | — |
| Plain word overlap | +0.83 [+0.37, +1.34] | -2.31 [-3.13, -1.49] | +0.15 [-0.30, +0.61] | 569 | 830 |
| Outdegree | -1.11 [-2.23, +0.02] | +37.63 [+35.94, +39.36] | +2.45 [+1.43, +3.43] | 4589 | 338 |
| Fixed order | +31.73 [+30.60, +32.85] | +45.50 [+43.88, +47.07] | +13.39 [+12.25, +14.55] | 5198 | 58 |

The separate calculation reproduced 12 detour panels. The four-component index used 678,298,112 bytes. Its sums agreed with the masked scores to 1.2e-15 across 26,706 checks. 6,496 route checks agreed with the earlier implementation.

## Switching guides and checking disagreements

[EXP-074](prereg/EXP-074.md) · [Metrics](../phase1_pilot/results/exp074_window.json) · Code `71646c6282` · 35.06 s on CPU

The recorded missions repeat EXP-073. Of 4,604 articles, 3,973 appeared as destinations in attempt records. Of the rest, 543 lacked 24 eligible starts. The other panel uses 24 starts per remaining destination. Only 88 destinations qualified, below the required 100. Its results are descriptive. All outcomes count finishes within one extra click.

P adds the four word scores equally. F uses the weights fitted on unfinished detours. The first letter governs the early moves. The second governs the last three available clicks, starting when a two-click finish can first be possible.

| Missions | Count | Goals | PP | FP | PF | FF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded | 11,296 | 2,955 | 49.7% | 49.6% | 47.3% | 47.4% |
| Other goals | 2,112 | 88 | 28.1% | 28.6% | 26.8% | 27.1% |

Loss in percentage points when replacing P with F. Positive favors P. Average each change over the two orders of replacement. Early and late sum to the total before rounding. Interaction is the early loss under late P minus the early loss under late F.

| Missions | Early | Late | Total | Interaction |
| --- | ---: | ---: | ---: | ---: |
| Recorded | -0.02 [-0.47, +0.46] | +2.33 [+1.71, +2.96] | +2.31 [+1.52, +3.12] | +0.26 [-0.07, +0.56] |
| Other goals | -0.40 [-1.75, +1.02] | +1.44 [-0.40, +3.36] | +1.04 [-1.33, +3.65] | -0.14 [-0.81, +0.47] |

Each guide and its rival rank unvisited options on the same page. At the first disagreement with two or three clicks left, check either the rival’s suggestion or the guide’s second choice. Same counts identical proposals. Hits link directly to the goal. Saves count hits that turn a miss into a finish. Within a row both rules use exactly the stated number of checks.

| Missions | Guide | Checks | Same | Rival hits | Rival saves | Second hits | Second saves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded | Plain | 2833 | 2123 | 357 | 121 | 378 | 139 |
| Recorded | Fitted | 2839 | 1946 | 612 | 339 | 505 | 251 |
| Other goals | Plain | 603 | 420 | 13 | 4 | 20 | 11 |
| Other goals | Fitted | 579 | 406 | 49 | 33 | 27 | 11 |

Completion on all missions. Exhaustive checks every eligible option at both opportunities. The final column compares the two one-query policies in percentage points. The disagreement trigger requires both guides.

| Missions | Guide | Unaided | Rival | Second | Exhaustive | Rival minus second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded | Plain | 49.7% | 50.8% | 51.0% | 73.7% | -0.16 [-0.34, +0.00] |
| Recorded | Fitted | 47.4% | 50.4% | 49.6% | 73.9% | +0.78 [+0.51, +1.05] |
| Other goals | Plain | 28.1% | 28.3% | 28.6% | 45.3% | -0.33 [-0.95, +0.00] |
| Other goals | Fitted | 27.1% | 28.6% | 27.6% | 46.0% | +1.04 [+0.24, +2.08] |

## Following references between papers

[EXP-075](prereg/EXP-075.md) · [Metrics](../phase1_pilot/results/exp075_papers.json) · Code `70f5b8f014` · 7.28 s on CPU

Follow citations from the citing paper to the cited paper. Branching starts have at least two references. Count eligible starts at finite distance three or more for each destination. The last three columns count destinations. Missing counts references with an absent endpoint.

| Corpus | Papers | Edges | Missing | Self-links | Branching | No starts | 1–23 | 24+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cora | 2708 | 5429 | 0 | 0 | 1579 | 2233 | 327 | 148 |
| CiteSeer | 3312 | 4591 | 17 | 124 | 1079 | 3039 | 262 | 11 |

Primary draws 24 starts per qualifying goal. Inclusive adds all starts for less frequent goals. No overlap counts openings where every available reference shares zero indexed terms with the goal. The last four columns give completion with one extra click. CiteSeer falls below the minimum 100 primary destinations and 500 missions.

| Corpus | Panel | Goals | Missions | No overlap | Fixed order | Outdegree | Plain | Fitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cora | Primary | 148 | 3,552 | 8.3% | 9.9% | 24.1% | 15.3% | 15.1% |
| Cora | Inclusive | 475 | 5,498 | 6.7% | 11.1% | 28.8% | 19.9% | 19.6% |
| CiteSeer | Primary | 11 | 264 | 0.8% | 9.5% | 39.8% | 24.2% | 23.5% |
| CiteSeer | Inclusive | 273 | 1,305 | 0.5% | 14.1% | 49.7% | 26.8% | 26.2% |

Primary differences in percentage points. The last two columns give total and late losses from replacing plain by fitted, using the same exchange as EXP-074.

| Corpus | Plain minus fixed | Plain minus degree | Total loss | Late loss |
| --- | ---: | ---: | ---: | ---: |
| Cora | +5.43 [+2.20, +8.56] | -8.78 [-12.67, -4.95] | +0.17 [-0.73, +1.15] | -0.39 [-0.87, +0.04] |
| CiteSeer | +14.77 [+6.44, +23.48] | -15.53 [-28.41, -1.13] | +0.76 [-1.89, +4.17] | +0.76 [+0.00, +1.89] |

Checks at the first eligible disagreement. Different counts events in which rival and second choice propose distinct checks. Even if one rule won all such events, its advantage in points on all missions could not exceed the ceiling. The last column gives the observed difference.

| Corpus | Guide | Checks | Different | Ceiling | Rival saves | Second saves | Rival minus second |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cora | Plain | 138 | 10 | 0.28 | 19 | 20 | -0.03 [-0.08, +0.00] |
| Cora | Fitted | 137 | 19 | 0.53 | 5 | 5 | +0.00 [+0.00, +0.00] |
| CiteSeer | Plain | 6 | 0 | 0.00 | 0 | 0 | +0.00 [+0.00, +0.00] |
| CiteSeer | Fitted | 5 | 1 | 0.38 | 2 | 1 | +0.38 [+0.00, +1.14] |

Sensitivity to the initial hash ordering and four alternative tie orders. Tied counts opening choices with several leaders. Minimum and maximum refer to complete trips.

| Corpus | Rule | Tied | Minimum | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Cora | Plain | 8.3% | 15.3% | 15.9% |
| Cora | Fitted | 8.3% | 15.1% | 15.7% |
| Cora | Outdegree | 18.8% | 24.1% | 27.1% |
| CiteSeer | Plain | 0.8% | 24.2% | 24.6% |
| CiteSeer | Fitted | 0.8% | 23.5% | 23.9% |
| CiteSeer | Outdegree | 17.8% | 39.8% | 49.6% |
