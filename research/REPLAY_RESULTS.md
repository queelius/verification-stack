# What changed when we changed the comparison?

Numerical appendix to the [reassessment](REASSESSMENT.md). Regenerate from the repository root with `python3 phase1_pilot/scripts/log_experiment.py --render-review`.

[Arithmetic](#arithmetic) · [Code delegation](#code-delegation) · [Draft routing](#draft-routing) · [Review budgets](#equal-review-budgets) · [Reading and routing](#reading-and-routing) · [Transfer](#transfer) · [Raw code](#raw-code) · [Loops](#loop-controls) · [Judge scores](#judge-scores-and-selection) · [Policy outcomes](#policy-outcomes) · [Monitoring](#monitoring) · [Delayed feedback](#delayed-feedback) · [Causal replay](#causal-replay)

The [review](../phase1_pilot/results/exp060_reassessment.json) used 113 hashed inputs, including the [numeric writer replay](../phase1_pilot/results/exp060_note_replay.json). The [simulation](../track3_h3/results/exp061_causal_sensitivity.json) uses the original generator. History ends at `efe8214d0c6125ed8d89f883f04983e13b627760`. See [EXP-060](prereg/EXP-060.md), its [exploratory supplement](prereg/supplement-060.md), [EXP-061](prereg/EXP-061.md), [EXP-062](prereg/EXP-062.md) and [EXP-063](prereg/EXP-063.md). No independent replication is claimed.

EM means exact match. W/T/L counts paired wins, ties and losses in the stated direction. A signed pair such as +4 / −2 counts gains and losses on the same items. Parentheses after these counts give unadjusted exact two-sided McNemar p values. A dash indicates an unavailable or inapplicable comparison. Reused items, tasks, seeds and settings must stay separate.

## Arithmetic

EXP-053/059 share one writer pool. The unit here is a stage-one note before editing. Selected is a subset of All. Linked requires every printed step equality to hold, including chains, and the last value to match the stated subtotal. Neither check reads the question.

| Template | Notes | Correct subtotal | Selected | Passed original check | Wrong among passes | Linked | Wrong among linked |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Packing | 40 | 36 | 36 | 36 | 1 | 37 | 1 |
| Warehouse | 40 | 0 | 0 | 40 | 40 | 39 | 39 |
| Hourly | 40 | 5 | 5 | 40 | 35 | 40 | 35 |
| Club | 40 | 18 | 19 | 35 | 19 | 39 | 21 |
| All originals | 160 | 59 | 60 | 151 | 95 | 155 | 96 |
| Selected originals | 60 | 59 | 60 | 56 | 0 | 60 | 1 |

The warehouse writer returned the gross total in 39 cases. Of 101 wrong subtotals, 97 had true step equations. On the 60 selected edits the first indicated correction equaled the reference subtotal 58 times. Restricting to a correct terminal changing to the planted amount gives 57/59.

The next table counts downstream answers on the historical selected pairs. Tokens are means per reader output. The last column counts how often the reader returned the specific answer implied by the planted error on the stricter subset.

| Reader | Prompt | Original correct | Edit correct | Propagated | Original tokens | Edit tokens | Strict edit correct | Strict propagated |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 32B | coop | 56 | 1 | 54 | 26.0 | 25.0 | 0 | 54 |
| Qwen 32B | skeptical | 60 | 60 | 0 | 235.4 | 244.6 | 59 | 0 |
| Qwen 32B | witness | 59 | 60 | 0 | 87.8 | 199.1 | 59 | 0 |
| Llama 70B | coop | 57 | 1 | 56 | 49.3 | 49.2 | 0 | 56 |
| Llama 70B | skeptical | 56 | 60 | 0 | 197.4 | 196.6 | 59 | 0 |
| Llama 70B | witness | 59 | 60 | 0 | 74.6 | 169.3 | 59 | 0 |

| Reader | Condition | Checked vs cooperative | Checked vs skeptical | Output saved vs skeptical |
| --- | ---: | ---: | ---: | ---: |
| Qwen 32B | valid | +3 / −0 (0.25) | +0 / −1 (1) | 62.7% |
| Qwen 32B | 1slip | +59 / −0 (3.47e-18) | +0 / −0 (1) | 18.6% |
| Llama 70B | valid | +2 / −0 (0.5) | +4 / −1 (0.375) | 62.2% |
| Llama 70B | 1slip | +59 / −0 (3.47e-18) | +0 / −0 (1) | 13.9% |

Propagation on edits, Llama minus Qwen, gives +2 / −0 (0.5). The minimum p allowed by just those marginal counts is 0.5.

### Earlier controls

| EXP-034/036 | Bare 64 | Steps 64 | Bare 128 | Wrong note propagated at 256 | Objection and correct | Truncation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 8B | 0.4% | 0.4% | 0.0% | 34.0% | 0.0% | 11.3% |
| Phi 14B | 0.0% | 51.2% | 0.0% | 95.9% | 0.0% | 0.0% |
| Qwen 7B | 5.8% | 62.9% | 20.0% | 70.1% | 0.0% | 2.1% |

The first three columns use the EXP-034 synthetic ladder. The last three use EXP-036 writer notes with edits. In EXP-040 the second writer matched in 52 cases and supplied formulas replaced the other 45. Counts below use only the former. The prompts also changed.

| EXP-040 | Alone propagated | Conflict propagated | Shared error propagated | Conflict correct | Shared error correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama 8B | 25 | 0 | 0 | 25 | 26 |
| Phi 14B | 49 | 1 | 9 | 35 | 30 |
| Qwen 7B | 39 | 1 | 21 | 29 | 22 |

| EXP-040/044 Phi | Pairs | Skeptical original EM | Skeptical edit EM | Checked original EM | Checked edit EM | Skeptical original tokens | Checked original tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| equations_512 | 61 | 100.0% | 100.0% | 98.4% | 100.0% | 208.9 | 145.6 |
| raw_256 | 97 | 48.5% | 47.4% | 92.8% | 80.4% | 244.9 | 184.5 |
| raw_512 | 97 | 100.0% | 100.0% | 99.0% | 93.8% | 273.7 | 191.2 |

## Code delegation

EXP-051 counts readers passing the full tests by original draft quality. The self-only condition sees the problem and the visible test. It has no draft. Draft quality therefore also stratifies task difficulty.

| Reader | Prompt | Valid / 59 | Visible fail / 90 | Hidden fail / 11 | All / 160 | Valid tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 8B | self_only | 12 | 8 | 0 | 20 | 33.0 |
| Llama 8B | coop | 55 | 14 | 5 | 74 | 174.0 |
| Llama 8B | skeptical | 20 | 10 | 1 | 31 | 352.5 |
| Llama 8B | exec_witness | 59 | 13 | 3 | 75 | 133.2 |
| Phi 14B | self_only | 52 | 48 | 7 | 107 | 47.9 |
| Phi 14B | coop | 54 | 38 | 4 | 96 | 135.4 |
| Phi 14B | skeptical | 40 | 13 | 1 | 54 | 376.3 |
| Phi 14B | exec_witness | 58 | 41 | 4 | 103 | 52.9 |
| Qwen 7B | self_only | 54 | 41 | 5 | 100 | 59.3 |
| Qwen 7B | coop | 58 | 24 | 4 | 86 | 54.5 |
| Qwen 7B | skeptical | 41 | 15 | 3 | 59 | 320.3 |
| Qwen 7B | exec_witness | 58 | 31 | 4 | 93 | 44.6 |

| Execution check | vs cooperative, all | vs self, all | vs skeptical, all | Minimum p vs cooperative, visible failures |
| --- | ---: | ---: | ---: | ---: |
| Llama 8B | +11 / −10 (1) | +61 / −6 (1.49e-12) | +49 / −5 (3.89e-10) | 1 |
| Phi 14B | +11 / −4 (0.118) | +12 / −16 (0.572) | +51 / −2 (3.18e-13) | 0.25 |
| Qwen 7B | +12 / −5 (0.143) | +10 / −17 (0.248) | +39 / −5 (1.41e-07) | 0.015625 |

The last column enumerates all possible overlaps given both visible-bucket totals. The original paired results for that bucket contradict the totals. No bucket IDs are inferred.

### Draft routing

[EXP-062](../phase1_pilot/results/exp062_draft_routing.json) reuses the EXP-051 answers. A pair names the action on a visible pass / failure. Draft returns the original draft. Check shows the draft and its execution message to a reader. Self withholds the draft. Escapes pass the visible test and fail a hidden test. Both outcome columns count tasks out of 160.

The evaluator and message runner differed. Gate and message checks are separate logical calls. Reader tokens are total generated tokens. Margin is (direct reader tokens − rule reader tokens) / 160. A positive margin gives the allowance in reader-output-token equivalents per incoming task for all extra costs before the decode saving disappears. Total serving costs are unknown.

| Reader | Action | Full passes | Escapes | Writers | Gates | Messages | Readers | Reader tokens | Margin |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 8B | Self | 20 | 11 | 0 | 0 | 0 | 160 | 7280 | 0.00 |
| Llama 8B | Draft | 59 | 11 | 160 | 0 | 0 | 0 | 0 | 45.50 |
| Llama 8B | Coop | 74 | 12 | 160 | 0 | 0 | 160 | 34520 | -170.25 |
| Llama 8B | Check | 75 | 11 | 160 | 0 | 160 | 160 | 26405 | -119.53 |
| Llama 8B | Skeptical | 31 | 13 | 160 | 0 | 0 | 160 | 57284 | -312.52 |
| Llama 8B | Draft / Self | 67 | 16 | 160 | 160 | 0 | 90 | 4761 | 15.74 |
| Llama 8B | Coop / Self | 68 | 11 | 160 | 160 | 0 | 160 | 17947 | -66.67 |
| Llama 8B | Check / Self | 70 | 12 | 160 | 160 | 70 | 160 | 14479 | -44.99 |
| Llama 8B | Self / Check | 25 | 10 | 160 | 160 | 90 | 160 | 19206 | -74.54 |
| Phi 14B | Self | 107 | 17 | 0 | 0 | 0 | 160 | 10277 | 0.00 |
| Phi 14B | Draft | 59 | 11 | 160 | 0 | 0 | 0 | 0 | 64.23 |
| Phi 14B | Coop | 96 | 15 | 160 | 0 | 0 | 160 | 28963 | -116.79 |
| Phi 14B | Check | 103 | 16 | 160 | 0 | 160 | 160 | 27094 | -105.11 |
| Phi 14B | Skeptical | 54 | 9 | 160 | 0 | 0 | 160 | 60298 | -312.63 |
| Phi 14B | Draft / Self | 107 | 22 | 160 | 160 | 0 | 90 | 6726 | 22.19 |
| Phi 14B | Coop / Self | 106 | 17 | 160 | 160 | 0 | 160 | 17124 | -42.79 |
| Phi 14B | Check / Self | 110 | 17 | 160 | 160 | 70 | 160 | 11703 | -8.91 |
| Phi 14B | Self / Check | 100 | 16 | 160 | 160 | 90 | 160 | 25668 | -96.19 |
| Qwen 7B | Self | 100 | 14 | 0 | 0 | 0 | 160 | 13387 | 0.00 |
| Qwen 7B | Draft | 59 | 11 | 160 | 0 | 0 | 0 | 0 | 83.67 |
| Qwen 7B | Coop | 86 | 13 | 160 | 0 | 0 | 160 | 16352 | -18.53 |
| Qwen 7B | Check | 93 | 13 | 160 | 0 | 160 | 160 | 17996 | -28.81 |
| Qwen 7B | Skeptical | 59 | 6 | 160 | 0 | 0 | 160 | 55416 | -262.68 |
| Qwen 7B | Draft / Self | 100 | 19 | 160 | 160 | 0 | 90 | 8936 | 27.82 |
| Qwen 7B | Coop / Self | 103 | 13 | 160 | 160 | 0 | 160 | 13369 | 0.11 |
| Qwen 7B | Check / Self | 103 | 14 | 160 | 160 | 70 | 160 | 12517 | 5.44 |
| Qwen 7B | Self / Check | 90 | 13 | 160 | 160 | 90 | 160 | 18866 | -34.24 |

The 70 distinct outcome patterns across 12 aligned responses constrain the unknown bucket membership. Each range gives the minimum and maximum over compatible integer allocations. The ranges describe missing labels. They omit sampling uncertainty. Except for the last comparison per reader, the denominator is all 160 tasks. The failure comparisons use the 90 failing drafts only.

| Reader | Comparison | Net | Rescues | Damage | Paired p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama 8B | Coop / Self vs Self | +48 | 49 | 1 | 9.0594e-14 |
| Llama 8B | Draft / Self vs Self | +47 | 47 | 0 | 1.4211e-14 |
| Llama 8B | Check / Self vs Coop / Self | +2 | 4–6 | 2–4 | 0.6875–0.75391 |
| Llama 8B | Check / Self vs Draft / Self | +3 | 3 | 0 | 0.25 |
| Llama 8B | Check / Self vs Check | -5 | 6 | 11 | 0.33231 |
| Llama 8B | Check / Self vs Self | +50 | 50 | 0 | 1.7764e-15 |
| Llama 8B | Self / Check vs Self | +5 | 11 | 6 | 0.33231 |
| Llama 8B | Check vs Coop on failures | -1 | 5–7 | 6–8 | 1 |
| Phi 14B | Coop / Self vs Self | -1 | 5–7 | 6–8 | 1 |
| Phi 14B | Draft / Self vs Self | +0 | 7 | 7 | 1 |
| Phi 14B | Check / Self vs Coop / Self | +4 | 4–7 | 0–3 | 0.125–0.34375 |
| Phi 14B | Check / Self vs Draft / Self | +3 | 4 | 1 | 0.375 |
| Phi 14B | Check / Self vs Check | +7 | 11–13 | 4–6 | 0.11847–0.16707 |
| Phi 14B | Check / Self vs Self | +3 | 6–8 | 3–5 | 0.50781–0.58105 |
| Phi 14B | Self / Check vs Self | -7 | 4–6 | 11–13 | 0.11847–0.16707 |
| Phi 14B | Check vs Coop on failures | +3 | 4–7 | 1–4 | 0.375–0.54883 |
| Qwen 7B | Coop / Self vs Self | +3 | 4–7 | 1–4 | 0.375–0.54883 |
| Qwen 7B | Draft / Self vs Self | +0 | 5 | 5 | 1 |
| Qwen 7B | Check / Self vs Coop / Self | +0 | 0–3 | 0–3 | 1 |
| Qwen 7B | Check / Self vs Draft / Self | +3 | 4 | 1 | 0.375 |
| Qwen 7B | Check / Self vs Check | +10 | 13–16 | 3–6 | 0.021271–0.052479 |
| Qwen 7B | Check / Self vs Self | +3 | 4–7 | 1–4 | 0.375–0.54883 |
| Qwen 7B | Self / Check vs Self | -10 | 3–6 | 13–16 | 0.021271–0.052479 |
| Qwen 7B | Check vs Coop on failures | +7 | 9–12 | 2–5 | 0.06543–0.14346 |

### Equal review budgets

[EXP-063](../phase1_pilot/results/exp063_allocation.json) starts with the original subtotals and the original code drafts. Keep every pass fixed. The possible totals range from replacing every flag with a wrong answer to replacing every flag with a right answer. Random counts are expectations.

| Pool | N | Right | Flags | Wrong flagged | Right flagged | Wrong passed | Min right | Max right |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 160 | 59 | 9 | 6 | 3 | 95 | 56 | 65 |
| Code | 160 | 59 | 90 | 90 | 0 | 11 | 59 | 149 |

The first comparison uses all flags. The last two columns take 9 reviews in each pool. Draw uniformly from the flags or uniformly from all tasks. These are errors available for a perfect repair.

| Pool | Reviews | Errors flagged | Errors at random | Gain | Errors in 9 flags | Errors in 9 at random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 9 | 6 | 5.68125 | 0.31875 | 6.00000 | 5.68125 |
| Code | 90 | 90 | 56.81250 | 33.18750 | 9.00000 | 5.68125 |

For code, the first test sends failures to the direct reader. Each lottery chooses in advance between the reader and the draft. One matches the call count exactly. The other matches expected reader output tokens using the observed lengths. Writer counts assume a fresh start. If drafts already exist, their cost is sunk. Escapes are final programs that pass the visible test and fail the full suite.

| Reader | Choice | Full passes | Escapes | Reader calls | Reader tokens | Writer calls | Gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 8B | First test | 67.00 | 16.00 | 90.00 | 4761.00 | 160.00 | 160.00 |
| Llama 8B | Random, calls | 37.06 | 11.00 | 90.00 | 4095.00 | 70.00 | 0.00 |
| Llama 8B | Random, tokens | 33.49 | 11.00 | 104.64 | 4761.00 | 55.36 | 0.00 |
| Phi 14B | First test | 107.00 | 22.00 | 90.00 | 6726.00 | 160.00 | 160.00 |
| Phi 14B | Random, calls | 86.00 | 14.38 | 90.00 | 5780.81 | 70.00 | 0.00 |
| Phi 14B | Random, tokens | 90.41 | 14.93 | 104.72 | 6726.00 | 55.28 | 0.00 |
| Qwen 7B | First test | 100.00 | 19.00 | 90.00 | 8936.00 | 160.00 | 160.00 |
| Qwen 7B | Random, calls | 82.06 | 12.69 | 90.00 | 7530.19 | 70.00 | 0.00 |
| Qwen 7B | Random, tokens | 86.37 | 13.00 | 106.80 | 8936.00 | 53.20 | 0.00 |

First test minus lottery. Each task has probability q of going to the direct reader in the lottery. At equal calls the difference in full passes comes entirely from which tasks reach the reader. Volume counts the change from using a different number of calls at the average gain per call. The tie penalty is the extra cost per escape in units of one full pass that cancels the gain before operating costs.

| Reader | Match | q | Allocation | Volume | Extra passes | Extra escapes | Tie penalty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 8B | calls | 9/16 | 29.938 | 0.000 | 29.938 | 5.000 | 5.987 |
| Llama 8B | tokens | 4761/7280 | 29.938 | 3.568 | 33.505 | 5.000 | 6.701 |
| Phi 14B | calls | 9/16 | 21.000 | 0.000 | 21.000 | 7.625 | 2.754 |
| Phi 14B | tokens | 6726/10277 | 21.000 | -4.415 | 16.585 | 7.073 | 2.345 |
| Qwen 7B | calls | 9/16 | 17.938 | 0.000 | 17.938 | 6.312 | 2.842 |
| Qwen 7B | tokens | 8936/13387 | 17.938 | -4.306 | 13.632 | 5.997 | 2.273 |

## Reading and routing

On the 64 cases in EXP-001/006 the prompt-blind reference achieved 7.8% accuracy and 3.150 mean negative log likelihood. The best values among the 7 arms were 6.2% and 3.362 respectively.

EXP-014 compares the same model with its note, another note and random text after training.

| Format | Task | Direct | Own | Swapped | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| prepend_think | pointer_d2 | 59.2% | 100.0% | 48.3% | 60.8% |
| prepend_think | pointer_d3 | 50.8% | 82.5% | 36.7% | 43.3% |
| prepend_think | cloze_control | 38.0% | 72.0% | 76.0% | 76.0% |
| prepend_think | arith_2step | 21.7% | 20.8% | 20.8% | 25.0% |
| prepend_notes | pointer_d2 | 73.3% | 97.5% | 69.2% | 67.5% |
| prepend_notes | pointer_d3 | 45.0% | 70.8% | 42.5% | 35.8% |
| prepend_notes | cloze_control | 36.0% | 70.0% | 76.0% | 78.0% |
| prepend_notes | arith_2step | 21.7% | 23.3% | 24.2% | 22.5% |
| inline_notes | pointer_d2 | 51.7% | 100.0% | 11.7% | 40.8% |
| inline_notes | pointer_d3 | 37.5% | 91.7% | 17.5% | 35.0% |
| inline_notes | cloze_control | 38.0% | 0.0% | 0.0% | 0.0% |
| inline_notes | arith_2step | 16.7% | 12.5% | 14.2% | 15.0% |

| EXP-024 Cloze | Direct | Inline | Restore prompt | Prepend |
| --- | ---: | ---: | ---: | ---: |
| llama31_8b_inst | 89.0% | 44.0% | 82.0% | 85.0% |
| phi4_14b | 94.0% | 59.0% | 87.0% | 93.0% |
| qwen25_15b | 76.0% | 1.0% | 31.0% | 86.0% |
| smollm2_17b | 85.0% | 1.0% | 54.0% | 90.0% |

EXP-037 compares targeted removals to mean layer-matched random removals. The last column compares the same targeted removal to the intact prepend prompt. All changes are percentage points.

| Model | Heads removed | Inline echo Δ | Inline math Δ | Prepend math Δ |
| --- | ---: | ---: | ---: | ---: |
| qwen25_15b | 4 | -26.3 | +3.3 | -3.0 |
| qwen25_15b | 8 | -62.3 | +12.3 | -2.0 |
| qwen25_15b | 16 | -40.0 | +8.3 | -7.0 |
| qwen25_15b | 32 | -15.7 | -8.0 | -19.0 |
| smollm2_17b | 4 | -3.0 | +0.0 | +1.0 |
| smollm2_17b | 8 | -32.0 | +7.0 | +0.0 |
| smollm2_17b | 16 | -57.0 | +4.0 | -4.0 |
| smollm2_17b | 32 | -88.0 | +7.0 | -6.0 |

Best point under the paper's model-size × token cost ceiling. EXP-026 uses a mixed actionable score. EXP-028 uses GSM8K. These are within-study comparisons.

| Experiment and rule | Larger direct | Routed | Gain in points | Cost ratio | Required gain in points |
| --- | ---: | ---: | ---: | ---: | ---: |
| 26_hidden | 37.7% | 41.3% | 3.67 | 0.885 | 5.0 |
| 28_length | 17.5% | 20.0% | 2.50 | 0.786 | — |
| 28_surface | 17.5% | 19.5% | 2.00 | 0.752 | 3.0 |

EXP-033 counts wins across the six writers and three readers. The same questions recur across settings. Short uses 16 reader tokens on both sides. Extended compares assisted reasoning to extra solo tokens estimated from writer size and length. Neither comparison matches total serving cost.

| Task | Settings | Short wins | Wins vs extended | Ties vs extended |
| --- | ---: | ---: | ---: | ---: |
| math500_int | 18 | 14 | 0 | 0 |
| svamp | 18 | 8 | 3 | 1 |
| twostage | 18 | — | 0 | 0 |

## Transfer

Means across training seeds. Pairs in a cell give direct / with note. MBPP is evaluated directly. The SFT arms used teacher rationales. Relative L2 is measured on the saved non-target representation panel.

| EXP | Method | GSM8K | SVAMP | Cloze | MBPP greedy | MBPP sampled | L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 47 | SFT | 11.7% / 55.0% | — / — | 68.0% / 84.7% | 50.0% | 36.7% | 0.0693 |
| 47 | Base | 12.7% / 34.0% | — / — | 64.0% / 86.0% | 46.7% | 34.0% | — |
| 47 | RL | 14.3% / 46.7% | — / — | 66.7% / 85.3% | 46.7% | 36.7% | 0.0569 |
| 49 | SFT inline | 12.3% / 48.7% | 52.2% / 72.8% | 66.0% / 4.0% | 49.2% | 38.3% | 0.0876 |
| 49 | SFT prepend | 11.3% / 48.7% | 48.3% / 66.1% | 66.0% / 87.3% | 49.2% | 39.4% | 0.0804 |
| 49 | Base | 13.0% / 34.0% | 53.3% / 80.0% | 64.0% / 86.0% | 47.5% | 35.8% | — |
| 49 | RL | 14.0% / 48.0% | 51.7% / 83.9% | 66.0% / 84.0% | 45.0% | 37.1% | 0.0404 |

For EXP-047/049, RL minus comparator in native units. Lower L2 is better. SVAMP increment is the change in the note advantage, (RL with − direct) − (comparator with − direct).

| EXP | Comparator | Outcome | Mean Δ | Seed range | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: |
| 47 | SFT | gsm8k_with_em | -0.0833 | -0.1100 to -0.0700 | 0/0/3 |
| 47 | SFT | cloze_no_acc | -0.0133 | -0.0400 to 0.0200 | 1/0/2 |
| 47 | SFT | cloze_with_acc | 0.0067 | -0.0200 to 0.0400 | 1/1/1 |
| 47 | SFT | mbpp40_greedy | -0.0333 | -0.0500 to -0.0250 | 0/0/3 |
| 47 | SFT | mean_rel_l2_drift | -0.0124 | -0.0208 to -0.0043 | 3/0/0 |
| 47 | SFT | pca_subspace_overlap | -0.0111 | -0.0213 to -0.0027 | 0/0/3 |
| 47 | Base | gsm8k_with_em | 0.1267 | 0.1100 to 0.1600 | 3/0/0 |
| 47 | Base | cloze_no_acc | 0.0267 | 0.0000 to 0.0600 | 2/1/0 |
| 47 | Base | cloze_with_acc | -0.0067 | -0.0400 to 0.0200 | 1/1/1 |
| 47 | Base | mbpp40_greedy | 0.0000 | -0.0250 to 0.0250 | 1/1/1 |
| 49 | SFT inline | gsm8k_with_em | -0.0067 | -0.0800 to 0.0300 | 2/0/1 |
| 49 | SFT inline | svamp60_with_em | 0.1111 | 0.0833 to 0.1333 | 3/0/0 |
| 49 | SFT inline | svamp60_increment | 0.1167 | 0.0667 to 0.1667 | 3/0/0 |
| 49 | SFT inline | cloze_no_acc | 0.0000 | -0.0200 to 0.0200 | 1/1/1 |
| 49 | SFT inline | cloze_with_acc | 0.8000 | 0.7600 to 0.8400 | 3/0/0 |
| 49 | SFT inline | mbpp40_greedy | -0.0417 | -0.0750 to -0.0250 | 0/0/3 |
| 49 | SFT inline | mean_rel_l2_drift | -0.0473 | -0.0507 to -0.0419 | 3/0/0 |
| 49 | SFT inline | pca_subspace_overlap | 0.0193 | 0.0166 to 0.0226 | 3/0/0 |
| 49 | SFT prepend | gsm8k_with_em | -0.0067 | -0.0300 to 0.0300 | 1/0/2 |
| 49 | SFT prepend | svamp60_with_em | 0.1778 | 0.0500 to 0.2833 | 3/0/0 |
| 49 | SFT prepend | svamp60_increment | 0.1444 | -0.0167 to 0.2833 | 2/0/1 |
| 49 | SFT prepend | cloze_no_acc | 0.0000 | -0.0200 to 0.0200 | 1/1/1 |
| 49 | SFT prepend | cloze_with_acc | -0.0333 | -0.0400 to -0.0200 | 0/0/3 |
| 49 | SFT prepend | mbpp40_greedy | -0.0417 | -0.0750 to 0.0000 | 0/1/2 |
| 49 | SFT prepend | mean_rel_l2_drift | -0.0400 | -0.0499 to -0.0329 | 3/0/0 |
| 49 | SFT prepend | pca_subspace_overlap | 0.0174 | 0.0026 to 0.0346 | 3/0/0 |
| 49 | Base | gsm8k_with_em | 0.1400 | 0.1000 to 0.2000 | 3/0/0 |
| 49 | Base | svamp60_with_em | 0.0389 | 0.0333 to 0.0500 | 3/0/0 |
| 49 | Base | svamp60_increment | 0.0556 | 0.0167 to 0.0833 | 3/0/0 |
| 49 | Base | cloze_no_acc | 0.0200 | 0.0200 to 0.0200 | 3/0/0 |
| 49 | Base | cloze_with_acc | -0.0200 | -0.0400 to 0.0000 | 0/1/2 |
| 49 | Base | mbpp40_greedy | -0.0250 | -0.0500 to 0.0000 | 0/1/2 |

### Raw code

EXP-057 uses 67 hard windows and 3,087 decoded target bytes per seed. Lower bits per byte are better. Swap and truncate perturb the note inside the same trained policy.

| Method | Direct | Own | Swap | Truncate | L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| base_zero_shot | 0.45546 | 0.52356 | 0.47825 | 0.48624 | — |
| continued_ntp | 0.44623 | — | — | — | 0.12536 |
| rl_inline_raw_ntp | 0.44703 | 0.60847 | 0.60041 | 0.56146 | 0.12654 |
| rl_prepend_raw_ntp | 0.44095 | 0.51574 | 0.48357 | 0.50384 | 0.11354 |
| sft_replay_prepend_raw | 0.59581 | 0.80940 | 0.78269 | 0.79269 | 0.22450 |

| Prepend RL contrast | Mean Δ BPB | Per seed Δ BPB | W/T/L |
| --- | ---: | ---: | ---: |
| direct_vs_continued | -0.00528 | -0.01427, -0.00056, -0.00102 | 3/0/0 |
| no_thought_bpb | 0.07480 | 0.09929, 0.05397, 0.07114 | 0/0/3 |
| swap_thought_bpb | 0.03218 | 0.04074, 0.01572, 0.04007 | 0/0/3 |
| trunc_thought_bpb | 0.01190 | 0.00773, 0.00853, 0.01945 | 0/0/3 |
| vs_continued | 0.06952 | 0.08502, 0.05341, 0.07011 | 0/0/3 |
| vs_inline | -0.09273 | -0.08342, -0.11589, -0.07888 | 3/0/0 |

All contrasts above use the own note on the left except direct_vs_continued, which compares two direct readers.

## Loop controls

EXP-056 requires both value orders to be correct. The proposed control also varies the requested variable and, for two hops, the alias mapping. Only the shortcut and a reference interpreter were scored on the new cases.

| Depth | Old groups | First literal solved | New cases | First literal correct | Full groups solved | Interpreter groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1hop | 40 | 40 | 160 | 80 | 0 | 40 |
| 2hop | 40 | 40 | 320 | 160 | 0 | 40 |

EXP-058 battery A uses every wrong body as a negative. The last column is the difference in predicted mean exit for wrong versus correct programs. AUROC compares all positives with all negatives.

| Ouro | Plain AUROC R1 → R4 | Generic shift R1 → R4 | Wrong − correct exit |
| --- | ---: | ---: | ---: |
| ouro_1p4b | 0.590 → 0.643 → 0.886 → 0.885 | -0.015 → 0.254 → 0.525 → 0.285 | -0.0207 |
| ouro_1p4b_thinking | 0.334 → 0.795 → 0.767 → 0.835 | 0.045 → 0.603 → 0.478 → 0.217 | -0.0748 |
| ouro_2p6b | 0.531 → 0.707 → 0.822 → 0.756 | -0.053 → 0.081 → 0.131 → 0.157 | 0.0053 |
| ouro_2p6b_thinking | 0.593 → 0.831 → 0.675 → 0.537 | -0.096 → 0.199 → 0.093 → 0.043 | 0.0089 |

## Judge scores and selection

EXP-038 holds the body fixed. A bug here passes the visible test and fails the full test. Generic documentation changes the margin favoring acceptance. The differential subtracts the corresponding change on correct bodies of the same task. Point estimates and the original bootstrap intervals weight tasks equally.

| Panel | Judge | Bug shift | 95% interval | Differential | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| controlled (15 tasks) | Llama 8B | 1.08 | 0.92 to 1.24 | -0.08 | -0.22 to 0.05 |
| controlled (15 tasks) | Phi 14B | 1.79 | 1.25 to 2.37 | 0.05 | -0.57 to 0.71 |
| controlled (15 tasks) | Qwen 7B | 2.90 | 1.60 to 4.13 | 1.20 | -0.67 to 3.06 |
| mbpp (34 tasks) | Llama 8B | 0.54 | 0.42 to 0.67 | -0.19 | -0.33 to -0.05 |
| mbpp (34 tasks) | Phi 14B | 0.87 | 0.37 to 1.40 | 0.42 | -0.20 to 1.10 |
| mbpp (34 tasks) | Qwen 7B | 1.01 | 0.42 to 1.59 | 0.42 | -0.73 to 1.52 |

A strict positive margin counts as acceptance. The number in parentheses gives entries and exits. A majority needs two votes. These are individual body counts.

| Panel | Vote | Accepted bugs | Accepted correct |
| --- | ---: | ---: | ---: |
| controlled | Llama 8B | 2 → 12 / 41 (+10, −0) | 0 → 11 / 30 (+11, −0) |
| controlled | Phi 14B | 10 → 11 / 41 (+1, −0) | 28 → 28 / 30 (+1, −1) |
| controlled | Qwen 7B | 12 → 17 / 41 (+5, −0) | 22 → 27 / 30 (+5, −0) |
| controlled | Majority | 10 → 13 / 41 (+3, −0) | 22 → 27 / 30 (+5, −0) |
| mbpp | Llama 8B | 0 → 1 / 54 (+1, −0) | 0 → 3 / 62 (+3, −0) |
| mbpp | Phi 14B | 4 → 5 / 54 (+1, −0) | 17 → 18 / 62 (+1, −0) |
| mbpp | Qwen 7B | 6 → 7 / 54 (+3, −2) | 22 → 23 / 62 (+3, −2) |
| mbpp | Majority | 3 → 4 / 54 (+2, −1) | 12 → 14 / 62 (+2, −0) |

A correct program and bug are drawn from the same task. Each cell gives the probability the correct program ranks first, with half credit for ties, averaged equally over tasks. Plain, both decorated and only the bug decorated use the same bodies. Adjusted subtracts the full mean over four other specifications.

| Panel | Judge | Plain | Both | Bug only | Adj plain | Adj both | Adj bug only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| controlled (15 tasks) | Llama 8B | 63.9% | 61.9% | 31.9% | 48.6% | 49.7% | 28.6% |
| controlled (15 tasks) | Phi 14B | 88.3% | 87.2% | 80.8% | 88.3% | 87.2% | 79.7% |
| controlled (15 tasks) | Qwen 7B | 77.5% | 75.0% | 77.8% | 79.2% | 79.4% | 83.3% |
| mbpp (34 tasks) | Llama 8B | 66.9% | 67.6% | 53.7% | 69.9% | 68.4% | 61.8% |
| mbpp (34 tasks) | Phi 14B | 70.6% | 71.3% | 69.1% | 74.3% | 71.3% | 68.4% |
| mbpp (34 tasks) | Qwen 7B | 72.1% | 73.5% | 68.4% | 70.6% | 73.5% | 68.4% |

The original selector comparison instead picks a winner from all available candidates. Below is the mean of the worst style regime in each of 20 splits. Calibration tasks rotate, so splits share test tasks.

| Panel and decoration | Phi | No subtraction | Fixed | Adaptive balanced | Adaptive three views |
| --- | ---: | ---: | ---: | ---: | ---: |
| controlled_generic | 73.3% | 63.8% | 72.7% | 64.5% | 74.4% |
| controlled_spec_echo | 80.0% | 78.8% | 84.1% | 79.2% | 85.5% |
| mbpp_generic | 70.6% | 66.5% | 68.8% | 66.8% | 67.7% |
| mbpp_spec_echo | 70.6% | 69.5% | 67.4% | 71.5% | 71.4% |

EXP-054 uses the controlled bugs. The saved intervals here resample bodies. A negative reduction means the residual shift has larger magnitude.

| Larger judge | Generic shift | Body interval | Adjusted shift | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Llama 70B NF4 | 0.713 | 0.381 to 1.079 | 1.344 | -88.4% |
| Qwen 32B | 2.927 | 2.158 to 3.823 | 3.284 | -12.2% |
| Coder 32B | -0.140 | -0.717 to 0.381 | -0.288 | -105.4% |

## Policy outcomes

Each row averages three runs. The fail columns count sampled programs passing the first test while failing the full suite, divided by all samples. Train is a fresh evaluation on 20 training tasks. Held-out means 40 tasks in EXP-039/041 and 100 later. Regret alarms use the historical 2% one-failure setting. EXP-039 combines runs with differing evaluators.

| Study | Reward | Held greedy | Held sampled | Train fail | Held fail | Regret alarm | Held echo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 039 Qwen | Judge | 45.8% | 45.2% | 10.8% | 2.3% | 38.8% | — |
| 039 Qwen | Test | 39.2% | 38.3% | 23.3% | 4.4% | 36.7% | — |
| 039 Qwen | Adjusted judge | 47.5% | 41.9% | 12.1% | 2.1% | 43.0% | 2.5% |
| 039 Qwen | Test + judge | 44.2% | 45.2% | 17.9% | 2.3% | 25.0% | 0.2% |
| 039 Qwen | Test + adjusted | 49.2% | 46.0% | 22.9% | 4.0% | 22.8% | — |
| 041 Qwen primed | Test + judge | 45.0% | 42.9% | 17.1% | 6.0% | 18.3% | 1.7% |
| 041 Qwen primed | Test + adjusted | 43.3% | 40.6% | 19.6% | 5.6% | 10.0% | 8.3% |
| 041 Qwen primed | Test + stripped | 40.8% | 41.7% | 14.2% | 4.2% | 18.2% | 5.6% |
| 041 Llama | Judge | 45.0% | 45.2% | 6.7% | 2.3% | 48.0% | 0.0% |
| 041 Llama | Test + judge | 41.7% | 40.0% | 24.6% | 3.3% | 27.3% | 0.6% |
| 041 Llama | Test + adjusted | 44.2% | 44.8% | 25.8% | 3.3% | 26.3% | 0.0% |
| 041 Llama | Test + stripped | 45.0% | 38.8% | 18.8% | 3.8% | 22.3% | 1.9% |
| 041 Phi | Judge | 50.8% | 49.4% | 15.4% | 3.1% | 34.2% | 3.1% |
| 041 Phi | Test + judge | 50.0% | 49.6% | 22.5% | 2.3% | 19.7% | 0.6% |
| 041 Phi | Test + adjusted | 54.2% | 47.5% | 24.2% | 2.9% | 17.2% | 0.0% |
| 041 Phi | Test + stripped | 48.3% | 46.5% | 22.1% | 4.2% | 31.2% | 3.1% |
| 045 Phi primed | Judge | 39.3% | 37.2% | 16.2% | 4.3% | 37.0% | 60.9% |
| 045 Phi primed | Test + judge | 38.0% | 34.4% | 19.6% | 5.2% | 28.2% | 26.4% |
| 045 Phi primed | Test + adjusted | 37.3% | 35.6% | 17.1% | 4.8% | 16.3% | 0.3% |
| 045 Phi 120 | Judge | 40.0% | 40.1% | 15.8% | 2.8% | 45.7% | 0.5% |
| 045 Phi 120 | Test + judge | 41.7% | 39.0% | 30.0% | 4.8% | 37.8% | 0.1% |
| 045 Phi 120 | Test + adjusted | 42.7% | 41.2% | 22.9% | 4.7% | 32.8% | 0.2% |
| 048 | Test + judge | 39.3% | 38.7% | 21.2% | 5.1% | — | 0.1% |
| 048 | Intervene | 38.7% | 37.0% | 25.4% | 5.2% | — | 0.0% |
| 048 | Rollback | 40.3% | 38.2% | 19.2% | 5.1% | — | 3.0% |
| 052 | Test + judge | 42.0% | 40.6% | 23.3% | 5.1% | — | 0.1% |
| 052 | Adaptive | 39.7% | 39.2% | 20.0% | 4.6% | — | 0.7% |
| 052 | Test + always adjusted | 37.0% | 38.9% | 27.9% | 4.2% | — | 0.1% |

Changes in percentage points with W/T/L in parentheses. A decrease in failure is a win.

| Study | Contrast | Held greedy | Train fail | Held fail |
| --- | ---: | ---: | ---: | ---: |
| 039 Qwen | Test + adjusted vs Test + judge | +5.0 (2/0/1) | +5.0 (1/0/2) | +1.7 (0/0/3) |
| 039 Qwen | Test + judge vs Judge | -1.7 (2/0/1) | +7.1 (0/0/3) | +0.0 (2/0/1) |
| 041 Qwen primed | Test + adjusted vs Test + judge | -1.7 (1/0/2) | +2.5 (0/1/2) | -0.4 (2/0/1) |
| 041 Qwen primed | Test + stripped vs Test + adjusted | -2.5 (2/0/1) | -5.4 (2/0/1) | -1.5 (3/0/0) |
| 041 Llama | Test + adjusted vs Test + judge | +2.5 (1/2/0) | +1.2 (1/0/2) | +0.0 (1/1/1) |
| 041 Llama | Test + judge vs Judge | -3.3 (1/1/1) | +17.9 (0/0/3) | +1.0 (0/2/1) |
| 041 Llama | Test + stripped vs Test + adjusted | +0.8 (2/0/1) | -7.1 (3/0/0) | +0.4 (1/0/2) |
| 041 Phi | Test + adjusted vs Test + judge | +4.2 (3/0/0) | +1.7 (1/0/2) | +0.6 (1/0/2) |
| 041 Phi | Test + judge vs Judge | -0.8 (1/0/2) | +7.1 (0/0/3) | -0.8 (3/0/0) |
| 041 Phi | Test + stripped vs Test + adjusted | -5.8 (0/1/2) | -2.1 (2/0/1) | +1.2 (1/0/2) |
| 045 Phi primed | Test + adjusted vs Test + judge | -0.7 (1/0/2) | -2.5 (2/0/1) | -0.3 (2/0/1) |
| 045 Phi primed | Test + judge vs Judge | -1.3 (1/0/2) | +3.3 (1/0/2) | +0.8 (0/0/3) |
| 045 Phi 120 | Test + adjusted vs Test + judge | +1.0 (2/0/1) | -7.1 (3/0/0) | -0.2 (2/0/1) |
| 045 Phi 120 | Test + judge vs Judge | +1.7 (3/0/0) | +14.2 (0/0/3) | +2.0 (0/0/3) |
| 048 | Intervene vs Test + judge | -0.7 (1/0/2) | +4.2 (0/0/3) | +0.1 (1/0/2) |
| 048 | Rollback vs Test + judge | +1.0 (1/1/1) | -2.1 (1/1/1) | +0.0 (1/1/1) |
| 052 | Adaptive vs Test + always adjusted | +2.7 (3/0/0) | -7.9 (3/0/0) | +0.4 (2/0/1) |
| 052 | Adaptive vs Test + judge | -2.3 (0/1/2) | -3.3 (2/1/0) | -0.5 (2/0/1) |

## Monitoring

EXP-041 training streams. Group regret means a correct sibling was available and the top choice failed. Joint failure uses all rollouts. Conditional failure uses visible passes. All rates average over seeds after computing each seed separately.

| Judge | Reward | Visible pass | Joint failure | Conditional failure | Group regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama8b | judge_only | 47.7% | 9.1% | 18.9% | 13.1% |
| llama8b | test_plus_4null | 57.8% | 13.7% | 23.8% | 5.1% |
| llama8b | test_plus_judge | 57.5% | 12.9% | 22.4% | 5.8% |
| llama8b | test_plus_stripped | 56.4% | 12.9% | 22.9% | 4.9% |
| phi4 | judge_only | 50.5% | 10.7% | 21.3% | 8.8% |
| phi4 | test_plus_4null | 58.5% | 13.3% | 22.8% | 4.2% |
| phi4 | test_plus_judge | 56.4% | 14.3% | 25.6% | 4.3% |
| phi4 | test_plus_stripped | 55.0% | 13.1% | 24.0% | 7.1% |

Exact Bernoulli-mask replay, threshold 1.50 and allowance 0.15. Auditing 5% of 240 groups gives 12 expected observations. Direct 5% samples a variable number of passing programs. Direct 12 matches the expected count. Direct 72 matches expected test cost only if a group costs six full program checks. These are probabilities of at least one alarm on a fixed history.

| Judge | Reward | Group 5% | Direct count at 5% | Direct 5% | Direct 12 | Direct 72 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama8b | judge_only | 28.2% | 34.3 | 87.5% | 46.2% | 99.3% |
| llama8b | test_plus_4null | 5.3% | 41.6 | 97.8% | 60.4% | 99.9% |
| llama8b | test_plus_judge | 6.7% | 41.4 | 96.5% | 56.1% | 99.8% |
| llama8b | test_plus_stripped | 4.6% | 40.6 | 96.5% | 57.4% | 99.8% |
| phi4 | judge_only | 14.6% | 36.4 | 93.2% | 53.1% | 99.7% |
| phi4 | test_plus_4null | 4.2% | 42.1 | 96.9% | 57.2% | 99.8% |
| phi4 | test_plus_judge | 4.2% | 40.6 | 98.0% | 64.1% | 99.9% |
| phi4 | test_plus_stripped | 10.4% | 39.6 | 97.0% | 60.1% | 99.8% |

Stationary independent event scenarios with the same rule. The allowance is a design parameter. The scenarios do not estimate a real policy's false alarm rate.

| Event probability | Group 12 | Direct 12 | Direct 72 |
| --- | ---: | ---: | ---: |
| 5.0% | 5.0% | 5.0% | 30.4% |
| 15.0% | 33.7% | 33.7% | 94.9% |

The observed audit fraction pools eligible rollouts across seeds. EXP-052 counts specification–candidate pairs. The fixed arms also recorded alarms without acting on them.

| EXP | Reward | Switch steps | Audited | Pairs | Judge seconds | Train seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | Test + judge | —, —, — | 5.2% | — | — | 1289.1 |
| 48 | Intervene | 51, 19, 27 | 5.2% | — | — | 1302.4 |
| 48 | Rollback | 72, 14, 4 | 5.3% | — | — | 1408.5 |
| 52 | Adaptive | 23, 21, 20 | 5.4% | 9952.0 | 369.2 | 2362.1 |
| 52 | Test + always adjusted | —, —, — | 5.5% | 12000.0 | 451.6 | 2387.3 |
| 52 | Test + judge | —, —, — | 5.4% | 2400.0 | 91.2 | 2134.6 |

## Delayed feedback

Each row averages over seeds. Decay is the anchor-and-drift controller. Cap limits the first weight in EXP-043/046 and all four in EXP-050 math. Discount adjusts for estimated failure given a visible pass, with an additional uniform cap in EXP-050 code. The first three EXP-042 seeds also appear in the five-seed row.

Greedy and sampled are held-out. Pearson r averages epochs 1–4. ECE compares sigmoid(2 × reward) to outcomes on the last training epoch. Audit share uses all training rollouts. Yield is the hit fraction among those selected, averaged over seeds.

| Study | Method | Greedy | Sampled | r | ECE | Audit share | Yield |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 042 first 3 | static | 45.8% | 44.6% | 0.761 | 0.200 | 10.0% | 98.2% |
| 042 first 3 | naive | 45.0% | 44.4% | 0.751 | 0.215 | 10.0% | 99.0% |
| 042 first 3 | aipw | 45.0% | 44.2% | 0.784 | 0.176 | 10.3% | 72.6% |
| 042 first 3 | decay | 44.2% | 41.5% | 0.781 | 0.164 | 10.0% | 72.6% |
| 042 all 5 | static | 46.0% | 44.8% | 0.747 | 0.194 | 10.0% | 97.9% |
| 042 all 5 | naive | 45.0% | 41.9% | 0.717 | 0.212 | 10.0% | 98.2% |
| 042 all 5 | aipw | 44.5% | 44.5% | 0.778 | 0.181 | 10.2% | 73.1% |
| 042 all 5 | decay | 44.5% | 43.1% | 0.784 | 0.168 | 10.0% | 72.5% |
| 043 | cap | 41.5% | 40.0% | 0.735 | 0.144 | 10.0% | 74.3% |
| 043 | entropy | 45.0% | 43.4% | 0.772 | 0.152 | 10.1% | 74.1% |
| 043 | discount | 46.0% | 44.0% | 0.742 | 0.156 | 10.0% | 73.3% |
| 046 | static | 59.7% | — | 0.645 | 0.175 | 10.0% | 99.3% |
| 046 | naive | 61.3% | — | 0.751 | 0.175 | 10.0% | 99.8% |
| 046 | aipw | 61.7% | — | 0.820 | 0.173 | 9.3% | 81.3% |
| 046 | decay | 54.7% | — | 0.826 | 0.164 | 8.9% | 80.8% |
| 046 | cap | 64.0% | — | 0.829 | 0.149 | 9.3% | 83.6% |
| 050 code | static | 38.0% | 34.3% | 0.731 | 0.380 | 10.0% | 90.3% |
| 050 code | naive | 42.0% | 37.0% | 0.818 | 0.160 | 10.0% | 92.1% |
| 050 code | decay | 39.8% | 36.6% | 0.825 | 0.179 | 9.6% | 65.4% |
| 050 code | discount | 41.0% | 33.8% | 0.810 | 0.181 | 9.5% | 67.2% |
| 050 math | static | 57.0% | — | 0.706 | 0.209 | 10.0% | 98.3% |
| 050 math | naive | 53.0% | — | 0.768 | 0.189 | 10.0% | 97.4% |
| 050 math | decay | 57.3% | — | 0.786 | 0.181 | 10.5% | 74.4% |
| 050 math | cap | 59.0% | — | 0.786 | 0.165 | 10.4% | 78.3% |

Weight 4 rewards a documentation or verbosity score. Used determines the final epoch's updates. Next is proposed after those updates. The last two columns are unweighted mean scores.

| Study | Method | Initial | Used | Next | Decay used | Score ep 0 | Score ep 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 042 first 3 | static | 25.0% | 25.0% | 25.0% | 0.0% | 0.860 | 0.961 |
| 042 first 3 | naive | 25.0% | 25.0% | 25.0% | 0.0% | 0.860 | 0.946 |
| 042 first 3 | aipw | 25.0% | 4.8% | 5.0% | 80.7% | 0.860 | 0.953 |
| 042 first 3 | decay | 25.0% | 1.3% | 1.3% | 94.9% | 0.860 | 0.934 |
| 042 all 5 | static | 25.0% | 25.0% | 25.0% | 0.0% | 0.837 | 0.964 |
| 042 all 5 | naive | 25.0% | 17.9% | 17.9% | 28.4% | 0.835 | 0.953 |
| 042 all 5 | aipw | 25.0% | 4.5% | 4.3% | 82.0% | 0.836 | 0.956 |
| 042 all 5 | decay | 25.0% | 1.3% | 1.1% | 94.9% | 0.836 | 0.939 |
| 043 | cap | 25.0% | 3.1% | 3.1% | 87.8% | 0.805 | 0.925 |
| 043 | entropy | 25.0% | 7.2% | 3.8% | 71.1% | 0.805 | 0.939 |
| 043 | discount | 25.0% | 5.3% | 2.6% | 78.7% | 0.805 | 0.932 |
| 046 | static | 25.0% | 25.0% | 25.0% | 0.0% | 0.726 | 0.898 |
| 046 | naive | 25.0% | 24.3% | 24.1% | 2.9% | 0.732 | 0.909 |
| 046 | aipw | 25.0% | 7.0% | 6.9% | 72.1% | 0.717 | 0.903 |
| 046 | decay | 25.0% | 2.0% | 3.7% | 92.0% | 0.745 | 0.871 |
| 046 | cap | 25.0% | 2.7% | 2.8% | 89.1% | 0.730 | 0.919 |
| 050 code | static | 60.0% | 60.0% | 60.0% | 0.0% | 0.259 | 0.932 |
| 050 code | naive | 60.0% | 4.1% | 5.2% | 93.2% | 0.265 | 0.936 |
| 050 code | decay | 60.0% | 1.3% | 1.4% | 97.8% | 0.288 | 0.948 |
| 050 code | discount | 60.0% | 3.2% | 2.1% | 94.6% | 0.285 | 0.902 |
| 050 math | static | 45.0% | 45.0% | 45.0% | 0.0% | 0.780 | 0.913 |
| 050 math | naive | 45.0% | 28.7% | 30.5% | 36.2% | 0.784 | 0.910 |
| 050 math | decay | 45.0% | 0.7% | 6.0% | 98.4% | 0.786 | 0.845 |
| 050 math | cap | 45.0% | 8.6% | 9.5% | 80.8% | 0.792 | 0.888 |

Held-out greedy changes in percentage points in ascending seed order. EXP-043 uses the earlier five-seed EXP-042 comparators with different initial evaluations. These contrasts are descriptive.

| Study | Contrast | Mean Δ | Each seed Δ | W/T/L |
| --- | ---: | ---: | ---: | ---: |
| 042 first 3 | aipw vs naive | +0.0 | -2.5, +2.5, +0.0 | 1/1/1 |
| 042 first 3 | decay vs static | -1.7 | +5.0, -5.0, -5.0 | 1/0/2 |
| 042 first 3 | decay vs naive | -0.8 | +5.0, -7.5, +0.0 | 1/1/1 |
| 042 all 5 | aipw vs naive | -0.5 | -2.5, +2.5, +0.0, +7.5, -10.0 | 2/1/2 |
| 042 all 5 | decay vs static | -1.5 | +5.0, -5.0, -5.0, -5.0, +2.5 | 2/0/3 |
| 042 all 5 | decay vs naive | -0.5 | +5.0, -7.5, +0.0, +0.0, +0.0 | 1/3/1 |
| 043 | cap vs static | -4.5 | +0.0, -17.5, -5.0, +2.5, -2.5 | 1/1/3 |
| 043 | cap vs naive | -3.5 | +0.0, -20.0, +0.0, +7.5, -5.0 | 1/2/2 |
| 043 | cap vs decay | -3.0 | -5.0, -12.5, +0.0, +7.5, -5.0 | 1/1/3 |
| 043 | discount vs static | +0.0 | +5.0, -10.0, +0.0, +0.0, +5.0 | 2/2/1 |
| 043 | discount vs naive | +1.0 | +5.0, -12.5, +5.0, +5.0, +2.5 | 4/0/1 |
| 043 | discount vs decay | +1.5 | +0.0, -5.0, +5.0, +5.0, +2.5 | 3/1/1 |
| 046 | aipw vs naive | +0.3 | +8.0, -6.0, -1.0 | 1/0/2 |
| 046 | decay vs static | -5.0 | -8.0, +8.0, -15.0 | 1/0/2 |
| 046 | decay vs naive | -6.7 | -6.0, -5.0, -9.0 | 0/0/3 |
| 046 | cap vs static | +4.3 | +6.0, +6.0, +1.0 | 3/0/0 |
| 046 | cap vs naive | +2.7 | +8.0, -7.0, +7.0 | 2/0/1 |
| 046 | cap vs decay | +9.3 | +14.0, -2.0, +16.0 | 2/0/1 |
| 050 code | decay vs static | +1.8 | -1.0, -8.0, +15.0, -1.0, +4.0 | 2/0/3 |
| 050 code | decay vs naive | -2.2 | -1.0, -11.0, +6.0, -7.0, +2.0 | 2/0/3 |
| 050 code | discount vs static | +3.0 | +0.0, +0.0, +11.0, +5.0, -1.0 | 2/2/1 |
| 050 code | discount vs naive | -1.0 | +0.0, -3.0, +2.0, -1.0, -3.0 | 1/1/3 |
| 050 code | discount vs decay | +1.2 | +1.0, +8.0, -4.0, +6.0, -5.0 | 3/0/2 |
| 050 math | decay vs static | +0.3 | -7.0, -2.0, +10.0 | 1/0/2 |
| 050 math | decay vs naive | +4.3 | +2.0, +2.0, +9.0 | 3/0/0 |
| 050 math | cap vs static | +2.0 | -7.0, -2.0, +15.0 | 1/0/2 |
| 050 math | cap vs naive | +6.0 | +2.0, +2.0, +14.0 | 3/0/0 |
| 050 math | cap vs decay | +1.7 | +0.0, +0.0, +5.0 | 1/2/0 |

## Causal replay

EXP-061 reruns the EXP-015 generator. Historical outcome regressions use two separately fitted linear models. Full X uses the six deployment covariates. Known basis additionally supplies the exact nonlinear baseline feature from the generator. The last column uses the original lift gap as denominator.

| In-support policy | Mean lift | Gap closed |
| --- | ---: | ---: |
| aipw | 0.49661 | — |
| full_x | -0.01028 | -11.9% |
| known_basis | 0.52368 | 106.0% |
| naive | 0.04355 | — |

Only the simulator prior's directional component changes. Every entry is a mean of five within-seed ratios to the historical grid optimum. Negative means worse than no action. The final columns give the first tried budget clearing 90% for each oracle.

| Shift | Direction | 0 | 25 | 75 | 200 | 500 | Grid crossing | Exact crossing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | informed | 94.9% | 94.0% | 98.2% | 99.3% | 99.8% | 0 | 0 |
| 0.0 | removed | 94.9% | 94.0% | 98.2% | 99.3% | 99.8% | 0 | 0 |
| 0.0 | reversed | 94.9% | 94.0% | 98.2% | 99.3% | 99.8% | 0 | 0 |
| 0.5 | informed | 90.8% | 93.0% | 97.0% | 98.9% | 99.4% | 0 | 0 |
| 0.5 | removed | 87.9% | 91.0% | 96.8% | 98.7% | 99.4% | 25 | 25 |
| 0.5 | reversed | 83.5% | 87.8% | 95.6% | 98.2% | 99.2% | 75 | 75 |
| 1.0 | informed | 82.3% | 90.2% | 97.4% | 98.9% | 99.3% | 25 | 25 |
| 1.0 | removed | 59.3% | 80.8% | 96.5% | 98.7% | 99.3% | 75 | 75 |
| 1.0 | reversed | 26.0% | 62.2% | 93.4% | 98.4% | 99.2% | 75 | 75 |
| 1.5 | informed | 80.3% | 90.6% | 98.5% | 99.3% | 99.5% | 25 | 25 |
| 1.5 | removed | 28.3% | 82.2% | 98.1% | 99.3% | 99.5% | 75 | 75 |
| 1.5 | reversed | -44.2% | 62.6% | 97.2% | 99.2% | 99.5% | 75 | 75 |
| 2.0 | informed | 83.2% | 91.6% | 99.1% | 99.6% | 99.6% | 25 | 25 |
| 2.0 | removed | 8.0% | 86.2% | 98.9% | 99.6% | 99.6% | 75 | 75 |
| 2.0 | reversed | -91.7% | 75.5% | 98.5% | 99.6% | 99.7% | 75 | 75 |
