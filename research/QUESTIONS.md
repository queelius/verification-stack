# Living Research Question & Hypothesis Registry

Updated 12 December 2026 UTC. This registry keeps the original decision rules. The current readings draw on [the reassessment](REASSESSMENT.md), [study notes](COMPARISON_NOTES.md) and [evidence ledger](evidence.jsonl). An open question can have strong evidence on one component. A missed joint criterion does not establish its converse.

### Status Legend
- `open` — Defined with explicit falsification criterion; not yet tested at a decisive scale.
- `micro-validated` — Core mechanism/invariant verified in code and/or CPU micro-pilot (`EXP-001`), but full target scale remains untested.
- `partially-confirmed` — Confirmed under conditional constraints (e.g., continuous pretraining or warm-start required; see Track 1 §5.5).
- `confirmed` — Passed all preregistered confirmation criteria across decisive scale & multi-seed replicates.
- `falsified` — Failed decisive kill criterion at target scale; pivot or archive in [`research/BACKLOG.md`](BACKLOG.md) Graveyard.

---

## Quick Status Dashboard

| ID | Title | Track / Tier | Status | Linked Experiments |
| :--- | :--- | :--- | :---: | :--- |
| `RQ-01` | SSL-as-RL & Small-Model Weight-Class Punching | Track 1 / Tier 0A | `open` | `EXP-001`, `EXP-012`, `EXP-014`, `EXP-016`, `EXP-018`, `EXP-020`, `EXP-022`, `EXP-024`, `EXP-026`, `EXP-028`, `EXP-030`, `EXP-032`, `EXP-033`, `EXP-034`, `EXP-036`, `EXP-037`, `EXP-040`, `EXP-044`, `EXP-047`, `EXP-049`, `EXP-051`, `EXP-053`, `EXP-055`, `EXP-056`, `EXP-057`, `EXP-058`, `EXP-059`, `EXP-060`, `EXP-062`, `EXP-063`, `EXP-064`, `EXP-065`, `EXP-067`, `EXP-069`, `EXP-070`, `EXP-071`, `EXP-073` |
| `RQ-02` | Structural Verification Asymmetry & Grounded Inversion | Track 2 / Tier 0B | `open` | `EXP-013`, `EXP-017`, `EXP-019`, `EXP-021`, `EXP-023`, `EXP-025`, `EXP-027`, `EXP-029`, `EXP-031`, `EXP-035`, `EXP-038`, `EXP-039`, `EXP-041`, `EXP-045`, `EXP-048`, `EXP-052`, `EXP-054`, `EXP-058`, `EXP-060`, `EXP-062`, `EXP-063`, `EXP-066`, `EXP-068`, `EXP-071`, `EXP-072`, `EXP-073`, `EXP-074`, `EXP-075` |
| `RQ-03` | Compressing Slow Verification & Quarantining Epistemic Remainder | Track 3 / Tiers 1–3 | `open` | `EXP-015`, `EXP-042`, `EXP-043`, `EXP-046`, `EXP-050`, `EXP-060`, `EXP-061` |
| `RQ-04` | Learning decisions from observed sequences | Cross-track | `open` | `EXP-064`, `EXP-065`, `EXP-066`, `EXP-067`, `EXP-068`, `EXP-069`, `EXP-070`, `EXP-071`, `EXP-072`, `EXP-073`, `EXP-074`, `EXP-075` |
| `H1` | Cold-Start Support vs. On-Policy Transfer (`I2-Hybrid` Bridge) | Cross-Track (1 & 3) | `open` | `EXP-001`, `EXP-012`, `EXP-014`, `EXP-016`, `EXP-018`, `EXP-020`, `EXP-022`, `EXP-026`, `EXP-028`, `EXP-030`, `EXP-032`, `EXP-033`, `EXP-036`, `EXP-037`, `EXP-040`, `EXP-044`, `EXP-047`, `EXP-049`, `EXP-051`, `EXP-053`, `EXP-055`, `EXP-056`, `EXP-057`, `EXP-059`, `EXP-060`, `EXP-062`, `EXP-063` |
| `H1a` | Strictly Proper Brier (`R3`) vs. Binary Exact-Match (`R1`) Starvation | Track 1 | `micro-validated` | `EXP-001`, `EXP-014`, `EXP-016`, `EXP-018`, `EXP-020`, `EXP-022`, `EXP-024`, `EXP-002`, `EXP-060` |
| `H1b` | Parametric De-Congestion (`160M` + Latent CoT vs. `410M` NTP) | Track 1 | `open` | `EXP-001`, `EXP-016`, `EXP-018`, `EXP-020`, `EXP-022`, `EXP-026`, `EXP-028`, `EXP-030`, `EXP-056`, `EXP-002`, `EXP-060` |
| `H1c` | Teacher-Free Compute-Elastic Filter (`T2-self`) vs. `T2-scale` / `T1` / `T0` | Track 1 | `open` | `EXP-001`, `EXP-026`, `EXP-028`, `EXP-030`, `EXP-057`, `EXP-002`, `EXP-003`, `EXP-060` |
| `H2` | Cross-Modal Stealth-Goodhart Defense Against Correlated Priors | Cross-Track (2 & 3) | `open` | `EXP-013`, `EXP-017`, `EXP-019`, `EXP-021`, `EXP-023`, `EXP-025`, `EXP-027`, `EXP-029`, `EXP-031`, `EXP-035`, `EXP-038`, `EXP-039`, `EXP-041`, `EXP-045`, `EXP-048`, `EXP-052`, `EXP-054`, `EXP-060`, `EXP-062`, `EXP-063` |
| `H3` | Quasi-Experimental Replay + Co-Adaptive Sim Causal Latency Floor | Cross-Track (2 & 3) | `open` | `EXP-015`, `EXP-042`, `EXP-043`, `EXP-046`, `EXP-050`, `EXP-060`, `EXP-061` |

Use the [generated index](LEDGER_STATUS.md) for complete counts and the [priority queue](BACKLOG.md) for next steps. The older evidence arguments are preserved at `efe8214:research/QUESTIONS.md`. Full-scale plans EXP-002–005 are listed for orientation.

---

## Part A: Core Thesis Questions

### `RQ-01` — SSL-as-RL & Small-Model Weight-Class Punching
- **Current status** is `open`. Extra computation helps on some tasks. The full small-model test still needs matched inference costs and all specified controls.
- **Question:** Can framing self-supervised next-token prediction as RL over unsupervised latent chain-of-thought (`SSL-as-RL`) enable small models ($N$ parameters) to match or beat $2.5\times$–$6\times$ larger dense NTP models at $\le 1.0\times$ matched inference FLOPs without teacher distillation?
- **Falsification Criterion:** ([`01-ssl-as-rl-latent-cot.md §5.5`](../01-ssl-as-rl-latent-cot.md)) Falsified if, at controlled from-scratch (`160M` vs. `410M`/`1.0B` on 2B tokens) and continued-pretraining (`Qwen2.5-0.5B/1.5B`) scales on Regime 1 algorithmic tasks, no small-model latent-CoT RL arm simultaneously beats (a) FLOPs-matched pause-token control `B3` by $\ge 3$ pp and (b) FLOPs-matched larger NTP baseline `B2` (`410M`) at $\le 1.0\times$ `B2` inference FLOPs, while passing causal thought faithfulness ($\Delta\text{NLL}_{\text{swap}} > 0.15$ nats, $\Delta\text{NLL}_{\text{trunc}} > 0$, monotonic OOD depth scaling) and expanding OOD `pass@64`.
- **Current evidence.** [EXP-014/024/026/028/033](REPLAY_RESULTS.md#reading-and-routing) distinguish recovering from a poor note placement from beating a clean direct baseline at equal cost. [EXP-062](REPLAY_RESULTS.md#draft-routing) changes which answers a reader sees. [EXP-063](REPLAY_RESULTS.md#equal-review-budgets) measures the gain over random assignment at two reader budgets. Total inference cost remains unknown.
- **Still needed.** Match direct, assisted, pause and continuous performance on unseen tasks with actual routing, prefill, generation and replay costs. Keep the same reader and prompt information on both sides.

### `RQ-02` — Structural Verification Asymmetry & Grounded Inversion
- **Current status** is `open`. Some local propositions can be checked cheaply. Coverage of natural errors and transfer of generated tasks remain unresolved.
- **Question:** Outside math and software unit tests, can the 8 structural verification mechanisms (grounded real-artifact inversion, NP witnesses/autoformalization, conservation/PDE residuals, primal–dual gaps, grounded round-trips, sandboxed execution, mechanical-leaf adversaries, MDL compression) provide zero-false-positive Tier 0B gates without collapsing into cold-start $\sigma=0$ or Hadamard ill-posedness?
- **Falsification Criterion:** Falsified if, in a non-math/code synthesis domain (`EXP-004`: Scientific PDE solver synthesis or Executable Contract/Tax PoV auditing), lexicographically gated Tier 0B structural verifiers fail to sustain rising held-out ground-truth accuracy over $10^3+$ RL steps or collapse via unphysical/loophole false positives despite physical/formal priors $\Omega_{\text{prior}}(y)$.
- **Current evidence.** [EXP-060](REPLAY_RESULTS.md#arithmetic) shows selection removes an entire failure family. [EXP-062](REPLAY_RESULTS.md#draft-routing) shows an unchanged success rate can hide more failures getting through a visible test. [EXP-063](REPLAY_RESULTS.md#equal-review-budgets) bounds the gain if only flagged answers can change.
- **Still needed.** Test a fixed task relation on an incoming population and a held-out family. Measure the benefit of a warning separately from a correction and from recomputation.

### `RQ-03` — Compressing Slow/Delayed Verification & Quarantining the Epistemic Remainder
- **Current status** is `open`. The delayed-label studies show changes in training rewards and controller behavior. No general causal latency floor has been measured.
- **Question:** For domains with verification latency $\tau \in [10^5, 10^8]\,\text{s}$ (medicine, macroeconomics, materials, novels), can a recalibrated Tier 1–3 funnel (chronological/quasi-experimental replay + recalibrated surrogates + Multi-Fidelity GFlowNets + CCMV auto-decaying milestones + Debate/Peer Prediction) yield compounding real-world lift while exposing irreducible normative/causal trade-offs cleanly to humans?
- **Falsification Criterion:** Falsified if, across $\ge 3$ slow recalibration epochs in a realistic simulator or live anchor (`EXP-005`), the multi-tier funnel fails to (a) outperform naive top-$K$ proxy promotion in real hit-rate per dollar-day, or (b) automatically detect and decay a Goodharted proxy milestone via CCMV / Anchor-and-Drift before terminal objective turns negative.
- **Current evidence.** [EXP-042/043/046/050](REPLAY_RESULTS.md#delayed-feedback) restrict controller access to labels. [EXP-061](REPLAY_RESULTS.md#causal-replay) varies a prior in a synthetic intervention problem. These studies did not run the full EXP-005 comparison with top-$K$ promotion on real hit-rate per dollar-day. Missing a component study’s own threshold does not decide RQ-03.
- **Still needed.** Define label arrivals and the estimand. Compare matched evidence budgets and interventions with independent outcomes.

### `RQ-04` — What does predicting a record of decisions teach?
- **Current status** is `open`. [Research note](NAVIGATION.md) · [Generated results](NAVIGATION_RESULTS.md). The encyclopedia studies share one archive. The final transfer test also uses two citation graphs.
- **What helps finish a route?** [EXP-064](prereg/EXP-064.md) measured whether a human click allowed a perfect continuation. [EXP-065](prereg/EXP-065.md) found that keeping goals paired with actions helped forecast clicks and finish new journeys. A two-click lookup reversed the policy ranking. [EXP-066](prereg/EXP-066.md) reproduced this and compared ways to spend a limited number of checks.
- **Does the opening depend on the goal?** [EXP-067](prereg/EXP-067.md) found value beyond recorded final links but missed the distant opening test. [EXP-068](prereg/EXP-068.md) required different openings at the same distance. Matching a supplied pair and finding the moves gave different rankings.
- **Which relationships did the learner use?** [EXP-069](prereg/EXP-069.md) fixed the learner and pair count while leaving coverage unequal. [EXP-070](prereg/EXP-070.md) aligned article frequencies and found small gains for link vectors. [EXP-071](prereg/EXP-071.md) traced the apparent click advantage on random samples to the tie rule when a goal vector was missing.
- **What does a costly choice reveal?** [EXP-072](prereg/EXP-072.md) recovered destination pairings even from two unfinished trips whose first moves forfeited a shortest route to either goal. [EXP-073](prereg/EXP-073.md) trained on these pairs. It beat a random orientation control but completed fewer trips than plain word overlap.
- **Where did the loss occur?** [EXP-074](prereg/EXP-074.md) traced the recorded loss to decisions near the end. Too few unrecorded goals qualified for the separate test.
- **Does the ordering transfer?** [EXP-075](prereg/EXP-075.md) found a different ordering for word similarity and outdegree on Cora. The CiteSeer primary panel was too small.
- **Question.** When do the relationships preserved in a record let a learner make better decisions on new tasks? A human author can condense years of work into a few sentences. A trajectory, a sequence of measurements and the links an editor adds between articles can carry different parts of that information. Specify what was observed, how it was selected, and which independently scored decisions it should improve.
- **Test.** Preserve the observations and the cost of using them. Break the relationship to the goal, or change what is recorded, and test both predictive loss and decisions under a new constraint. Compare a policy that can exploit local regularities. Give each goal and budget an explicit score.
- **Failure criterion.** Reject a proposed transfer mechanism for the tested setting if it improves prediction but misses its registered decision threshold on unseen tasks. A successful comparison within one archive leaves generalization across sources, tasks and scales open.

---

## Part B: Deep Cross-Track Hypotheses & Sub-Hypotheses

### `H1` — Cold-Start Support vs. On-Policy Transfer (Continuous-Pretraining $\to$ Hybrid RL Bridge)
- **Current status** is `open`. The proposed continuous-pretraining to hybrid-RL bridge lacks a decisive comparison.
- **Claim ([`00-unified-framework.md §4 Tension 1`](../00-unified-framework.md)):** Pretraining a small model with differentiable continuous latent computation (`B4` / `PonderLM-2` / `Huginn` style) followed by strictly on-policy hybrid RL (`I2-Hybrid` / `HRPO`) on teacher-free compute-elastic tokens (`T2-self`) simultaneously breaks through the discrete RL cold-start support wall AND preserves cross-domain transfer geometry destroyed by off-policy teacher SFT distillation (`B5`).
- **Falsification Criterion:** On matched small backbones (`160M` from-scratch; `Qwen2.5-0.5B/1.5B-Base`), compare (a) cold-start discrete RL (`I1`), (b) off-policy 7B-distilled SFT + RL (`B5`), and (c) continuous latent pretraining + on-policy hybrid RL (`I2-Hybrid`). **Confirm `H1`** iff (c) strictly outperforms (a) on OOD algorithmic `pass@64` ($d=6,8$) AND strictly outperforms (b) on non-target transfer domains (coding, general QA, PCA latent preservation) at matched inference FLOPs. **Falsify `H1`** if (c) fails either inequality.
- **Current evidence.** [EXP-047/049](REPLAY_RESULTS.md#transfer) show less relative L2 movement and a specific SVAMP result with full updates. Direct Cloze ties and code results constrain the interpretation. [EXP-057](REPLAY_RESULTS.md#raw-code) separates training from note use.
- **Still needed.** Match data retention, target exposure, format, training work and supervision. Evaluate direct transfer separately from reading notes and test the actual hybrid transition.

### `H1a` — Strictly Proper Brier Reward (`R3`) vs. Binary Exact-Match (`R1`) Variance Starvation
- **Current status** is `micro-validated`. The pilot showed reward variation. It could not establish improved reasoning or long-run calibration.
- **Claim ([`01-ssl-as-rl-latent-cot.md §1.3, §5.4`](../01-ssl-as-rl-latent-cot.md)):** On small models with low base accuracy, binary exact-match reward `R1` suffers catastrophic zero-variance group collapse ($\sigma = 0$) and calibration degradation, whereas bounded strictly proper token-level Brier-score gain `R3` ($\text{BS}(q,v^*)=2q(v^*)-\sum_v q(v)^2-1\in[-2,0]$) anchored to frozen $p_{\theta_{\text{ref}}}$ eliminates $\sigma=0$ starvation, avoids $-\infty$ log-likelihood tail variance, and preserves Regime 3 aleatoric calibration.
- **Falsification Criterion:** Falsified if `R3` fails to reduce `sigma=0` group fraction relative to `R1` on small models, yields higher gradient variance / worse Regime 3 ECE than `R1`/`R2`, or underperforms `R2` (clipped log-gain) on both Hard-BPB and Regime 1 accuracy across `EXP-002`.
- **Current evidence.** [EXP-001](../phase1_pilot/results/micro_pilot_metrics.json) records zero variation under the binary reward and variation under Brier. [EXP-006](REPLAY_RESULTS.md#reading-and-routing) limits capability claims. The clipped log gain has a [counterexample to strict propriety](../01-ssl-as-rl-latent-cot.md).
- **Still needed.** Compare R1, R2 and R3 after the task is learned above a prompt-blind control. Separate group variation, useful gradients and predictive calibration.

### `H1b` — Parametric De-Congestion (`160M` + Latent Compute vs. `410M` NTP)
- **Current status** is `open`. The intended parameter-scale comparison remains outstanding.
- **Claim ([`00-unified-framework.md §2.1`](../00-unified-framework.md)):** Decomposing parameter capacity into parametric memory ($N_{\text{mem}}$) and serial algorithmic depth ($N_{\text{comp}}$), offloading serial computation into temporal latent steps during from-scratch pretraining (`B4`/`I2`) frees weights for factual knowledge and allows a `160M` model to match/beat a `410M` (`2.5×`) standard NTP baseline at $\le 1.0\times$ inference FLOPs on algorithmic tasks while preserving Regime 3 calibration.
- **Falsification Criterion:** Falsified if in `EXP-002` (`160M` vs. `410M` on 2B tokens), neither `B4` nor `I2-Hybrid` nor `RL-R2/R3` matches `410M` (`B2a`) accuracy/Hard-BPB at $\le 1.0\times$ `410M` inference FLOPs on Regime 1, or if `B4`/`I2` degrades Regime 3 factual/aleatoric recall relative to `B1` (`160M` NTP).
- **Current evidence.** [The pilot and routing controls](REPLAY_RESULTS.md#reading-and-routing) document undertraining and the difference between a positive point estimate and the specified minimum gain. [EXP-056](REPLAY_RESULTS.md#loop-controls) has a fixed-position solution.
- **Still needed.** Preregister the full parameter, token and inference-cost ladder, including the pause and continuous controls and negative tests for shortcuts.

### `H1c` — Teacher-Free Compute-Elastic Filtering (`T2-self`) vs. Cross-Scale (`T2-scale`), Entropy (`T1`), & All-Token (`T0`)
- **Current status** is `open`. Training-token selection and inference routing answer different questions.
- **Claim ([`01-ssl-as-rl-latent-cot.md §4.1, §5.4`](../01-ssl-as-rl-latent-cot.md)):** Selecting top-20% tokens via strictly teacher-free within-group predictive-gain standard deviation (`T2-self`, $\sigma > 0$) filters out both predictable syntax (~80% of tokens) and irreducible aleatoric noise (Regime 3), capturing the majority of cross-scale teacher-filter lift (`T2-scale`) while strictly beating raw entropy filtering (`T1`) and all-token updates (`T0`) per training FLOP.
- **Falsification Criterion:** Falsified if (a) `T2-self` fails to beat `T0` and `T1` at matched training FLOPs on Regimes 1 & 2, or (b) `T2-scale` outperforms `T2-self` by $>5$ pp while `T2-self` fails to beat `B3` (showing external teacher token selection is required).
- **Current evidence.** [EXP-026/028/030](COMPARISON_NOTES.md#what-the-early-controls-taught-us) test route selection. A feature that distinguishes a random die prompt need not predict the effect of extra computation.
- **Still needed.** Compare T2-self, T2-scale, T1 and T0 at matched training cost. Use held-out within-policy action differences to evaluate a runtime gate.

### `H2` — Cross-Modal Structural Decorrelation + Inverse-Scaling Oversight Against Low-KL Stealth Goodharting
- **Current status** is `open`. The proposed defense has conditional successes. The full hidden-failure and detection criterion is unresolved.
- **Claim ([`00-unified-framework.md §4 Tension 2`](../00-unified-framework.md)):** Same-corpus LLM ensembles (WCO/UWO, BTS) share correlated pretraining priors and fail silently against **low-KL stealth Goodharting**. Neutralizing stealth Goodharting requires cross-modal decorrelation: (i) deterministic Tier 0B programmatic committees (`PAJAMA` + metamorphic `IPT`), (ii) pretraining/retrieval-isolated neural surrogates, and (iii) Peer Prediction (inverse scaling against deception, `2601.20299`) paired with 2% out-of-band randomized ground-truth spot-audits.
- **Falsification Criterion:** On a synthesis benchmark with known hidden ground truth and injected decoy traps (`BL-03` synthetic CPU testbed $\to$ `EXP-004` full scale), run GRPO KL-sweeps (`Gao et al.` protocol) comparing (a) a $K$-model same-corpus LLM WCO/UWO ensemble against (b) the modality-decorrelated stack + 2% randomized spot-audits. **Confirm `H2`** iff (b) cuts stealth-Goodhart FP escape rate by $\ge 50\%$ at matched gold reward and triggers drift alerts before gold reward turns negative. **Falsify `H2`** if (b) matches (a)'s overoptimization collapse curve.
- **Current evidence.** [EXP-038/054](REPLAY_RESULTS.md#judge-scores-and-selection) separate score shifts from rankings. In [EXP-041](REPLAY_RESULTS.md#monitoring) selection regret fell as the incidence of hidden bugs increased. [EXP-048/052](REPLAY_RESULTS.md#policy-outcomes) missed joint targets.
- **Still needed.** Compare the proposed package with strong single judges, execution alone and a matched false-alarm baseline under the same label cost and training conditions.

### `H3` — Quasi-Experimental Replay + Co-Adaptive Simulation Quantifies an Irreducible Causal Latency Floor
- **Current status** is `open`. Supplying the simulator with the direction of the shift changes the measured pilot budget. The runs do not identify a universal time or sample minimum.
- **Claim ([`00-unified-framework.md §4 Tension 3`](../00-unified-framework.md)):** Replacing naive masked observational replay (which collapses under clinician ordering leakage and unobserved counterfactuals) with propensity-logged natural-experiment / staggered-rollout replay scored by doubly robust (AIPW) estimators—paired with co-adaptive multi-agent Tier 2 simulation (`The AI Economist` style)—eliminates confounding collapse inside historical propensity support, while tracing a quantifiable minimum Tier 3 interventional budget outside support.
- **Falsification Criterion:** In a structural causal testbed with known ground-truth dynamics, ordering bias / strategic co-adaptation, and logged propensities (`BL-04` synthetic CPU testbed $\to$ `EXP-005` live loop), compare (a) naive masked observational replay, (b) propensity-weighted AIPW quasi-experimental replay, and (c) AIPW replay + co-adaptive Tier 2 simulator + budgeted Tier 3 randomized micro-pilots. **Confirm `H3`** iff (b) eliminates (a)'s in-support confounding collapse AND (c) achieves strictly superior out-of-support interventional lift with a smooth shift-vs-Tier-3-budget Pareto curve. **Falsify `H3`** if (b) fails to beat (a) or (c) matches (b) out-of-support.
- **Current evidence.** [EXP-061](REPLAY_RESULTS.md#causal-replay) reproduces the EXP-015 grid. Equal covariates failed to rescue a misspecified linear regression. Removing directional information changed the first qualifying budget. [The cap study](REPLAY_RESULTS.md#delayed-feedback) cannot attribute the outcome to a nonbinding cap.
- **Still needed.** Separate assignment and audit propensities. Vary adoption rate independently of context shift and model knowledge. Measure elapsed time when timing is the claim.
