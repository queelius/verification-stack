# Prior Art, Related Work & Novelty Positioning (Audited 2026-11-30)

> **Purpose:** Records verified 2022–2026 literature across Tracks 1–3 and pins down the exact **novelty gap** for each proposed mechanism before committing larger GPU budgets or drafting papers.

---

## 1. Track 1 — Ephemeral Prepended Background Context & SSL-as-RL (`RQ-01`, `H1`)

### Closest Existing Work
| Paper | Venue / ID | What It Does | Key Structural Difference From Our Work |
| :--- | :--- | :--- | :--- |
| **Quiet-STaR** (Zelikman et al.) | COLM 2024 (`arXiv:2403.09629`) | Generates per-token thoughts on raw text and optimizes via REINFORCE with a learned mixing head. | Places thoughts **inline** between prefix and target: `[x_{<t}, <think> z_t </think>] -> x_t`. Requires a mixing head to survive inline OOD disruption. |
| **RPT** (Reinforcement Pre-Training) | 2025 (`arXiv:2506.08007`) | Reframes next-token prediction as GRPO next-token reasoning on web text. | Relies on an already-distilled `14B` reasoning init and places thoughts **inline** before `x_t`; uses binary exact-match reward (`R1`, which we showed hits `sigma=0` starvation on small base models, `DE-001`). |
| **RLPT** (Li et al., Tencent) | Sept 2025 (`arXiv:2509.19249`) | Next-segment reasoning RL on general pre-training data without external verifiers. | Places thoughts **inline** between context and target segment. |
| **RLP** (NVlabs) | ICLR 2026 (`arXiv:2510.01265`) | Pretraining RL with EMA information-gain reward (`log p(x_t | x_{<t}, c_t) - log p_EMA(x_t | x_{<t})`). | Closest overall RL objective—**crucially, RLP still evaluates `(x_{<t}, c_t) -> x_t` inline** (wedged between context and next token), whereas we **relocate** `z_t` *before* the prefix (`[z_t, x_{<t}] -> x_t`) and use bounded strictly proper Brier gain (`R3`) against a frozen anchor (`DE-002`). |
| **GenRead** (Yu et al.) | ICLR 2023 (`arXiv:2209.10063`) | Generates a background document from a QA query and prepends it to the question before answering. | Static prompting/SFT for open-domain QA only—no per-token ephemeral erasure, no unsupervised next-token RL, no hard-token filtering. |
| **Coconut** (Hao et al.) / **LT-Tuning** (Liu et al.) | COLM 2025 (`arXiv:2412.06769`) / Feb 2026 (`arXiv:2602.10229`) | Continuous hidden-state latent reasoning + Context-Prediction-Fusion to stabilize recurrent hidden states. | Continuous latent vectors inserted after the prefix (our `EXP-011` `DE-010` showed fixed continuous steps from random init block induction heads unless warm-started from `B1`, verified in `EXP-012`). |
| **LoopRPT** (Tang et al.) | Mar 2026 (`arXiv:2603.19714`) | Reinforcement pre-training specifically for Looped LMs (e.g., Ouro) assigning stepwise RL rewards to recurrent latent loops via EMA teacher. | Validates our Track 1 looped-vs-discrete comparison (`EXP-012`); orthogonal to our discrete prepended-context placement discovery. |
| **Beginning Lock-In Effect (BLE)** | AAAI 2026 | Shows reasoning models suffer strong path dependence from early prefix tokens. | Reinforces why optimizing ephemeral prepended context via RL—and **erasing** it after each hard token—prevents prefix pollution from poisoning downstream text. |

### Clear Novelty Gap (Track 1)
Every major SSL-as-RL / Reinforcement Pre-Training method (**Quiet-STaR**, **RPT**, **RLPT**, **RLP**) evaluates `(x_{<t}, z_t) -> x_t` **inline**, breaking the natural `x_{<t} -> x_t` boundary of pretrained base models (`DE-011`). Conversely, **GenRead** prepends generated context only for static QA without per-token RL or erasure.

**Our contribution — Ephemeral Prepended Background Context SSL-as-RL:** Generate $z_t \sim \pi_\theta(\cdot \mid x_{<t})$ so the thought sees the full prompt, **relocate $z_t$ to the start of the sequence** (`[z_t, x_{<t}] -> x_t`) so the pretrained continuation boundary stays 100% intact, train with bounded strictly proper Brier gain anchored to a frozen reference model, and **erase $z_t$** before advancing. `EXP-012` (`1M`) and `EXP-014` (`Qwen2.5-0.5B`) already show this eliminates inline zero-shot collapse (`+34.5` to `+40.6` pp), beats inline `<think>` RL by `+43.8` pp (`79.8%` vs. `36.0%`), preserves everyday English (`70–72%` vs. `0.0%` for both inline framings), and induces spontaneous, causally faithful multi-hop thoughts (`ΔNLL_swap = +1.28` to `+1.88` nats).

---

## 2. Track 2 — Cross-Modal Defense Against Correlated-Prior Stealth Goodharting (`RQ-02`, `H2`)

### Closest Existing Work
| Paper | Venue / ID | What It Does | Relation to Our Work |
| :--- | :--- | :--- | :--- |
| **Nine Judges, Two Effective Votes** (Kohli, Apple) | May 2026 (`arXiv:2605.29800`) | Proves empirically across 9 frontier LLMs (7 families) that correlated errors collapse a 9-judge panel to **1.9–2.5 effective votes** (Kish $n_{\text{eff}}$); aggregation fixes $\le 11\%$ of the gap. | **Directly motivates `H2`:** proves empirically that same-modality LLM panels lack independence. |
| **Evaluator Ensembles Under Reward Hacking** (Afrin & Shihab) | Aug 2026 (`arXiv:2608.08002`) | Theoretical covariance-geometry analysis proving ensemble means retain **common-mode error** along the all-ones direction while cross-judge disagreement only sees orthogonal noise. | **Exact mathematical diagnosis** of the failure mode we reproduced in `EXP-013` (where WCO/UWO variance shrank `4.1×` at $\rho=0.9$ while stealth FPs hit `58%`). |
| **WCO / UWO Ensembles** (Coste et al.) | ICLR 2024 (`arXiv:2310.02743`) | Min / uncertainty-penalized reward model ensembles against Gao et al. (`2210.10760`) overoptimization. | Our baseline control: works at $\rho=0.0$, breaks at $\rho \ge 0.4$ (`EXP-013`). |
| **Peer Prediction Inverse Scaling** (Qiu, Carroll, & Allen) | Jan 2026 (`arXiv:2601.20299`) | Peer prediction resists deception better as capability gap widens (`0.135B` supervising `8B`). | One orthogonal modality inside our `H2` composite stack (cancels context-independent decoys). |
| **PAJAMA** (`2607.22561`) / **IPT** (`2604.15149`) / **EvilGenie** (`2511.21654`) / **Dynalize** (`2610.13601`) | 2025–2026 | Programmatic judge committees, metamorphic invariance tests, coding reward-hacking benchmarks, and dynamic penalty evolution. | Complementary defenses; none combines partial deterministic checks + isolated surrogate + Peer Prediction + 2% out-of-band CUSUM spot-audits against correlated-prior stealth Goodharting. |
| **Alex's Sister Repo (`verifier-rl`)** | Local (`github.com/queelius/expert-iteration`) | Verifier-anchored RL reducing the Goodhart attack surface (with Hiroshi Fujinoki). | Direct internal synergy to cross-pollinate when scaling `H2` to real LLM judges (`EXP-004`). |

### Clear Novelty Gap (Track 2)
Kohli (`2605.29800`) and Afrin & Shihab (`2608.08002`) establish *why* correlated LLM-judge panels fail via common-mode error. **Our contribution (`H2`)** is an operational, cross-modal cure—combining orthogonal checks (partial programmatic invariants + isolated surrogate + Peer Prediction + 2% randomized out-of-band CUSUM spot-audits)—that cuts stealth FP escape by `91%` and halts overoptimization before true quality turns negative (`EXP-013`). Next validation step: real multi-family LLM judges (`Qwen2.5-7B` + `Llama-3.1-8B` + `Phi-4`).

---

## 3. Track 3 — Causal Interventional Replay & Auto-Decaying Milestones (`RQ-03`, `H3`)

### Closest Existing Work
| Paper | Venue / ID | What It Does | Relation to Our Work |
| :--- | :--- | :--- | :--- |
| **HINDCAST** (Ye et al.) | Jul 2026 (`arXiv:2607.14051`) | Leak-free historical replay of Polymarket prediction markets using frozen pre-$t_0$ snapshots. | Solves **passive prediction** replay; does not address active causal intervention or Lucas strategic shift. |
| **Outcome-Based Forecasting RL** (Turtel et al. `2505.17989`; OpenForecaster `2512.25070`; Levy et al. Oxford 2026) | 2025–2026 | GRPO / proper-scoring-rule RL on historical forecasting archives. | Passive price-taker forecasting; breaks when actions alter outcomes or push outside historical support. |
| **Predictions as Surrogates** (Ji, Lei, & Zrnic) | *Biometrika* 2026 | Revisits classical Prentice surrogate endpoints via Prediction-Powered Inference (PPI) with AI proxies. | **Static** statistical estimation & confidence intervals—does not handle **adaptive RL optimization** hacking a historically valid surrogate endpoint. |
| **PAVs** (Setlur et al., `2410.08146`) / **Multi-Fidelity GFlowNets** (`2306.11715`) | 2023–2024 | Step-level progress advantages and diversity-preserving multi-fidelity active promotion. | Static process verifiers without closed-loop Prentice auto-decay when slow ground truth resolves. |

### Clear Novelty Gap (Track 3)
Existing LLM replay work (**HINDCAST**, **OpenForecaster**, **Turtel et al.**) handles *passive prediction*, while **PPI / Predictions as Surrogates** handles *static* observational inference. **Our contribution (`H3` + `CCMV`)** targets **active RL under delayed feedback**: unifying propensity-logged AIPW replay (in-support), co-adaptive simulation + budgeted randomized micro-pilots (quantifying an irreducible **Causal Latency Floor** outside support), and **Prentice-criterion auto-decaying milestone weights (CCMV)** that automatically quarantine a surrogate endpoint the moment slow Tier 3 outcomes reveal it is being Goodharted (`EXP-015`).

---

## 4. Round 5 Prior-Art Audit Across Active Publication Tracks (Audited `2026-12-22`, Claude Opus 5.6 MCP Review)

> **Audit Note:** Surfaced via Hugging Face Papers + arXiv search during the Round 5 independent Area Chair critique (`claude-opus-5-6`, `/dev/shm/opus56_review_round5.md`). Abstracts/openings checked; a failed search cannot establish novelty. Cite every overlapping paper below explicitly in the corresponding manuscript.

### 4.1 Paper 5 / Delegation & Routing (`EXP-082`, `083`, `085`, `087`, `EXP-091`)
| Paper | arXiv / Reference | Overlap With Our Work | Narrow Potentially New Angle |
| :--- | :--- | :--- | :--- |
| **Learning to Defer** (Mozannar & Sontag) | `arXiv:2006.01862` | Optimal accept/defer threshold when verifier precision beats fallback (`π > s`); classical Chow's reject rule. | Separates a **neutral `PASS` badge** (`Holm p=1.0`, null) from **permission-to-defer prompt scaffolding** (`EXP-085`, `CLM-184`) and tests **output-interface-driven token economics** (full re-emission `-6.1%` on code vs. CoT skipping `-32%` on math vs. `ACCEPT` pointer in `EXP-091`). |
| **FrugalGPT** (Chen et al.) | `arXiv:2305.05176` | Cascading cheap drafts to stronger LLMs via confidence/scoring gates. | Full unselected-stream 3D `(FLOPs, Acc, Hidden-Escapes)` accounting & `λ*` breakeven vs. `solve_scratch` (`EXP-083`, `087`). |
| **AutoMix** (Aggarwal et al.) | `arXiv:2310.12963` | Self-verification-gated small-to-large LLM routing. | Live prospective unified-sandbox escape accounting (`0/9` cells beat scratch at `λ=2` in `EXP-087`). |
| **Unified Routing & Cascading** | `arXiv:2410.10347` | Formalizes routing vs. cascading tradeoffs across cost/quality frontiers. | Direct empirical comparison of `route_draft_self` vs. `perm_pass_fail` / `clean_pass_fail` / `bare_draft` under byte-identical prompts. |
| **When Does Verification Pay Off?** | `arXiv:2512.02304` | Analyzes conditions under which test-time verification yields net accuracy gains. | Explicitly cross-checks prompt-permission confounds and `π - s` sign crossing under fixed prompts. |
| **Easier to Mislead Than to Correct** | `arXiv:2606.01637` | Shows authority/verifier labels raise draft adoption regardless of correctness. | De-confounds bare authority badges (null under neutral scaffolds) from explicit permission-to-defer clauses. |

### 4.2 Standalone Sensor Representation Paper (`EXP-076`–`078`, `084`, `086`, `088`, `EXP-090`)
| Paper | arXiv / Reference | Overlap With Our Work | Narrow Potentially New Angle |
| :--- | :--- | :--- | :--- |
| **Cross-Dimensional HAR Pretext** | **`arXiv:2010.13713`** | **Uses the exact same two datasets (UCI HAR + MotionSense)** with a cross-axis sensor prediction pretext! Must cite prominently and compare protocols. | Documents the **clock-synchronization proxy-vs-decision reversal** (`33/33` subjects across 4 encoders), full-rank phase geometry (`DE-031`), and **orbit amplitude `[mean, amp]` as recovered activity signal** amortized to `1×` FLOPs (`EXP-086`, `088`; subject to `EXP-090` whitening & untrained-teacher controls). |
| **Self-Supervised Label Augmentation (SLA)** | **`arXiv:1910.05872`** | Multi-transform self-supervision and distilling multi-transform inference into a single pass (alongside Data Distillation). | Unlabeled orbit-moment `[mean, amp]` distillation specifically rescuing synchronized-sensor phase entanglement. |
| **Frame Averaging** (Puny et al.) | `arXiv:2110.03336` | Exact group-orbit averaging to build invariant representations from non-invariant backbones. | Extends orbit mean to `[mean, amp]` (`EXP-086`) and amortizes `16×` orbit inference to `1×` student (`EXP-088`). |
| **Equivariant SSL** (Dangovski et al.) | `arXiv:2111.00899` | Partial invariance / equivariance beating strict invariance on downstream tasks. | Explains interior `α` mixing via `α²` multi-task weight on temporal targets + orbit amplitude extraction. |
| **Whitening SSL (`W-MSE`)** / **VICReg** | `arXiv:2007.06346` / `arXiv:2105.04906` | Decorrelation/whitening of representation coordinates during SSL. | Directly explains our `EXP-088` `orbit_distill_1x_d` PCA-target whitening confound hypothesis (dissected in `EXP-090`). |
| **RankMe** (Garrido et al.) | `arXiv:2210.02885` | Label-free effective-rank quality diagnostics for SSL representations. | Our `EXP-088` shows phase-variance diagnostics fail across architectures (capacity Simpson's paradox) and across methods (`aux_orbit_joint` vs. `distill_d`), retiring it for model selection. |

### 4.3 Verifier-Free Background-Deletion Notes (`EXP-079`–`081`, `089`, `EXP-092`) — Most Exposed Track
| Paper | arXiv / Reference | Overlap With Our Work | Narrow Potentially New Angle |
| :--- | :--- | :--- | :--- |
| **InfoMem** | **`arXiv:2606.03329`** | **Rewards memory construction via answer log-likelihood gain with vs. without memory** — essentially identical to our continuation-LL reward signal! Do **not** claim "likelihood-rewarded notes" as novel. | Only viable novel angle: demonstrating empirically that **total-NLL memory rewards saturate on non-state / shared-context content** (`EXP-089` Stage 2: `+0.009` nats swap-sensitive gain despite `+4.99` nats total gain, `swap_ed` down `-28.5%`) and testing a **sibling-contrastive reward** fix (`EXP-092`). |
| **RECAP** | **`arXiv:2611.31258`** | Preserving full-context continuation behavior under compact memory/context compression. | Exposes failure modes under strict frozen-reader background deletion (`[Z, L]`) against raw-span / `literal_head` / `literal_tail` baselines. |
| **PCRL** (RL Prompt Compression) | `arXiv:2308.08758` | RL-trained discrete prompt compression for frozen LLMs. | Multi-branch hindsight trap (`EXP-079`) + total-NLL state-vs-palette objective flaw (`EXP-089`, `092`). |
| **Nano-Capsulator** | `arXiv:2402.18700` | Prompt/context compression into short natural-language capsules preserving downstream semantics. | Counterfactual swap-specificity & derangement decomposition separating distractor filtering from state tracking. |
| **Quiet-STaR** / **BoLT** / **TRIP** | `arXiv:2403.09629` / `2503.18866` / `2612.05253` | Continuation-likelihood thought optimization (`Quiet-STaR`), MC-EM discrete thoughts (`BoLT`), prepended intact-prefix thoughts (`TRIP`). | Strict deleted-background `[Z, L]` evaluation against verbatim slices and raw-span baselines. |

---

## 5. Round 6 Prior-Art Audit — Track 1 (Paper 5) & Track 2 (Group-Orbit Boundary) (Audited `2026-12-22`, Claude Opus 5.6 Review)

> **Audit Note:** Surfaced during the Round 6 independent Area Chair critique (`claude-opus-5-6`, `/dev/shm/opus56_review_round6.md`, `#252`, `$3.25` list cost across 14 web searches). Abstracts/summaries checked; a failed search cannot establish novelty. All 11 citations below must be positioned explicitly in Paper 5 (Track 1) and any Track 2 boundary note.

### 5.1 Track 1 — Paper 5 (`EXP-082`, `083`, `085`, `087`, `091`, **`EXP-094`**)
| Paper | arXiv / Reference | Overlap With Our Work | Narrow Potentially New Angle (Verified in `EXP-094`) |
| :--- | :--- | :--- | :--- |
| **Revision or Re-Solving?** (COLM 2026) | **`arXiv:2604.01029`** | Separates re-solving from draft content and shows weak code drafts can hurt downstream accuracy (no accept-token arm in examined sections). | Controlled separation of neutral badge, permission wording, and asymmetric vs. symmetric 1-token output interfaces on same-task `(d+, d-)` pairs (`EXP-094`). |
| **Systematic Overcorrection in Code Review** | **`arXiv:2603.00539`** | Finds that asking LLMs for explanations and fixes during code review raises misjudgment — **directly predicting `d+` overcorrection under `inspect_then_accept`**. | **`EXP-094` `K3` (`DE-035`) directly confirms this prediction `0/16`**: `clean_inspect_accept` gains `+20.2..+36.8 pp` on `d-` on `Qwen-7B/14B` ONLY by overcorrecting `d+` by `-11.8` to `-27.5 pp` at `2.0–2.7×` FLOPs, while hurting `Phi-4` on `d-` (`-20.2..-51.5 pp`). |
| **Code Monitor Red Teaming** | **`HF:2607.20852`** (`huggingface.co/papers/2607.20852.md`) | Studies code drafts that pass public/visible tests while failing hidden tests (`d-` hidden escapes). | Quantifies reader adoption & threshold saturation on naturally sampled `(d+, d-)` pairs with measured $\pi_{\text{nat}}$ (`MBPP+` `81.8%`, `HumanEval+` `67.2%`). |
| **Framing Effects in Security Review** | **`arXiv:2603.18740`** | Measures how prompt framing alters LLM security code review verdicts. | Isolates permission-to-defer compliance (`Llama-8B` & `Qwen-7B/14B` `100%/100%`) from neutral asymmetric-shortcut threshold shift (`Qwen-7B/14B` only; `0/4` rubber-stamping) and symmetric 1-token recovery. |
| **Threshold vs. Sensitivity in LLMs** | **`arXiv:2603.14893`** | Applies signal-detection separation of decision criterion (threshold) vs. sensitivity ($d'$) to LLM judgments. | Demonstrates via first-token log-prob margin AUROC (`0.66–0.81`) that internal correctness signal survives **even when greedy decoding is saturated at `100%/100%` ceiling** (`EXP-094` `K2`). |
| **Hidden-State Probes of Code Correctness** | **`arXiv:2612.01106`** | Trains hidden-state probes for within-task code correctness, reaching ~`0.64` within-task AUROC on instruct models. | Zero-training first-token log-prob margin (`log p(ACCEPT) - log p(REJECT / code_fence)`) reaches **`0.716–0.824`** within-task AUROC across `Qwen-7B/14B` and `Phi-4` (`EXP-094` `K2`). |

### 5.2 Track 2 — Group-Orbit Pretext & Post-Hoc Invariance (`EXP-076`–`078`, `084`, `086`, `088`, `090`, **`EXP-093`** — Track 2 CLOSED)
| Paper | arXiv / Reference | Overlap With Our Work | Relation to Track 2 Boundary Closure (`EXP-093`, `DE-034`) |
| :--- | :--- | :--- | :--- |
| **Post-Training Augmentation Invariance** | **`arXiv:2505.11702`** | Closest direct threat to Thesis A: trains a small post-hoc adapter on a frozen backbone and lifts rotated STL-10 accuracy from `71%` to `94%`. | `EXP-093` Stage A falsified Thesis A before Stage B (`G2` dense gap `+0.0112`, `G3` GAP gap `-2.41 pp`, `DE-034`), closing Track 2 cleanly without competing against `2505.11702`. |
| **Data Distillation** | **`arXiv:1712.04440`** | Distills multi-transform ensemble inference into a single `1×` student. | Direct ancestor of `EXP-088`/`090`'s `1×` orbit-distillation student (where `EXP-090` proved `distill_d` gains came from PCA-target whitening). |
| **Soft Equivariance Regularization** (ICLR 2026) | **`arXiv:2603.06693`** | Shows equivariance in deeper layers hurts linear evaluation and moves equivariance to intermediate layers. | Directly explains our `EXP-090` vs. `EXP-093` boundary: flattening into a small vector (`cnn_d16`) forces phase into the readout, whereas `ResNet18D4` + GAP discards `D4` phase for free (`0.08%` vs. `0.09%`, `DE-034`). |
| **Split Invariant-Equivariant Learning** | **`arXiv:2302.10283`** | Splits a shared trunk into separate invariant and equivariant heads. | Directly motivated `EXP-093`'s `joint_trunk` (`G5`) gate (not needed after Stage A closed Track 2 on `G1`–`G3`). |
| **Transformed-Image Reconstruction** | **`arXiv:2503.18753`** | Shared-trunk equivariant reconstruction + invariant representation learning. | Same shared-trunk competitor class as `2302.10283`; cited to scope our Track 2 boundary closure honestly. |

---

## 6. Round 8 Prior-Art Audit — SDT Criterion Steering, First-Token Verdict Mass, Sycophancy & Judge Calibration (Audited `2026-12-24`–`2026-12-25`)

> **Audit Note:** Surfaced during the Round 8 ambition & novelty audit (`#286`–`#290`) prior to `EXP-095` and `EXP-096`. Abstracts/summaries checked; full PDFs must be read before final manuscript submission. A negative search cannot establish novelty.

| Paper | arXiv / Reference | Overlap With Our Work | Exact Boundary / Relation to `EXP-095` & `EXP-096` |
| :--- | :--- | :--- | :--- |
| **Sensitivity or Criterion? Measuring and Moving When Language Models Act (FlipAct)** | **`arXiv:2610.15415`** | Separates SDT sensitivity ($d'$) vs. decision criterion ($c$) in LLM tool-use action decisions and moves criterion via activation steering / self-distillation. | **Do not claim general SDT $(d', c)$ framing as novel.** Our `EXP-095` studies code/math draft oversight under de-confounded `Badge × Permission × Paraphrase × Cross-Drafter` prompts (`E1` `PACKAGE_INTERACTION`, `E2` `H1` `PURE_THRESHOLD_SHIFT` 2+2 split), shows offline step-0 margin routing succeeds (`81.3%–84.7%`) while live step-0-only logit bias fails via BPE fragment escape (`DE-037`), and replicates `H5` `12/12` (`100%`) family sign reversal. |
| **Prior Audit-Repair Context Shifts LLM Verifier Thresholds Toward Leniency** | **`arXiv:2608.16003`** | Shows prior audit-repair history lowers false alarms via criterion leniency in LLM verifiers. | Complementary criterion-shift mechanism (history-driven leniency vs. our instruction/permission-clause leniency under zero-history single-turn draft oversight). |
| **Beyond Accuracy: Procedural Traces Shift Overseer Criteria** | **`arXiv:2609.18204`** | Demonstrates that trace verbosity shifts overseer decision criteria toward rejection. | Directly relevant to `EXP-095` `E1` (`drop_brief_steps` vs. `deference_follow` main effects & Phi-4 `-36.7` token drop) and `EXP-094`/`095` `H5` (`inspect_then_accept` opposite-sign family shift). |
| **The First Token Is Not the Verdict** | **`arXiv:2610.00054`** | Shows some LLM judges (e.g., Qwen3) fail to place probability mass on verdict tokens at step 0 (`12%–49%` of pairs). | Directly motivated our mandatory **first-token verdict probability-mass audit**: `EXP-096` verified `100.0%` top-1 verdict token (`mean p(A)+p(R) = 0.9968–1.0000`) across all 4 verifiers (`14,548` passes), and `EXP-095` `E2` reported exact `verdict_prob_mass` (`0.66–1.00` on `MBPP+` `p0`) alongside every margin AUROC. |
| **When Truth Is Overridden (Two-Stage Sycophancy)** | **`arXiv:2508.02087`** | Models sycophancy as a two-stage override where latent truth representation survives despite compliant output. | Consistent with `EXP-094` `K2` and `EXP-095` `E2` `H1`: permission wording induces massive threshold saturation (`Δc = -1.62..-2.45`, `0.0 pp` greedy gap on `3/4` readers) plus mild sensitivity compression on `2/4` readers (`Qwen-7B` `-0.128`, `Phi-4` `-0.111`), while first-token margin AUROC remains `0.667–0.769`. |
| **Calibrate, Don't Curate** | **`arXiv:2605.09702`** | Logistic calibration of LLM judge scores as a simple post-hoc operating-point baseline. | Included explicitly in `EXP-095` `E2` as the `logistic_calibration_margin` baseline against single-scalar `δ` and pre-registered `c*` (`H3 = KILL`, `5/10 = 50%`); reinforces that Paper 5's contribution is empirical oversight dissection, not a new calibrator. |
| **Correlated Verifiers & Best-of-N (`EXP-096` Stage 0 Killed)** | **`arXiv:2603.06612`**, **`arXiv:2607.10139`**, **`arXiv:2507.12399`**, **`arXiv:2611.33161`** | Correlated LLM-judge errors (`2603.06612`), cross-family Best-of-$N$ juries (`2607.10139`), single-verifier ROC-n-reroll (`2507.12399`), and shared verifier failure modes (`2611.33161`). | `EXP-096` Stage 0 (`CLM-209`, `DE-036`, `$0.00` SIUC) cleanly falsified super-Gaussian upper-tail excess (`KILL_NO_TAIL_EXCESS`, `0/12`, `TER = 0.68×–0.90×` strictly sub-Gaussian; bulk linear correlation `ρ = 0.42–0.69` over-predicts upper-tail survivor collapse due to stronger lower-tail `argmin` agreement), closing Wildcard #1 at Stage 0. |
