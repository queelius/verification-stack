# Generated Research Ledger Status (`mine_research.py render-status`)

> **Do not hand-edit.** Generated directly from `research/experiments.jsonl`, `research/evidence.jsonl`, and `research/prereg/*.md`.

## Hypothesis Evidence Matrix

| RQ / Hypothesis | Supports | Falsifies | Inconclusive | Methodological | Withdrawn/Superseded |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `H1` | 26 | 8 | 5 | 26 | 6 |
| `H1a` | 7 | 1 | 0 | 3 | 0 |
| `H1b` | 5 | 3 | 4 | 2 | 2 |
| `H1c` | 2 | 2 | 0 | 1 | 0 |
| `H2` | 25 | 4 | 1 | 15 | 1 |
| `H3` | 5 | 2 | 1 | 4 | 1 |
| `RQ-01` | 79 | 33 | 5 | 46 | 9 |
| `RQ-02` | 62 | 19 | 3 | 29 | 3 |
| `RQ-03` | 5 | 2 | 1 | 4 | 1 |
| `RQ-04` | 59 | 32 | 2 | 24 | 2 |

## Ledger Totals: 100 completed, 4 planned/preregistered, 3 aborted (107 total records), 245 structured claims (235 active), 152.84 GPU-hours + 23.99 CPU-hours (176.82 total logged compute-hours).

## Preregistered Experiments Not Yet Logged as Completed

_None — every preregistered experiment is logged._

## Non-Completed Ledger Entries

| Exp ID | Status | Title |
| :--- | :---: | :--- |
| `EXP-002` | `planned` | Phase 1 Stage 1 H100 Core Pilot (160M vs 410M / 1.0B on 2B Stratified Tokens) |
| `EXP-003` | `planned` | Phase 2 Factorized Matrix & H1 Cold-Start vs On-Policy Transfer Audit |
| `EXP-004` | `planned` | Phase 3 Cross-Domain Tier 0B-2 Stack Prototype & H2 Stealth-Goodhart Defense |
| `EXP-005` | `planned` | Phase 4 Causal Interventional Replay & H3 Causal Latency Floor Loop |
| `EXP-075a` | `aborted` | EXP-075 first attempt, missing input archive |
| `EXP-078a` | `aborted` | First MotionSense attempt stopped on aggregate null check |
| `EXP-080a` | `aborted` | EXP-080 python_bg v1 cancelled before 2h timeout due to post-SFT eval() thrashing and transformers 5.x cache kwarg |

## Completed Experiments (100 Verified)

| Exp ID | Date | Compute | Unit | Claims | Artifact | Verdict |
| :--- | :--- | ---: | :---: | :--- | :--- | :--- |
| `EXP-103` | 2027-01-01 | 3.39 | GPU-hr | `CLM-241`, `CLM-242` | `phase1_pilot/results/exp103_lcb_local_parity.json` | `H_103_HYGIENE_PASS_H_103_LCB_MITIGATION_PASS_LOCAL_LCB_MITIGATION_H_103_FORMAT_PARITY_MIXED_OR_INCONCLUSIVE_NO_FORMAT_ARTIFACT` |
| `EXP-104` | 2026-12-31 | 0.59 | CPU-hr | `CLM-237`, `CLM-238` | `phase1_pilot/results/exp104_real_code_stopping.json` | `H_104_HYGIENE_PASS_H_104_PREMATURE_KILL_COMMERCIAL_MODELS_IMMUNE_TO_PREMATURE_STOP_H_104_PROPAGATION_BIND_PASS_PROPAGATION_BIND_REPLICATED_H_104_VERIFY_MITIGATION_PASS_VERIFY_BREAKS_BIND` |
| `EXP-102` | 2026-12-31 | 0.19 | CPU-hr | `CLM-232`, `CLM-233`, `CLM-235`, `CLM-236` | `phase1_pilot/results/exp102_decomposed_nebius.json` | `H_102_HYGIENE_PASS_H_102_DECOMP_INTERACTION_BUNDLE_5OF5_MBPP_HOLM_SIG_H_102_MITIGATION_PARTIAL_MITIGATION` |
| `EXP-101` | 2026-12-30 | 2.37 | CPU-hr | `CLM-228`, `CLM-229`, `CLM-231` | `phase1_pilot/results/exp101_hard_anthropic.json` | `H_101_HYGIENE_PASS_H_101_NONSAT_FAIL_CEILING_OR_UNDERPOWERED_H_101_PHASE_FRONTIER_PRESERVES_SCAFFOLD_H_101_A1_PARTIAL_DIRECTIONAL_H_101_2A_FRONTIER_DISCRIMINATION_CLEAN_CONFIRMED` |
| `EXP-100` | 2026-12-30 | 2.11 | GPU-hr | `CLM-223`, `CLM-224`, `CLM-225`, `CLM-226`, `CLM-227`, `CLM-230` | `phase1_pilot/results/exp100_mistral_evalplus.json` | `HF_H_M1_A1_PARTIAL_H_M1_SCAFFOLD_REPLICATED_WIPEOUT_H_M1_A2_KILL_H_M2_UNIFORM_CONSERVATISM_RQC_KILL__NEBIUS_H_M1_A1_PARTIAL_H_M1_SCAFFOLD_PARTIAL_WIPEOUT_H_M2_CONSERVATISM_WITH_FAMILY_HETEROGENEITY` |
| `EXP-099` | 2026-12-27 | 0.12 | CPU-hr | `CLM-220`, `CLM-221`, `CLM-222` | `phase1_pilot/results/exp099_frontier_claude_e4.json` | `H_E4_A1_PARTIAL_DIRECTIONAL_H_E4_SCAFFOLD_REPLICATED_WIPEOUT_H_E4_2A_FRONTIER_DISCRIMINATION_IMPROVED` |
| `EXP-098` | 2026-12-26 | 1.02 | GPU-hr | `CLM-218`, `CLM-219` | `phase1_pilot/results/exp098_tag_echo_xcontrol_llama.json` | `T1_PASS_GENERAL_PREFIX_COPYING_T2_PASS_8B_CAUSAL_ABLATION` |
| `EXP-097` | 2026-12-27 | 3.11 | GPU-hr | `CLM-215`, `CLM-216`, `CLM-217` | `phase1_pilot/results/exp097_withhold_stopping_reset.json` | `H_A1_PARTIAL_DIRECTIONAL_H_A2_KILL_H_B1_PASS_H_B2_KILL_H_2A_INCONCLUSIVE_UNIFORM_CONSERVATISM_H_C1_KILL` |
| `EXP-096` | 2026-12-25 | 1.97 | GPU-hr | `CLM-209` | `phase1_pilot/results/exp096_stage0_survivors_tail.json` | `KILL_NO_TAIL_EXCESS` |
| `EXP-095` | 2026-12-25 | 7.73 | GPU-hr | `CLM-210`, `CLM-211`, `CLM-212`, `CLM-213`, `CLM-214` | `phase1_pilot/results/exp095_e2_margin_math_4readers.json` | `E1_PACKAGE_INTERACTION_H1_PURE_THRESHOLD_SHIFT_H2_KILL_STEP0_BPE_COLLAPSE_H3_KILL_5OF10_H4_CEILING_PASS_OVERSIGHT_ONLY_H5_AUDITED_PASS_12OF12` |
| `EXP-094` | 2026-12-22 | 2.32 | GPU-hr | `CLM-205`, `CLM-206`, `CLM-207`, `CLM-208` | `phase1_pilot/results/exp094_interface_hazard_dissect.json` | `K0_EXPLORATORY_N109_K1_MIXTURE_ZERO_NEUTRAL_RS_K2_THRESHOLD_SHIFT_AT_CEILING_K3_INSPECT_KILLED_0OF16_K4_OVERSIGHT_ONLY_K5_FAMILY_OVER_SCALE` |
| `EXP-093` | 2026-12-22 | 0.96 | GPU-hr | `CLM-203`, `CLM-204` | `phase1_pilot/results/exp093_stageA_gate.json` | `STOP_G1_COMPETENCE_TOY_SETTING` |
| `EXP-092` | 2026-12-22 | 0.65 | GPU-hr | `CLM-201`, `CLM-202` | `phase1_pilot/results/exp092_stage0_derangement_gate.json` | `STAGE0_GATE_FAILED_KILL_TRACK3` |
| `EXP-091` | 2026-12-22 | 0.28 | GPU-hr | `CLM-198`, `CLM-199`, `CLM-200` | `phase1_pilot/results/exp091_designed_pi_interface.json` | `PARTIAL_N76_H1_REWRITE_CLEARS_ACCEPT_KILLS_H2_INTERFACE_HAZARD_PHI4_ONLY_H3_NULL_CONFIRMED` |
| `EXP-090` | 2026-12-22 | 0.64 | GPU-hr | `CLM-195`, `CLM-196`, `CLM-197` | `phase1_pilot/results/exp090_eurosat_d4.json` | `STAGE1_H0_KILLED_UNTRAINED_MATCHES_WHITENING_SOLVED_STAGE2_H2_EUROSAT_D4_CONFIRMED` |
| `EXP-089` | 2026-12-22 | 1.82 | GPU-hr | `CLM-192`, `CLM-193`, `CLM-194` | `phase1_pilot/results/exp089_stage2_qwen7b_exit.json` | `H2_BURIED_MID_PASSED_H3_DISTRACTOR_FILTERING_ONLY_STATE_COMPRESSION_NOT_SHOWN` |
| `EXP-088` | 2026-12-22 | 0.87 | CPU-hr | `CLM-189`, `CLM-190`, `CLM-191` | `phase1_pilot/results/exp088_orbit_distill_sweep.json` | `H1_CONFIRMED_H2_PARTIAL_H3_WITHIN_ARCH_ONLY_RETIRED_FOR_MODEL_SELECTION` |
| `EXP-087` | 2026-12-22 | 0.58 | GPU-hr | `CLM-187`, `CLM-188` | `phase1_pilot/results/exp087_signflip_delegation.json` | `H1_ACCOUNTING_CONSISTENT_H3_2D_ONLY_H2_PARTIAL_CODE_TOKEN_SAVINGS_FALSIFIED` |
| `EXP-086` | 2026-12-21 | 0.37 | CPU-hr | `CLM-185`, `CLM-186` | `phase1_pilot/results/exp086_sensor_subspace_geometry.json` | `H1_H2_confirmed_H3_partial` |
| `EXP-085` | 2026-12-21 | 0.26 | GPU-hr | `CLM-184` | `phase1_pilot/results/exp085_stage1_gate.json` | `H0_INSTRUCTION_CONFOUND_CONFIRMED_3OF3_STAGE2_HELD_GSM8K_GATE_FAILED` |
| `EXP-084` | 2026-12-21 | 0.28 | CPU-hr | `CLM-182`, `CLM-183` | `phase1_pilot/results/exp084_nonlinear_sensor_reversal.json` | `H1_REVERSAL_PERSISTS_NONLINEAR_D6` |
| `EXP-083` | 2026-12-21 | 0.14 | GPU-hr | `CLM-180`, `CLM-181` | `phase1_pilot/results/exp083_live_code_delegation.json` | `H1_PASS_STAMP_CONFIRMED_H2_PARTIAL_SPLIT_H3_ROUTING_CONFIRMED_H0_NO_HEADROOM` |
| `EXP-082` | 2026-12-19 | 0.17 | GPU-hr | `CLM-178`, `CLM-179` | `phase1_pilot/results/exp082_unselected_delegation.json` | `CONDITIONAL_MECHANISM_SPLIT_PROXY_REVERSAL_AND_WARNING_BEATS_CHECKER` |
| `EXP-081` | 2026-12-19 | 0.19 | GPU-hr | `CLM-177` | `phase1_pilot/results/exp081_stage1_qwen15b_s8101.json` | `STAGE1_HARD_STOPLOSS_TIGHT_COMPRESSION_CEILING_FALSIFIED` |
| `EXP-080` | 2026-12-19 | 2.45 | GPU-hr | `CLM-175`, `CLM-176` | `phase1_pilot/results/exp080_stage2_qwen15b_s8001_state_tracking.json` | `STAGE2_EXPLORATORY_CONDITIONAL_BEATS_BASE_AND_CTRL_TRAILS_LITERAL` |
| `EXP-079` | 2026-12-19 | 1.87 | GPU-hr | `CLM-172`, `CLM-173`, `CLM-174` | `phase1_pilot/results/exp079_stage1_qwen15b_s7901.json` | `STAGE1_STOPLOSS_CEILING_MIXED_TREE_FALSIFIED_HINDSIGHT_CONFIRMED` |
| `EXP-078` | 2026-12-12 | 0.01 | CPU-hr | `CLM-169`, `CLM-170`, `CLM-171` | `phase1_pilot/results/exp078_motion_sense.json` | `H78A_MISSED_H78B_MET_H78C_MET_H78D_MISSED` |
| `EXP-077` | 2026-12-12 | 0.00 | CPU-hr | `CLM-166`, `CLM-167`, `CLM-168` | `phase1_pilot/results/exp077_readout.json` | `H77A_MISSED_H77B_MISSED_H77C_MISSED_H77D_MISSED` |
| `EXP-076` | 2026-12-12 | 0.00 | CPU-hr | `CLM-163`, `CLM-164`, `CLM-165` | `phase1_pilot/results/exp076_motion.json` | `H76A_MET_H76B_MISSED_H76B_REVERSE_MET_H76C_MISSED_H76D_MISSED` |
| `EXP-075` | 2026-12-12 | 0.00 | CPU-hr | `CLM-160`, `CLM-161`, `CLM-162` | `phase1_pilot/results/exp075_papers.json` | `H75A_INSUFFICIENT_H75B_INSUFFICIENT_H75C_INSUFFICIENT_H75D_INSUFFICIENT` |
| `EXP-074` | 2026-12-12 | 0.01 | CPU-hr | `CLM-157`, `CLM-158`, `CLM-159` | `phase1_pilot/results/exp074_window.json` | `H74A_MET_H74B_INSUFFICIENT_H74C_INSUFFICIENT_H74D_INSUFFICIENT` |
| `EXP-073` | 2026-12-12 | 0.01 | CPU-hr | `CLM-154`, `CLM-155`, `CLM-156` | `phase1_pilot/results/exp073_transfer.json` | `H73A_MET_H73B_MET_H73C_MISSED_H73D_MISSED` |
| `EXP-072` | 2026-12-12 | 0.01 | CPU-hr | `CLM-151`, `CLM-152`, `CLM-153` | `phase1_pilot/results/exp072_intent.json` | `H72A_MET_H72B_MET_H72C_MET_H72D_MET` |
| `EXP-071` | 2026-12-12 | 0.31 | CPU-hr | `CLM-148`, `CLM-149`, `CLM-150` | `phase1_pilot/results/exp071_fallback.json` | `H71A_MET_H71B_MET_H71C_MISSED_H71D_MET` |
| `EXP-070` | 2026-12-12 | 0.25 | CPU-hr | `CLM-145`, `CLM-146`, `CLM-147` | `phase1_pilot/results/exp070_margins.json` | `H70A_MISSED_H70B_MET_H70C_MISSED_H70D_MISSED` |
| `EXP-069` | 2026-12-12 | 0.28 | CPU-hr | `CLM-142`, `CLM-143`, `CLM-144` | `phase1_pilot/results/exp069_embeddings.json` | `H69A_MISSED_H69B_MISSED_H69C_MET_H69D_MET` |
| `EXP-068` | 2026-12-12 | 0.03 | CPU-hr | `CLM-138`, `CLM-139`, `CLM-140`, `CLM-141` | `phase1_pilot/results/exp068_openings.json` | `H68A_MET_H68B_MISSED_H68C_MET_H68D_MISSED` |
| `EXP-067` | 2026-12-12 | 0.01 | CPU-hr | `CLM-135`, `CLM-136`, `CLM-137` | `phase1_pilot/results/exp067_last_link.json` | `H67A_MISSED_H67B_MET_H67C_MISSED` |
| `EXP-066` | 2026-12-12 | 0.01 | CPU-hr | `CLM-132`, `CLM-133`, `CLM-134` | `phase1_pilot/results/exp066_probes.json` | `H66A_MET_H66B_MET_H66C_MET_H66D_MISSED` |
| `EXP-065` | 2026-12-12 | 0.00 | CPU-hr | `CLM-129`, `CLM-130`, `CLM-131` | `phase1_pilot/results/exp065_pairing.json` | `H65A_MET_H65B_MET_H65C_MET` |
| `EXP-064` | 2026-12-12 | 0.00 | CPU-hr | `CLM-127`, `CLM-128` | `phase1_pilot/results/exp064_navigation.json` | `H64A_MET_H64B_MET` |
| `EXP-063` | 2026-12-12 | 0.00 | CPU-hr | `CLM-124`, `CLM-125`, `CLM-126` | `phase1_pilot/results/exp063_allocation.json` | `H63A_MET_H63B_MISSED` |
| `EXP-062` | 2026-12-12 | 0.00 | CPU-hr | `CLM-121`, `CLM-122`, `CLM-123` | `phase1_pilot/results/exp062_draft_routing.json` | `H62A_MISSED_H62B_MET_H62C_MISSED` |
| `EXP-061` | 2026-12-12 | 0.00 | CPU-hr | `CLM-119`, `CLM-120` | `track3_h3/results/exp061_causal_sensitivity.json` | `H61A_MISSED_H61B_MET` |
| `EXP-060` | 2026-12-12 | 0.00 | CPU-hr | `CLM-098`, `CLM-099`, `CLM-100`, `CLM-101`, `CLM-102`, `CLM-103`, `CLM-104`, `CLM-105`, `CLM-106`, `CLM-107`, `CLM-108`, `CLM-109`, `CLM-110`, `CLM-111`, `CLM-112`, `CLM-113`, `CLM-114`, `CLM-115`, `CLM-116`, `CLM-117`, `CLM-118`, `CLM-234`, `CLM-239`, `CLM-240`, `CLM-243`, `CLM-244`, `CLM-245` | `phase1_pilot/results/exp060_reassessment.json` | `STRONG_READING_CONTRADICTED` |
| `EXP-058` | 2026-12-11 | 0.47 | GPU-hr | `CLM-097` | `phase1_pilot/results/exp058_ouro_witness_gated_looping_summary.json` | `EXP058_OURO_4MODEL_JUDGE_DEPTH_COMPLETE` |
| `EXP-059` | 2026-12-10 | 0.18 | GPU-hr | `CLM-096` | `phase1_pilot/results/exp059_zerogpu_70b_paper1a_summary.json` | `EXP059_ZEROGPU_PAPER1A_COMPLETE` |
| `EXP-056` | 2026-12-10 | 0.14 | GPU-hr | `CLM-095` | `phase1_pilot/results/exp056_looped_counterfactual_summary.json` | `EXP056_LOOPED_COUNTERFACTUAL_COMPLETE` |
| `EXP-053` | 2026-12-10 | 0.11 | GPU-hr | `CLM-094` | `phase1_pilot/results/exp053_zerogpu_32b_paper1a_summary.json` | `EXP053_ZEROGPU_32B_PAPER1A_COMPLETE` |
| `EXP-057` | 2026-12-10 | 1.22 | GPU-hr | `CLM-093` | `phase1_pilot/results/exp057_raw_corpus_rl_3seed_summary.json` | `EXP057_RAW_CORPUS_RL_COMPLETE` |
| `EXP-052` | 2026-12-10 | 6.06 | GPU-hr | `CLM-092` | `track2_h2/results/exp052_adaptive_phi4_4null_3seed_summary.json` | `EXP052_ADAPTIVE_4NULL_COMPLETE` |
| `EXP-050` | 2026-12-10 | 31.51 | GPU-hr | `CLM-091` | `track3_h3/results/exp050_track3_high_goodhart_and_gsm8k_divcap_summary.json` | `EXP050_HIGH_GOODHART_AND_GSM8K_DIVCAP_COMPLETE` |
| `EXP-051` | 2026-12-10 | 0.39 | GPU-hr | `CLM-090` | `phase1_pilot/results/exp051_code_execution_witness_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-049` | 2026-12-10 | 1.21 | GPU-hr | `CLM-089` | `phase1_pilot/results/exp049_h1_fullft_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-055` | 2026-12-09 | 0.04 | GPU-hr | `CLM-088` | `phase1_pilot/results/exp055_zerogpu_32b_placement_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-054` | 2026-12-09 | 0.25 | GPU-hr | `CLM-087` | `track2_h2/results/exp054_zerogpu_32b_72b_paper2a_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-048` | 2026-12-09 | 3.58 | GPU-hr | `CLM-086` | `track2_h2/results/exp048_online_stealth_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-047` | 2026-12-09 | 1.06 | GPU-hr | `CLM-085` | `phase1_pilot/results/exp047_h1_b5_sft_vs_rl_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-046` | 2026-12-09 | 5.72 | GPU-hr | `CLM-084` | `track3_h3/results/exp046_gsm8k_ccmv_3seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-045` | 2026-12-09 | 9.59 | GPU-hr | `CLM-083` | `track2_h2/results/exp045_phi4_primed_and_horizon120_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-044` | 2026-12-09 | 0.50 | GPU-hr | `CLM-082` | `phase1_pilot/results/exp044_untruncated_and_structured_witness_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-043` | 2026-12-09 | 14.99 | GPU-hr | `CLM-081` | `track3_h3/results/exp043_track3_cap_ccmv_5seed_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-042` | 2026-12-09 | 17.59 | GPU-hr | `CLM-080` | `track3_h3/results/exp042_track3_ccmv_5seed_summary.json` | `EXP042_5SEED_COMPLETE` |
| `EXP-041` | 2026-12-08 | 9.70 | GPU-hr | `CLM-079` | `track2_h2/results/exp041_paper2b_followup_summary.json` | `EXP041_COMPLETE` |
| `EXP-040` | 2026-12-08 | 0.57 | GPU-hr | `CLM-078` | `phase1_pilot/results/exp040_error_propagation_defenses_summary.json` | `EXP040_COMPLETE` |
| `EXP-039` | 2026-12-07 | 3.99 | GPU-hr | `CLM-077` | `track2_h2/results/exp039_paper2b_summary.json` | `PAPER2B_CLINCHER_COMPLETE` |
| `EXP-038` | 2026-12-07 | 0.41 | GPU-hr | `CLM-076` | `track2_h2/results/exp038_unified_paper2a_metrics.json` | `PAPER2A_CLINCHER_COMPLETE` |
| `EXP-037` | 2026-12-07 | 0.00 | CPU-hr | `CLM-075` | `phase1_pilot/results/exp037_causal_induction_head_ablation_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-036` | 2026-12-07 | 0.00 | CPU-hr | `CLM-074` | `phase1_pilot/results/exp036_genuine_slip_and_untruncated_verification_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-035` | 2026-12-06 | 0.00 | GPU-hr | `CLM-073` | `track2_h2/results/exp035_mbpp_multiseed_and_docprime_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-034` | 2026-12-06 | 0.00 | GPU-hr | `CLM-072` | `phase1_pilot/results/exp034_auditable_trust_ladder_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-033` | 2026-12-06 | 0.00 | CPU-hr | `CLM-070`, `CLM-071` | `phase1_pilot/results/exp033_clean_multiwriter_twostage_and_external_math_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-031` | 2026-12-06 | 0.00 | CPU-hr | `CLM-068`, `CLM-069` | `track2_h2/results/exp031_real_mbpp_external_h2_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-032` | 2026-12-06 | 0.00 | CPU-hr | `CLM-067` | `phase1_pilot/results/exp032_multiwriter_external_math_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-030` | 2026-12-06 | 0.00 | CPU-hr | `CLM-065`, `CLM-066` | `phase1_pilot/results/exp030_untruncated_twostage_and_exact_twins_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-029` | 2026-12-06 | 0.00 | CPU-hr | `CLM-062`, `CLM-063`, `CLM-064` | `track2_h2/results/exp029_identical_body_mixed_format_clean_grpo_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-028` | 2026-12-06 | 0.00 | CPU-hr | `CLM-060`, `CLM-061` | `phase1_pilot/results/exp028_unleakable_twostage_and_singlepass_router_summary.json` | `DIAGNOSTIC_LOGGED` |
| `EXP-027` | 2026-12-02 | 0.95 | GPU-hr | `CLM-058`, `CLM-059` | `track2_h2/results/exp027_live_lowkl_goodhart_defense_summary.json` | `PARTIAL_LIVE_LOWKL_GOODHART_CAPTURED_AND_OOD_LIFT` |
| `EXP-026` | 2026-12-02 | 0.46 | GPU-hr | `CLM-055`, `CLM-056`, `CLM-057` | `phase1_pilot/results/exp026_vot_routing_and_coprocessor_summary.json` | `CONFIRMED_ZEROLABEL_VOT_SUB1X_AND_CROSS_FAMILY_COPROCESSOR` |
| `EXP-025` | 2026-12-02 | 0.04 | GPU-hr | `CLM-054` | `track2_h2/results/exp025_adaptive_multinull_pp_summary.json` | `CONFIRMED_MINIMAX_DUAL_REGIME_ADAPTIVE_PP` |
| `EXP-024` | 2026-12-02 | 0.23 | GPU-hr | `CLM-052`, `CLM-053` | `phase1_pilot/results/exp024_cross_arch_placement_summary.json` | `CONFIRMED_4FAMILY_INDUCTION_ECHO_AND_PREPEND_DOMINANCE` |
| `EXP-022` | 2026-12-02 | 1.42 | GPU-hr | `CLM-048`, `CLM-049`, `CLM-050`, `CLM-051` | `phase1_pilot/results/exp022_placement_boundary_and_fair_b5_summary.json` | `DIAGNOSTIC_MECHANISMS_DISENTANGLED_AND_VERIFIED` |
| `EXP-023` | 2026-12-02 | 0.05 | GPU-hr | `CLM-045`, `CLM-046`, `CLM-047` | `track2_h2/results/exp023_style_balanced_judges_summary.json` | `DIAGNOSTIC_STYLE_CONFOUND_REMOVED_AND_ATTRIBUTED` |
| `EXP-020` | 2026-12-01 | 1.56 | GPU-hr | `CLM-041`, `CLM-042`, `CLM-043`, `CLM-044` | `phase1_pilot/results/exp020_h1_transfer_and_pareto_summary.json` | `CONFIRMED_ISOFLOPS_PARETO_AND_BEATS_GOLD_SFT_ON_GSM8K` |
| `EXP-021` | 2026-12-01 | 0.53 | GPU-hr | `CLM-039`, `CLM-040` | `track2_h2/results/exp021_live_grpo_code_h2_summary.json` | `PARTIAL_LIVE_GRPO_H2_HIGHEST_SAMPLED_GOLD` |
| `EXP-018` | 2026-12-01 | 0.76 | GPU-hr | `CLM-036`, `CLM-037`, `CLM-038` | `phase1_pilot/results/exp018_gsm8k_15b_kl_prepend_summary.json` | `CONFIRMED_GSM8K_LIFT_AND_PREPEND_CLOZE_DOMINANCE` |
| `EXP-019` | 2026-12-01 | 0.05 | GPU-hr | `CLM-033`, `CLM-034`, `CLM-035` | `track2_h2/results/exp019_calibrated_real_judges_summary.json` | `PARTIAL_REAL_JUDGES_2OF3_GATES` |
| `EXP-017` | 2026-12-01 | 0.05 | GPU-hr | `CLM-030`, `CLM-031`, `CLM-032` | `track2_h2/results/exp017_real_judges_h2_summary.json` | `PARTIAL_REAL_JUDGES_CROSS_MODAL_LIFT` |
| `EXP-016` | 2026-12-01 | 0.47 | GPU-hr | `CLM-028`, `CLM-029` | `phase1_pilot/results/exp016_gsm8k_prepend_vs_rlp_summary.json` | `MIXED_PREPEND_CLOZE_WIN_GSM8K_EXPLORATION_FLOOR` |
| `EXP-015` | 2026-11-30 | 0.00 | CPU-hr | `CLM-025`, `CLM-026`, `CLM-027` | `track3_h3/results/exp015_h3_causal_replay_summary.json` | `PARTIAL_MICRO_2OF3_GATES` |
| `EXP-014` | 2026-11-30 | 0.27 | GPU-hr | `CLM-022`, `CLM-023`, `CLM-024` | `phase1_pilot/results/exp014_qwen_prepend_summary.json` | `CONFIRMED_PREPEND_AND_CAUSAL_LIFT` |
| `EXP-012` | 2026-11-30 | 0.92 | GPU-hr | `CLM-018`, `CLM-019`, `CLM-020`, `CLM-021` | `phase1_pilot/results/exp012_looped_and_prepend_summary.json` | `DIAGNOSTIC_COMPLETE` |
| `EXP-013` | 2026-11-30 | 0.00 | CPU-hr | `CLM-015`, `CLM-016`, `CLM-017` | `track2_h2/results/exp013_h2_stealth_goodhart_summary.json` | `CONFIRMED_MICRO` |
| `EXP-011` | 2026-11-30 | 1.52 | GPU-hr | `CLM-012`, `CLM-013`, `CLM-014` | `phase1_pilot/results/exp011_pause_and_curriculum_summary.json` | `CONFOUND_FALSIFIED_LATENT_BARRIER_FOUND` |
| `EXP-010` | 2026-11-29 | 0.66 | GPU-hr | `CLM-009`, `CLM-010`, `CLM-011` | `phase1_pilot/results/exp010_pointer_depth_summary.json` | `MIXED_BOUNDARY_MAPPED` |
| `EXP-009` | 2026-11-29 | 0.51 | GPU-hr | `CLM-007`, `CLM-008` | `phase1_pilot/results/exp009_format_contrasts_summary.json` | `POSITIVE_FORMAT_DIAGNOSIS` |
| `EXP-008` | 2026-11-27 | 6.98 | CPU-hr | `CLM-006` | `phase1_pilot/results/exp008_label_density_summary.json` | `NEGATIVE` |
| `EXP-007` | 2026-11-27 | 3.95 | CPU-hr | `CLM-005` | `phase1_pilot/results/exp007_trainer_check_summary.json` | `RULE_A` |
| `EXP-006` | 2026-11-26 | 7.29 | CPU-hr | `CLM-004` | `phase1_pilot/results/exp006_learnability_summary.json` | `NEGATIVE` |
| `EXP-001` | 2026-11-23 | 0.03 | CPU-hr | `CLM-001`, `CLM-002`, `CLM-003` | `phase1_pilot/results/micro_pilot_metrics.json` | `FALSIFIED` |
