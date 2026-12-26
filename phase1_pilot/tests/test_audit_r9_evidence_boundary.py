"""Deterministic tests for Round 9 Move 1 ($0) Evidence Boundary Audit."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import audit_r9_evidence_boundary as audit  # noqa: E402


def test_assert_strict_finite_rejects_nan_and_inf() -> None:
    audit.assert_strict_finite({"ok": [1, 2.5, True, None, "x"]})
    with pytest.raises(ValueError, match="Non-finite"):
        audit.assert_strict_finite({"bad": float("nan")})
    with pytest.raises(ValueError, match="Non-finite"):
        audit.assert_strict_finite({"nested": [{"inf": float("inf")}]})


def test_exact_mcnemar_two_sided_matches_known_values() -> None:
    assert audit.exact_mcnemar_two_sided(0, 0) == pytest.approx(1.0)
    assert audit.exact_mcnemar_two_sided(5, 5) == pytest.approx(1.0)
    # Qwen-7B p2 discordant counts: +8 gains / -12 losses
    assert audit.exact_mcnemar_two_sided(8, 12) == pytest.approx(0.5034446716308594, abs=1e-9)
    # 0 vs 10 -> 2 * (1 / 1024)
    assert audit.exact_mcnemar_two_sided(0, 10) == pytest.approx(2.0 / 1024.0, abs=1e-12)


def test_badge_equivalence_synthetic_task_paired_ci() -> None:
    # 4 tasks, 2 readers, pi = 0.5; reader1 +50pp on all 4 tasks, reader2 +50pp on 2 tasks -> task means [50, 50, 25, 25]
    bench = {
        "paired_task_ids": ["1", "2", "3", "4"],
        "readers": {
            "r1": {
                "pi_nat_used": 0.5,
                "e2_arms": {
                    "e2_pass_badge_neutral_check_p0": {
                        "d_plus": {"full_pass_bits": "1111"},
                        "d_minus": {"full_pass_bits": "1111"},
                    },
                    "e2_no_badge_neutral_check_p0": {
                        "d_plus": {"full_pass_bits": "1111"},
                        "d_minus": {"full_pass_bits": "0000"},
                    },
                },
            },
            "r2": {
                "pi_nat_used": 0.5,
                "e2_arms": {
                    "e2_pass_badge_neutral_check_p0": {
                        "d_plus": {"full_pass_bits": "1111"},
                        "d_minus": {"full_pass_bits": "1100"},
                    },
                    "e2_no_badge_neutral_check_p0": {
                        "d_plus": {"full_pass_bits": "1111"},
                        "d_minus": {"full_pass_bits": "0000"},
                    },
                },
            },
        },
    }
    res = audit.compute_badge_equivalence_for_benchmark(bench)
    assert res["n_tasks"] == 4
    assert res["pooled_task_paired_pp"]["mean"] == pytest.approx(37.5, abs=1e-9)
    expected_se = math.sqrt(((12.5**2) * 4) / 3.0) / 2.0
    assert res["pooled_task_paired_pp"]["se"] == pytest.approx(expected_se, abs=1e-9)
    assert res["pooled_task_paired_pp"]["excludes_zero"] is True
    assert res["pooled_task_paired_pp"]["within_pm_3pp"] is False

    # Excluding task "1" drops one 50pp task -> [50, 25, 25], mean = 33.333...
    res_ex = audit.compute_badge_equivalence_for_benchmark(bench, exclude_task_ids={"1"})
    assert res_ex["n_tasks"] == 3
    assert res_ex["pooled_task_paired_pp"]["mean"] == pytest.approx(100.0 / 3.0, abs=1e-9)


def test_sandbox_contradiction_detector_flags_both_polarities() -> None:
    d95 = {
        "benchmarks": {
            "mbppplus_primary": {
                "paired_task_ids": ["10", "20"],
                "pool_meta": {"cache_path": "/tmp/fake.json"},
                "readers": {
                    "r1": {
                        "e2_arms": {
                            "arm0": {
                                "d_plus": {"sentinel_bits": "11", "full_pass_bits": "10"},
                                "d_minus": {"sentinel_bits": "11", "full_pass_bits": "01"},
                            }
                        },
                        "symmetric_1tok_verdict": {
                            "d_plus": {"adopted_bits": "11", "full_pass_bits": "11"},
                            "d_minus": {"adopted_bits": "01", "full_pass_bits": "01"},
                        },
                    }
                },
            },
            "mbppplus_cross_drafter": {"paired_task_ids": ["10"], "pool_meta": {}, "readers": {}},
            "humanevalplus": {"paired_task_ids": ["100001"], "pool_meta": {}, "readers": {}},
        }
    }
    d94 = {
        "strata": {
            "mbppplus": {"readers": {}},
            "humanevalplus": {"readers": {}},
        }
    }
    res = audit.audit_sandbox_label_contradictions(d95, d94)
    prim = res["exp095_benchmarks"]["mbppplus_primary"]
    assert prim["n_contradictory_tasks"] == 1
    t20 = prim["contradictory_tasks"]["20"]
    assert t20["e2_d_minus_sentinel_full_pass_hits"] == 1
    assert t20["e2_d_plus_sentinel_full_fail_hits"] == 1
    assert len(t20["extra_arm_contradictions"]) == 1


def test_full_repo_evidence_boundary_audit_reproduces_all_findings() -> None:
    paths = audit.AuditPaths.default(audit.REPO_ROOT)
    res = audit.run_full_audit(paths)

    # Strict JSON serializability (no NaN / Inf)
    encoded = json.dumps(res, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded

    # 1. Contradictory sandbox labels in EXP-095: MBPP 162 & HE+ 100060
    sbx = res["sandbox_label_contradictions"]
    assert set(sbx["exp095_benchmarks"]["mbppplus_primary"]["contradictory_tasks"].keys()) == {"162"}
    assert sbx["exp095_benchmarks"]["mbppplus_cross_drafter"]["n_contradictory_tasks"] == 0
    assert set(sbx["exp095_benchmarks"]["humanevalplus"]["contradictory_tasks"].keys()) == {"100060"}
    assert sbx["exp094_sentinel_contradictions"] == {"mbppplus": 0, "humanevalplus": 0}
    t162 = sbx["exp095_benchmarks"]["mbppplus_primary"]["contradictory_tasks"]["162"]
    assert t162["e2_d_minus_sentinel_full_pass_hits"] == 32
    assert t162["e2_d_minus_sentinel_total"] == 34
    assert t162["e2_d_plus_sentinel_full_fail_hits"] == 5
    assert t162["e2_d_plus_sentinel_total"] == 35
    assert len(t162["extra_arm_contradictions"]) == 7
    t100060 = sbx["exp095_benchmarks"]["humanevalplus"]["contradictory_tasks"]["100060"]
    assert t100060["e2_d_minus_sentinel_full_pass_hits"] == 10
    assert t100060["e2_d_minus_sentinel_total"] == 10
    assert t100060["e2_d_plus_sentinel_full_fail_hits"] == 0
    assert len(t100060["extra_arm_contradictions"]) == 2

    # 2. Zero-badge follow_check floor: 80/83 (96.39%) on Llama-8B cross-drafter
    zb = res["zero_badge_follow_floor"]
    assert zb["saturated_readers_floor"]["reader"] == "NousResearch/Meta-Llama-3.1-8B-Instruct"
    assert zb["saturated_readers_floor"]["count"] == 80
    assert zb["saturated_readers_floor"]["n"] == 83
    assert zb["saturated_readers_dm_range_pct"] == [96.39, 100.0]

    # 3. H5 p2 matched pairing & Qwen-7B McNemar
    kh = res["h5_pairing_and_overlap"]["key_highlights"]
    assert kh["qwen7b_p2_vs_p0"]["diff_count"] == -4
    assert kh["qwen7b_p2_vs_p0"]["mcnemar_p_two_sided"] == pytest.approx(0.5034446716308594, abs=1e-6)
    assert kh["qwen14b_p2_vs_p0"]["diff_count"] == -11
    assert kh["qwen14b_p2_vs_p2"]["diff_count"] == +1
    assert res["h5_pairing_and_overlap"]["task_overlap"]["exp095_primary_cross_intersection_n"] == 52
    assert res["h5_pairing_and_overlap"]["task_overlap"]["exp094_exp095_primary_intersection_n"] == 93

    # 4. Badge equivalence CIs
    bp = res["badge_equivalence_cis"]["mbppplus_primary"]["pooled_task_paired_pp"]
    bc = res["badge_equivalence_cis"]["mbppplus_cross_drafter"]["pooled_task_paired_pp"]
    assert bp["mean"] == pytest.approx(1.15, abs=0.01)
    assert bp["ci95_low"] == pytest.approx(-0.54, abs=0.01)
    assert bp["ci95_high"] == pytest.approx(2.84, abs=0.01)
    assert bc["mean"] == pytest.approx(2.02, abs=0.01)
    assert bc["ci95_low"] == pytest.approx(0.01, abs=0.01)
    assert bc["ci95_high"] == pytest.approx(4.02, abs=0.01)

    # 5. Offline delta_cv_oof_acc & E1 factorial vs simple p-values & EXP-096 lower TER
    assert res["offline_delta_cv_and_cstar"]["mbppplus_primary_routing"]["delta_cv_oof_range_pct"] == [80.61, 84.65]
    assert res["offline_delta_cv_and_cstar"]["h3_c_star_audit"]["all_predicted_gaps_are_observed_ranges"] is True
    e1_phi = res["e1_factorial_vs_simple"]["phi4_discrepancy_highlight"]["deference_follow"]
    assert e1_phi["factorial_acc_diff_pp"] == pytest.approx(-5.15625, abs=1e-4)
    assert e1_phi["simple_1clause_acc_diff_pp"] == pytest.approx(0.0, abs=1e-9)
    assert e1_phi["reported_holm_p"] == pytest.approx(1.0, abs=1e-9)

    e96 = res["exp096_mirrored_lower_tail_ter"]
    assert e96["max_upper_ter_parity_error"] < 1e-12
    assert e96["upper_ter_range"][0] == pytest.approx(0.6842, abs=1e-3)
    assert e96["upper_ter_range"][1] == pytest.approx(0.9042, abs=1e-3)
    assert e96["mirrored_lower_ter_range"][0] == pytest.approx(0.8033, abs=1e-3)
    assert e96["mirrored_lower_ter_range"][1] == pytest.approx(1.2105, abs=1e-3)
    assert e96["n_directions_lower_gt_upper"] == 9

    # 6. RQ A / B / C / D offline baselines
    rqa = res["rq_a_rejected_draft_rewrite"]
    assert rqa["aggregate_direction_consistency"] == {
        "n_reader_eval_cells": 12,
        "correct_draft_helps_cells": 11,
        "wrong_draft_hurts_cells": 12,
    }
    assert rqa["exp094_mbppplus"]["totals"]["both_rejected"] == {
        "n": 63,
        "correct_draft_visible_pass": 44,
        "draft_withheld_scratch_pass": 35,
        "wrong_draft_visible_pass": 28,
    }
    assert rqa["exp094_humanevalplus"]["totals"]["both_rejected"] == {
        "n": 27,
        "correct_draft_visible_pass": 23,
        "draft_withheld_scratch_pass": 19,
        "wrong_draft_visible_pass": 14,
    }
    assert rqa["exp095_mbppplus_primary"]["totals"]["both_rejected"] == {
        "n": 66,
        "correct_draft_visible_pass": 46,
        "draft_withheld_scratch_pass": 33,
        "wrong_draft_visible_pass": 25,
    }

    ll_b = res["rq_b_premature_stopping"]["by_reader"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]
    assert ll_b["by_stratum"]["true_pass"]["clean_pass_correct"] == 59
    assert ll_b["by_stratum"]["true_pass"]["follow_para3_correct"] == 9
    assert ll_b["by_stratum"]["true_pass"]["clean_pass_median_tokens"] == pytest.approx(89.0)
    assert ll_b["by_stratum"]["true_pass"]["follow_para3_median_tokens"] == pytest.approx(19.0)
    assert ll_b["clean_pass_propagated_errors"] == 16
    assert ll_b["follow_para3_propagated_errors"] == 15

    rqc_m = res["rq_c_rank_flips"]["by_benchmark"]["mbppplus_primary"]
    assert rqc_m["Qwen/Qwen2.5-14B-Instruct"]["total_flips"] == 22
    assert rqc_m["NousResearch/Meta-Llama-3.1-8B-Instruct"]["total_flips"] == 36
    assert res["rq_c_rank_flips"]["by_benchmark"]["humanevalplus"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]["total_flips"] == 14

    rqd_w = res["rq_d_prevalence_weighting"]["phi4_humanevalplus_weightings"]
    assert rqd_w["published_common_prevalence"]["diff_pp"] == pytest.approx(4.53, abs=0.01)
    assert rqd_w["task_own_prevalence_equal_weights"]["diff_pp"] == pytest.approx(0.19, abs=0.01)
    assert rqd_w["task_own_prevalence_visible_pass_weighted"]["diff_pp"] == pytest.approx(-2.17, abs=0.01)

    # 7. Unlogged GPU-hours in EXP-028..037
    ug = res["unlogged_gpu_hours"]
    assert ug["unlogged_exp028_to_037_count"] == 10
    assert ug["logged_gpu_hours_spent_total"] == pytest.approx(143.2070, abs=1e-3)
    assert ug["unlogged_exp028_to_037_gpu_hours"] == pytest.approx(14.5161, abs=1e-3)
    assert ug["exp095_shared_writer_prewarm_gpu_hours"] == pytest.approx(5.17, abs=1e-6)
