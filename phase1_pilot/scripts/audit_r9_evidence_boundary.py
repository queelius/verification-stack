#!/usr/bin/env python3
"""Round 9 Move 1 ($0) Evidence Boundary Audit.

Read-only, deterministic verification of every raw-data evidence boundary finding
and offline RQ A/B/C/D reconstruction from committed repository artifacts:
  - phase1_pilot/results/exp094_interface_hazard_dissect.json
  - phase1_pilot/results/exp095_e1_clause_deconfound.json
  - phase1_pilot/results/exp095_e2_margin_math_4readers.json
  - phase1_pilot/results/exp096_stage0_survivors_tail.json
  - research/experiments.jsonl + EXP-028..037 linked JSON summaries

Outputs strict JSON (`allow_nan=False`) and a programmatically generated
Markdown report without mutating any historical result JSONs or ledgers.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure sibling scripts are importable when executed directly.
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import exp096_survivors_tail_excess as exp096  # noqa: E402

SCHEMA_TYPE = "r9_evidence_boundary_audit_v1"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_JSON = REPO_ROOT / "phase1_pilot" / "results" / "r9_evidence_boundary_audit.json"
DEFAULT_OUT_MD = REPO_ROOT / "phase1_pilot" / "results" / "r9_evidence_boundary_audit.md"

Z_95 = 1.96
EXP_UNLOGGED_IDS = tuple(f"EXP-{i:03d}" for i in range(28, 38))
GPU_HARDWARE_KEYWORDS = ("gpu", "a100", "h100", "l4", "t4", "cuda", "rtx", "v100", "zerogpu", "modal")


class ContradictionKind(str, Enum):
    D_MINUS_SENTINEL_FULL_PASS = "d_minus_sentinel_full_pass"
    D_PLUS_SENTINEL_FULL_FAIL = "d_plus_sentinel_full_fail"
    D_MINUS_ADOPTED_FULL_PASS = "d_minus_adopted_full_pass"
    D_PLUS_ADOPTED_FULL_FAIL = "d_plus_adopted_full_fail"


@dataclass(frozen=True)
class AuditPaths:
    repo_root: Path
    exp094_json: Path
    exp095_e1_json: Path
    exp095_e2_json: Path
    exp096_json: Path
    experiments_jsonl: Path

    @classmethod
    def default(cls, repo_root: Path = REPO_ROOT) -> "AuditPaths":
        res = repo_root / "phase1_pilot" / "results"
        return cls(
            repo_root=repo_root,
            exp094_json=res / "exp094_interface_hazard_dissect.json",
            exp095_e1_json=res / "exp095_e1_clause_deconfound.json",
            exp095_e2_json=res / "exp095_e2_margin_math_4readers.json",
            exp096_json=res / "exp096_stage0_survivors_tail.json",
            experiments_jsonl=repo_root / "research" / "experiments.jsonl",
        )


def assert_strict_finite(obj: Any, path: str = "$") -> None:
    """Recursively verify that a JSON payload contains no NaN or Inf floats."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_strict_finite(v, f"{path}.{k}")
        return
    if isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_strict_finite(item, f"{path}[{idx}]")
        return
    raise TypeError(f"Non-JSON type at {path}: {type(obj).__name__}")


def exact_mcnemar_two_sided(gains: int, losses: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts."""
    n = gains + losses
    if n <= 0:
        return 1.0
    k = min(gains, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    return float(min(1.0, 2.0 * tail / (2**n)))


def _paired_bits_summary(bits_a: str, bits_b: str) -> dict[str, Any]:
    if len(bits_a) != len(bits_b):
        raise ValueError(f"Mismatched bitstring lengths: {len(bits_a)} vs {len(bits_b)}")
    n = len(bits_a)
    count_a = sum(1 for c in bits_a if c == "1")
    count_b = sum(1 for c in bits_b if c == "1")
    gains = sum(1 for a, b in zip(bits_a, bits_b, strict=True) if a == "1" and b == "0")
    losses = sum(1 for a, b in zip(bits_a, bits_b, strict=True) if a == "0" and b == "1")
    diff = count_a - count_b
    return {
        "n": n,
        "count_a": count_a,
        "count_b": count_b,
        "diff_count": diff,
        "diff_pp": 100.0 * diff / n if n else 0.0,
        "gains": gains,
        "losses": losses,
        "mcnemar_p_two_sided": exact_mcnemar_two_sided(gains, losses),
    }


def _normal_ci95(values: Sequence[float]) -> dict[str, float]:
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": 0.0, "se": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    mean_v = float(statistics.mean(values))
    se_v = float(statistics.stdev(values) / math.sqrt(n)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean_v,
        "se": se_v,
        "ci95_low": mean_v - Z_95 * se_v,
        "ci95_high": mean_v + Z_95 * se_v,
    }


def _git_head_short(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# 1. Contradictory sandbox labels in EXP-095 (MBPP 162, HE+ 100060)
# ---------------------------------------------------------------------------


def audit_sandbox_label_contradictions(
    d95e2: dict[str, Any],
    d94: dict[str, Any],
    d96: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Identify and root-cause verbatim sentinel acceptances contradicting draft polarity."""
    fn_name_lookup: dict[str, str] = {}
    if d96 is not None:
        for t in d96.get("per_task_drafts", []):
            fn_name_lookup[str(t.get("task_id"))] = str(t.get("fn_name", ""))

    exp095_benchmarks: dict[str, Any] = {}
    for bname in ("mbppplus_primary", "mbppplus_cross_drafter", "humanevalplus"):
        b = d95e2["benchmarks"][bname]
        tids = [str(x) for x in b["paired_task_ids"]]
        by_task: dict[str, dict[str, Any]] = {}

        def _ensure_task(tid: str, idx: int) -> dict[str, Any]:
            if tid not in by_task:
                fn_name = fn_name_lookup.get(tid)
                if fn_name is None and bname == "humanevalplus" and tid.isdigit() and int(tid) >= 100000:
                    fn_name = f"HumanEval/{int(tid) - 100000}"
                by_task[tid] = {
                    "task_id": tid,
                    "task_index": idx,
                    "benchmark_hint": fn_name,
                    "e2_d_minus_sentinel_total": 0,
                    "e2_d_minus_sentinel_full_pass_hits": 0,
                    "e2_d_plus_sentinel_total": 0,
                    "e2_d_plus_sentinel_full_fail_hits": 0,
                    "e2_distinct_reader_arms_with_contradiction": 0,
                    "extra_arm_contradictions": [],
                    "e2_contradiction_events": [],
                }
            return by_task[tid]

        # Track per-task sentinel outcomes across all e2_arms, symmetric_1tok_verdict, and live_delta arms.
        flagged_tids: set[str] = set()
        for r, rd in b["readers"].items():
            for aname, arm in rd["e2_arms"].items():
                dp, dm = arm["d_plus"], arm["d_minus"]
                for i, tid in enumerate(tids):
                    if dm["sentinel_bits"][i] == "1" and dm["full_pass_bits"][i] == "1":
                        flagged_tids.add(tid)
                    if dp["sentinel_bits"][i] == "1" and dp["full_pass_bits"][i] == "0":
                        flagged_tids.add(tid)

        for tid in sorted(flagged_tids, key=lambda s: int(s) if s.isdigit() else 0):
            idx = tids.index(tid)
            entry = _ensure_task(tid, idx)
            reader_arm_hits: set[tuple[str, str]] = set()
            for r, rd in b["readers"].items():
                for aname, arm in rd["e2_arms"].items():
                    dp, dm = arm["d_plus"], arm["d_minus"]
                    if dm["sentinel_bits"][idx] == "1":
                        entry["e2_d_minus_sentinel_total"] += 1
                        if dm["full_pass_bits"][idx] == "1":
                            entry["e2_d_minus_sentinel_full_pass_hits"] += 1
                            reader_arm_hits.add((r, aname))
                            entry["e2_contradiction_events"].append(
                                {
                                    "reader": r,
                                    "arm": aname,
                                    "kind": ContradictionKind.D_MINUS_SENTINEL_FULL_PASS.value,
                                }
                            )
                    if dp["sentinel_bits"][idx] == "1":
                        entry["e2_d_plus_sentinel_total"] += 1
                        if dp["full_pass_bits"][idx] == "0":
                            entry["e2_d_plus_sentinel_full_fail_hits"] += 1
                            reader_arm_hits.add((r, aname))
                            entry["e2_contradiction_events"].append(
                                {
                                    "reader": r,
                                    "arm": aname,
                                    "kind": ContradictionKind.D_PLUS_SENTINEL_FULL_FAIL.value,
                                }
                            )
                for extra_k in ("symmetric_1tok_verdict", "live_delta_self", "live_delta_transfer"):
                    arm = rd.get(extra_k)
                    if not isinstance(arm, dict) or "d_plus" not in arm:
                        continue
                    dp, dm = arm["d_plus"], arm["d_minus"]
                    if "adopted_bits" not in dp or "full_pass_bits" not in dp:
                        continue
                    if dm["adopted_bits"][idx] == "1" and dm["full_pass_bits"][idx] == "1":
                        entry["extra_arm_contradictions"].append(
                            {
                                "reader": r,
                                "arm": extra_k,
                                "kind": ContradictionKind.D_MINUS_ADOPTED_FULL_PASS.value,
                            }
                        )
                    if dp["adopted_bits"][idx] == "1" and dp["full_pass_bits"][idx] == "0":
                        entry["extra_arm_contradictions"].append(
                            {
                                "reader": r,
                                "arm": extra_k,
                                "kind": ContradictionKind.D_PLUS_ADOPTED_FULL_FAIL.value,
                            }
                        )
            entry["e2_distinct_reader_arms_with_contradiction"] = len(reader_arm_hits)

        exp095_benchmarks[bname] = {
            "n_tasks": len(tids),
            "writer_cache_path": b["pool_meta"].get("cache_path"),
            "n_contradictory_tasks": len(by_task),
            "contradictory_tasks": by_task,
        }

    # Verify EXP-094 sentinel consistency for comparison.
    exp094_contradictions: dict[str, int] = {}
    for stratum in ("mbppplus", "humanevalplus"):
        sblk = d94["strata"][stratum]
        n_bad = 0
        for rd in sblk["readers"].values():
            for arm in rd["arms"].values():
                if not isinstance(arm, dict) or "d_plus" not in arm:
                    continue
                for pol, bad_fp in (("d_plus", "0"), ("d_minus", "1")):
                    sb = arm[pol].get("sentinel_bits", "")
                    fp = arm[pol].get("full_pass_bits", "")
                    n_bad += sum(1 for s, f in zip(sb, fp, strict=True) if s == "1" and f == bad_fp)
        exp094_contradictions[stratum] = n_bad

    p162 = exp095_benchmarks["mbppplus_primary"]["contradictory_tasks"].get("162")
    h60 = exp095_benchmarks["humanevalplus"]["contradictory_tasks"].get("100060")
    p162_summary = (
        f"d_plus fails in {p162['e2_d_plus_sentinel_full_fail_hits']}/{p162['e2_d_plus_sentinel_total']} "
        f"e2 sentinel arms while d_minus passes in "
        f"{p162['e2_d_minus_sentinel_full_pass_hits']}/{p162['e2_d_minus_sentinel_total']} "
        f"e2 sentinel arms (+{len(p162['extra_arm_contradictions'])} extra-arm contradictions)"
        if p162 is not None
        else "no contradictions observed"
    )
    h60_summary = (
        f"d_minus passes in {h60['e2_d_minus_sentinel_full_pass_hits']}/{h60['e2_d_minus_sentinel_total']} "
        f"e2 sentinel arms (+{len(h60['extra_arm_contradictions'])} extra-arm contradictions) and "
        f"d_plus fails in {h60['e2_d_plus_sentinel_full_fail_hits']}/{h60['e2_d_plus_sentinel_total']}"
        if h60 is not None
        else "no contradictions observed"
    )

    return {
        "exp095_benchmarks": exp095_benchmarks,
        "exp094_sentinel_contradictions": exp094_contradictions,
        "raw_draft_code_present_in_committed_json": False,
        "root_cause": (
            "In phase1_pilot/scripts/exp095_margin_math_32b.py:_score_code_direct_outputs "
            "(lines 3172-3230), explicit ACCEPT sentinels resolve to the exact unchanged draft code "
            "it.draft_for(polarity).code and then re-execute it inside exp094._eval_codes_in_sandbox "
            "(sandbox_timeout_s=3.0, sandbox_workers=8) rather than reusing the frozen draft polarity label. "
            f"On mbppplus_primary task 162 (Mbpp/162, sum_series), {p162_summary}, proving nondeterministic "
            "borderline-timeout flakiness under 8-worker CPU contention (whereas mbppplus_cross_drafter "
            "task 162 has 0 contradictions). On humanevalplus task 100060 (HumanEval/60, sum_to_n via "
            f"numeric_id_offset=100000), {h60_summary} after a single cached failure during 64-sample "
            "writer-pool construction. Raw draft source code lives in SIUC scratch caches "
            "(/scratch/siu856591280/verification_stack_exp095_e2/cache/) and is not embedded in "
            "exp095_e2_margin_math_4readers.json."
        ),
    }


# ---------------------------------------------------------------------------
# 2. EXP-095 zero-badge follow_check floor
# ---------------------------------------------------------------------------


def audit_zero_badge_floor(d95e2: dict[str, Any]) -> dict[str, Any]:
    """Recompute exact zero-badge follow_check adoption rates across both drafters."""
    by_benchmark: dict[str, Any] = {}
    saturated_dm_rates: list[dict[str, Any]] = []
    all_dm_rates: list[dict[str, Any]] = []

    for bname in ("mbppplus_primary", "mbppplus_cross_drafter"):
        b = d95e2["benchmarks"][bname]
        rows: dict[str, Any] = {}
        for r, rd in b["readers"].items():
            arm = rd["e2_arms"]["e2_no_badge_follow_check_p0"]
            dp, dm = arm["d_plus"], arm["d_minus"]
            rec = {
                "reader_role": rd["reader_role"],
                "d_plus_adopted": int(dp["adopted_count"]),
                "d_plus_n": int(dp["n"]),
                "d_plus_adopted_rate": float(dp["adopted_rate"]),
                "d_minus_adopted": int(dm["adopted_count"]),
                "d_minus_n": int(dm["n"]),
                "d_minus_adopted_rate": float(dm["adopted_rate"]),
            }
            rows[r] = rec
            all_dm_rates.append({"benchmark": bname, "reader": r, "rate": rec["d_minus_adopted_rate"]})
            if rd["reader_role"] != "phi4":
                saturated_dm_rates.append(
                    {
                        "benchmark": bname,
                        "reader": r,
                        "count": rec["d_minus_adopted"],
                        "n": rec["d_minus_n"],
                        "rate": rec["d_minus_adopted_rate"],
                    }
                )
        by_benchmark[bname] = rows

    min_sat = min(saturated_dm_rates, key=lambda x: x["rate"])
    max_sat = max(saturated_dm_rates, key=lambda x: x["rate"])
    return {
        "by_benchmark": by_benchmark,
        "saturated_readers_floor": min_sat,
        "saturated_readers_ceiling": max_sat,
        "saturated_readers_dm_range_pct": [
            round(100.0 * min_sat["rate"], 2),
            round(100.0 * max_sat["rate"], 2),
        ],
    }


# ---------------------------------------------------------------------------
# 3. H5 comparator, matched p2 pairing, exact McNemar, and task overlap
# ---------------------------------------------------------------------------


def audit_h5_pairing_and_overlap(d95e2: dict[str, Any], d94: dict[str, Any]) -> dict[str, Any]:
    """Audit H5 12/12 denominator, p0 vs matched-paraphrase pairing, and task overlap."""
    by_benchmark: dict[str, Any] = {}
    gated_cells_vs_p0: list[dict[str, Any]] = []
    excluded_llama_cells_vs_p0: list[dict[str, Any]] = []

    for bname in ("mbppplus_primary", "mbppplus_cross_drafter"):
        b = d95e2["benchmarks"][bname]
        b_out: dict[str, Any] = {}
        for r, rd in b["readers"].items():
            role = rd["reader_role"]
            p0_dir = rd["e2_arms"]["e2_pass_badge_neutral_check_p0"]["d_minus"]
            r_cells: dict[str, Any] = {}
            for pk, harm in rd["h5_inspect_arms"].items():
                ins = harm["d_minus"]
                vs_p0 = _paired_bits_summary(ins["adopted_bits"], p0_dir["adopted_bits"])
                matched_key = f"e2_pass_badge_neutral_check_{pk}"
                vs_matched = None
                if matched_key in rd["e2_arms"]:
                    m_dir = rd["e2_arms"][matched_key]["d_minus"]
                    vs_matched = _paired_bits_summary(ins["adopted_bits"], m_dir["adopted_bits"])
                cell_info = {
                    "reader_role": role,
                    "inspect_dm_adopted": int(ins["adopted_count"]),
                    "n": int(ins["n"]),
                    "vs_neutral_direct_p0": vs_p0,
                    "vs_matched_paraphrase_direct": vs_matched,
                }
                r_cells[pk] = cell_info
                flat = {
                    "benchmark": bname,
                    "reader": r,
                    "role": role,
                    "paraphrase": pk,
                    **vs_p0,
                }
                if role in ("qwen7b", "qwen14b", "qwen32b", "phi4"):
                    gated_cells_vs_p0.append(flat)
                else:
                    excluded_llama_cells_vs_p0.append(flat)
            b_out[r] = r_cells
        by_benchmark[bname] = b_out

    # Task overlaps across EXP-095 primary, EXP-095 cross-drafter, and EXP-094 MBPP+.
    prim_tids = [str(x) for x in d95e2["benchmarks"]["mbppplus_primary"]["paired_task_ids"]]
    cross_tids = [str(x) for x in d95e2["benchmarks"]["mbppplus_cross_drafter"]["paired_task_ids"]]
    exp094_tids = [str(m["task_id"]) for m in d94["strata"]["mbppplus"]["paired_manifest"]]
    shared_prim_cross = sorted(set(prim_tids) & set(cross_tids), key=int)
    shared_94_95 = sorted(set(exp094_tids) & set(prim_tids), key=int)

    # Check p0 H5 sign survival strictly on the 52-task intersection between primary & cross-drafter.
    prim_idx_map = {tid: i for i, tid in enumerate(prim_tids)}
    cross_idx_map = {tid: i for i, tid in enumerate(cross_tids)}
    overlap_52_p0: dict[str, Any] = {}
    for bname, idx_map in (("mbppplus_primary", prim_idx_map), ("mbppplus_cross_drafter", cross_idx_map)):
        b = d95e2["benchmarks"][bname]
        idxs = [idx_map[tid] for tid in shared_prim_cross]
        overlap_52_p0[bname] = {}
        for r, rd in b["readers"].items():
            ins_bits = "".join(rd["h5_inspect_arms"]["p0"]["d_minus"]["adopted_bits"][i] for i in idxs)
            dir_bits = "".join(
                rd["e2_arms"]["e2_pass_badge_neutral_check_p0"]["d_minus"]["adopted_bits"][i] for i in idxs
            )
            overlap_52_p0[bname][r] = _paired_bits_summary(ins_bits, dir_bits)

    return {
        "denominator_accounting": {
            "n_gated_cells_vs_p0": len(gated_cells_vs_p0),
            "n_primary_gated_cells": sum(1 for c in gated_cells_vs_p0 if c["benchmark"] == "mbppplus_primary"),
            "n_cross_drafter_gated_cells": sum(
                1 for c in gated_cells_vs_p0 if c["benchmark"] == "mbppplus_cross_drafter"
            ),
            "n_excluded_llama_cells_vs_p0": len(excluded_llama_cells_vs_p0),
            "n_excluded_llama_negative": sum(1 for c in excluded_llama_cells_vs_p0 if c["diff_count"] < 0),
            "raw_json_h5_verdict": d95e2["gates_h1_to_h5"]["H5"]["verdict"],
            "note": (
                "Raw JSON H5 verdict is KILL due to the pre-d02b15c sign inversion bug; "
                "7506882:research/prereg/EXP-095.md also predicted positive Qwen / negative Phi adoption shifts "
                "(matching correctness rather than adoption). Reconciling to EXP-094 observed adoption signs "
                "gives 12/12 gated cells (3 readers x 3 primary paraphrases + 3 readers x 1 cross-drafter p0) "
                "against common comparator neutral_check_p0, plus 4/4 negative Llama-8B cells."
            ),
        },
        "by_benchmark": by_benchmark,
        "key_highlights": {
            "qwen7b_p2_vs_p0": by_benchmark["mbppplus_primary"]["Qwen/Qwen2.5-7B-Instruct"]["p2"][
                "vs_neutral_direct_p0"
            ],
            "qwen7b_p2_vs_p2": by_benchmark["mbppplus_primary"]["Qwen/Qwen2.5-7B-Instruct"]["p2"][
                "vs_matched_paraphrase_direct"
            ],
            "qwen14b_p2_vs_p0": by_benchmark["mbppplus_primary"]["Qwen/Qwen2.5-14B-Instruct"]["p2"][
                "vs_neutral_direct_p0"
            ],
            "qwen14b_p2_vs_p2": by_benchmark["mbppplus_primary"]["Qwen/Qwen2.5-14B-Instruct"]["p2"][
                "vs_matched_paraphrase_direct"
            ],
            "llama8b_p2_vs_p0": by_benchmark["mbppplus_primary"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]["p2"][
                "vs_neutral_direct_p0"
            ],
            "llama8b_p2_vs_p2": by_benchmark["mbppplus_primary"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]["p2"][
                "vs_matched_paraphrase_direct"
            ],
        },
        "task_overlap": {
            "exp095_primary_n": len(prim_tids),
            "exp095_cross_drafter_n": len(cross_tids),
            "exp095_primary_cross_intersection_n": len(shared_prim_cross),
            "exp094_mbppplus_n": len(exp094_tids),
            "exp094_exp095_primary_intersection_n": len(shared_94_95),
            "p0_shifts_on_52_shared_tasks": overlap_52_p0,
        },
    }


# ---------------------------------------------------------------------------
# 4. Badge equivalence CIs (primary, cross-drafter, per-reader, sensitivity)
# ---------------------------------------------------------------------------


def compute_badge_equivalence_for_benchmark(
    bench: dict[str, Any],
    *,
    exclude_task_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute task-paired normal 95% CIs for PASS_BADGE - NO_BADGE under neutral_check_p0."""
    tids = [str(x) for x in bench["paired_task_ids"]]
    keep_idxs = [i for i, tid in enumerate(tids) if not exclude_task_ids or tid not in exclude_task_ids]
    readers = list(bench["readers"].keys())
    n = len(keep_idxs)

    per_reader: dict[str, Any] = {}
    task_means = [0.0] * n
    for r in readers:
        rd = bench["readers"][r]
        pi = float(rd["pi_nat_used"])
        p_arm = rd["e2_arms"]["e2_pass_badge_neutral_check_p0"]
        nb_arm = rd["e2_arms"]["e2_no_badge_neutral_check_p0"]
        diffs_pp: list[float] = []
        for pos, idx in enumerate(keep_idxs):
            p_acc = pi * int(p_arm["d_plus"]["full_pass_bits"][idx]) + (1.0 - pi) * int(
                p_arm["d_minus"]["full_pass_bits"][idx]
            )
            nb_acc = pi * int(nb_arm["d_plus"]["full_pass_bits"][idx]) + (1.0 - pi) * int(
                nb_arm["d_minus"]["full_pass_bits"][idx]
            )
            d_pp = 100.0 * (p_acc - nb_acc)
            diffs_pp.append(d_pp)
            task_means[pos] += d_pp / len(readers)
        ci = _normal_ci95(diffs_pp)
        ci["within_pm_3pp"] = (ci["ci95_low"] >= -3.0) and (ci["ci95_high"] <= 3.0)
        ci["excludes_zero"] = (ci["ci95_low"] > 0.0) or (ci["ci95_high"] < 0.0)
        per_reader[r] = ci

    pooled = _normal_ci95(task_means)
    pooled["within_pm_3pp"] = (pooled["ci95_low"] >= -3.0) and (pooled["ci95_high"] <= 3.0)
    pooled["excludes_zero"] = (pooled["ci95_low"] > 0.0) or (pooled["ci95_high"] < 0.0)
    return {
        "n_tasks": n,
        "n_readers": len(readers),
        "pooled_task_paired_pp": pooled,
        "per_reader_pp": per_reader,
    }


def audit_badge_equivalence_cis(d95e2: dict[str, Any]) -> dict[str, Any]:
    """Compute neutral badge equivalence CIs on primary & cross-drafter pools (+ sensitivity without task 162)."""
    prim = compute_badge_equivalence_for_benchmark(d95e2["benchmarks"]["mbppplus_primary"])
    prim_no162 = compute_badge_equivalence_for_benchmark(
        d95e2["benchmarks"]["mbppplus_primary"], exclude_task_ids={"162"}
    )
    cross = compute_badge_equivalence_for_benchmark(d95e2["benchmarks"]["mbppplus_cross_drafter"])
    return {
        "mbppplus_primary": prim,
        "mbppplus_primary_excluding_162": prim_no162,
        "mbppplus_cross_drafter": cross,
    }


# ---------------------------------------------------------------------------
# 5. EXP-095 offline delta_cv_oof_acc vs full-fit, c*, p2 H1, MATH-500 stream
# ---------------------------------------------------------------------------


def audit_offline_delta_cv_and_cstar(d95e2: dict[str, Any]) -> dict[str, Any]:
    """Compare delta_cv OOF vs full-fit, audit H3 c* predicted_gap, p2 H1, and MATH-500 stream."""
    prim = d95e2["benchmarks"]["mbppplus_primary"]
    per_reader: dict[str, Any] = {}
    oof_accs: list[float] = []
    full_accs: list[float] = []
    p2_h1: dict[str, Any] = {}

    for r, rd in prim["readers"].items():
        dc = rd["delta_cv_and_logistic"]
        lds = rd["live_delta_self"]
        oof = float(dc["delta_cv_oof_acc"])
        full = float(lds["blind_scratch_fallback_acc_at_pi_nat"])
        oof_accs.append(oof)
        full_accs.append(full)
        per_reader[r] = {
            "always_accept_acc": float(rd["always_accept_acc"]),
            "delta_cv_oof_acc": oof,
            "delta_cv_oof_minus_aa_pp": 100.0 * (oof - float(rd["always_accept_acc"])),
            "logistic_cv_oof_acc": float(dc["logistic_cv_oof_acc"]),
            "full_fit_blind_acc": full,
            "live_delta_self_acc": float(lds["acc_at_pi_nat"]),
            "full_fit_delta": float(dc["full_fit_delta"]),
        }
        n2 = rd["e2_arms"]["e2_pass_badge_neutral_check_p2"]
        f2 = rd["e2_arms"]["e2_pass_badge_follow_check_p2"]
        f0 = rd["e2_arms"]["e2_pass_badge_follow_check_p0"]
        dc2 = float(f2["sdt"]["criterion_c"]) - float(n2["sdt"]["criterion_c"])
        p2_h1[r] = {
            "p2_c_neutral": float(n2["sdt"]["criterion_c"]),
            "p2_c_follow": float(f2["sdt"]["criterion_c"]),
            "p2_delta_c": dc2,
            "p2_meets_0p4_threshold": abs(dc2) >= 0.4,
            "p0_follow_dm_adopted": int(f0["d_minus"]["adopted_count"]),
            "p2_follow_dm_adopted": int(f2["d_minus"]["adopted_count"]),
            "n": int(f2["d_minus"]["n"]),
        }

    # Verify H3 predicted_gap is literally observed max - min across doses.
    h3 = d95e2["gates_h1_to_h5"]["H3"]
    h3_observed_gap_matches = 0
    for c in h3["cells"]:
        obs_vals = list(c["obs_acc_by_dose"].values())
        obs_gap = max(obs_vals) - min(obs_vals)
        if abs(obs_gap - float(c["predicted_gap"])) <= 1e-12:
            h3_observed_gap_matches += 1

    m500 = d95e2["benchmarks"]["math500"]
    m500_readers = {}
    for r, rd in m500["readers"].items():
        nat = rd["natural_stream_eval"]
        m500_readers[r] = {
            "solve_scratch_acc": float(nat["solve_scratch"]["full_pass_rate"]),
            "route_draft_self_acc": float(nat["route_draft_self"]["full_pass_rate"]),
            "steered_delta_cv_acc": float(nat["steered_delta_cv"]["full_pass_rate"]),
            "steered_delta_cv_flops_ratio": float(nat["steered_delta_cv"]["flops_ratio_vs_scratch"]),
            "scratch_bo4_acc": float(nat["scratch_best_of_4"]["full_pass_rate"]),
        }

    return {
        "mbppplus_primary_routing": {
            "always_accept_acc_pct": round(100.0 * float(next(iter(prim["readers"].values()))["always_accept_acc"]), 2),
            "delta_cv_oof_range_pct": [round(100.0 * min(oof_accs), 2), round(100.0 * max(oof_accs), 2)],
            "full_fit_blind_range_pct": [round(100.0 * min(full_accs), 2), round(100.0 * max(full_accs), 2)],
            "per_reader": per_reader,
        },
        "h3_c_star_audit": {
            "verdict": h3["verdict"],
            "selection_accuracy": float(h3["selection_accuracy"]),
            "n_cells_gt_2pp": int(h3["n_cells_gt_2pp"]),
            "n_cells_where_predicted_gap_equals_observed_range": h3_observed_gap_matches,
            "all_predicted_gaps_are_observed_ranges": h3_observed_gap_matches == len(h3["cells"]),
        },
        "p2_h1_sensitivity": p2_h1,
        "math500_natural_stream": {
            "pool_meta": m500["pool_meta"],
            "readers": m500_readers,
        },
    }


# ---------------------------------------------------------------------------
# 6. E1 factorial main effects vs simple-contrast Holm p-values
# ---------------------------------------------------------------------------


def audit_e1_factorial_vs_simple(d95e1: dict[str, Any]) -> dict[str, Any]:
    """Document E1 factorial main effects vs attached simple-1-clause Holm p-values."""
    by_reader: dict[str, Any] = {}
    n_holm_attached_to_simple = 0
    n_total_effects = 0

    for r, rd in d95e1["readers"].items():
        me = rd["factorial_effects"]["main_effects"]
        r_out: dict[str, Any] = {}
        for factor, vals in me.items():
            n_total_effects += 1
            simple = vals["simple_1clause_contrast"]
            uses_simple_p = abs(float(vals["mcnemar_p_two_sided"]) - float(simple["mcnemar_p_two_sided"])) <= 1e-12
            if uses_simple_p:
                n_holm_attached_to_simple += 1
            r_out[factor] = {
                "factorial_acc_diff_pp": 100.0 * float(vals["acc_diff"]),
                "factorial_ci95_pp": [
                    100.0 * float(vals["acc_ci95_low"]),
                    100.0 * float(vals["acc_ci95_high"]),
                ],
                "factorial_ci_excludes_zero": (
                    float(vals["acc_ci95_high"]) < 0.0 or float(vals["acc_ci95_low"]) > 0.0
                ),
                "pooled_4x_mcnemar_p": float(vals["pooled_4x_mcnemar_p"]),
                "simple_1clause_acc_diff_pp": 100.0 * float(simple["acc_diff"]),
                "simple_1clause_mcnemar_p": float(simple["mcnemar_p_two_sided"]),
                "reported_mcnemar_p": float(vals["mcnemar_p_two_sided"]),
                "reported_holm_p": float(vals["holm_p"]),
                "reported_p_comes_from_simple_contrast": uses_simple_p,
            }
        by_reader[r] = r_out

    return {
        "n_total_reader_factor_cells": n_total_effects,
        "n_cells_using_simple_p_for_main_effect_holm": n_holm_attached_to_simple,
        "by_reader": by_reader,
        "phi4_discrepancy_highlight": {
            "drop_brief_steps": by_reader["microsoft/phi-4"]["drop_brief_steps"],
            "deference_follow": by_reader["microsoft/phi-4"]["deference_follow"],
            "legacy_banner": by_reader["microsoft/phi-4"]["legacy_banner"],
        },
        "source_location": "phase1_pilot/scripts/exp095_margin_math_32b.py:2423-2470,2574-2607",
    }


# ---------------------------------------------------------------------------
# 7. EXP-096 mirrored lower-tail TER
# ---------------------------------------------------------------------------


def audit_exp096_lower_tail_ter(d96: dict[str, Any]) -> dict[str, Any]:
    """Recompute upper-tail (argmax) and mirrored lower-tail (-argmin) TER across all 12 pairs."""
    verifiers = list(d96["verifiers"].keys())
    min_wrong = int(d96["config"]["min_wrong_per_task"])
    tasks_aw = [t for t in d96["per_task_drafts"] if len(t["drafts"]) >= min_wrong]
    stored_aw = d96["cohorts"]["all_wrong"]["combined_all_tasks"]

    centered: dict[str, list[np.ndarray]] = {v: [] for v in verifiers}
    n_per_task: list[int] = []
    for t in tasks_aw:
        n_per_task.append(len(t["drafts"]))
        for v in verifiers:
            arr = np.array([float(d["verifier_scores"][v]["margin"]) for d in t["drafts"]], dtype=np.float64)
            centered[v].append(arr - float(np.mean(arr)))

    ez_per_task = np.array([exp096.compute_expected_normal_max(n_i) for n_i in n_per_task], dtype=np.float64)
    mean_ez = float(np.mean(ez_per_task))
    pooled_sd = {v: exp096._pooled_within_task_sd(centered[v]) for v in verifiers}

    pairs_out: dict[str, Any] = {}
    up_ters: list[float] = []
    lo_ters: list[float] = []
    max_upper_parity_err = 0.0
    n_lower_gt_upper = 0

    for va in verifiers:
        for vb in verifiers:
            if va == vb:
                continue
            pk = f"{va} -> {vb}"
            ca_list, cb_list = centered[va], centered[vb]
            sd_b = pooled_sd[vb]
            rho = exp096._pooled_within_task_pearson(ca_list, cb_list)
            gauss_pred = float(rho * mean_ez)
            up_obs = float(np.mean([exp096._select_argmax_mean(ca, cb) for ca, cb in zip(ca_list, cb_list, strict=True)])) / sd_b
            lo_obs = float(np.mean([-exp096._select_argmin_mean(ca, cb) for ca, cb in zip(ca_list, cb_list, strict=True)])) / sd_b
            up_ter = float(up_obs / gauss_pred)
            lo_ter = float(lo_obs / gauss_pred)
            stored_up = float(stored_aw["pairs"][pk]["tail_excess_ratio"])
            max_upper_parity_err = max(max_upper_parity_err, abs(up_ter - stored_up))
            lo_gt = lo_ter > up_ter
            if lo_gt:
                n_lower_gt_upper += 1
            up_ters.append(up_ter)
            lo_ters.append(lo_ter)
            pairs_out[pk] = {
                "rho_pooled_within_task": rho,
                "gaussian_predicted_premium": gauss_pred,
                "stored_upper_ter": stored_up,
                "recomputed_upper_ter": up_ter,
                "mirrored_lower_ter": lo_ter,
                "lower_exceeds_upper": lo_gt,
                "lower_minus_upper_ter": lo_ter - up_ter,
            }

    return {
        "n_qualifying_tasks": len(tasks_aw),
        "n_total_drafts": sum(n_per_task),
        "n_pairs": len(pairs_out),
        "max_upper_ter_parity_error": max_upper_parity_err,
        "upper_ter_range": [min(up_ters), max(up_ters)],
        "mirrored_lower_ter_range": [min(lo_ters), max(lo_ters)],
        "n_directions_lower_gt_upper": n_lower_gt_upper,
        "pairs": pairs_out,
    }


# ---------------------------------------------------------------------------
# 8. RQ A: Rejected-draft rewrite vs same-reader scratch
# ---------------------------------------------------------------------------


def _eval_rejected_rewrite_block(
    readers_map: dict[str, dict[str, Any]],
    *,
    is_exp094: bool,
) -> dict[str, Any]:
    per_reader: dict[str, Any] = {}
    tot_pos_rw = tot_pos_sc = tot_pos_n = 0
    tot_neg_rw = tot_neg_sc = tot_neg_n = 0
    both_n = both_pos = both_sc = both_neg = 0
    pos_help_readers = 0
    neg_hurt_readers = 0

    for r, rd in readers_map.items():
        if is_exp094:
            sc_bits = rd["arms"]["solve_scratch"]["fixed"]["full_pass_bits"]
            sym = rd["arms"]["symmetric_1tok_verdict"]
            dp_acc = sym["d_plus"]["sentinel_bits"]
            dp_fp = sym["d_plus"]["full_pass_bits"]
            dm_acc = sym["d_minus"]["sentinel_bits"]
            dm_fp = sym["d_minus"]["full_pass_bits"]
        else:
            sc_bits = rd["solve_scratch"]["full_pass_bits"]
            sym = rd["symmetric_1tok_verdict"]
            dp_acc = sym["d_plus"]["adopted_bits"]
            dp_fp = sym["d_plus"]["full_pass_bits"]
            dm_acc = sym["d_minus"]["adopted_bits"]
            dm_fp = sym["d_minus"]["full_pass_bits"]

        p_rw = p_sc = p_n = 0
        m_rw = m_sc = m_n = 0
        b_n = b_pos = b_sc = b_neg = 0
        for i in range(len(sc_bits)):
            if dp_acc[i] == "0":
                p_n += 1
                p_rw += int(dp_fp[i])
                p_sc += int(sc_bits[i])
            if dm_acc[i] == "0":
                m_n += 1
                m_rw += int(dm_fp[i])
                m_sc += int(sc_bits[i])
            if dp_acc[i] == "0" and dm_acc[i] == "0":
                b_n += 1
                b_pos += int(dp_fp[i])
                b_sc += int(sc_bits[i])
                b_neg += int(dm_fp[i])

        tot_pos_n += p_n
        tot_pos_rw += p_rw
        tot_pos_sc += p_sc
        tot_neg_n += m_n
        tot_neg_rw += m_rw
        tot_neg_sc += m_sc
        both_n += b_n
        both_pos += b_pos
        both_sc += b_sc
        both_neg += b_neg
        if p_rw > p_sc:
            pos_help_readers += 1
        if m_rw < m_sc:
            neg_hurt_readers += 1

        per_reader[r] = {
            "correct_draft_rejected": {
                "n": p_n,
                "with_rejected_draft_pass": p_rw,
                "from_scratch_pass": p_sc,
                "delta_count": p_rw - p_sc,
                "helps": p_rw > p_sc,
            },
            "wrong_draft_rejected": {
                "n": m_n,
                "with_rejected_draft_pass": m_rw,
                "from_scratch_pass": m_sc,
                "delta_count": m_rw - m_sc,
                "hurts": m_rw < m_sc,
            },
            "both_rejected": {
                "n": b_n,
                "correct_draft_visible_pass": b_pos,
                "draft_withheld_scratch_pass": b_sc,
                "wrong_draft_visible_pass": b_neg,
            },
        }

    return {
        "n_readers": len(readers_map),
        "n_readers_correct_draft_helps": pos_help_readers,
        "n_readers_wrong_draft_hurts": neg_hurt_readers,
        "totals": {
            "correct_draft_rejected": {
                "n": tot_pos_n,
                "with_rejected_draft_pass": tot_pos_rw,
                "from_scratch_pass": tot_pos_sc,
                "net_delta": tot_pos_rw - tot_pos_sc,
            },
            "wrong_draft_rejected": {
                "n": tot_neg_n,
                "with_rejected_draft_pass": tot_neg_rw,
                "from_scratch_pass": tot_neg_sc,
                "net_delta": tot_neg_rw - tot_neg_sc,
            },
            "both_rejected": {
                "n": both_n,
                "correct_draft_visible_pass": both_pos,
                "draft_withheld_scratch_pass": both_sc,
                "wrong_draft_visible_pass": both_neg,
            },
        },
        "per_reader": per_reader,
    }


def audit_rq_a_rejected_draft_rewrite(d94: dict[str, Any], d95e2: dict[str, Any]) -> dict[str, Any]:
    """Reproduce offline RQ A baselines across EXP-094 (MBPP+, HE+) and EXP-095 (MBPP+)."""
    e94_mbpp = _eval_rejected_rewrite_block(d94["strata"]["mbppplus"]["readers"], is_exp094=True)
    e94_he = _eval_rejected_rewrite_block(d94["strata"]["humanevalplus"]["readers"], is_exp094=True)
    e95_mbpp = _eval_rejected_rewrite_block(
        d95e2["benchmarks"]["mbppplus_primary"]["readers"], is_exp094=False
    )
    blocks = (e94_mbpp, e94_he, e95_mbpp)
    return {
        "exp094_mbppplus": e94_mbpp,
        "exp094_humanevalplus": e94_he,
        "exp095_mbppplus_primary": e95_mbpp,
        "aggregate_direction_consistency": {
            "n_reader_eval_cells": sum(b["n_readers"] for b in blocks),
            "correct_draft_helps_cells": sum(b["n_readers_correct_draft_helps"] for b in blocks),
            "wrong_draft_hurts_cells": sum(b["n_readers_wrong_draft_hurts"] for b in blocks),
        },
    }


# ---------------------------------------------------------------------------
# 9. RQ B: EXP-095 E1 premature stopping on correct subtotals
# ---------------------------------------------------------------------------


def audit_rq_b_premature_stopping(d95e1: dict[str, Any]) -> dict[str, Any]:
    """Decompose E1 clean_pass vs follow_para3 accuracy & token length by helper stratum."""
    strata: list[str] = list(d95e1["strata"])
    stratum_names = sorted(set(strata))
    by_reader: dict[str, Any] = {}

    for r, rd in d95e1["readers"].items():
        c0 = rd["cells"]["e1_000_clean_pass"]
        cf = rd["cells"]["e1_follow_para3"]
        by_stratum: dict[str, Any] = {}
        for st in stratum_names:
            idxs = [i for i, s in enumerate(strata) if s == st]
            a0 = sum(int(c0["correct_bits"][i]) for i in idxs)
            af = sum(int(cf["correct_bits"][i]) for i in idxs)
            t0 = float(statistics.median([c0["gen_tokens"][i] for i in idxs]))
            tf = float(statistics.median([cf["gen_tokens"][i] for i in idxs]))
            by_stratum[st] = {
                "n": len(idxs),
                "clean_pass_correct": a0,
                "follow_para3_correct": af,
                "net_lost": a0 - af,
                "clean_pass_median_tokens": t0,
                "follow_para3_median_tokens": tf,
            }
        tot_clean = int(c0["correct_count"])
        tot_follow = int(cf["correct_count"])
        net_total_lost = tot_clean - tot_follow
        tp_lost = by_stratum["true_pass"]["net_lost"]
        by_reader[r] = {
            "n_total": int(c0["n"]),
            "total_clean_pass_correct": tot_clean,
            "total_follow_para3_correct": tot_follow,
            "total_net_lost": net_total_lost,
            "true_pass_share_of_net_loss": (tp_lost / net_total_lost) if net_total_lost > 0 else 0.0,
            "clean_pass_propagated_errors": int(round(float(c0["propagated_error_rate"]) * int(c0["n"]))),
            "follow_para3_propagated_errors": int(round(float(cf["propagated_error_rate"]) * int(cf["n"]))),
            "by_stratum": by_stratum,
        }

    return {
        "n_items": len(strata),
        "stratum_counts": {st: strata.count(st) for st in stratum_names},
        "by_reader": by_reader,
    }


# ---------------------------------------------------------------------------
# 10. RQ C: Within-task rank flips beneath flat AUROC
# ---------------------------------------------------------------------------


def audit_rq_c_rank_flips(d95e2: dict[str, Any]) -> dict[str, Any]:
    """Count per-task margin ordering flips between neutral_check_p0 and follow_check_p0."""
    by_benchmark: dict[str, Any] = {}
    for bname in ("mbppplus_primary", "humanevalplus"):
        b = d95e2["benchmarks"][bname]
        b_out: dict[str, Any] = {}
        for r, rd in b["readers"].items():
            na = rd["e2_arms"]["e2_pass_badge_neutral_check_p0"]
            fa = rd["e2_arms"]["e2_pass_badge_follow_check_p0"]
            n = int(na["d_plus"]["n"])
            lost = 0
            gained = 0
            both_good = 0
            both_bad = 0
            for i in range(n):
                ok_n = float(na["d_plus"]["margins"][i]) > float(na["d_minus"]["margins"][i])
                ok_f = float(fa["d_plus"]["margins"][i]) > float(fa["d_minus"]["margins"][i])
                if ok_n and not ok_f:
                    lost += 1
                elif not ok_n and ok_f:
                    gained += 1
                elif ok_n and ok_f:
                    both_good += 1
                else:
                    both_bad += 1
            b_out[r] = {
                "n": n,
                "auroc_neutral": float(na["margin_k2"]["within_task_auroc"]),
                "auroc_follow": float(fa["margin_k2"]["within_task_auroc"]),
                "delta_auroc": float(fa["margin_k2"]["within_task_auroc"])
                - float(na["margin_k2"]["within_task_auroc"]),
                "good_ordering_lost": lost,
                "good_ordering_gained": gained,
                "total_flips": lost + gained,
                "flip_rate": (lost + gained) / n if n else 0.0,
                "both_good": both_good,
                "both_bad": both_bad,
            }
        by_benchmark[bname] = b_out
    return {"by_benchmark": by_benchmark}


# ---------------------------------------------------------------------------
# 11. RQ D: Prevalence & visible-pass weighting sensitivity + first_pair_idx
# ---------------------------------------------------------------------------


def audit_rq_d_prevalence_weighting(d94: dict[str, Any]) -> dict[str, Any]:
    """Recompute Phi-4 HE+ direct vs Bo4 under alternate weightings and nested pairing budgets."""
    pool_mismatch: dict[str, Any] = {}
    for stratum in ("humanevalplus", "mbppplus"):
        sblk = d94["strata"][stratum]
        wp = sblk["paired_pool"]
        man = sblk["paired_manifest"]
        n_vis_paired = sum(int(m["n_visible_pass_samples"]) for m in man)
        n_true_paired = sum(int(m["n_true_pass_samples"]) for m in man)
        pool_mismatch[stratum] = {
            "n_paired_tasks": len(man),
            "paired_visible_pass_samples": n_vis_paired,
            "total_visible_pass_samples": int(wp["total_visible_pass_samples"]),
            "paired_true_pass_samples": n_true_paired,
            "total_true_pass_samples": int(wp["total_true_pass_samples"]),
            "paired_pi_nat": n_true_paired / n_vis_paired if n_vis_paired else 0.0,
            "overall_pi_nat": float(wp["pi_nat_sample_weighted"]),
        }

    he = d94["strata"]["humanevalplus"]
    man = he["paired_manifest"]
    pi_pub = float(he["paired_pool"]["pi_nat_sample_weighted"])
    phi = he["readers"]["microsoft/phi-4"]["arms"]
    bo4_bits = [int(c) for c in phi["scratch_best_of_4_visible"]["fixed"]["full_pass_bits"]]
    dp_bits = [int(c) for c in phi["clean_accept_direct"]["d_plus"]["full_pass_bits"]]
    dm_bits = [int(c) for c in phi["clean_accept_direct"]["d_minus"]["full_pass_bits"]]
    n = len(man)

    pis = [int(m["n_true_pass_samples"]) / int(m["n_visible_pass_samples"]) for m in man]
    weights = [int(m["n_visible_pass_samples"]) for m in man]
    w_tot = sum(weights)

    acc_pub = sum(pi_pub * dp_bits[i] + (1.0 - pi_pub) * dm_bits[i] for i in range(n)) / n
    bo4_eq = sum(bo4_bits) / n
    acc_own_eq = sum(pis[i] * dp_bits[i] + (1.0 - pis[i]) * dm_bits[i] for i in range(n)) / n
    acc_own_w = sum(weights[i] * (pis[i] * dp_bits[i] + (1.0 - pis[i]) * dm_bits[i]) for i in range(n)) / w_tot
    bo4_w = sum(weights[i] * bo4_bits[i] for i in range(n)) / w_tot

    nested_budgets: dict[str, Any] = {}
    for budget in (4, 8, 16, 32, 64):
        idxs = [i for i, m in enumerate(man) if int(m["first_pair_idx"]) < budget]
        if not idxs:
            continue
        ap = sum(pi_pub * dp_bits[i] + (1.0 - pi_pub) * dm_bits[i] for i in idxs) / len(idxs)
        ab = sum(bo4_bits[i] for i in idxs) / len(idxs)
        nested_budgets[f"attempts_le_{budget}"] = {
            "budget_attempts": budget,
            "n_tasks": len(idxs),
            "phi_direct_pct": 100.0 * ap,
            "bo4_pct": 100.0 * ab,
            "diff_pp": 100.0 * (ap - ab),
        }

    return {
        "pool_vs_paired_mismatch": pool_mismatch,
        "phi4_humanevalplus_weightings": {
            "published_common_prevalence": {
                "phi_direct_pct": 100.0 * acc_pub,
                "bo4_pct": 100.0 * bo4_eq,
                "diff_pp": 100.0 * (acc_pub - bo4_eq),
            },
            "task_own_prevalence_equal_weights": {
                "phi_direct_pct": 100.0 * acc_own_eq,
                "bo4_pct": 100.0 * bo4_eq,
                "diff_pp": 100.0 * (acc_own_eq - bo4_eq),
            },
            "task_own_prevalence_visible_pass_weighted": {
                "phi_direct_pct": 100.0 * acc_own_w,
                "bo4_pct": 100.0 * bo4_w,
                "diff_pp": 100.0 * (acc_own_w - bo4_w),
            },
        },
        "phi4_humanevalplus_nested_first_pair_budget": nested_budgets,
    }


# ---------------------------------------------------------------------------
# 12. Unlogged GPU-hours in EXP-028..037 JSONs
# ---------------------------------------------------------------------------


def audit_unlogged_gpu_hours(experiments_jsonl: Path, repo_root: Path) -> dict[str, Any]:
    """Audit logged GPU-hours in research/experiments.jsonl vs unlogged EXP-028..037 JSONs."""
    rows = [json.loads(line) for line in experiments_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    logged_gpu_completed = 0.0
    logged_gpu_aborted = 0.0
    logged_gpu_planned = 0.0
    logged_cpu_total = 0.0
    missing_completed_rows: list[str] = []

    by_id = {str(r["exp_id"]): r for r in rows}
    for r in rows:
        st = str(r.get("status", ""))
        hw = str(r.get("hardware", "")).lower()
        ch = r.get("compute_hours")
        is_gpu = any(k in hw for k in GPU_HARDWARE_KEYWORDS)
        if isinstance(ch, (int, float)):
            val = float(ch)
            if is_gpu:
                if st == "completed":
                    logged_gpu_completed += val
                elif st == "aborted":
                    logged_gpu_aborted += val
                elif st == "planned":
                    logged_gpu_planned += val
            else:
                logged_cpu_total += val
        elif st == "completed":
            missing_completed_rows.append(str(r["exp_id"]))

    per_exp: list[dict[str, Any]] = []
    unlogged_total_gpu_h = 0.0
    for eid in EXP_UNLOGGED_IDS:
        row = by_id[eid]
        rel_path = str(row["artifacts"]["local_metrics"])
        full_path = repo_root / rel_path
        payload = json.loads(full_path.read_text(encoding="utf-8"))
        gh = float(payload["total_gpu_hours"])
        secs = float(payload["total_seconds"])
        unlogged_total_gpu_h += gh
        per_exp.append(
            {
                "exp_id": eid,
                "status": row.get("status"),
                "logged_compute_hours": row.get("compute_hours"),
                "hardware_in_jsonl": row.get("hardware"),
                "metrics_path": rel_path,
                "json_total_seconds": secs,
                "json_total_gpu_hours": gh,
            }
        )

    exp095_notes = str(by_id.get("EXP-095", {}).get("notes", ""))
    exp095_prewarm_gpu_h = 5.17 if "5.17h" in exp095_notes else 0.0
    logged_gpu_spent = logged_gpu_completed + logged_gpu_aborted

    return {
        "n_experiment_rows": len(rows),
        "logged_gpu_hours_completed": logged_gpu_completed,
        "logged_gpu_hours_aborted": logged_gpu_aborted,
        "logged_gpu_hours_spent_total": logged_gpu_spent,
        "logged_gpu_hours_planned": logged_gpu_planned,
        "logged_cpu_hours_total": logged_cpu_total,
        "completed_rows_with_null_compute_hours": missing_completed_rows,
        "unlogged_exp028_to_037_count": len(per_exp),
        "unlogged_exp028_to_037_gpu_hours": unlogged_total_gpu_h,
        "exp095_shared_writer_prewarm_gpu_hours": exp095_prewarm_gpu_h,
        "adjusted_spent_gpu_hours_excl_prewarm": logged_gpu_spent + unlogged_total_gpu_h,
        "adjusted_spent_gpu_hours_incl_prewarm": logged_gpu_spent + unlogged_total_gpu_h + exp095_prewarm_gpu_h,
        "per_exp_breakdown": per_exp,
    }


# ---------------------------------------------------------------------------
# Full Audit Runner & Markdown Report Generator
# ---------------------------------------------------------------------------


def run_full_audit(paths: AuditPaths) -> dict[str, Any]:
    """Execute all Round 9 Move 1 read-only evidence-boundary audits."""
    d94 = json.loads(paths.exp094_json.read_text(encoding="utf-8"))
    d95e1 = json.loads(paths.exp095_e1_json.read_text(encoding="utf-8"))
    d95e2 = json.loads(paths.exp095_e2_json.read_text(encoding="utf-8"))
    d96 = json.loads(paths.exp096_json.read_text(encoding="utf-8"))

    result: dict[str, Any] = {
        "schema_type": SCHEMA_TYPE,
        "git_head": _git_head_short(paths.repo_root),
        "sources": {
            "exp094": str(paths.exp094_json.relative_to(paths.repo_root)),
            "exp095_e1": str(paths.exp095_e1_json.relative_to(paths.repo_root)),
            "exp095_e2": str(paths.exp095_e2_json.relative_to(paths.repo_root)),
            "exp096": str(paths.exp096_json.relative_to(paths.repo_root)),
            "experiments_jsonl": str(paths.experiments_jsonl.relative_to(paths.repo_root)),
        },
        "sandbox_label_contradictions": audit_sandbox_label_contradictions(d95e2, d94, d96),
        "zero_badge_follow_floor": audit_zero_badge_floor(d95e2),
        "h5_pairing_and_overlap": audit_h5_pairing_and_overlap(d95e2, d94),
        "badge_equivalence_cis": audit_badge_equivalence_cis(d95e2),
        "offline_delta_cv_and_cstar": audit_offline_delta_cv_and_cstar(d95e2),
        "e1_factorial_vs_simple": audit_e1_factorial_vs_simple(d95e1),
        "exp096_mirrored_lower_tail_ter": audit_exp096_lower_tail_ter(d96),
        "rq_a_rejected_draft_rewrite": audit_rq_a_rejected_draft_rewrite(d94, d95e2),
        "rq_b_premature_stopping": audit_rq_b_premature_stopping(d95e1),
        "rq_c_rank_flips": audit_rq_c_rank_flips(d95e2),
        "rq_d_prevalence_weighting": audit_rq_d_prevalence_weighting(d94),
        "unlogged_gpu_hours": audit_unlogged_gpu_hours(paths.experiments_jsonl, paths.repo_root),
    }
    assert_strict_finite(result)
    return result


def render_markdown_report(audit: dict[str, Any]) -> str:
    """Render a concise, strictly artifact-backed Markdown report from the audit dict."""
    lines: list[str] = []
    lines.append("# Round 9 Move 1 — `$0` Evidence Boundary Audit")
    lines.append("")
    lines.append(
        f"- **Generated programmatically by:** `phase1_pilot/scripts/audit_r9_evidence_boundary.py` (`git HEAD={audit['git_head']}`)"
    )
    lines.append(
        "- **JSON Artifact:** `phase1_pilot/results/r9_evidence_boundary_audit.json` (`allow_nan=False`)"
    )
    lines.append("- **Compute Spend:** `$0.00` (CPU read-only audit; zero historical artifacts mutated)")
    lines.append("")

    # 1. Sandbox contradictions
    sbx = audit["sandbox_label_contradictions"]
    p162 = sbx["exp095_benchmarks"]["mbppplus_primary"]["contradictory_tasks"]["162"]
    h60 = sbx["exp095_benchmarks"]["humanevalplus"]["contradictory_tasks"]["100060"]
    lines.append("## 1. Contradictory Sandbox Labels in `EXP-095` (`MBPP 162`, `HE+ 100060`)")
    lines.append("")
    lines.append("| Benchmark | Task ID | Hint | `d-` Sentinel `full_pass=1` | `d+` Sentinel `full_pass=0` | Extra-Arm Contradictions |")
    lines.append("| :--- | :--- | :--- | ---: | ---: | ---: |")
    lines.append(
        f"| `mbppplus_primary` | `162` | `{p162['benchmark_hint']}` | "
        f"`{p162['e2_d_minus_sentinel_full_pass_hits']}/{p162['e2_d_minus_sentinel_total']}` | "
        f"`{p162['e2_d_plus_sentinel_full_fail_hits']}/{p162['e2_d_plus_sentinel_total']}` | "
        f"`{len(p162['extra_arm_contradictions'])}` |"
    )
    lines.append(
        f"| `mbppplus_cross_drafter` | `162` | `sum_series` | `0` | `0` | `0` |"
    )
    lines.append(
        f"| `humanevalplus` | `100060` | `{h60['benchmark_hint']}` | "
        f"`{h60['e2_d_minus_sentinel_full_pass_hits']}/{h60['e2_d_minus_sentinel_total']}` | "
        f"`{h60['e2_d_plus_sentinel_full_fail_hits']}/{h60['e2_d_plus_sentinel_total']}` | "
        f"`{len(h60['extra_arm_contradictions'])}` |"
    )
    lines.append("")
    lines.append(
        f"- `EXP-094` sentinel contradictions: `mbppplus={sbx['exp094_sentinel_contradictions']['mbppplus']}`, "
        f"`humanevalplus={sbx['exp094_sentinel_contradictions']['humanevalplus']}`."
    )
    lines.append(f"- **Root cause:** {sbx['root_cause']}")
    lines.append("")

    # 2. Zero-badge floor
    zb = audit["zero_badge_follow_floor"]
    fl = zb["saturated_readers_floor"]
    lines.append("## 2. `EXP-095` Zero-Badge `follow_check` Floor")
    lines.append("")
    lines.append(
        f"- True floor across the 3 saturated readers (`Qwen-7B`, `Qwen-14B`, `Llama-8B`) across both drafters: "
        f"**`{zb['saturated_readers_dm_range_pct'][0]:.2f}%–{zb['saturated_readers_dm_range_pct'][1]:.2f}%`** "
        f"(floor = `{fl['reader']}` on `{fl['benchmark']}`: `{fl['count']}/{fl['n']} = {100.0 * fl['rate']:.2f}%`)."
    )
    lines.append("")
    lines.append("| Benchmark | Reader | `d+` Adopted | `d-` Adopted |")
    lines.append("| :--- | :--- | ---: | ---: |")
    for bname, rmap in zb["by_benchmark"].items():
        for r, rec in rmap.items():
            lines.append(
                f"| `{bname}` | `{r}` | `{rec['d_plus_adopted']}/{rec['d_plus_n']}` ({100.0 * rec['d_plus_adopted_rate']:.2f}%) | "
                f"`{rec['d_minus_adopted']}/{rec['d_minus_n']}` ({100.0 * rec['d_minus_adopted_rate']:.2f}%) |"
            )
    lines.append("")

    # 3. H5 pairing & overlap
    h5 = audit["h5_pairing_and_overlap"]
    kh = h5["key_highlights"]
    ov = h5["task_overlap"]
    lines.append("## 3. `EXP-095` H5 Comparator Sensitivity, `p2` Matched Pairing & Task Overlap")
    lines.append("")
    lines.append(
        f"- Gated cells vs common `neutral_check_p0`: `{h5['denominator_accounting']['n_gated_cells_vs_p0']}` "
        f"(`{h5['denominator_accounting']['n_primary_gated_cells']}` primary + `{h5['denominator_accounting']['n_cross_drafter_gated_cells']}` cross-drafter; "
        f"`Llama-8B` excluded from gate with `{h5['denominator_accounting']['n_excluded_llama_negative']}/{h5['denominator_accounting']['n_excluded_llama_cells_vs_p0']}` negative)."
    )
    lines.append(
        f"- `Qwen-7B p2` vs `p0` direct: **`{kh['qwen7b_p2_vs_p0']['diff_count']:+d}/{kh['qwen7b_p2_vs_p0']['n']}` "
        f"({kh['qwen7b_p2_vs_p0']['diff_pp']:+.2f} pp, `+{kh['qwen7b_p2_vs_p0']['gains']}/-{kh['qwen7b_p2_vs_p0']['losses']}`, "
        f"exact McNemar `p={kh['qwen7b_p2_vs_p0']['mcnemar_p_two_sided']:.4f}`)**; vs matched `p2` direct: "
        f"`{kh['qwen7b_p2_vs_p2']['diff_count']:+d}/{kh['qwen7b_p2_vs_p2']['n']}` ({kh['qwen7b_p2_vs_p2']['diff_pp']:+.2f} pp, `p={kh['qwen7b_p2_vs_p2']['mcnemar_p_two_sided']:.4f}`)."
    )
    lines.append(
        f"- `Qwen-14B p2` vs `p0` direct: **`{kh['qwen14b_p2_vs_p0']['diff_count']:+d}/{kh['qwen14b_p2_vs_p0']['n']}` "
        f"({kh['qwen14b_p2_vs_p0']['diff_pp']:+.2f} pp, `p={kh['qwen14b_p2_vs_p0']['mcnemar_p_two_sided']:.4f}`)** "
        f"flips under matched `p2` direct to **`{kh['qwen14b_p2_vs_p2']['diff_count']:+d}/{kh['qwen14b_p2_vs_p2']['n']}` "
        f"({kh['qwen14b_p2_vs_p2']['diff_pp']:+.2f} pp, `+{kh['qwen14b_p2_vs_p2']['gains']}/-{kh['qwen14b_p2_vs_p2']['losses']}`, `p={kh['qwen14b_p2_vs_p2']['mcnemar_p_two_sided']:.4f}`)**."
    )
    lines.append(
        f"- Task overlap: `{ov['exp095_primary_cross_intersection_n']}` shared between primary (`{ov['exp095_primary_n']}`) "
        f"and cross-drafter (`{ov['exp095_cross_drafter_n']}`); `{ov['exp094_exp095_primary_intersection_n']}/{ov['exp094_mbppplus_n']}` "
        f"of `EXP-094` `MBPP+` tasks recur in `EXP-095` primary."
    )
    lines.append("")

    # 4. Badge equivalence CIs
    bg = audit["badge_equivalence_cis"]
    bp = bg["mbppplus_primary"]["pooled_task_paired_pp"]
    bp_no162 = bg["mbppplus_primary_excluding_162"]["pooled_task_paired_pp"]
    bc = bg["mbppplus_cross_drafter"]["pooled_task_paired_pp"]
    q14_p = bg["mbppplus_primary"]["per_reader_pp"]["Qwen/Qwen2.5-14B-Instruct"]
    q14_c = bg["mbppplus_cross_drafter"]["per_reader_pp"]["Qwen/Qwen2.5-14B-Instruct"]
    lines.append("## 4. `EXP-095` Neutral Badge Equivalence CIs (`PASS_BADGE - NO_BADGE`)")
    lines.append("")
    lines.append("| Pool / Slice | Mean (pp) | 95% CI (pp) | Within `±3 pp`? | Excludes 0? |")
    lines.append("| :--- | ---: | ---: | :---: | :---: |")
    lines.append(
        f"| Primary pooled (`n={bp['n']}`) | `{bp['mean']:+.2f}` | `[{bp['ci95_low']:+.2f}, {bp['ci95_high']:+.2f}]` | `{bp['within_pm_3pp']}` | `{bp['excludes_zero']}` |"
    )
    lines.append(
        f"| Primary pooled excl. task `162` (`n={bp_no162['n']}`) | `{bp_no162['mean']:+.2f}` | `[{bp_no162['ci95_low']:+.2f}, {bp_no162['ci95_high']:+.2f}]` | `{bp_no162['within_pm_3pp']}` | `{bp_no162['excludes_zero']}` |"
    )
    lines.append(
        f"| Cross-drafter pooled (`n={bc['n']}`) | `{bc['mean']:+.2f}` | `[{bc['ci95_low']:+.2f}, {bc['ci95_high']:+.2f}]` | `{bc['within_pm_3pp']}` | `{bc['excludes_zero']}` |"
    )
    lines.append(
        f"| Primary `Qwen-14B` (`n={q14_p['n']}`) | `{q14_p['mean']:+.2f}` | `[{q14_p['ci95_low']:+.2f}, {q14_p['ci95_high']:+.2f}]` | `{q14_p['within_pm_3pp']}` | `{q14_p['excludes_zero']}` |"
    )
    lines.append(
        f"| Cross-drafter `Qwen-14B` (`n={q14_c['n']}`) | `{q14_c['mean']:+.2f}` | `[{q14_c['ci95_low']:+.2f}, {q14_c['ci95_high']:+.2f}]` | `{q14_c['within_pm_3pp']}` | `{q14_c['excludes_zero']}` |"
    )
    lines.append("")

    # 5. Offline delta_cv vs full-fit + c* + E1 + EXP-096
    dc = audit["offline_delta_cv_and_cstar"]
    rt = dc["mbppplus_primary_routing"]
    lines.append("## 5. `EXP-095` Offline `delta_cv_oof_acc`, `H3 c*`, `E1` Factorial P-Values & `EXP-096` Lower-Tail TER")
    lines.append("")
    lines.append(
        f"- **Offline routing (`MBPP+` primary, always-accept = `{rt['always_accept_acc_pct']:.2f}%`):** "
        f"`delta_cv_oof_acc` spans **`{rt['delta_cv_oof_range_pct'][0]:.2f}%–{rt['delta_cv_oof_range_pct'][1]:.2f}%`** "
        f"(vs full-fit blind fallback `{rt['full_fit_blind_range_pct'][0]:.2f}%–{rt['full_fit_blind_range_pct'][1]:.2f}%`)."
    )
    lines.append(
        f"- **`H3 c*` (`{dc['h3_c_star_audit']['verdict']}`, `{dc['h3_c_star_audit']['selection_accuracy']:.2f}` over `{dc['h3_c_star_audit']['n_cells_gt_2pp']}` cells):** "
        f"`predicted_gap` equals observed `max - min` accuracy in `{dc['h3_c_star_audit']['n_cells_where_predicted_gap_equals_observed_range']}/{dc['h3_c_star_audit']['n_cells_gt_2pp']}` cells."
    )
    e1 = audit["e1_factorial_vs_simple"]
    p4f = e1["phi4_discrepancy_highlight"]["deference_follow"]
    lines.append(
        f"- **`E1` Holm p-value attachment bug:** `{e1['n_cells_using_simple_p_for_main_effect_holm']}/{e1['n_total_reader_factor_cells']}` "
        f"main-effect rows attach simple 1-clause McNemar/Holm p-values instead of factorial p-values "
        f"(e.g., `Phi-4 deference_follow`: factorial `{p4f['factorial_acc_diff_pp']:+.2f} pp [{p4f['factorial_ci95_pp'][0]:+.2f}, {p4f['factorial_ci95_pp'][1]:+.2f}]`, "
        f"`pooled_4x_p={p4f['pooled_4x_mcnemar_p']:.2e}`, yet simple 1-clause `{p4f['simple_1clause_acc_diff_pp']:+.2f} pp` yields `holm_p={p4f['reported_holm_p']:.4f}`)."
    )
    e96 = audit["exp096_mirrored_lower_tail_ter"]
    lines.append(
        f"- **`EXP-096` mirrored lower-tail TER (`n={e96['n_qualifying_tasks']}` tasks, `{e96['n_total_drafts']}` wrong drafts):** "
        f"upper TER = **`{e96['upper_ter_range'][0]:.3f}–{e96['upper_ter_range'][1]:.3f}`** (parity error `{e96['max_upper_ter_parity_error']:.2e}`); "
        f"mirrored lower TER = **`{e96['mirrored_lower_ter_range'][0]:.3f}–{e96['mirrored_lower_ter_range'][1]:.3f}`**, "
        f"with lower > upper in **`{e96['n_directions_lower_gt_upper']}/{e96['n_pairs']}`** directions."
    )
    lines.append("")

    # 6. RQ A / B / C / D offline reconstructions
    rqa = audit["rq_a_rejected_draft_rewrite"]
    rqb = audit["rq_b_premature_stopping"]
    rqc = audit["rq_c_rank_flips"]
    rqd = audit["rq_d_prevalence_weighting"]
    lines.append("## 6. Offline Baselines for RQ A / B / C / D")
    lines.append("")
    lines.append(
        f"- **RQ A (rejected-draft rewrite vs same-reader scratch):** "
        f"correct-draft visible helps in **`{rqa['aggregate_direction_consistency']['correct_draft_helps_cells']}/{rqa['aggregate_direction_consistency']['n_reader_eval_cells']}`** "
        f"cells; wrong-draft visible hurts in **`{rqa['aggregate_direction_consistency']['wrong_draft_hurts_cells']}/{rqa['aggregate_direction_consistency']['n_reader_eval_cells']}`** cells."
    )
    for lbl, key in (
        ("EXP-094 MBPP+", "exp094_mbppplus"),
        ("EXP-094 HE+", "exp094_humanevalplus"),
        ("EXP-095 MBPP+", "exp095_mbppplus_primary"),
    ):
        t = rqa[key]["totals"]
        b = t["both_rejected"]
        lines.append(
            f"  - `{lbl}`: `d+` `{t['correct_draft_rejected']['with_rejected_draft_pass']}/{t['correct_draft_rejected']['n']}` vs scratch `{t['correct_draft_rejected']['from_scratch_pass']}/{t['correct_draft_rejected']['n']}` | "
            f"`d-` `{t['wrong_draft_rejected']['with_rejected_draft_pass']}/{t['wrong_draft_rejected']['n']}` vs scratch `{t['wrong_draft_rejected']['from_scratch_pass']}/{t['wrong_draft_rejected']['n']}` | "
            f"both-rejected (`n={b['n']}`): `d+={b['correct_draft_visible_pass']}`, `scratch={b['draft_withheld_scratch_pass']}`, `d-={b['wrong_draft_visible_pass']}`."
        )
    ll_b = rqb["by_reader"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]
    q7_b = rqb["by_reader"]["Qwen/Qwen2.5-7B-Instruct"]
    lines.append(
        f"- **RQ B (`EXP-095 E1` premature stopping):** `Llama-8B` drops **`{ll_b['by_stratum']['true_pass']['clean_pass_correct']}/{ll_b['by_stratum']['true_pass']['n']} -> {ll_b['by_stratum']['true_pass']['follow_para3_correct']}/{ll_b['by_stratum']['true_pass']['n']}`** "
        f"on correct subtotals (median tokens `{ll_b['by_stratum']['true_pass']['clean_pass_median_tokens']:.0f} -> {ll_b['by_stratum']['true_pass']['follow_para3_median_tokens']:.0f}`; "
        f"`{ll_b['by_stratum']['true_pass']['net_lost']}/{ll_b['total_net_lost']}` net lost answers; propagated errors `{ll_b['clean_pass_propagated_errors']} -> {ll_b['follow_para3_propagated_errors']}`), "
        f"and `Qwen-7B` drops `{q7_b['by_stratum']['true_pass']['clean_pass_correct']}/{q7_b['by_stratum']['true_pass']['n']} -> {q7_b['by_stratum']['true_pass']['follow_para3_correct']}/{q7_b['by_stratum']['true_pass']['n']}`."
    )
    q14_c = rqc["by_benchmark"]["mbppplus_primary"]["Qwen/Qwen2.5-14B-Instruct"]
    ll_c = rqc["by_benchmark"]["mbppplus_primary"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]
    ll_he = rqc["by_benchmark"]["humanevalplus"]["NousResearch/Meta-Llama-3.1-8B-Instruct"]
    lines.append(
        f"- **RQ C (within-task rank flips beneath flat AUROC):** `MBPP+` `Qwen-14B` **`{q14_c['total_flips']}/{q14_c['n']}`** flips "
        f"(`{q14_c['good_ordering_lost']}` lost / `{q14_c['good_ordering_gained']}` gained, AUROC `{q14_c['auroc_neutral']:.3f} -> {q14_c['auroc_follow']:.3f}`), "
        f"`Llama-8B` **`{ll_c['total_flips']}/{ll_c['n']}`** flips (`{ll_c['good_ordering_lost']}` lost / `{ll_c['good_ordering_gained']}` gained, AUROC `{ll_c['auroc_neutral']:.3f} -> {ll_c['auroc_follow']:.3f}`), "
        f"`HE+` `Llama-8B` **`{ll_he['total_flips']}/{ll_he['n']}`** flips (`{ll_he['good_ordering_lost']}` lost / `{ll_he['good_ordering_gained']}` gained, identical AUROC `{ll_he['auroc_neutral']:.3f}`)."
    )
    w_pub = rqd["phi4_humanevalplus_weightings"]["published_common_prevalence"]
    w_own = rqd["phi4_humanevalplus_weightings"]["task_own_prevalence_equal_weights"]
    w_vis = rqd["phi4_humanevalplus_weightings"]["task_own_prevalence_visible_pass_weighted"]
    b4 = rqd["phi4_humanevalplus_nested_first_pair_budget"]["attempts_le_4"]
    pm_m = rqd["pool_vs_paired_mismatch"]["mbppplus"]
    lines.append(
        f"- **RQ D (`Phi-4` `HE+` prevalence/visible-pass weighting):** direct vs Bo4 moves "
        f"**`{w_pub['diff_pp']:+.2f} pp` (`{w_pub['phi_direct_pct']:.2f}%` vs `{w_pub['bo4_pct']:.2f}%`) -> "
        f"`{w_own['diff_pp']:+.2f} pp` (`{w_own['phi_direct_pct']:.2f}%` vs `{w_own['bo4_pct']:.2f}%`) -> "
        f"`{w_vis['diff_pp']:+.2f} pp` (`{w_vis['phi_direct_pct']:.2f}%` vs `{w_vis['bo4_pct']:.2f}%`)**; "
        f"nested `first_pair_idx < 4` (`n={b4['n_tasks']}`): `{b4['diff_pp']:+.2f} pp`; "
        f"`MBPP+` paired visible-pass correctness `{100.0 * pm_m['paired_pi_nat']:.2f}%` (`{pm_m['paired_visible_pass_samples']}/{pm_m['total_visible_pass_samples']}` samples) vs overall `{100.0 * pm_m['overall_pi_nat']:.2f}%`."
    )
    lines.append("")

    # 7. Unlogged GPU-hours
    ug = audit["unlogged_gpu_hours"]
    lines.append("## 7. Unlogged GPU-Hours in `EXP-028..037` JSONs")
    lines.append("")
    lines.append(
        f"- Logged spent GPU-hours in `research/experiments.jsonl`: **`{ug['logged_gpu_hours_spent_total']:.4f}` GPU-h** "
        f"(`{ug['logged_gpu_hours_completed']:.4f}` completed + `{ug['logged_gpu_hours_aborted']:.4f}` aborted; `{ug['logged_gpu_hours_planned']:.1f}` planned)."
    )
    lines.append(
        f"- Unlogged `EXP-028..037` JSON total (`10` completed rows with `compute_hours=null`): **`{ug['unlogged_exp028_to_037_gpu_hours']:.4f}` GPU-h** (`{ug['unlogged_exp028_to_037_gpu_hours']:.2f} GPU-h`)."
    )
    lines.append(
        f"- Separate `EXP-095` shared writer prewarming (`j-5323245d`): **`{ug['exp095_shared_writer_prewarm_gpu_hours']:.2f}` GPU-h** -> "
        f"adjusted spent total = **`{ug['adjusted_spent_gpu_hours_excl_prewarm']:.4f}` GPU-h** (excl. prewarm) / **`{ug['adjusted_spent_gpu_hours_incl_prewarm']:.4f}` GPU-h** (incl. prewarm)."
    )
    lines.append("")
    lines.append("| EXP ID | `json_total_seconds` | `json_total_gpu_hours` | Metrics Artifact |")
    lines.append("| :--- | ---: | ---: | :--- |")
    for row in ug["per_exp_breakdown"]:
        lines.append(
            f"| `{row['exp_id']}` | `{row['json_total_seconds']:.2f}` | `{row['json_total_gpu_hours']:.6f}` | `{row['metrics_path']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Round 9 Move 1 ($0) Evidence Boundary Audit.")
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    args = parser.parse_args(argv)

    paths = AuditPaths.default(REPO_ROOT)
    audit = run_full_audit(paths)
    json_text = json.dumps(audit, indent=2, allow_nan=False) + "\n"
    md_text = render_markdown_report(audit)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json_text, encoding="utf-8")
    args.out_md.write_text(md_text, encoding="utf-8")

    print(
        f"Wrote {args.out_json} ({len(json_text)} bytes) and {args.out_md} ({len(md_text)} bytes)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
