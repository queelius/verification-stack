#!/usr/bin/env python3
"""EXP-093 (Track 2): Strictly Gated G0 Probe Hygiene -> Stage A ResNet-18 EuroSAT-D4 Map Pretext Gate (G1-G3) -> Conditional Stage B Full Suite (G4-G5).

Implements Opus 5.6's Round 6 Track 2 audit catches and sequential decision gates:

  G0 ($0 CPU, BEFORE ANY GPU):
    - Audits EXP-090's EuroSAT d=32 probe & CI confounds (seed-level t-CIs vs. tile-only CIs,
      retraction of PCA condition number as DE-033 mechanism).
    - Fits probes with train-only weighted standardization + SVD whitening and group-aware
      stratified K-fold CV regularization (Multinomial Logistic, Ridge, whitened kNN) plus
      a deterministic 128-tree Random Forest.
    - Verifies programmatically that:
        (a) arbitrary invertible feature rescalings (extreme diagonal kappa=1e6, Haar orthogonal,
            and general invertible PCA whitening) move linear/logistic accuracy by <= 0.5 pp, AND
        (b) RF reseeding across independent seeds moves accuracy by <= 0.5 pp.

  Stage A (`--stage stageA_gate`, <= $1.50 HF `a100-large`, 3 seeds {0, 1, 2}):
    - Pure-PyTorch `ResNet18D4` (3x3 s=1 stem, NO maxpool, exact D4-equivariant AvgPool2d(2)
      downsampling, GroupNorm throughout, channels 64->128->256->512, 16x16x512 map + 512-D GAP).
    - Dense pretext target on `blanchon/EuroSAT_MSI` TorchGeo spatial split (16,200/5,400/5,400,
      overlap=0): 16x16x4 NIR/SWIR maps [B08, B8A, B11, B12] = [7, 12, 10, 11] (cirrus B10=9
      excluded) + 16-D D4-invariant spectral summary via thin 1x1 conv map decoder + linear summary head.
    - Non-circular dense transfer eval (G2): freeze each trunk and refit an identical globally
      optimal 1x1 conv decoder (train-split CV-ridge fit, test-split eval) on HELD-OUT Sentinel-2
      red-edge bands [B05, B06, B07] = [4, 5, 6] ({4,5,6} disjoint from RGB [3,2,1] and NIR/SWIR
      [7,12,10,11]).
    - Evaluates `A_sync`, `B_inv`, `untrained` (plus `rgb_summary_12` and `+ rgb_summary_12`
      concatenations) with seed-level Student-t 95% CIs on:
        G1 (Competence): A_sync GAP bal-acc >= 76.7% AND A_sync - untrained >= +5.0 pp
        G2 (Dense Value): held-out B05-B07 refit R^2: A_sync - B_inv >= +0.10 (seed t-CI > +0.05)
        G3 (Problem Exists): land-cover GAP bal-acc: B_inv - A_sync >= +3.0 pp (seed t-CI > 0.0 pp)

  Stage B (`--stage stageB_full --stageA-gate-json ...`, <= $5.00 HF `a100-large`):
    - STRICTLY BLOCKED unless G0 + G1 + G2 + G3 ALL PASS in `--stageA-gate-json`!
    - 5 seeds {0..4}: map `A_sync`, `B_inv`, `joint_trunk` (simultaneous dense + invariant branch).
    - 3 seeds {0..2}: `vec32_A_sync`, `vec32_B_inv`, `A_mix_025`, `vicreg_d4`, `supervised_ceiling`.
    - 5 readouts on frozen `A_sync` trunk (5 seeds):
        (1) GAP (1x),
        (2) GAP + probe trained on all 8 D4 views (1x inference, group-CV by tile),
        (3) 8x D4 orbit mean (8x),
        (4) distilled small invariant head on frozen 16x16 map (~1.014x; unwhitened primary +
            1 explicit whitening ablation),
        (5) separate 1x ResNet18D4 student (2.00x total serving cost).
    - Gates:
        G4: Distilled small head (unwhitened) beats BOTH (1) GAP and (2) 8-view probe by >= +2.0 pp
            (seed t-CI > 0.0 pp on both).
        G5: Joint trunk is >= 2.0 pp worse on invariance (vs. B_inv) OR >= 0.05 R^2 worse on
            held-out B05-B07 dense transfer (vs. A_sync); else limit Thesis A to frozen trunks.

Supports `--stage {g0_probe_check,stageA_gate,stageB_full,all}`, `--stageA-gate-json`,
and `--mode {synthetic_smoke,real}`. Pure PyTorch + NumPy (no torchvision/scipy/sklearn).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
REPO_ROOT = PILOT_DIR.parent
for _p in (str(REPO_ROOT), str(PILOT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.exp084_nonlinear_sensor_reversal import seed_everything
from scripts.exp086_sensor_subspace_geometry import compute_phase_covariance_decomposition
from scripts.exp088_orbit_distill_sweep import weighted_r2
from scripts.exp090_whitening_eurosat_d4 import (
    D4_ORDER,
    DEFAULT_EUROSAT_CACHE_DIR,
    EUROSAT_CIRRUS_INDEX,
    EUROSAT_CLASS_NAMES,
    EUROSAT_HF_DATASET,
    EUROSAT_IMG_SIZE,
    EUROSAT_NUM_BANDS,
    EUROSAT_NUM_CLASSES,
    EUROSAT_RGB_INDICES,
    EUROSAT_SPATIAL_SPLIT_BASE_URL,
    EUROSAT_TARGET_INDICES,
    _apply_random_d4_batch,
    _class_balanced_weights,
    _fetch_spatial_split_stems,
    _validate_eurosat_disjoint_splits,
    apply_d4_numpy,
    apply_d4_torch,
    classify_multiclass,
    d4_orbit_mean_numpy,
    extract_d4_spectral_summary,
    fit_rf_probe as fit_rf_probe_exp090,
    verify_d4_group_axioms,
)

Float = NDArray[np.float64]
Int = NDArray[np.int64]

# ---------------------------------------------------------------------------
# Pinned Sentinel-2 Band Partition (Programmatically Disjoint)
# 0:B01, 1:B02(B), 2:B03(G), 3:B04(R), 4:B05(RE1), 5:B06(RE2), 6:B07(RE3),
# 7:B08(NIR), 8:B09, 9:B10(Cirrus), 10:B11(SWIR1), 11:B12(SWIR2), 12:B8A
# ---------------------------------------------------------------------------
EUROSAT_RED_EDGE_INDICES: tuple[int, int, int] = (4, 5, 6)
assert set(EUROSAT_RED_EDGE_INDICES).isdisjoint(set(EUROSAT_RGB_INDICES) | set(EUROSAT_TARGET_INDICES))
assert EUROSAT_CIRRUS_INDEX not in (
    set(EUROSAT_RGB_INDICES) | set(EUROSAT_TARGET_INDICES) | set(EUROSAT_RED_EDGE_INDICES)
)

D4_INVERSES: tuple[int, ...] = (0, 3, 2, 1, 4, 5, 6, 7)

DEFAULT_OUTPUT_G0 = PILOT_DIR / "results" / "exp093_g0_probe_check.json"
DEFAULT_OUTPUT_STAGEA = PILOT_DIR / "results" / "exp093_stageA_gate.json"
DEFAULT_OUTPUT_STAGEB = PILOT_DIR / "results" / "exp093_stageB_full.json"
DEFAULT_REPORT_STAGEA = PILOT_DIR / "runs" / "exp093_stageA_gate_report.md"
DEFAULT_REPORT_STAGEB = PILOT_DIR / "runs" / "exp093_stageB_full_report.md"
DEFAULT_EXP090_EUROSAT_JSON = PILOT_DIR / "results" / "exp090_eurosat_d4.json"

# Preregistered Gate Thresholds (FROZEN per research/prereg/EXP-093.md)
G0_MAX_RESCALE_DRIFT_PP: float = 0.5
G0_MAX_RF_RESEED_DRIFT_PP: float = 0.5
G1_MIN_ASYNC_BAL_ACC_PCT: float = 76.7  # rgb_summary_12 MLP (71.70%) + 5.0 pp
G1_MIN_ASYNC_OVER_UNTRAINED_PP: float = 5.0
G2_MIN_DENSE_R2_GAP: float = 0.10
G2_MIN_DENSE_R2_CI_LO: float = 0.05
G3_MIN_INV_GAP_PP: float = 3.0
G3_MIN_INV_CI_LO_PP: float = 0.0
G4_MIN_HEAD_GAIN_PP: float = 2.0
G4_MIN_HEAD_CI_LO_PP: float = 0.0
G5_MIN_JOINT_INV_DEFICIT_PP: float = 2.0
G5_MIN_JOINT_DENSE_DEFICIT_R2: float = 0.05

# CV regularization grids (log-spaced)
DEFAULT_RIDGE_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
DEFAULT_LOGREG_GRID: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
DEFAULT_DENSE_RIDGE_GRID: tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)


class StageChoice(str, Enum):
    G0_PROBE_CHECK = "g0_probe_check"
    STAGEA_GATE = "stageA_gate"
    STAGEB_FULL = "stageB_full"
    ALL = "all"


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class ProbeName(str, Enum):
    CV_LOGREG = "cv_logreg"
    CV_RIDGE = "cv_ridge"
    WHITENED_KNN = "whitened_knn"
    RF_HYGIENIC = "rf_hygienic"


PRIMARY_PROBE = ProbeName.CV_LOGREG
STAGEA_PROBES: tuple[ProbeName, ...] = (
    ProbeName.CV_LOGREG,
    ProbeName.CV_RIDGE,
    ProbeName.WHITENED_KNN,
    ProbeName.RF_HYGIENIC,
)


class StageAModelArm(str, Enum):
    A_SYNC = "A_sync"
    B_INV = "B_inv"
    UNTRAINED = "untrained"


class StageBModelArm(str, Enum):
    A_SYNC = "A_sync"
    B_INV = "B_inv"
    JOINT_TRUNK = "joint_trunk"
    VEC32_A_SYNC = "vec32_A_sync"
    VEC32_B_INV = "vec32_B_inv"
    A_MIX_025 = "A_mix_025"
    VICREG_D4 = "vicreg_d4"
    SUPERVISED_CEILING = "supervised_ceiling"


class FrozenASyncReadout(str, Enum):
    GAP_1X = "readout_1_gap_1x"
    GAP_8VIEW_PROBE_1X = "readout_2_gap_8view_probe_1x"
    ORBIT_MEAN_8X = "readout_3_orbit_mean_8x"
    DISTILLED_HEAD_UNWHITENED = "readout_4_distilled_head_unwhitened"
    DISTILLED_HEAD_WHITENED = "readout_4_ablation_distilled_head_whitened"
    SEPARATE_STUDENT_2X = "readout_5_separate_student_2x"


class StageAVerdict(str, Enum):
    PASS_PROCEED_TO_STAGEB = "PASS_PROCEED_TO_STAGEB"
    STOP_G0_PROBE_HYGIENE_FAILED = "STOP_G0_PROBE_HYGIENE_FAILED"
    STOP_G1_COMPETENCE_TOY_SETTING = "STOP_G1_COMPETENCE_TOY_SETTING"
    STOP_G2_THESIS_A_DEAD_DENSE_VALUE = "STOP_G2_THESIS_A_DEAD_DENSE_VALUE"
    STOP_G3_GAP_ALREADY_FIXES_IT = "STOP_G3_GAP_ALREADY_FIXES_IT"
    INVALID_INTEGRITY = "INVALID_INTEGRITY"


class StageBVerdict(str, Enum):
    BLOCKED_STAGEA_FAILED = "BLOCKED_STAGEA_FAILED"
    THESIS_A_FULL_CONFIRMED = "THESIS_A_FULL_CONFIRMED"
    THESIS_A_FROZEN_RELEASED_TRUNKS_ONLY = "THESIS_A_FROZEN_RELEASED_TRUNKS_ONLY"
    METHOD_CLAIM_DROPPED_G4_FAILED = "METHOD_CLAIM_DROPPED_G4_FAILED"


@dataclass(frozen=True)
class Exp093Config:
    stageA_seeds: tuple[int, ...] = (0, 1, 2)
    stageB_core_seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    stageB_aux_seeds: tuple[int, ...] = (0, 1, 2)
    base_channels: int = 64
    gn_groups: int = 8
    pretext_epochs: int = 25
    joint_epochs: int = 25
    vicreg_epochs: int = 25
    supervised_epochs: int = 30
    distill_head_epochs: int = 20
    distill_student_epochs: int = 25
    batch_size: int = 128
    lr: float = 1e-3
    distill_lr: float = 2e-3
    weight_decay: float = 1e-2
    summary_loss_weight: float = 0.25
    joint_inv_weight: float = 1.0
    cv_folds: int = 5
    knn_k: int = 15
    rf_n_trees: int = 300
    rf_max_depth: int = 7
    rf_min_samples_leaf: int = 4
    rf_n_thresholds: int = 15
    bootstrap_draws: int = 2000
    encode_batch_size: int = 256
    torch_threads: int = 4
    device: str = "auto"
    use_amp_bf16: bool = True


# ---------------------------------------------------------------------------
# Exact Pure-NumPy Student-t Quantile & Seed-Level t-CIs (Zero SciPy Dep)
# ---------------------------------------------------------------------------


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t_val: float, df: int) -> float:
    """Exact Student-t CDF for integer degrees of freedom df >= 1."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    x = df / (df + t_val * t_val)
    ib = _reg_inc_beta(0.5 * df, 0.5, x)
    return 1.0 - 0.5 * ib if t_val >= 0.0 else 0.5 * ib


def student_t_crit_95(df: int) -> float:
    """Exact two-sided 95% Student-t critical value t_{0.975, df} (pure Python/NumPy)."""
    if df < 1:
        raise ValueError(f"df must be >= 1, got {df}")
    if df == 1:
        return math.tan(math.pi * (0.975 - 0.5))
    if df == 2:
        # Exact closed form for df=2: CDF(t) = 0.5 + t / (2 sqrt(t^2 + 2))
        # Solving t / sqrt(t^2 + 2) = 0.95 -> t = 0.95 * sqrt(2 / (1 - 0.95^2))
        return 0.95 * math.sqrt(2.0 / (1.0 - 0.95 * 0.95))
    lo, hi = 1.95, 13.0
    target = 0.975
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
        if (hi - lo) < 1e-13:
            break
    return 0.5 * (lo + hi)


def seed_t_summary(values: list[float] | NDArray[np.floating[Any]], *, scale: float = 1.0) -> dict[str, Any]:
    """Compute mean, Bessel-corrected std (ddof=1), SE, and exact 95% Student-t CI across seeds."""
    arr = np.asarray(values, dtype=np.float64) * float(scale)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"seed_t_summary expects non-empty 1D array, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise FloatingPointError("Nonfinite seed values in seed_t_summary")
    n = int(arr.size)
    mean = float(arr.mean())
    if n == 1:
        return {
            "n_seeds": 1,
            "mean": mean,
            "std_ddof1": None,
            "se": None,
            "t_crit_95": None,
            "seed_t_ci95_low": None,
            "seed_t_ci95_high": None,
            "seed_values": [float(v) for v in arr],
        }
    std = float(arr.std(ddof=1))
    se = std / math.sqrt(float(n))
    t_crit = student_t_crit_95(n - 1)
    half = t_crit * se
    return {
        "n_seeds": n,
        "mean": mean,
        "std_ddof1": std,
        "se": se,
        "t_crit_95": float(t_crit),
        "seed_t_ci95_low": float(mean - half),
        "seed_t_ci95_high": float(mean + half),
        "seed_values": [float(v) for v in arr],
    }


def paired_seed_contrast(
    vals_hi: list[float] | NDArray[np.floating[Any]],
    vals_lo: list[float] | NDArray[np.floating[Any]],
    *,
    corr_hi_sn: Float | None = None,
    corr_lo_sn: Float | None = None,
    w_test_bal: Float | None = None,
    boot_idx: Int | None = None,
    as_pp: bool = True,
) -> dict[str, Any]:
    """Paired seed-level Student-t contrast (primary) + explicitly labeled tile bootstrap CI (secondary)."""
    a = np.asarray(vals_hi, dtype=np.float64)
    b = np.asarray(vals_lo, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Mismatched seed arrays: {a.shape} vs {b.shape}")
    diff = a - b
    scale = 100.0 if as_pp else 1.0
    summary = seed_t_summary(diff, scale=scale)
    out: dict[str, Any] = {
        "unit": "pp" if as_pp else "raw",
        **summary,
        "mean_raw": float(diff.mean()),
    }
    if corr_hi_sn is not None and corr_lo_sn is not None and w_test_bal is not None:
        flips = corr_hi_sn - corr_lo_sn
        rescues = float(((flips == 1.0).astype(np.float64) @ w_test_bal).mean())
        damage = float(((flips == -1.0).astype(np.float64) @ w_test_bal).mean())
        if abs((rescues - damage) - float(diff.mean())) > 1e-9:
            raise ValueError(
                f"Rescue-damage mismatch: rescues-damage={rescues - damage:.6f} vs mean={float(diff.mean()):.6f}"
            )
        out["rescues"] = rescues
        out["damage"] = damage
        out["added_correct_total"] = int((flips > 0).sum())
        out["lost_correct_total"] = int((flips < 0).sum())
        if boot_idx is not None:
            mean_flip_per_tile = flips.mean(axis=0)
            boot_w = w_test_bal[boot_idx]
            boot_vals = np.sum(mean_flip_per_tile[boot_idx] * boot_w, axis=1) / np.sum(boot_w, axis=1)
            lo, hi = np.quantile(boot_vals, (0.025, 0.975))
            out["tile_bootstrap_ci95_low"] = float(lo * scale)
            out["tile_bootstrap_ci95_high"] = float(hi * scale)
            out["tile_ci_note"] = "Tile-level bootstrap only (ignores seed variance); use seed_t_ci95 for inference."
    return out


# ---------------------------------------------------------------------------
# G0 Probe Hygiene Suite: Train-Only Whitening + Group-Aware CV + 128-Tree RF
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightedWhitener:
    """Train-only weighted coordinate standardization + exact SVD whitening.

    Guarantees affine invariance under:
      1. Extreme diagonal rescaling (kappa up to 1e12) via exact coordinate standardization;
      2. Arbitrary orthogonal rotations Q in O(d) and general invertible matrices A in GL(d)
         via weighted SVD whitening (mapping X A -> Z Q_orth for orthogonal Q_orth).
    """

    mean: Float          # (d,)
    inv_sd: Float        # (d,) zero for constant columns
    proj: Float          # (d, r) maps standardized features to whitened rank-r coordinates
    kept_rank: int
    input_dim: int

    @classmethod
    def fit(cls, x: Float, weights: Float, *, rcond: float = 1e-8) -> WeightedWhitener:
        x64 = np.asarray(x, dtype=np.float64)
        w = np.asarray(weights, dtype=np.float64)
        w = w / float(w.sum())
        if x64.ndim != 2 or x64.shape[0] != w.shape[0]:
            raise ValueError(f"Invalid shapes for WeightedWhitener: x={x64.shape}, w={w.shape}")
        if not np.isfinite(x64).all():
            raise FloatingPointError("Nonfinite features in WeightedWhitener.fit")

        mean = w @ x64
        xc = x64 - mean[None, :]
        var = w @ np.square(xc)
        sd = np.sqrt(np.maximum(var, 0.0))
        active = sd > 1e-12
        inv_sd = np.zeros_like(sd)
        inv_sd[active] = 1.0 / sd[active]

        if not active.any():
            raise ValueError("All features are constant in WeightedWhitener.fit")

        xs = xc * inv_sd[None, :]
        xw = xs * np.sqrt(w)[:, None]
        # Economy SVD of weighted standardized features: xw = U S Vt, cov = V S^2 Vt
        try:
            _, s, vt = np.linalg.svd(xw, full_matrices=False)
        except np.linalg.LinAlgError:
            gram = xw.T @ xw
            gram = 0.5 * (gram + gram.T)
            evals, evecs = np.linalg.eigh(gram)
            order = np.argsort(evals)[::-1]
            s = np.sqrt(np.maximum(evals[order], 0.0))
            vt = evecs[:, order].T
        s_max = float(s[0]) if s.size > 0 else 0.0
        if s_max <= 1e-15:
            raise ValueError("Degenerate rank-0 feature matrix in WeightedWhitener.fit")
        keep = s > (rcond * s_max)
        s_keep = s[keep]
        v_keep = vt[keep].T  # (d, r)
        proj = v_keep / s_keep[None, :]
        return cls(
            mean=mean,
            inv_sd=inv_sd,
            proj=proj,
            kept_rank=int(s_keep.size),
            input_dim=int(x64.shape[1]),
        )

    def transform(self, x: Float) -> Float:
        x64 = np.asarray(x, dtype=np.float64)
        xs = (x64 - self.mean[None, :]) * self.inv_sd[None, :]
        z = xs @ self.proj
        if not np.isfinite(z).all():
            raise FloatingPointError("Nonfinite features after WeightedWhitener.transform")
        return z


def make_stratified_group_folds(
    labels: Int,
    *,
    n_folds: int = 5,
    groups: Int | None = None,
) -> Int:
    """Deterministic stratified K-fold assignment, strictly keeping identical `groups` in the same fold."""
    y = np.asarray(labels, dtype=np.int64)
    n = len(y)
    if groups is None:
        fold_ids = np.empty(n, dtype=np.int64)
        for cls in np.unique(y):
            idx = np.flatnonzero(y == cls)
            for pos, i in enumerate(idx):
                fold_ids[i] = pos % n_folds
        return fold_ids

    g = np.asarray(groups, dtype=np.int64)
    if len(g) != n:
        raise ValueError(f"groups len {len(g)} != labels len {n}")
    uniq_g, first_idx = np.unique(g, return_index=True)
    g_labels = y[first_idx]
    g_to_fold: dict[int, int] = {}
    for cls in np.unique(g_labels):
        cls_groups = uniq_g[g_labels == cls]
        for pos, gid in enumerate(cls_groups):
            g_to_fold[int(gid)] = pos % n_folds
    return np.asarray([g_to_fold[int(gid)] for gid in g], dtype=np.int64)


def balanced_macro_accuracy(y_true: Int, y_pred: Int, *, n_classes: int) -> float:
    """Exact unweighted mean per-class recall (class-balanced macro-accuracy)."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    recalls: list[float] = []
    for c in range(n_classes):
        mask = y_t == c
        cnt = int(mask.sum())
        if cnt > 0:
            recalls.append(float((y_p[mask] == c).mean()))
    if not recalls:
        raise ValueError("No labeled examples in balanced_macro_accuracy")
    return float(np.mean(recalls))


def _solve_weighted_ridge_svd(
    z_tr: Float,
    y_tr: Int,
    w_tr: Float,
    z_ev: Float,
    *,
    n_classes: int,
    lambdas: tuple[float, ...],
) -> dict[float, Int]:
    """Solve weighted ridge on whitened features across ALL lambdas via one SVD."""
    w = w_tr / float(w_tr.sum())
    targets = np.eye(n_classes, dtype=np.float64)[y_tr]
    bias = w @ targets
    # z_tr is already weighted zero-mean from WeightedWhitener, re-center defensively.
    z_mu = w @ z_tr
    zc = z_tr - z_mu[None, :]
    z_ev_c = z_ev - z_mu[None, :]
    sqrt_w = np.sqrt(w)
    a = zc * sqrt_w[:, None]
    yc = (targets - bias[None, :]) * sqrt_w[:, None]
    if a.shape[0] >= a.shape[1]:
        # Whitened features have a.T @ a ~ I (degenerate singular values ~1.0), which can trigger
        # LAPACK dgesdd SVD nonconvergence; symmetric Gram eigendecomposition is exact, faster,
        # and well-conditioned on whitened features, with direct Cholesky/LU solve fallback.
        gram = a.T @ a
        gram = 0.5 * (gram + gram.T)
        rhs = a.T @ yc
        preds: dict[float, Int] = {}
        try:
            evals, vecs = np.linalg.eigh(gram)
            evals = np.maximum(evals, 0.0)
            vty = vecs.T @ rhs
            for lam in lambdas:
                beta = vecs @ (vty / (evals + float(lam))[:, None])
                scores = z_ev_c @ beta + bias[None, :]
                preds[float(lam)] = scores.argmax(axis=1).astype(np.int64)
            return preds
        except np.linalg.LinAlgError:
            eye = np.eye(gram.shape[0], dtype=np.float64)
            for lam in lambdas:
                beta = np.linalg.solve(gram + float(lam) * eye, rhs)
                scores = z_ev_c @ beta + bias[None, :]
                preds[float(lam)] = scores.argmax(axis=1).astype(np.int64)
            return preds

    try:
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        uty = u.T @ yc  # (r, C)
        v = vt.T
        s2 = s * s
        preds = {}
        for lam in lambdas:
            scale = s / (s2 + float(lam))
            beta = v @ (scale[:, None] * uty)
            scores = z_ev_c @ beta + bias[None, :]
            preds[float(lam)] = scores.argmax(axis=1).astype(np.int64)
        return preds
    except np.linalg.LinAlgError:
        gram = a.T @ a
        gram = 0.5 * (gram + gram.T)
        rhs = a.T @ yc
        eye = np.eye(gram.shape[0], dtype=np.float64)
        preds = {}
        for lam in lambdas:
            beta = np.linalg.solve(gram + float(lam) * eye, rhs)
            scores = z_ev_c @ beta + bias[None, :]
            preds[float(lam)] = scores.argmax(axis=1).astype(np.int64)
        return preds


def fit_cv_ridge_probe(
    x_fit: Float,
    y_fit: Int,
    w_fit: Float,
    x_eval: Float,
    *,
    n_classes: int,
    n_folds: int = 5,
    groups: Int | None = None,
    lambdas: tuple[float, ...] = DEFAULT_RIDGE_GRID,
) -> tuple[Int, dict[str, Any]]:
    """Train-only whitened Ridge probe with deterministic group-aware stratified K-fold CV."""
    fold_ids = make_stratified_group_folds(y_fit, n_folds=n_folds, groups=groups)
    cv_preds: dict[float, Int] = {float(l): np.empty(len(y_fit), dtype=np.int64) for l in lambdas}

    for k in range(n_folds):
        va_m = fold_ids == k
        tr_m = ~va_m
        wh = WeightedWhitener.fit(x_fit[tr_m], w_fit[tr_m])
        z_tr = wh.transform(x_fit[tr_m])
        z_va = wh.transform(x_fit[va_m])
        fold_out = _solve_weighted_ridge_svd(
            z_tr, y_fit[tr_m], w_fit[tr_m], z_va, n_classes=n_classes, lambdas=lambdas
        )
        for lam, pr in fold_out.items():
            cv_preds[lam][va_m] = pr

    cv_scores = {
        lam: balanced_macro_accuracy(y_fit, pr, n_classes=n_classes) for lam, pr in cv_preds.items()
    }
    best_lam = max(lambdas, key=lambda l: (cv_scores[float(l)], float(l)))

    wh_full = WeightedWhitener.fit(x_fit, w_fit)
    z_full = wh_full.transform(x_fit)
    z_eval = wh_full.transform(x_eval)
    eval_pred = _solve_weighted_ridge_svd(
        z_full, y_fit, w_fit, z_eval, n_classes=n_classes, lambdas=(float(best_lam),)
    )[float(best_lam)]
    return eval_pred, {
        "best_lambda": float(best_lam),
        "best_cv_bal_acc": float(cv_scores[float(best_lam)]),
        "kept_rank": wh_full.kept_rank,
        "cv_scores": {str(k): float(v) for k, v in cv_scores.items()},
    }


def _solve_weighted_logreg_path(
    z_tr: Float,
    y_tr: Int,
    w_tr: Float,
    z_ev: Float,
    *,
    n_classes: int,
    lambdas_desc: tuple[float, ...],
) -> dict[float, Int]:
    """Exact convex float64 L-BFGS multinomial logistic regression along descending L2 path.

    Starts from rotationally invariant (W=0, b=log(class_prior)) so every L-BFGS step is
    orthogonally equivariant to float64 precision (< 1e-11), guaranteeing ~0.00 pp drift
    under any invertible linear transformation A in GL(d).
    """
    w = w_tr / float(w_tr.sum())
    r = z_tr.shape[1]
    z_t = torch.from_numpy(np.ascontiguousarray(z_tr, dtype=np.float64))
    y_t = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.int64))
    w_t = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64))
    z_ev_t = torch.from_numpy(np.ascontiguousarray(z_ev, dtype=np.float64))

    priors = np.bincount(y_tr, weights=w, minlength=n_classes)
    priors = np.maximum(priors, 1e-12)
    b_init = np.log(priors / float(priors.sum()))

    weight = torch.zeros((r, n_classes), dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(b_init, dtype=torch.float64, requires_grad=True)

    preds: dict[float, Int] = {}
    for lam in lambdas_desc:
        lam_f = float(lam)
        opt = torch.optim.LBFGS(
            [weight, bias],
            lr=1.0,
            max_iter=80,
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            history_size=20,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            opt.zero_grad()
            logits = z_t @ weight + bias
            log_probs = F.log_softmax(logits, dim=1)
            nll = -(w_t * log_probs[torch.arange(len(y_t)), y_t]).sum()
            reg = 0.5 * lam_f * (weight * weight).sum()
            loss = nll + reg
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            ev_logits = (z_ev_t @ weight + bias).numpy()
            if not np.isfinite(ev_logits).all():
                raise FloatingPointError(f"Nonfinite logits in logreg at lam={lam_f}")
            preds[lam_f] = ev_logits.argmax(axis=1).astype(np.int64)
    return preds


def fit_cv_logreg_probe(
    x_fit: Float,
    y_fit: Int,
    w_fit: Float,
    x_eval: Float,
    *,
    n_classes: int,
    n_folds: int = 5,
    groups: Int | None = None,
    lambdas: tuple[float, ...] = DEFAULT_LOGREG_GRID,
) -> tuple[Int, dict[str, Any]]:
    """Train-only whitened Multinomial Logistic probe with deterministic group-aware K-fold CV."""
    lambdas_desc = tuple(sorted((float(l) for l in lambdas), reverse=True))
    fold_ids = make_stratified_group_folds(y_fit, n_folds=n_folds, groups=groups)
    cv_preds: dict[float, Int] = {lam: np.empty(len(y_fit), dtype=np.int64) for lam in lambdas_desc}

    for k in range(n_folds):
        va_m = fold_ids == k
        tr_m = ~va_m
        wh = WeightedWhitener.fit(x_fit[tr_m], w_fit[tr_m])
        z_tr = wh.transform(x_fit[tr_m])
        z_va = wh.transform(x_fit[va_m])
        fold_out = _solve_weighted_logreg_path(
            z_tr, y_fit[tr_m], w_fit[tr_m], z_va, n_classes=n_classes, lambdas_desc=lambdas_desc
        )
        for lam, pr in fold_out.items():
            cv_preds[lam][va_m] = pr

    cv_scores = {
        lam: balanced_macro_accuracy(y_fit, pr, n_classes=n_classes) for lam, pr in cv_preds.items()
    }
    best_lam = max(lambdas_desc, key=lambda l: (cv_scores[l], l))

    wh_full = WeightedWhitener.fit(x_fit, w_fit)
    z_full = wh_full.transform(x_fit)
    z_eval = wh_full.transform(x_eval)
    eval_pred = _solve_weighted_logreg_path(
        z_full, y_fit, w_fit, z_eval, n_classes=n_classes, lambdas_desc=(float(best_lam),)
    )[float(best_lam)]
    return eval_pred, {
        "best_lambda": float(best_lam),
        "best_cv_bal_acc": float(cv_scores[float(best_lam)]),
        "kept_rank": wh_full.kept_rank,
        "cv_scores": {str(k): float(v) for k, v in cv_scores.items()},
    }


def fit_whitened_knn_probe(
    x_fit: Float,
    y_fit: Int,
    w_fit: Float,
    x_eval: Float,
    *,
    n_classes: int,
    k: int = 15,
    chunk_size: int = 512,
) -> tuple[Int, dict[str, Any]]:
    """Train-only whitened L2 (Mahalanobis) distance-weighted kNN probe (affine-invariant)."""
    wh = WeightedWhitener.fit(x_fit, w_fit)
    z_fit = wh.transform(x_fit)
    z_ev = wh.transform(x_eval)
    k_eff = min(k, len(z_fit))
    w_norm = w_fit / float(w_fit.sum())

    fit_sq = np.sum(z_fit * z_fit, axis=1)  # (N_fit,)
    preds = np.empty(len(z_ev), dtype=np.int64)
    for start in range(0, len(z_ev), chunk_size):
        end = min(len(z_ev), start + chunk_size)
        zb = z_ev[start:end]
        ev_sq = np.sum(zb * zb, axis=1, keepdims=True)
        d2 = np.maximum(ev_sq + fit_sq[None, :] - 2.0 * (zb @ z_fit.T), 0.0)
        nn_idx = np.argpartition(d2, kth=k_eff - 1, axis=1)[:, :k_eff]
        nn_d = np.sqrt(np.take_along_axis(d2, nn_idx, axis=1)) + 1e-6
        nn_w = w_norm[nn_idx] / nn_d
        nn_y = y_fit[nn_idx]
        votes = np.zeros((end - start, n_classes), dtype=np.float64)
        for j in range(k_eff):
            np.add.at(votes, (np.arange(end - start), nn_y[:, j]), nn_w[:, j])
        preds[start:end] = votes.argmax(axis=1)
    return preds, {"k": int(k_eff), "kept_rank": wh.kept_rank}


@dataclass
class _BinnedTreeNode:
    is_leaf: bool
    probs: Float
    feature: int = -1
    bin_thr: int = 0
    left: _BinnedTreeNode | None = None
    right: _BinnedTreeNode | None = None


def _quantile_bin_features(
    x_fit: Float,
    x_eval: Float,
    *,
    n_bins: int = 24,
) -> tuple[NDArray[np.int16], NDArray[np.int16]]:
    """Quantile-bin each coordinate on x_fit ONLY (monotone / positive diagonal-scale invariant)."""
    n_fit, d = x_fit.shape
    n_eval = x_eval.shape[0]
    b_fit = np.zeros((n_fit, d), dtype=np.int16)
    b_eval = np.zeros((n_eval, d), dtype=np.int16)
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    for f in range(d):
        col = x_fit[:, f]
        if float(col.max() - col.min()) <= 1e-12 * max(1.0, abs(float(col.max()))):
            continue
        edges = np.unique(np.quantile(col, qs))
        if edges.size == 0:
            continue
        b_fit[:, f] = np.searchsorted(edges, col, side="right").astype(np.int16)
        b_eval[:, f] = np.searchsorted(edges, x_eval[:, f], side="right").astype(np.int16)
    return b_fit, b_eval


def _build_binned_cart_tree(
    b_x: NDArray[np.int16],
    y_int: Int,
    w_vec: Float,
    *,
    n_classes: int,
    n_bins: int,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
    max_features: int,
    rng: np.random.Generator,
) -> _BinnedTreeNode:
    n_samples, n_feats = b_x.shape
    class_w = np.bincount(y_int, weights=w_vec, minlength=n_classes)
    total_w = float(class_w.sum())
    probs = class_w / total_w if total_w > 0.0 else np.full(n_classes, 1.0 / n_classes)

    if (
        depth >= max_depth
        or n_samples < 2 * min_samples_leaf
        or total_w <= 1e-15
        or int((class_w > 1e-15).sum()) <= 1
    ):
        return _BinnedTreeNode(is_leaf=True, probs=probs)

    parent_gini = 1.0 - float(np.sum(np.square(probs)))
    if parent_gini <= 1e-12:
        return _BinnedTreeNode(is_leaf=True, probs=probs)

    feat_idx = rng.choice(n_feats, size=min(max_features, n_feats), replace=False)
    best_gain = 1e-12
    best_feat = -1
    best_thr = 0
    bc_len = n_bins * n_classes

    for f in feat_idx:
        bins = b_x[:, f]
        b_max = int(bins.max())
        b_min = int(bins.min())
        if b_max <= b_min:
            continue
        hist_c = np.bincount(bins, minlength=n_bins)
        cum_c = np.cumsum(hist_c[:-1])
        valid_c = (cum_c >= min_samples_leaf) & ((n_samples - cum_c) >= min_samples_leaf)
        if not valid_c.any():
            continue
        hist_w = np.bincount(bins.astype(np.int64) * n_classes + y_int, weights=w_vec, minlength=bc_len).reshape(n_bins, n_classes)
        lw = np.cumsum(hist_w[:-1], axis=0)[valid_c]
        rw = class_w[None, :] - lw
        lw_sum = lw.sum(axis=1)
        rw_sum = total_w - lw_sum
        ok = (lw_sum > 1e-15) & (rw_sum > 1e-15)
        if not ok.any():
            continue
        cand_bins = np.flatnonzero(valid_c)[ok]
        lw = lw[ok]
        rw = rw[ok]
        lw_sum = lw_sum[ok]
        rw_sum = rw_sum[ok]
        g_left = 1.0 - np.sum(np.square(lw / lw_sum[:, None]), axis=1)
        g_right = 1.0 - np.sum(np.square(rw / rw_sum[:, None]), axis=1)
        gains = parent_gini - (lw_sum * g_left + rw_sum * g_right) / total_w
        k_best = int(np.argmax(gains))
        g_best = float(gains[k_best])
        if g_best > best_gain:
            best_gain = g_best
            best_feat = int(f)
            best_thr = int(cand_bins[k_best])

    if best_feat < 0:
        return _BinnedTreeNode(is_leaf=True, probs=probs)

    left_mask = b_x[:, best_feat] <= best_thr
    n_left = int(left_mask.sum())
    if n_left < min_samples_leaf or (n_samples - n_left) < min_samples_leaf:
        return _BinnedTreeNode(is_leaf=True, probs=probs)
    right_mask = ~left_mask
    return _BinnedTreeNode(
        is_leaf=False,
        probs=probs,
        feature=best_feat,
        bin_thr=best_thr,
        left=_build_binned_cart_tree(
            b_x[left_mask], y_int[left_mask], w_vec[left_mask],
            n_classes=n_classes, n_bins=n_bins, depth=depth + 1, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features, rng=rng,
        ),
        right=_build_binned_cart_tree(
            b_x[right_mask], y_int[right_mask], w_vec[right_mask],
            n_classes=n_classes, n_bins=n_bins, depth=depth + 1, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features, rng=rng,
        ),
    )


def _predict_binned_tree_probs(node: _BinnedTreeNode, b_x: NDArray[np.int16], n_classes: int) -> Float:
    out = np.empty((len(b_x), n_classes), dtype=np.float64)

    def _fill(nd: _BinnedTreeNode, idx: Int) -> None:
        if idx.size == 0:
            return
        if nd.is_leaf or nd.left is None or nd.right is None:
            out[idx] = nd.probs
            return
        go_left = b_x[idx, nd.feature] <= nd.bin_thr
        _fill(nd.left, idx[go_left])
        _fill(nd.right, idx[~go_left])

    _fill(node, np.arange(len(b_x), dtype=np.int64))
    return out


def fit_rf_probe_hygienic(
    x_fit: Float,
    y_fit: Int,
    w_fit: Float,
    x_eval: Float,
    *,
    n_classes: int,
    seed: int,
    n_trees: int = 200,
    max_depth: int = 7,
    min_samples_leaf: int = 4,
    n_thresholds: int = 15,
    whiten: bool = True,
) -> Int:
    """Fast deterministic train-whitened histogram-binned pure-NumPy RF (200 trees, G0 <= 0.5 pp drift)."""
    x_f = np.asarray(x_fit, dtype=np.float64)
    x_e = np.asarray(x_eval, dtype=np.float64)
    y_f = np.asarray(y_fit, dtype=np.int64)
    w_f = np.asarray(w_fit, dtype=np.float64)
    w_f = w_f / float(w_f.sum())
    if whiten:
        wh = WeightedWhitener.fit(x_f, w_f)
        x_f = wh.transform(x_f)
        x_e = wh.transform(x_e)
    n_bins = max(4, int(n_thresholds) + 1)
    b_fit, b_eval = _quantile_bin_features(x_f, x_e, n_bins=n_bins)

    n_sup, d = b_fit.shape
    max_features = max(2, min(d, int(round(math.sqrt(d)))))
    rng = np.random.default_rng(seed)

    prob_sum = np.zeros((len(b_eval), n_classes), dtype=np.float64)
    for _ in range(n_trees):
        boot = rng.integers(0, n_sup, size=n_sup)
        tree = _build_binned_cart_tree(
            b_fit[boot], y_f[boot], w_f[boot],
            n_classes=n_classes, n_bins=n_bins, depth=0, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features, rng=rng,
        )
        prob_sum += _predict_binned_tree_probs(tree, b_eval, n_classes)
    if not np.isfinite(prob_sum).all():
        raise FloatingPointError("Nonfinite probabilities in fit_rf_probe_hygienic")
    return prob_sum.argmax(axis=1).astype(np.int64)


def evaluate_all_probes(
    x_fit: Float,
    y_fit: Int,
    w_fit: Float,
    x_eval: Float,
    y_eval: Int,
    w_eval_bal: Float,
    *,
    n_classes: int,
    probe_seed: int,
    cfg: Exp093Config,
    groups: Int | None = None,
    include_rf: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run G0-hygienic probe suite on frozen features with exact balanced/micro accuracy."""
    out: dict[str, dict[str, Any]] = {}

    pr_lr, meta_lr = fit_cv_logreg_probe(
        x_fit, y_fit, w_fit, x_eval,
        n_classes=n_classes, n_folds=cfg.cv_folds, groups=groups,
    )
    corr_lr = (pr_lr == y_eval).astype(np.float64)
    out[ProbeName.CV_LOGREG.value] = {
        "balanced_accuracy": float(corr_lr @ w_eval_bal),
        "balanced_accuracy_pct": float((corr_lr @ w_eval_bal) * 100.0),
        "micro_accuracy": float(corr_lr.mean()),
        "micro_accuracy_pct": float(corr_lr.mean() * 100.0),
        "correct_vec": corr_lr,
        "meta": meta_lr,
    }

    pr_ri, meta_ri = fit_cv_ridge_probe(
        x_fit, y_fit, w_fit, x_eval,
        n_classes=n_classes, n_folds=cfg.cv_folds, groups=groups,
    )
    corr_ri = (pr_ri == y_eval).astype(np.float64)
    out[ProbeName.CV_RIDGE.value] = {
        "balanced_accuracy": float(corr_ri @ w_eval_bal),
        "balanced_accuracy_pct": float((corr_ri @ w_eval_bal) * 100.0),
        "micro_accuracy": float(corr_ri.mean()),
        "micro_accuracy_pct": float(corr_ri.mean() * 100.0),
        "correct_vec": corr_ri,
        "meta": meta_ri,
    }

    pr_knn, meta_knn = fit_whitened_knn_probe(
        x_fit, y_fit, w_fit, x_eval, n_classes=n_classes, k=cfg.knn_k
    )
    corr_knn = (pr_knn == y_eval).astype(np.float64)
    out[ProbeName.WHITENED_KNN.value] = {
        "balanced_accuracy": float(corr_knn @ w_eval_bal),
        "balanced_accuracy_pct": float((corr_knn @ w_eval_bal) * 100.0),
        "micro_accuracy": float(corr_knn.mean()),
        "micro_accuracy_pct": float(corr_knn.mean() * 100.0),
        "correct_vec": corr_knn,
        "meta": meta_knn,
    }

    if include_rf:
        pr_rf = fit_rf_probe_hygienic(
            x_fit, y_fit, w_fit, x_eval,
            n_classes=n_classes,
            seed=probe_seed + 777,
            n_trees=cfg.rf_n_trees,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            n_thresholds=cfg.rf_n_thresholds,
        )
        corr_rf = (pr_rf == y_eval).astype(np.float64)
        out[ProbeName.RF_HYGIENIC.value] = {
            "balanced_accuracy": float(corr_rf @ w_eval_bal),
            "balanced_accuracy_pct": float((corr_rf @ w_eval_bal) * 100.0),
            "micro_accuracy": float(corr_rf.mean()),
            "micro_accuracy_pct": float(corr_rf.mean() * 100.0),
            "correct_vec": corr_rf,
            "meta": {"n_trees": cfg.rf_n_trees, "max_depth": cfg.rf_max_depth},
        }
    return out


# ---------------------------------------------------------------------------
# Pure-PyTorch ResNet18-D4 (Exact AvgPool2d(2) + GroupNorm, 16x16 Map + 512 GAP)
# ---------------------------------------------------------------------------


class BasicBlockD4(nn.Module):
    """ResNet-18 BasicBlock with exact D4-equivariant AvgPool2d(2) downsampling & GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, *, downsample: bool = False, gn_groups: int = 8) -> None:
        super().__init__()
        self.downsample = downsample
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2) if downsample else nn.Identity()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(min(gn_groups, out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(gn_groups, out_ch), out_ch)

        if downsample or in_ch != out_ch:
            sc_layers: list[nn.Module] = []
            if downsample:
                sc_layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            if in_ch != out_ch:
                sc_layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False))
                sc_layers.append(nn.GroupNorm(min(gn_groups, out_ch), out_ch))
            self.shortcut: nn.Module = nn.Sequential(*sc_layers)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool(x)
        h = F.relu(self.gn1(self.conv1(h)), inplace=True)
        h = self.gn2(self.conv2(h))
        return F.relu(h + self.shortcut(x), inplace=True)


class ResNet18D4Trunk(nn.Module):
    """Pure-PyTorch ResNet-18 trunk for 64x64 EuroSAT-D4 (no torchvision, zero BatchNorm).

    Spatial progression on 64x64 input:
      - stem:   3x3 s=1 pad=1, NO maxpool -> (C, 64, 64)
      - layer1: 2 blocks, C -> C          -> (C, 64, 64)
      - layer2: 2 blocks, C -> 2C (AvgPool2d) -> (2C, 32, 32)
      - layer3: 2 blocks, 2C -> 4C (AvgPool2d) -> (4C, 16, 16)
      - layer4: 2 blocks, 4C -> 8C (stride=1)  -> (8C, 16, 16)
    With default base_channels=64: exact 64->128->256->512 ResNet-18 progression (11,173,952 params),
    yielding a 16x16x512 spatial feature map and 512-D GAP from the exact same trunk tensor.
    """

    def __init__(self, in_ch: int = 3, base_channels: int = 64, gn_groups: int = 8) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        self.base_channels = base_channels
        self.out_channels = c4
        self.gn_groups = gn_groups

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(min(gn_groups, c1), c1),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(
            BasicBlockD4(c1, c1, downsample=False, gn_groups=gn_groups),
            BasicBlockD4(c1, c1, downsample=False, gn_groups=gn_groups),
        )
        self.layer2 = nn.Sequential(
            BasicBlockD4(c1, c2, downsample=True, gn_groups=gn_groups),
            BasicBlockD4(c2, c2, downsample=False, gn_groups=gn_groups),
        )
        self.layer3 = nn.Sequential(
            BasicBlockD4(c2, c3, downsample=True, gn_groups=gn_groups),
            BasicBlockD4(c3, c3, downsample=False, gn_groups=gn_groups),
        )
        self.layer4 = nn.Sequential(
            BasicBlockD4(c3, c4, downsample=False, gn_groups=gn_groups),
            BasicBlockD4(c4, c4, downsample=False, gn_groups=gn_groups),
        )

    def forward_map(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        return self.layer4(h)

    def forward_gap(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_map(x).mean(dim=(-2, -1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.forward_map(x)
        gap = fmap.mean(dim=(-2, -1))
        return fmap, gap


class ResNet18D4MapPretext(nn.Module):
    """ResNet18D4 trunk + thin 1x1 conv map decoder (16x16x4) + linear summary decoder (16-D)."""

    def __init__(self, base_channels: int = 64, gn_groups: int = 8) -> None:
        super().__init__()
        self.trunk = ResNet18D4Trunk(in_ch=3, base_channels=base_channels, gn_groups=gn_groups)
        c_out = self.trunk.out_channels
        self.map_decoder = nn.Conv2d(c_out, 4, kernel_size=1, stride=1, bias=True)
        self.summary_decoder = nn.Linear(c_out, 16)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap, gap = self.trunk(x)
        return self.map_decoder(fmap), self.summary_decoder(gap)


class ResNet18D4Vec32Pretext(nn.Module):
    """32-D vector-bottleneck ablation testing whether a narrow bottleneck causes phase capture."""

    def __init__(self, map_size: int = 16, base_channels: int = 64, gn_groups: int = 8, bottleneck_dim: int = 32) -> None:
        super().__init__()
        self.trunk = ResNet18D4Trunk(in_ch=3, base_channels=base_channels, gn_groups=gn_groups)
        self.map_size = map_size
        self.bottleneck_dim = bottleneck_dim
        c_out = self.trunk.out_channels
        # Exact D4-equivariant spatial pooling to 4x4 before flattening into a 32-D vector.
        pool_k = max(1, map_size // 4)
        self.pre_pool = nn.AvgPool2d(kernel_size=pool_k, stride=pool_k)
        grid = map_size // pool_k
        self.bottleneck = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_out * grid * grid, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, bottleneck_dim),
        )
        self.map_decoder = nn.Linear(bottleneck_dim, 4 * map_size * map_size)
        self.summary_decoder = nn.Linear(bottleneck_dim, 16)

    def encode_vec(self, x: torch.Tensor) -> torch.Tensor:
        fmap = self.trunk.forward_map(x)
        return self.bottleneck(self.pre_pool(fmap))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_vec(x)
        pred_map = self.map_decoder(z).view(-1, 4, self.map_size, self.map_size)
        pred_sum = self.summary_decoder(z)
        return pred_map, pred_sum


class SmallInvariantHead(nn.Module):
    """Compact post-hoc invariant adapter on frozen 16x16x512 trunk map (~1.014x total FLOPs)."""

    def __init__(self, in_ch: int = 512, hidden_ch: int = 128, out_dim: int = 512, gn_groups: int = 8) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.hidden_ch = hidden_ch
        self.out_dim = out_dim
        self.conv1 = nn.Conv2d(in_ch, hidden_ch, kernel_size=1, stride=1, bias=False)
        self.gn1 = nn.GroupNorm(min(gn_groups, hidden_ch), hidden_ch)
        self.conv2 = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(min(gn_groups, hidden_ch), hidden_ch)
        self.proj = nn.Linear(hidden_ch, out_dim)

    def forward(self, fmap: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gn1(self.conv1(fmap)), inplace=True)
        h = F.relu(self.gn2(self.conv2(h)), inplace=True)
        return self.proj(h.mean(dim=(-2, -1)))


class ResNet18D4JointTrunk(nn.Module):
    """Single ResNet18D4 trunk trained jointly with a dense 1x1 map head + invariant branch (G5)."""

    def __init__(self, base_channels: int = 64, gn_groups: int = 8) -> None:
        super().__init__()
        self.trunk = ResNet18D4Trunk(in_ch=3, base_channels=base_channels, gn_groups=gn_groups)
        c_out = self.trunk.out_channels
        self.map_decoder = nn.Conv2d(c_out, 4, kernel_size=1, stride=1, bias=True)
        self.summary_decoder = nn.Linear(c_out, 16)
        self.inv_head = SmallInvariantHead(
            in_ch=c_out, hidden_ch=max(32, c_out // 4), out_dim=c_out, gn_groups=gn_groups
        )
        self.inv_summary_decoder = nn.Linear(c_out, 16)

    def forward_inv_embed(self, x: torch.Tensor) -> torch.Tensor:
        return self.inv_head(self.trunk.forward_map(x))


class VICRegD4Model(nn.Module):
    """ResNet18D4 trunk + 2-layer VICReg expander for D4-invariant SSL baseline."""

    def __init__(self, base_channels: int = 64, gn_groups: int = 8) -> None:
        super().__init__()
        self.trunk = ResNet18D4Trunk(in_ch=3, base_channels=base_channels, gn_groups=gn_groups)
        c_out = self.trunk.out_channels
        exp_dim = c_out * 2
        self.projector = nn.Sequential(
            nn.Linear(c_out, exp_dim),
            nn.LayerNorm(exp_dim),
            nn.ReLU(inplace=True),
            nn.Linear(exp_dim, exp_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gap = self.trunk.forward_gap(x)
        return gap, self.projector(gap)


def _symmetrize_d4_conv_weights(model: nn.Module) -> None:
    """Temporarily replace every 3x3 Conv2d kernel with its exact D4 orbit average (for unit verification)."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Conv2d) and m.weight.shape[-2] == m.weight.shape[-1] and m.weight.shape[-1] > 1:
                w = m.weight.data
                acc = torch.zeros_like(w)
                for g in range(D4_ORDER):
                    acc += apply_d4_torch(w, g)
                m.weight.data.copy_(acc / float(D4_ORDER))


def verify_resnet18_d4_equivariance(
    *,
    base_channels: int = 64,
    img_size: int = 64,
    gn_groups: int = 8,
    seed: int = 9300,
) -> dict[str, Any]:
    """Verify exact D4 architectural grid equivariance (< 1e-4) & general-weight orbit equivariance/invariance.

    Checks two complementary properties:
      1. Architectural zero-seam check: with D4-symmetrized 3x3 kernels, ResNet18D4's 16x16 map
         satisfies exact D4 equivariance ||F(T_g x) - T_g F(x)||_max < 1e-4 and exact GAP
         D4 invariance ||GAP(F(T_g x)) - GAP(F(x))||_max < 1e-4 (which standard stride-2 ResNet-18 FAILS).
      2. General unconstrained weights check: 8x orbit-symmetrized map (1/8) sum_g T_{g^-1} F(T_g x)
         is exact D4-equivariant (< 1e-4) and 8x orbit-averaged GAP is exact D4-invariant (< 1e-4),
         while single-pass GAP retains non-zero D4 phase variance so G3 is a genuine empirical test.
    """
    seed_everything(seed)
    x = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    # 1. General unconstrained weights: orbit equivariance & orbit GAP invariance + non-zero single-pass phase.
    trunk_gen = ResNet18D4Trunk(in_ch=3, base_channels=base_channels, gn_groups=gn_groups)
    trunk_gen.eval()
    with torch.no_grad():
        def orbit_sym_map_and_gap(inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            fmaps_unrot: list[torch.Tensor] = []
            gaps: list[torch.Tensor] = []
            for g in range(D4_ORDER):
                fg = trunk_gen.forward_map(apply_d4_torch(inp, g))
                fmaps_unrot.append(apply_d4_torch(fg, D4_INVERSES[g]))
                gaps.append(fg.mean(dim=(-2, -1)))
            sym_map = torch.stack(fmaps_unrot, dim=0).mean(dim=0)
            orb_gaps = torch.stack(gaps, dim=1)  # (B, 8, C)
            return sym_map, orb_gaps.mean(dim=1), orb_gaps

        sym_map_0, orb_gap_0, single_orb_t = orbit_sym_map_and_gap(x)
        max_orb_map_err = 0.0
        max_orb_gap_err = 0.0
        # Verify on D4 generators {1 (rot90), 4 (flip), 5 (flip+rot90)} which generate all of D4.
        for h in (1, 4, 5):
            xh = apply_d4_torch(x, h)
            sm_h, og_h, _ = orbit_sym_map_and_gap(xh)
            max_orb_map_err = max(max_orb_map_err, float((sm_h - apply_d4_torch(sym_map_0, h)).abs().max().item()))
            max_orb_gap_err = max(max_orb_gap_err, float((og_h - orb_gap_0).abs().max().item()))

        single_orb = single_orb_t.numpy().astype(np.float64)
        # Compute phase variance over 2 random images using the exact single-pass GAP across D4.
        x2 = torch.randn(2, 3, img_size, img_size, dtype=torch.float32)
        orb_2 = torch.stack([trunk_gen.forward_gap(apply_d4_torch(x2, g)) for g in range(D4_ORDER)], dim=1).numpy().astype(np.float64)
        unconstrained_gap_phase_var = float(compute_phase_covariance_decomposition(orb_2).phase_var_frac)

    # 2. Symmetrized-kernel architectural grid equivariance/invariance (proves zero stride-parity seam).
    trunk_sym = ResNet18D4Trunk(in_ch=3, base_channels=base_channels, gn_groups=gn_groups)
    trunk_sym.load_state_dict(trunk_gen.state_dict())
    _symmetrize_d4_conv_weights(trunk_sym)
    trunk_sym.eval()
    with torch.no_grad():
        fmap_0, gap_0 = trunk_sym(x)
        max_arch_map_err = 0.0
        max_arch_gap_err = 0.0
        for g in range(D4_ORDER):
            fmap_g, gap_g = trunk_sym(apply_d4_torch(x, g))
            max_arch_map_err = max(max_arch_map_err, float((fmap_g - apply_d4_torch(fmap_0, g)).abs().max().item()))
            max_arch_gap_err = max(max_arch_gap_err, float((gap_g - gap_0).abs().max().item()))

    return {
        "base_channels": base_channels,
        "img_size": img_size,
        "map_shape": list(fmap_0.shape[1:]),
        "gap_dim": int(gap_0.shape[-1]),
        "trunk_params": int(sum(p.numel() for p in trunk_gen.parameters())),
        "max_arch_map_equivariance_err": max_arch_map_err,
        "max_arch_gap_invariance_err": max_arch_gap_err,
        "max_orbit_map_equivariance_err": max_orb_map_err,
        "max_orbit_gap_invariance_err": max_orb_gap_err,
        "unconstrained_single_pass_gap_phase_var_frac": unconstrained_gap_phase_var,
        "passed_lt_1e4": bool(
            max_arch_map_err < 1e-4
            and max_arch_gap_err < 1e-4
            and max_orb_map_err < 1e-4
            and max_orb_gap_err < 1e-4
        ),
    }


def _resnet18_d4_trunk_macs(img_size: int = 64, base_channels: int = 64) -> int:
    c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
    h1, h2, h3, h4 = img_size, img_size // 2, img_size // 4, img_size // 4

    def block_macs(in_ch: int, out_ch: int, h_out: int, downsample: bool) -> int:
        # pool -> conv1 (3x3) -> conv2 (3x3) + optional 1x1 shortcut at h_out
        m = in_ch * out_ch * 9 * h_out * h_out + out_ch * out_ch * 9 * h_out * h_out
        if in_ch != out_ch:
            m += in_ch * out_ch * h_out * h_out
        return m

    macs = 3 * c1 * 9 * h1 * h1  # stem
    macs += block_macs(c1, c1, h1, False) + block_macs(c1, c1, h1, False)
    macs += block_macs(c1, c2, h2, True) + block_macs(c2, c2, h2, False)
    macs += block_macs(c2, c3, h3, True) + block_macs(c3, c3, h3, False)
    macs += block_macs(c3, c4, h4, False) + block_macs(c4, c4, h4, False)
    return macs


def describe_exp093_costs(img_size: int = 64, base_channels: int = 64, gn_groups: int = 8) -> dict[str, Any]:
    """Exact total parameters and serving FLOPs (dense + invariant tasks) for every EXP-093 readout."""
    trunk = ResNet18D4Trunk(in_ch=3, base_channels=base_channels, gn_groups=gn_groups)
    c4 = trunk.out_channels
    head = SmallInvariantHead(in_ch=c4, hidden_ch=max(32, c4 // 4), out_dim=c4, gn_groups=gn_groups)
    map_h = img_size // 4

    trunk_params = int(sum(p.numel() for p in trunk.parameters()))
    head_params = int(sum(p.numel() for p in head.parameters()))
    dense_dec_params = c4 * 3 + 3  # 1x1 conv for B05-B07
    probe_params = c4 * EUROSAT_NUM_CLASSES + EUROSAT_NUM_CLASSES

    trunk_flops = 2 * _resnet18_d4_trunk_macs(img_size=img_size, base_channels=base_channels)
    dense_dec_flops = 2 * (c4 * 3 * map_h * map_h)
    head_macs = (c4 * head.hidden_ch + head.hidden_ch * head.hidden_ch * 9) * map_h * map_h + head.hidden_ch * c4
    head_flops = 2 * head_macs
    base_1x_flops = trunk_flops + dense_dec_flops

    entries = [
        ("readout_1_gap_1x", trunk_params + dense_dec_params + probe_params, 1, trunk_flops + dense_dec_flops),
        ("readout_2_gap_8view_probe_1x", trunk_params + dense_dec_params + probe_params, 1, trunk_flops + dense_dec_flops),
        ("readout_3_orbit_mean_8x", trunk_params + dense_dec_params + probe_params, D4_ORDER, D4_ORDER * trunk_flops + dense_dec_flops),
        ("readout_4_distilled_head_unwhitened", trunk_params + head_params + dense_dec_params + probe_params, 1, trunk_flops + head_flops + dense_dec_flops),
        ("readout_4_ablation_distilled_head_whitened", trunk_params + head_params + dense_dec_params + probe_params, 1, trunk_flops + head_flops + dense_dec_flops),
        ("readout_5_separate_student_2x", 2 * trunk_params + dense_dec_params + probe_params, 2, 2 * trunk_flops + dense_dec_flops),
        ("joint_trunk_both_tasks", trunk_params + head_params + dense_dec_params + probe_params, 1, trunk_flops + head_flops + dense_dec_flops),
        ("two_separate_trunks_Async_plus_Binv", 2 * trunk_params + dense_dec_params + probe_params, 2, 2 * trunk_flops + dense_dec_flops),
    ]
    out: dict[str, Any] = {
        "trunk_params": trunk_params,
        "small_invariant_head_params": head_params,
        "trunk_flops_per_image": trunk_flops,
        "small_invariant_head_flops_per_image": head_flops,
        "readouts": {},
    }
    for name, params, passes, flops in entries:
        out["readouts"][name] = {
            "total_serving_params": int(params),
            "params_ratio_vs_1x_trunk": float(params / (trunk_params + dense_dec_params + probe_params)),
            "trunk_forward_passes": int(passes),
            "total_serving_flops_per_image": int(flops),
            "flops_ratio_vs_1x_trunk": float(flops / base_1x_flops),
        }
    return out


# ---------------------------------------------------------------------------
# EuroSAT 13-Band Data Loader (RGB + NIR/SWIR Pretext + Held-Out B05-B07 Dense)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Exp093DatasetBundle:
    x_rgb: NDArray[np.float32]         # (N, 3, H, H) z-scored on train_rows
    y_nir_swir: NDArray[np.float32]    # (N, 4, H, H) z-scored on train_rows
    y_red_edge: NDArray[np.float32]    # (N, 3, H, H) HELD-OUT B05-B07, z-scored on train_rows
    rgb_summary_12: Float              # (N, 12) D4-invariant zero-pretext RGB summary
    labels: Int                        # (N,) in 0..9
    train_rows: Int
    val_rows: Int
    test_rows: Int
    split_audit: dict[str, Any]
    provenance: dict[str, Any]


@dataclass(frozen=True)
class Exp093DenseTargets:
    y_map_sync: NDArray[np.float32]    # (N, 4, map_h, map_h) NIR/SWIR dense map
    y_map_inv: NDArray[np.float32]     # (N, 4, map_h, map_h) exact D4 orbit average of y_map_sync
    y_summary_16: NDArray[np.float32]  # (N, 16) D4-invariant spectral summary
    y_re_map: NDArray[np.float32]      # (N, 3, map_h, map_h) HELD-OUT B05-B07 dense map
    y_re_map_inv: NDArray[np.float32]  # (N, 3, map_h, map_h) exact D4 orbit average of B05-B07
    max_inv_err: float


def _area_pool_numpy(arr: NDArray[np.floating[Any]], out_hw: int) -> NDArray[np.float64]:
    x = np.asarray(arr, dtype=np.float64)
    n, c, h, w = x.shape
    if h != w or (h % out_hw != 0):
        raise ValueError(f"Cannot area-pool {x.shape} to {out_hw}x{out_hw}")
    k = h // out_hw
    return x.reshape(n, c, out_hw, k, out_hw, k).mean(axis=(3, 5))


def build_exp093_dense_targets(
    bundle: Exp093DatasetBundle,
    *,
    map_size: int | None = None,
) -> Exp093DenseTargets:
    """Build dense map pretext targets (16x16x4 NIR/SWIR + 16-D summary) & held-out B05-B07 maps."""
    h = int(bundle.x_rgb.shape[-1])
    ms = (h // 4) if map_size is None else map_size
    tr = bundle.train_rows

    # 1. Pretext 16-D D4-invariant summary (exact reuse of verified EXP-090 extractor).
    raw_sum = extract_d4_spectral_summary(bundle.y_nir_swir)
    sum_mu = raw_sum[tr].mean(axis=0)
    sum_sd = np.maximum(raw_sum[tr].std(axis=0), 1e-6)
    y_sum = ((raw_sum - sum_mu[None, :]) / sum_sd[None, :]).astype(np.float32)

    # 2. Pretext 16x16x4 NIR/SWIR dense map (standardized per-band across train (N, H, W) -> D4-equivariant).
    nir_pool = _area_pool_numpy(bundle.y_nir_swir, ms)
    n_mu = nir_pool[tr].mean(axis=(0, 2, 3), keepdims=True)
    n_sd = np.maximum(nir_pool[tr].std(axis=(0, 2, 3), keepdims=True), 1e-6)
    y_map_sync = (nir_pool - n_mu) / n_sd
    y_map_inv = d4_orbit_mean_numpy(y_map_sync)

    # 3. Held-out 16x16x3 Red-Edge B05-B07 dense transfer map (disjoint bands, never seen in pretext).
    re_pool = _area_pool_numpy(bundle.y_red_edge, ms)
    r_mu = re_pool[tr].mean(axis=(0, 2, 3), keepdims=True)
    r_sd = np.maximum(re_pool[tr].std(axis=(0, 2, 3), keepdims=True), 1e-6)
    y_re_map = (re_pool - r_mu) / r_sd
    y_re_map_inv = d4_orbit_mean_numpy(y_re_map)

    sample = y_map_inv[: min(32, len(y_map_inv))]
    max_inv_err = max(
        float(np.max(np.abs(apply_d4_numpy(sample, g) - sample))) for g in range(D4_ORDER)
    )
    if max_inv_err > 1e-11:
        raise ValueError(f"y_map_inv failed D4 invariance: err={max_inv_err:.3e}")

    return Exp093DenseTargets(
        y_map_sync=y_map_sync.astype(np.float32),
        y_map_inv=y_map_inv.astype(np.float32),
        y_summary_16=y_sum,
        y_re_map=y_re_map.astype(np.float32),
        y_re_map_inv=y_re_map_inv.astype(np.float32),
        max_inv_err=max_inv_err,
    )


def make_synthetic_eurosat_d4_exp093(
    *,
    seed: int = 9300,
    n_train: int = 120,
    n_val: int = 60,
    n_test: int = 60,
    img_size: int = 32,
) -> Exp093DatasetBundle:
    """Deterministic synthetic 10-class EuroSAT-D4 with disjoint RGB, NIR/SWIR, and Red-Edge B05-B07."""
    rng = np.random.default_rng(seed)
    n_total = n_train + n_val + n_test
    train_rows = np.arange(0, n_train, dtype=np.int64)
    val_rows = np.arange(n_train, n_train + n_val, dtype=np.int64)
    test_rows = np.arange(n_train + n_val, n_total, dtype=np.int64)

    labels = np.concatenate([
        np.tile(np.arange(EUROSAT_NUM_CLASSES), n_train // EUROSAT_NUM_CLASSES + 1)[:n_train],
        np.tile(np.arange(EUROSAT_NUM_CLASSES), n_val // EUROSAT_NUM_CLASSES + 1)[:n_val],
        np.tile(np.arange(EUROSAT_NUM_CLASSES), n_test // EUROSAT_NUM_CLASSES + 1)[:n_test],
    ]).astype(np.int64)
    rng.shuffle(labels[train_rows])
    rng.shuffle(labels[val_rows])
    rng.shuffle(labels[test_rows])

    rgb_proto = rng.normal(0.0, 1.3, size=(EUROSAT_NUM_CLASSES, 3))
    nir_proto = rng.normal(0.0, 1.3, size=(EUROSAT_NUM_CLASSES, 4))
    re_proto = rng.normal(0.0, 1.3, size=(EUROSAT_NUM_CLASSES, 3))

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, img_size), np.linspace(-1.0, 1.0, img_size), indexing="ij")
    base_orient_1 = xx + 0.5 * yy
    base_orient_2 = (xx > 0.0).astype(np.float64) - 0.5
    base_radial = np.sqrt(xx ** 2 + yy ** 2) - 0.7

    x_rgb_raw = np.empty((n_total, 3, img_size, img_size), dtype=np.float32)
    y_nir_raw = np.empty((n_total, 4, img_size, img_size), dtype=np.float32)
    y_re_raw = np.empty((n_total, 3, img_size, img_size), dtype=np.float32)

    for i in range(n_total):
        c = int(labels[i])
        g = int(rng.integers(0, D4_ORDER))
        amp1 = float(rng.normal(0.0, 1.5))
        amp2 = float(rng.normal(0.0, 1.2))
        rad_amp = float(0.45 * ((c % 3) - 1) + rng.normal(0.0, 0.25))
        spatial = apply_d4_numpy(amp1 * base_orient_1 + amp2 * base_orient_2, g) + rad_amp * base_radial
        for ch in range(3):
            w_sp = 1.0 if ch != 2 else -0.8
            x_rgb_raw[i, ch] = (rgb_proto[c, ch] + w_sp * spatial + rng.normal(0.0, 0.30, size=(img_size, img_size))).astype(np.float32)
        for ch in range(4):
            w_sp = 1.1 if ch % 2 == 0 else -0.9
            y_nir_raw[i, ch] = (nir_proto[c, ch] + w_sp * spatial + rng.normal(0.0, 0.25, size=(img_size, img_size))).astype(np.float32)
        for ch in range(3):
            w_sp = 0.95 if ch != 1 else -0.85
            y_re_raw[i, ch] = (re_proto[c, ch] + w_sp * spatial + rng.normal(0.0, 0.25, size=(img_size, img_size))).astype(np.float32)

    def _std_train(raw: NDArray[np.float32]) -> NDArray[np.float32]:
        mu = raw[train_rows].mean(axis=(0, 2, 3), keepdims=True)
        sd = np.maximum(raw[train_rows].std(axis=(0, 2, 3), keepdims=True), 1e-6)
        return ((raw - mu) / sd).astype(np.float32)

    x_rgb = _std_train(x_rgb_raw)
    y_nir = _std_train(y_nir_raw)
    y_re = _std_train(y_re_raw)

    raw_rgb_sum = extract_d4_spectral_summary(x_rgb)
    rgb_mu = raw_rgb_sum[train_rows].mean(axis=0)
    rgb_sd = np.maximum(raw_rgb_sum[train_rows].std(axis=0), 1e-6)
    rgb_summary_12 = (raw_rgb_sum - rgb_mu[None, :]) / rgb_sd[None, :]

    split_audit = _validate_eurosat_disjoint_splits(
        {f"syn_tr_{i}" for i in train_rows},
        {f"syn_va_{i}" for i in val_rows},
        {f"syn_te_{i}" for i in test_rows},
        labels, train_rows, val_rows, test_rows,
    )
    return Exp093DatasetBundle(
        x_rgb=x_rgb,
        y_nir_swir=y_nir,
        y_red_edge=y_re,
        rgb_summary_12=rgb_summary_12,
        labels=labels,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        split_audit=split_audit,
        provenance={
            "mode": "synthetic_smoke",
            "seed": seed,
            "img_size": img_size,
            "rgb_indices": list(EUROSAT_RGB_INDICES),
            "pretext_target_indices": list(EUROSAT_TARGET_INDICES),
            "held_out_red_edge_indices": list(EUROSAT_RED_EDGE_INDICES),
            "bands_disjoint_verified": True,
        },
    )


def load_real_eurosat_msi_exp093(cache_dir: Path = DEFAULT_EUROSAT_CACHE_DIR) -> Exp093DatasetBundle:
    """Load real ungated `blanchon/EuroSAT_MSI` with TorchGeo spatial splits and disjoint B05-B07."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading real EuroSAT_MSI requires `datasets` (run via `uv run --with datasets ...`)."
        ) from exc

    stems_by_split, sha_by_split = _fetch_spatial_split_stems(cache_dir)
    ds_dict = load_dataset(EUROSAT_HF_DATASET)

    n_expected = sum(len(v) for v in stems_by_split.values())
    x_rgb_raw = np.empty((n_expected, 3, EUROSAT_IMG_SIZE, EUROSAT_IMG_SIZE), dtype=np.float32)
    y_nir_raw = np.empty((n_expected, 4, EUROSAT_IMG_SIZE, EUROSAT_IMG_SIZE), dtype=np.float32)
    y_re_raw = np.empty((n_expected, 3, EUROSAT_IMG_SIZE, EUROSAT_IMG_SIZE), dtype=np.float32)
    labels = np.empty(n_expected, dtype=np.int64)

    cirrus_means: list[float] = []
    nir_means: list[float] = []
    re_means: list[float] = []
    b08_b8a_pairs: list[tuple[float, float]] = []
    b07_b08_pairs: list[tuple[float, float]] = []

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    seen_stems: set[str] = set()
    cursor = 0

    for split_key in sorted(ds_dict.keys()):
        for row in ds_dict[split_key]:
            stem = Path(str(row["filename"])).stem
            if stem in seen_stems:
                raise ValueError(f"Duplicate EuroSAT stem: {stem}")
            seen_stems.add(stem)
            if stem in stems_by_split["train"]:
                train_idx.append(cursor)
            elif stem in stems_by_split["val"]:
                val_idx.append(cursor)
            elif stem in stems_by_split["test"]:
                test_idx.append(cursor)
            else:
                raise ValueError(f"EuroSAT sample {stem} missing from TorchGeo spatial split")

            arr = np.asarray(row["image"], dtype=np.float32)
            if arr.shape == (EUROSAT_IMG_SIZE, EUROSAT_IMG_SIZE, EUROSAT_NUM_BANDS):
                arr = np.transpose(arr, (2, 0, 1))
            elif arr.shape != (EUROSAT_NUM_BANDS, EUROSAT_IMG_SIZE, EUROSAT_IMG_SIZE):
                raise ValueError(f"Unexpected EuroSAT shape {arr.shape}")

            x_rgb_raw[cursor] = arr[list(EUROSAT_RGB_INDICES)]
            y_nir_raw[cursor] = arr[list(EUROSAT_TARGET_INDICES)]
            y_re_raw[cursor] = arr[list(EUROSAT_RED_EDGE_INDICES)]
            labels[cursor] = int(row["label"])

            if cursor < 512:
                cirrus_means.append(float(arr[EUROSAT_CIRRUS_INDEX].mean()))
                b08_m = float(arr[7].mean())
                b8a_m = float(arr[12].mean())
                b07_m = float(arr[6].mean())
                nir_means.append(b08_m)
                re_means.append(float(arr[list(EUROSAT_RED_EDGE_INDICES)].mean()))
                b08_b8a_pairs.append((b08_m, b8a_m))
                b07_b08_pairs.append((b07_m, b08_m))
            cursor += 1

    if cursor != n_expected:
        raise ValueError(f"Expected {n_expected} EuroSAT_MSI rows, matched {cursor}")

    mean_cirrus = float(np.mean(cirrus_means))
    mean_nir = float(np.mean(nir_means))
    mean_re = float(np.mean(re_means))
    b08_b8a_r = float(np.corrcoef([p[0] for p in b08_b8a_pairs], [p[1] for p in b08_b8a_pairs])[0, 1])
    b07_b08_r = float(np.corrcoef([p[0] for p in b07_b08_pairs], [p[1] for p in b07_b08_pairs])[0, 1])
    if not (mean_cirrus < 200.0 and mean_nir > 300.0 and mean_re > 300.0 and b08_b8a_r > 0.85 and b07_b08_r > 0.70):
        raise ValueError(
            f"Sentinel-2 channel guard failed: cirrus={mean_cirrus:.1f}, nir={mean_nir:.1f}, "
            f"red_edge={mean_re:.1f}, r(B08,B8A)={b08_b8a_r:.3f}, r(B07,B08)={b07_b08_r:.3f}"
        )

    train_rows = np.asarray(train_idx, dtype=np.int64)
    val_rows = np.asarray(val_idx, dtype=np.int64)
    test_rows = np.asarray(test_idx, dtype=np.int64)
    split_audit = _validate_eurosat_disjoint_splits(
        stems_by_split["train"], stems_by_split["val"], stems_by_split["test"],
        labels, train_rows, val_rows, test_rows,
    )

    def _std_train(raw: NDArray[np.float32]) -> NDArray[np.float32]:
        mu = raw[train_rows].mean(axis=(0, 2, 3), keepdims=True)
        sd = np.maximum(raw[train_rows].std(axis=(0, 2, 3), keepdims=True), 1e-6)
        return ((raw - mu) / sd).astype(np.float32)

    x_rgb = _std_train(x_rgb_raw)
    y_nir = _std_train(y_nir_raw)
    y_re = _std_train(y_re_raw)

    raw_rgb_sum = extract_d4_spectral_summary(x_rgb)
    rgb_mu = raw_rgb_sum[train_rows].mean(axis=0)
    rgb_sd = np.maximum(raw_rgb_sum[train_rows].std(axis=0), 1e-6)
    rgb_summary_12 = (raw_rgb_sum - rgb_mu[None, :]) / rgb_sd[None, :]

    return Exp093DatasetBundle(
        x_rgb=x_rgb,
        y_nir_swir=y_nir,
        y_red_edge=y_re,
        rgb_summary_12=rgb_summary_12,
        labels=labels,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        split_audit=split_audit,
        provenance={
            "mode": "real",
            "hf_dataset": EUROSAT_HF_DATASET,
            "spatial_split_source": EUROSAT_SPATIAL_SPLIT_BASE_URL,
            "spatial_split_sha256": sha_by_split,
            "rgb_indices": list(EUROSAT_RGB_INDICES),
            "pretext_target_indices": list(EUROSAT_TARGET_INDICES),
            "held_out_red_edge_indices": list(EUROSAT_RED_EDGE_INDICES),
            "bands_disjoint_verified": True,
            "channel_guard": {
                "mean_cirrus_b10_dn": mean_cirrus,
                "mean_nir_b08_dn": mean_nir,
                "mean_red_edge_b05_b07_dn": mean_re,
                "corr_b08_b8a": b08_b8a_r,
                "corr_b07_b08": b07_b08_r,
            },
        },
    )


# ---------------------------------------------------------------------------
# Non-Circular Dense Transfer Eval (G2): Refit Optimal 1x1 Conv on B05-B07
# ---------------------------------------------------------------------------


def _amp_ctx(device: torch.device, use_amp_bf16: bool) -> Any:
    if device.type == "cuda" and use_amp_bf16:
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def eval_dense_red_edge_transfer(
    trunk: ResNet18D4Trunk,
    x_all_t: torch.Tensor,
    targets: Exp093DenseTargets,
    train_rows: Int,
    test_rows: Int,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
    n_cv_folds: int = 3,
    lambdas: tuple[float, ...] = DEFAULT_DENSE_RIDGE_GRID,
) -> dict[str, float]:
    """Freeze trunk and refit an identical optimal 1x1 conv decoder (train CV-ridge -> test eval)
    to predict held-out Sentinel-2 red-edge bands B05-B07 at 16x16 resolution.

    Streaming normal equations in float64 avoid storing (N_train x 256 x 512) in RAM and
    guarantee the exact global optimum for every trunk regardless of feature scale.
    """
    trunk.eval()
    c_feat = trunk.out_channels
    c_out = 3
    d_aug = c_feat + 1

    # Partition train_rows deterministically into n_cv_folds tile-level folds for ridge selection.
    fold_xtx = [np.zeros((d_aug, d_aug), dtype=np.float64) for _ in range(n_cv_folds)]
    fold_xty = [np.zeros((d_aug, c_out), dtype=np.float64) for _ in range(n_cv_folds)]
    fold_yty = [0.0 for _ in range(n_cv_folds)]
    fold_ysum = [np.zeros(c_out, dtype=np.float64) for _ in range(n_cv_folds)]
    fold_npix = [0 for _ in range(n_cv_folds)]

    # Pass 1: compute per-channel mean & std on train_rows (for scale-invariant ridge penalty).
    ch_sum = np.zeros(c_feat, dtype=np.float64)
    ch_sq = np.zeros(c_feat, dtype=np.float64)
    tot_pix = 0
    with torch.no_grad():
        for start in range(0, len(train_rows), batch_size):
            idx = train_rows[start : start + batch_size]
            xb = x_all_t[idx].to(device, non_blocking=True)
            with _amp_ctx(device, use_amp_bf16):
                fm = trunk.forward_map(xb)
            fm64 = fm.float().permute(0, 2, 3, 1).reshape(-1, c_feat).cpu().numpy().astype(np.float64)
            ch_sum += fm64.sum(axis=0)
            ch_sq += np.square(fm64).sum(axis=0)
            tot_pix += fm64.shape[0]
    ch_mu = ch_sum / float(tot_pix)
    ch_sd = np.sqrt(np.maximum(ch_sq / float(tot_pix) - ch_mu * ch_mu, 1e-12))
    ch_mu_t = torch.from_numpy(ch_mu.astype(np.float32)).to(device).view(1, c_feat, 1, 1)
    ch_sd_t = torch.from_numpy(ch_sd.astype(np.float32)).to(device).view(1, c_feat, 1, 1)

    # Pass 2: accumulate per-fold normal equations (standardized trunk features + bias column).
    y_re_t = torch.from_numpy(np.ascontiguousarray(targets.y_re_map, dtype=np.float32))
    with torch.no_grad():
        for f in range(n_cv_folds):
            f_rows = train_rows[f::n_cv_folds]
            for start in range(0, len(f_rows), batch_size):
                idx = f_rows[start : start + batch_size]
                xb = x_all_t[idx].to(device, non_blocking=True)
                yb = y_re_t[idx].to(device, non_blocking=True)
                with _amp_ctx(device, use_amp_bf16):
                    fm = trunk.forward_map(xb)
                fm_std = (fm.float() - ch_mu_t) / ch_sd_t
                x_flat = fm_std.permute(0, 2, 3, 1).reshape(-1, c_feat)
                ones = torch.ones((x_flat.shape[0], 1), dtype=torch.float32, device=device)
                xa = torch.cat([x_flat, ones], dim=1).double()
                yf = yb.permute(0, 2, 3, 1).reshape(-1, c_out).double()
                fold_xtx[f] += (xa.T @ xa).cpu().numpy()
                fold_xty[f] += (xa.T @ yf).cpu().numpy()
                fold_yty[f] += float((yf * yf).sum().item())
                fold_ysum[f] += yf.sum(dim=0).cpu().numpy()
                fold_npix[f] += int(xa.shape[0])

    total_xtx = sum(fold_xtx)
    total_xty = sum(fold_xty)
    reg_eye = np.eye(d_aug, dtype=np.float64)
    reg_eye[-1, -1] = 0.0  # never penalize bias

    best_lam = float(lambdas[0])
    best_cv_sse = float("inf")
    for lam in lambdas:
        sse_cv = 0.0
        for f in range(n_cv_folds):
            xtx_tr = total_xtx - fold_xtx[f]
            xty_tr = total_xty - fold_xty[f]
            n_tr_pix = float(tot_pix - fold_npix[f])
            w_f = np.linalg.solve(xtx_tr + (n_tr_pix * float(lam)) * reg_eye, xty_tr)
            # Exact validation SSE = y^T y - 2 tr(W^T X^T y) + tr(W^T X^T X W)
            sse_f = (
                fold_yty[f]
                - 2.0 * float(np.sum(w_f * fold_xty[f]))
                + float(np.sum(w_f * (fold_xtx[f] @ w_f)))
            )
            sse_cv += sse_f
        if sse_cv < best_cv_sse:
            best_cv_sse = sse_cv
            best_lam = float(lam)

    w_full = np.linalg.solve(total_xtx + (float(tot_pix) * best_lam) * reg_eye, total_xty)
    w_conv_t = torch.from_numpy(w_full[:c_feat, :].astype(np.float32)).to(device)  # (C, 3)
    b_conv_t = torch.from_numpy(w_full[c_feat, :].astype(np.float32)).to(device)   # (3,)

    # Evaluate strictly on spatial-test.
    y_true_list: list[np.ndarray] = []
    y_pred_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(test_rows), batch_size):
            idx = test_rows[start : start + batch_size]
            xb = x_all_t[idx].to(device, non_blocking=True)
            with _amp_ctx(device, use_amp_bf16):
                fm = trunk.forward_map(xb)
            fm_std = (fm.float() - ch_mu_t) / ch_sd_t
            pred = torch.einsum("nchw,co->nohw", fm_std, w_conv_t) + b_conv_t.view(1, c_out, 1, 1)
            y_pred_list.append(pred.cpu().numpy().astype(np.float64))
            y_true_list.append(targets.y_re_map[idx].astype(np.float64))

    y_true = np.concatenate(y_true_list, axis=0)  # (N_test, 3, H, W)
    y_pred = np.concatenate(y_pred_list, axis=0)
    y_inv = targets.y_re_map_inv[test_rows].astype(np.float64)

    r2_total = weighted_r2(y_true.reshape(len(y_true), -1), y_pred.reshape(len(y_pred), -1))

    # Within-tile spatial layout R^2 (after subtracting per-tile per-band mean).
    yt_sp = y_true - y_true.mean(axis=(-2, -1), keepdims=True)
    yp_sp = y_pred - y_pred.mean(axis=(-2, -1), keepdims=True)
    r2_spatial_only = weighted_r2(yt_sp.reshape(len(y_true), -1), yp_sp.reshape(len(y_pred), -1))

    # Orientation-only component Y - E_{h in D4}[h(Y)].
    yt_ori = y_true - y_inv
    yp_ori = y_pred - d4_orbit_mean_numpy(y_pred)
    r2_orient_only = weighted_r2(yt_ori.reshape(len(y_true), -1), yp_ori.reshape(len(y_pred), -1))

    return {
        "red_edge_r2_total": float(r2_total),
        "red_edge_r2_spatial_only": float(r2_spatial_only),
        "red_edge_r2_orient_only": float(r2_orient_only),
        "best_ridge_lambda": float(best_lam),
    }


# ---------------------------------------------------------------------------
# Batched Feature Extraction & D4 Orbit Encoding
# ---------------------------------------------------------------------------


def encode_gap_batched(
    trunk: ResNet18D4Trunk,
    x_all_t: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
) -> Float:
    trunk.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_all_t.shape[0], batch_size):
            xb = x_all_t[start : start + batch_size].to(device, non_blocking=True)
            with _amp_ctx(device, use_amp_bf16):
                zb = trunk.forward_gap(xb)
            chunks.append(zb.float().cpu().numpy().astype(np.float64))
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite GAP embeddings")
    return out


def encode_gap_d4_orbit(
    trunk: ResNet18D4Trunk,
    x_t: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
) -> Float:
    """Encode every image in x_t across all 8 exact D4 views -> shape (N, 8, C)."""
    n = x_t.shape[0]
    c = trunk.out_channels
    out = np.empty((n, D4_ORDER, c), dtype=np.float64)
    trunk.eval()
    with torch.no_grad():
        for g in range(D4_ORDER):
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                xb = apply_d4_torch(x_t[start:end].to(device, non_blocking=True), g)
                with _amp_ctx(device, use_amp_bf16):
                    zb = trunk.forward_gap(xb)
                out[start:end, g, :] = zb.float().cpu().numpy().astype(np.float64)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite D4 orbit GAP embeddings")
    return out


def encode_head_on_trunk_batched(
    trunk: ResNet18D4Trunk,
    head: SmallInvariantHead,
    x_all_t: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
) -> Float:
    trunk.eval()
    head.eval()
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_all_t.shape[0], batch_size):
            xb = x_all_t[start : start + batch_size].to(device, non_blocking=True)
            with _amp_ctx(device, use_amp_bf16):
                zb = head(trunk.forward_map(xb))
            chunks.append(zb.float().cpu().numpy().astype(np.float64))
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite SmallInvariantHead embeddings")
    return out


def encode_head_d4_orbit(
    trunk: ResNet18D4Trunk,
    head: SmallInvariantHead,
    x_t: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
) -> Float:
    n = x_t.shape[0]
    out = np.empty((n, D4_ORDER, head.out_dim), dtype=np.float64)
    trunk.eval()
    head.eval()
    with torch.no_grad():
        for g in range(D4_ORDER):
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                xb = apply_d4_torch(x_t[start:end].to(device, non_blocking=True), g)
                with _amp_ctx(device, use_amp_bf16):
                    zb = head(trunk.forward_map(xb))
                out[start:end, g, :] = zb.float().cpu().numpy().astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# Trainers for Stage A & Stage B Models
# ---------------------------------------------------------------------------


def train_map_pretext_model(
    *,
    alpha: float | None,
    x_all_t: torch.Tensor,
    targets: Exp093DenseTargets,
    train_rows: Int,
    test_rows: Int,
    seed: int,
    cfg: Exp093Config,
    device: torch.device,
) -> tuple[ResNet18D4MapPretext, dict[str, float] | None]:
    """Train ResNet18D4MapPretext (alpha=1.0 A_sync, alpha=0.0 B_inv, alpha=0.25 A_mix_025, None untrained)."""
    seed_everything(seed)
    model = ResNet18D4MapPretext(base_channels=cfg.base_channels, gn_groups=cfg.gn_groups).to(device)
    if alpha is None:
        model.eval()
        return model, None

    x_tr = x_all_t[train_rows].to(device)
    y_sync_tr = torch.from_numpy(np.ascontiguousarray(targets.y_map_sync[train_rows])).to(device)
    y_inv_tr = torch.from_numpy(np.ascontiguousarray(targets.y_map_inv[train_rows])).to(device)
    y_sum_tr = torch.from_numpy(np.ascontiguousarray(targets.y_summary_16[train_rows])).to(device)

    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.pretext_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 101)

    model.train()
    for _ in range(cfg.pretext_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            xb = x_tr[idx]
            ysb = y_sum_tr[idx]
            if alpha == 0.0:
                xb_aug, _ = _apply_random_d4_batch(xb, None, gen)
                ym_tgt = y_inv_tr[idx]
            else:
                xb_aug, ym_rot = _apply_random_d4_batch(xb, y_sync_tr[idx], gen)
                assert ym_rot is not None
                ym_tgt = ym_rot if alpha == 1.0 else ((1.0 - alpha) * y_inv_tr[idx] + alpha * ym_rot)

            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                pred_m, pred_s = model(xb_aug)
                loss = F.mse_loss(pred_m, ym_tgt) + cfg.summary_loss_weight * F.mse_loss(pred_s, ysb)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite pretext loss for alpha={alpha}")
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    # Evaluate pretext R^2 on canonical test_rows (diagnostic only; G2 uses held-out B05-B07!).
    pm_list: list[np.ndarray] = []
    ps_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(test_rows), cfg.encode_batch_size):
            idx = test_rows[start : start + cfg.encode_batch_size]
            xb = x_all_t[idx].to(device, non_blocking=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                pm, ps = model(xb)
            pm_list.append(pm.float().cpu().numpy().astype(np.float64))
            ps_list.append(ps.float().cpu().numpy().astype(np.float64))
    pm_te = np.concatenate(pm_list, axis=0)
    ps_te = np.concatenate(ps_list, axis=0)
    ym_te = targets.y_map_sync[test_rows].astype(np.float64)
    ys_te = targets.y_summary_16[test_rows].astype(np.float64)
    ym_inv_te = targets.y_map_inv[test_rows].astype(np.float64)
    pretext_diag = {
        "pretext_map_r2": float(weighted_r2(ym_te.reshape(len(ym_te), -1), pm_te.reshape(len(pm_te), -1))),
        "pretext_summary_r2": float(weighted_r2(ys_te, ps_te)),
        "pretext_orient_r2": float(
            weighted_r2(
                (ym_te - ym_inv_te).reshape(len(ym_te), -1),
                (pm_te - d4_orbit_mean_numpy(pm_te)).reshape(len(pm_te), -1),
            )
        ),
    }
    return model, pretext_diag


def train_vec32_pretext_model(
    *,
    alpha: float,
    x_all_t: torch.Tensor,
    targets: Exp093DenseTargets,
    train_rows: Int,
    seed: int,
    cfg: Exp093Config,
    device: torch.device,
) -> ResNet18D4Vec32Pretext:
    seed_everything(seed)
    map_size = int(targets.y_map_sync.shape[-1])
    model = ResNet18D4Vec32Pretext(
        map_size=map_size, base_channels=cfg.base_channels, gn_groups=cfg.gn_groups, bottleneck_dim=32
    ).to(device)
    x_tr = x_all_t[train_rows].to(device)
    y_sync_tr = torch.from_numpy(np.ascontiguousarray(targets.y_map_sync[train_rows])).to(device)
    y_inv_tr = torch.from_numpy(np.ascontiguousarray(targets.y_map_inv[train_rows])).to(device)
    y_sum_tr = torch.from_numpy(np.ascontiguousarray(targets.y_summary_16[train_rows])).to(device)

    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.pretext_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 202)

    model.train()
    for _ in range(cfg.pretext_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            xb = x_tr[idx]
            if alpha == 0.0:
                xb_aug, _ = _apply_random_d4_batch(xb, None, gen)
                ym_tgt = y_inv_tr[idx]
            else:
                xb_aug, ym_rot = _apply_random_d4_batch(xb, y_sync_tr[idx], gen)
                assert ym_rot is not None
                ym_tgt = ym_rot
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                pred_m, pred_s = model(xb_aug)
                loss = F.mse_loss(pred_m, ym_tgt) + cfg.summary_loss_weight * F.mse_loss(pred_s, y_sum_tr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite vec32 pretext loss")
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def _vicreg_loss(z1: torch.Tensor, z2: torch.Tensor, *, sim_w: float = 25.0, std_w: float = 25.0, cov_w: float = 1.0) -> torch.Tensor:
    z1f = z1.float()
    z2f = z2.float()
    sim_loss = F.mse_loss(z1f, z2f)
    z1c = z1f - z1f.mean(dim=0, keepdim=True)
    z2c = z2f - z2f.mean(dim=0, keepdim=True)
    std1 = torch.sqrt(z1c.var(dim=0, unbiased=False) + 1e-4)
    std2 = torch.sqrt(z2c.var(dim=0, unbiased=False) + 1e-4)
    std_loss = 0.5 * (F.relu(1.0 - std1).mean() + F.relu(1.0 - std2).mean())
    n, d = z1c.shape
    denom = max(1, n - 1)
    cov1 = (z1c.T @ z1c) / float(denom)
    cov2 = (z2c.T @ z2c) / float(denom)
    off1 = cov1 - torch.diag(torch.diag(cov1))
    off2 = cov2 - torch.diag(torch.diag(cov2))
    cov_loss = (off1.pow(2).sum() + off2.pow(2).sum()) / float(d)
    return sim_w * sim_loss + std_w * std_loss + cov_w * cov_loss


def train_joint_trunk_model(
    *,
    x_all_t: torch.Tensor,
    targets: Exp093DenseTargets,
    train_rows: Int,
    seed: int,
    cfg: Exp093Config,
    device: torch.device,
) -> ResNet18D4JointTrunk:
    """Train single ResNet18D4 trunk jointly with dense 16x16 map head + D4-invariant branch (G5)."""
    seed_everything(seed)
    model = ResNet18D4JointTrunk(base_channels=cfg.base_channels, gn_groups=cfg.gn_groups).to(device)
    x_tr = x_all_t[train_rows].to(device)
    y_sync_tr = torch.from_numpy(np.ascontiguousarray(targets.y_map_sync[train_rows])).to(device)
    y_sum_tr = torch.from_numpy(np.ascontiguousarray(targets.y_summary_16[train_rows])).to(device)

    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.joint_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 303)

    model.train()
    for _ in range(cfg.joint_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            if len(idx) < 4:
                continue
            xb = x_tr[idx]
            x1, ym1 = _apply_random_d4_batch(xb, y_sync_tr[idx], gen)
            x2, _ = _apply_random_d4_batch(xb, None, gen)
            assert ym1 is not None

            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                fm1, gap1 = model.trunk(x1)
                fm2 = model.trunk.forward_map(x2)
                pred_m = model.map_decoder(fm1)
                pred_s = model.summary_decoder(gap1)
                loss_dense = F.mse_loss(pred_m, ym1) + cfg.summary_loss_weight * F.mse_loss(pred_s, y_sum_tr[idx])

                inv1 = model.inv_head(fm1)
                inv2 = model.inv_head(fm2)
                loss_inv_sum = 0.5 * (
                    F.mse_loss(model.inv_summary_decoder(inv1), y_sum_tr[idx])
                    + F.mse_loss(model.inv_summary_decoder(inv2), y_sum_tr[idx])
                )
                loss_inv_cons = 0.04 * _vicreg_loss(inv1, inv2, sim_w=25.0, std_w=25.0, cov_w=1.0)
                loss = loss_dense + cfg.joint_inv_weight * (loss_inv_sum + loss_inv_cons)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite joint trunk loss")
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def train_vicreg_d4_model(
    *,
    x_all_t: torch.Tensor,
    train_rows: Int,
    seed: int,
    cfg: Exp093Config,
    device: torch.device,
) -> VICRegD4Model:
    """Train unlabeled VICReg with exact D4 augmentation on spatial-train."""
    seed_everything(seed)
    model = VICRegD4Model(base_channels=cfg.base_channels, gn_groups=cfg.gn_groups).to(device)
    x_tr = x_all_t[train_rows].to(device)
    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.vicreg_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 404)

    model.train()
    for _ in range(cfg.vicreg_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            if len(idx) < 4:
                continue
            xb = x_tr[idx]
            x1, _ = _apply_random_d4_batch(xb, None, gen)
            x2, _ = _apply_random_d4_batch(xb, None, gen)
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                _, p1 = model(x1)
                _, p2 = model(x2)
                loss = _vicreg_loss(p1, p2)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite VICReg loss")
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def train_supervised_ceiling(
    *,
    x_all_t: torch.Tensor,
    labels: Int,
    val_rows: Int,
    test_rows: Int,
    w_test_bal: Float,
    seed: int,
    cfg: Exp093Config,
    device: torch.device,
) -> tuple[ResNet18D4Trunk, Float, float]:
    """Label-matched end-to-end supervised ResNet18D4 ceiling trained on labeled `val_rows` with D4 aug."""
    seed_everything(seed)
    trunk = ResNet18D4Trunk(in_ch=3, base_channels=cfg.base_channels, gn_groups=cfg.gn_groups).to(device)
    clf = nn.Linear(trunk.out_channels, EUROSAT_NUM_CLASSES).to(device)

    x_va = x_all_t[val_rows].to(device)
    y_va = torch.from_numpy(np.ascontiguousarray(labels[val_rows], dtype=np.int64)).to(device)
    counts = np.bincount(labels[val_rows], minlength=EUROSAT_NUM_CLASSES).astype(np.float64)
    cls_w = torch.from_numpy((len(val_rows) / (EUROSAT_NUM_CLASSES * counts)).astype(np.float32)).to(device)

    n_fit = x_va.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(list(trunk.parameters()) + list(clf.parameters()), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.supervised_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 505)

    trunk.train()
    clf.train()
    for _ in range(cfg.supervised_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            xb_aug, _ = _apply_random_d4_batch(x_va[idx], None, gen)
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                logits = clf(trunk.forward_gap(xb_aug))
                loss = F.cross_entropy(logits, y_va[idx], weight=cls_w)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite supervised ceiling loss")
            loss.backward()
            opt.step()
        sched.step()

    trunk.eval()
    clf.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(test_rows), cfg.encode_batch_size):
            idx = test_rows[start : start + cfg.encode_batch_size]
            xb = x_all_t[idx].to(device, non_blocking=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                logits = clf(trunk.forward_gap(xb))
            preds.append(logits.float().argmax(dim=1).cpu().numpy().astype(np.int64))
    y_pred = np.concatenate(preds, axis=0)
    corr = (y_pred == labels[test_rows]).astype(np.float64)
    bal_acc = float(corr @ w_test_bal)
    return trunk, corr, bal_acc


def build_orbit_distill_target(
    z_orbit_mean_all: Float,
    train_rows: Int,
    *,
    whiten: bool,
) -> tuple[Float, dict[str, Any]]:
    """Build fit-only unlabeled distillation target from 8x D4 orbit mean.

    - Primary (`whiten=False`): global RMS normalization preserving relative PC variances.
    - Ablation (`whiten=True`): fit-only SVD PCA whitening to unit variance per retained PC.
    """
    tr_z = z_orbit_mean_all[train_rows]
    mu = tr_z.mean(axis=0)
    zc = z_orbit_mean_all - mu[None, :]
    if not whiten:
        rms = float(np.sqrt(np.mean(np.square(zc[train_rows]))))
        rms = max(rms, 1e-6)
        tgt = zc / rms
        return tgt, {"whiten": False, "target_dim": int(tgt.shape[1]), "global_rms": rms}

    w_unif = np.full(len(train_rows), 1.0 / float(len(train_rows)), dtype=np.float64)
    wh = WeightedWhitener.fit(z_orbit_mean_all[train_rows], w_unif, rcond=1e-4)
    tgt = wh.transform(z_orbit_mean_all)
    return tgt, {"whiten": True, "target_dim": int(tgt.shape[1]), "kept_rank": wh.kept_rank}


def train_distilled_small_head(
    frozen_trunk: ResNet18D4Trunk,
    x_all_t: torch.Tensor,
    target_all: Float,
    train_rows: Int,
    *,
    seed: int,
    cfg: Exp093Config,
    device: torch.device,
) -> SmallInvariantHead:
    """Distill compact SmallInvariantHead on top of FROZEN A_sync trunk map (spatial-train ONLY)."""
    seed_everything(seed)
    frozen_trunk.eval()
    for p in frozen_trunk.parameters():
        p.requires_grad_(False)

    out_dim = int(target_all.shape[1])
    c_in = frozen_trunk.out_channels
    head = SmallInvariantHead(
        in_ch=c_in, hidden_ch=max(32, c_in // 4), out_dim=out_dim, gn_groups=cfg.gn_groups
    ).to(device)

    x_tr = x_all_t[train_rows].to(device)
    y_tr = torch.from_numpy(np.ascontiguousarray(target_all[train_rows], dtype=np.float32)).to(device)
    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.distill_lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.distill_head_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 606)

    head.train()
    for _ in range(cfg.distill_head_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            xb_aug, _ = _apply_random_d4_batch(x_tr[idx], None, gen)
            with torch.no_grad():
                with _amp_ctx(device, cfg.use_amp_bf16):
                    fmap = frozen_trunk.forward_map(xb_aug)
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                pred = head(fmap.detach())
                loss = F.mse_loss(pred, y_tr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite distilled small head loss")
            loss.backward()
            opt.step()
        sched.step()
    head.eval()
    return head


def train_separate_distilled_student(
    x_all_t: torch.Tensor,
    target_all: Float,
    train_rows: Int,
    *,
    seed: int,
    cfg: Exp093Config,
    device: torch.device,
) -> tuple[ResNet18D4Trunk, nn.Linear]:
    """Train separate 1x ResNet18D4 student from scratch (charged at 2.00x total serving cost)."""
    seed_everything(seed)
    out_dim = int(target_all.shape[1])
    student = ResNet18D4Trunk(in_ch=3, base_channels=cfg.base_channels, gn_groups=cfg.gn_groups).to(device)
    proj = nn.Linear(student.out_channels, out_dim).to(device)

    x_tr = x_all_t[train_rows].to(device)
    y_tr = torch.from_numpy(np.ascontiguousarray(target_all[train_rows], dtype=np.float32)).to(device)
    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(list(student.parameters()) + list(proj.parameters()), lr=cfg.distill_lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.distill_student_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 707)

    student.train()
    proj.train()
    for _ in range(cfg.distill_student_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            xb_aug, _ = _apply_random_d4_batch(x_tr[idx], None, gen)
            opt.zero_grad(set_to_none=True)
            with _amp_ctx(device, cfg.use_amp_bf16):
                pred = proj(student.forward_gap(xb_aug))
                loss = F.mse_loss(pred, y_tr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite separate student loss")
            loss.backward()
            opt.step()
        sched.step()
    student.eval()
    proj.eval()
    return student, proj


# ---------------------------------------------------------------------------
# Stage 0 (G0): $0 Probe Hygiene Gate & EXP-090 Audit Re-Analysis
# ---------------------------------------------------------------------------


def audit_exp090_eurosat_json(path: Path = DEFAULT_EXP090_EUROSAT_JSON) -> dict[str, Any]:
    """Re-analyze EXP-090 EuroSAT JSON with seed-level t-CIs & retract cond as DE-033 mechanism."""
    if not path.exists():
        return {"present": False, "path": str(path)}
    d = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {"present": True, "path": str(path), "architectures": {}}
    for arch in ("cnn_d16", "cnn_d32"):
        ar = d["architectures"][arch]
        c = ar["contrasts"]
        raw_c = c["B_inv_minus_A_sync__teacher_raw_1x"]["linear_probe"]
        whi_lin = c["A_sync__teacher_whitened_minus_unwhitened"]["linear_probe"]
        whi_rf = c["A_sync__teacher_whitened_minus_unwhitened"]["rf_probe"]
        a_cond = ar["teachers"]["A_sync"]["diagnostics"]["pca_condition_number"]
        u_cond = ar["teachers"]["untrained_rand_init"]["diagnostics"]["pca_condition_number"]
        a_vs_u_whi = c["A_sync_minus_untrained__student_whitened_pca_d"]["linear_probe"]
        out["architectures"][arch] = {
            "raw_B_inv_minus_A_sync_linear_seed_t_ci": seed_t_summary(raw_c["seed_means"], scale=100.0),
            "raw_B_inv_minus_A_sync_linear_old_tile_ci_pp": [raw_c["ci95_low_pp"], raw_c["ci95_high_pp"]],
            "legacy_fixed_ridge_whitening_drift_pp": float(whi_lin["mean_pp"]),
            "legacy_fixed_ridge_whitening_seed_means_pp": [float(v * 100.0) for v in whi_lin["seed_means"]],
            "legacy_rf32_reseed_drift_pp": float(whi_rf["mean_pp"]),
            "legacy_rf32_old_tile_ci_pp": [whi_rf["ci95_low_pp"], whi_rf["ci95_high_pp"]],
            "A_sync_pca_cond": float(a_cond),
            "untrained_pca_cond": float(u_cond),
            "A_sync_minus_untrained_student_whi_pp": float(a_vs_u_whi["mean_pp"]),
        }
    out["de033_cond_mechanism_retracted"] = True
    out["retraction_evidence"] = (
        "EuroSAT A_sync cnn_d32 had pca_condition_number=690.5 vs untrained=132.4 yet beat untrained "
        "by +11.35 to +13.35 pp; condition number does not explain DE-033."
    )
    return out


def run_g0_probe_check(
    *,
    is_synthetic_smoke: bool = False,
    exp090_json_path: Path = DEFAULT_EXP090_EUROSAT_JSON,
    torch_threads: int = 4,
) -> dict[str, Any]:
    """Run G0 ($0 CPU probe-hygiene gate) verifying invertible-rescale <= 0.5 pp & RF reseed <= 0.5 pp."""
    started = time.monotonic()
    torch.set_num_threads(torch_threads)

    # 1. Exact ResNet18-D4 architectural equivariance/invariance verification.
    arch_check = verify_resnet18_d4_equivariance(
        base_channels=16 if is_synthetic_smoke else 64,
        img_size=32 if is_synthetic_smoke else 64,
        gn_groups=8,
        seed=9300,
    )

    # 2. Construct realistic anisotropic high-cond (~700) 10-class EuroSAT-scale features.
    rng = np.random.default_rng(9301)
    n_fit = 1200 if is_synthetic_smoke else 2500
    n_eval = 2400 if is_synthetic_smoke else 5400
    d = 16 if is_synthetic_smoke else 32
    n_classes = EUROSAT_NUM_CLASSES

    y_fit = np.tile(np.arange(n_classes), n_fit // n_classes + 1)[:n_fit].astype(np.int64)
    y_eval = np.tile(np.arange(n_classes), n_eval // n_classes + 1)[:n_eval].astype(np.int64)
    rng.shuffle(y_fit)
    rng.shuffle(y_eval)
    w_fit = _class_balanced_weights(y_fit, n_classes)
    w_eval = _class_balanced_weights(y_eval, n_classes)

    # High-condition-number correlated latent space (matching EXP-090 EuroSAT cnn_d32 cond ~ 690):
    # informative low-rank class structure + secondary modes mixed across correlated directions.
    centers = np.zeros((n_classes, d), dtype=np.float64)
    k_main = 8
    k_mid = max(4, d // 4)
    centers[:, :k_main] = rng.normal(0.0, 2.2, size=(n_classes, k_main))
    centers[:, k_main : k_main + k_mid] = rng.normal(0.0, 0.9, size=(n_classes, k_mid))
    sig_scales = np.geomspace(1.0, 26.0, d)  # cond(cov) ~ 676

    u_rand, _ = np.linalg.qr(rng.normal(size=(d, d)))
    mix_mat = sig_scales[None, :] * u_rand
    x_fit = (centers[y_fit] + rng.normal(0.0, 1.0, size=(n_fit, d))) @ mix_mat.T
    x_eval = (centers[y_eval] + rng.normal(0.0, 1.0, size=(n_eval, d))) @ mix_mat.T

    # Build 3 strict invertible linear transforms:
    #   (a) extreme diagonal rescaling (kappa = 1e6),
    #   (b) Haar-random orthogonal rotation,
    #   (c) general invertible PCA whitening (exact EXP-090 failure trigger!).
    diag_scales = np.geomspace(1e-3, 1e3, d)
    diag_mat = np.diag(diag_scales)
    orth_mat, _ = np.linalg.qr(rng.normal(size=(d, d)))
    wh_emp = WeightedWhitener.fit(x_fit, w_fit)
    pca_whiten_mat = wh_emp.inv_sd[:, None] * wh_emp.proj  # (d, d) invertible

    transforms: dict[str, Float] = {
        "identity": np.eye(d, dtype=np.float64),
        "diagonal_extreme_1e6": diag_mat,
        "orthogonal_haar": orth_mat,
        "general_invertible_pca_whiten": pca_whiten_mat,
    }

    n_folds = 3 if is_synthetic_smoke else 5
    rf_trees = 240 if is_synthetic_smoke else 300
    rf_depth = 7

    # Evaluate legacy EXP-090 fixed-ridge (0.1, common-RMS) vs EXP-093 whitened CV probes.
    legacy_ridge_acc: dict[str, float] = {}
    new_cv_ridge_acc: dict[str, float] = {}
    new_cv_logreg_acc: dict[str, float] = {}
    new_knn_acc: dict[str, float] = {}
    new_cv_ridge_lam: dict[str, float] = {}
    new_cv_logreg_lam: dict[str, float] = {}

    for tname, mat in transforms.items():
        xf = x_fit @ mat
        xe = x_eval @ mat

        p_leg = classify_multiclass(xf, y_fit, w_fit, xe, n_classes=n_classes)
        legacy_ridge_acc[tname] = float(((p_leg == y_eval).astype(np.float64) @ w_eval) * 100.0)

        p_ri, m_ri = fit_cv_ridge_probe(xf, y_fit, w_fit, xe, n_classes=n_classes, n_folds=n_folds)
        new_cv_ridge_acc[tname] = float(((p_ri == y_eval).astype(np.float64) @ w_eval) * 100.0)
        new_cv_ridge_lam[tname] = float(m_ri["best_lambda"])

        p_lr, m_lr = fit_cv_logreg_probe(xf, y_fit, w_fit, xe, n_classes=n_classes, n_folds=n_folds)
        new_cv_logreg_acc[tname] = float(((p_lr == y_eval).astype(np.float64) @ w_eval) * 100.0)
        new_cv_logreg_lam[tname] = float(m_lr["best_lambda"])

        p_knn, _ = fit_whitened_knn_probe(xf, y_fit, w_fit, xe, n_classes=n_classes, k=15)
        new_knn_acc[tname] = float(((p_knn == y_eval).astype(np.float64) @ w_eval) * 100.0)

    def _max_drift_from_id(acc_map: dict[str, float]) -> float:
        base = acc_map["identity"]
        return max(abs(v - base) for k, v in acc_map.items() if k != "identity")

    legacy_ridge_max_drift = _max_drift_from_id(legacy_ridge_acc)
    new_ridge_max_drift = _max_drift_from_id(new_cv_ridge_acc)
    new_logreg_max_drift = _max_drift_from_id(new_cv_logreg_acc)
    new_knn_max_drift = _max_drift_from_id(new_knn_acc)

    # RF reseeding stability test across independent RNG seeds (legacy 32-tree vs hygienic RF).
    rf_seeds = (101, 202, 303) if is_synthetic_smoke else (101, 202, 303, 404, 505)
    legacy_rf_accs: list[float] = []
    hygienic_rf_accs: list[float] = []
    for s in rf_seeds:
        p_rf_old = fit_rf_probe_hygienic(
            x_fit, y_fit, w_fit, x_eval,
            n_classes=n_classes, seed=s, n_trees=16 if is_synthetic_smoke else 32, max_depth=6, n_thresholds=15, whiten=True,
        )
        legacy_rf_accs.append(float(((p_rf_old == y_eval).astype(np.float64) @ w_eval) * 100.0))

        p_rf_new = fit_rf_probe_hygienic(
            x_fit, y_fit, w_fit, x_eval,
            n_classes=n_classes, seed=s, n_trees=rf_trees, max_depth=rf_depth, min_samples_leaf=4, n_thresholds=15, whiten=True,
        )
        hygienic_rf_accs.append(float(((p_rf_new == y_eval).astype(np.float64) @ w_eval) * 100.0))

    # Verify exact diagonal-scale invariance of hygienic RF under fixed seed.
    p_rf_diag = fit_rf_probe_hygienic(
        x_fit @ diag_mat, y_fit, w_fit, x_eval @ diag_mat,
        n_classes=n_classes, seed=rf_seeds[0], n_trees=rf_trees, max_depth=rf_depth, min_samples_leaf=4, n_thresholds=15, whiten=True,
    )
    rf_diag_acc = float(((p_rf_diag == y_eval).astype(np.float64) @ w_eval) * 100.0)
    rf_diag_drift_pp = abs(rf_diag_acc - hygienic_rf_accs[0])

    legacy_rf_max_reseed_drift = float(max(legacy_rf_accs) - min(legacy_rf_accs))
    hygienic_rf_max_reseed_drift = float(max(hygienic_rf_accs) - min(hygienic_rf_accs))

    # Also verify ResNet18-D4 feature rescale invariance on a mini synthetic EuroSAT batch.
    syn_b = make_synthetic_eurosat_d4_exp093(seed=9302, n_train=60, n_val=60, n_test=60, img_size=32)
    seed_everything(9302)
    mini_trunk = ResNet18D4Trunk(in_ch=3, base_channels=16, gn_groups=8)
    z_rn = encode_gap_batched(mini_trunk, torch.from_numpy(syn_b.x_rgb), device=torch.device("cpu"), batch_size=60, use_amp_bf16=False)
    rn_d = z_rn.shape[1]
    rn_diag = np.diag(np.geomspace(1e-3, 1e3, rn_d))
    w_sv = _class_balanced_weights(syn_b.labels[syn_b.val_rows], n_classes)
    w_st = _class_balanced_weights(syn_b.labels[syn_b.test_rows], n_classes)
    rn_lr_0, _ = fit_cv_logreg_probe(z_rn[syn_b.val_rows], syn_b.labels[syn_b.val_rows], w_sv, z_rn[syn_b.test_rows], n_classes=n_classes, n_folds=3)
    rn_lr_d, _ = fit_cv_logreg_probe(z_rn[syn_b.val_rows] @ rn_diag, syn_b.labels[syn_b.val_rows], w_sv, z_rn[syn_b.test_rows] @ rn_diag, n_classes=n_classes, n_folds=3)
    rn_ri_0, _ = fit_cv_ridge_probe(z_rn[syn_b.val_rows], syn_b.labels[syn_b.val_rows], w_sv, z_rn[syn_b.test_rows], n_classes=n_classes, n_folds=3)
    rn_ri_d, _ = fit_cv_ridge_probe(z_rn[syn_b.val_rows] @ rn_diag, syn_b.labels[syn_b.val_rows], w_sv, z_rn[syn_b.test_rows] @ rn_diag, n_classes=n_classes, n_folds=3)
    resnet_logreg_rescale_drift_pp = float(abs((((rn_lr_0 == syn_b.labels[syn_b.test_rows]) @ w_st) - ((rn_lr_d == syn_b.labels[syn_b.test_rows]) @ w_st)) * 100.0))
    resnet_ridge_rescale_drift_pp = float(abs((((rn_ri_0 == syn_b.labels[syn_b.test_rows]) @ w_st) - ((rn_ri_d == syn_b.labels[syn_b.test_rows]) @ w_st)) * 100.0))

    max_linear_logistic_rescale_drift_pp = max(
        new_ridge_max_drift,
        new_logreg_max_drift,
        resnet_logreg_rescale_drift_pp,
        resnet_ridge_rescale_drift_pp,
    )

    g0_rescale_pass = max_linear_logistic_rescale_drift_pp <= G0_MAX_RESCALE_DRIFT_PP
    g0_rf_pass = (hygienic_rf_max_reseed_drift <= G0_MAX_RF_RESEED_DRIFT_PP) and (rf_diag_drift_pp <= 1e-9)
    g0_arch_pass = bool(arch_check["passed_lt_1e4"])
    g0_passed = bool(g0_rescale_pass and g0_rf_pass and g0_arch_pass)

    elapsed = time.monotonic() - started
    return {
        "exp_id": "EXP-093",
        "stage": StageChoice.G0_PROBE_CHECK.value,
        "mode": "synthetic_smoke" if is_synthetic_smoke else "real",
        "hardware": f"CPU / {platform.machine()}",
        "elapsed_seconds": elapsed,
        "execution": {
            "git_sha": _git_sha_safe(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
        },
        "exp090_audit_reanalysis": audit_exp090_eurosat_json(exp090_json_path),
        "resnet18_d4_equivariance_check": arch_check,
        "sentinel2_band_disjointness": {
            "rgb": list(EUROSAT_RGB_INDICES),
            "pretext_nir_swir": list(EUROSAT_TARGET_INDICES),
            "held_out_red_edge": list(EUROSAT_RED_EDGE_INDICES),
            "cirrus_excluded": EUROSAT_CIRRUS_INDEX,
            "red_edge_disjoint_from_rgb_and_pretext": True,
        },
        "probe_hygiene_stress_test": {
            "n_fit": n_fit,
            "n_eval": n_eval,
            "feature_dim": d,
            "rf_n_trees_hygienic": rf_trees,
            "legacy_exp090_fixed_ridge_acc_pct": legacy_ridge_acc,
            "legacy_exp090_fixed_ridge_max_drift_pp": legacy_ridge_max_drift,
            "exp093_cv_ridge_acc_pct": new_cv_ridge_acc,
            "exp093_cv_ridge_selected_lambda": new_cv_ridge_lam,
            "exp093_cv_ridge_max_drift_pp": new_ridge_max_drift,
            "exp093_cv_logreg_acc_pct": new_cv_logreg_acc,
            "exp093_cv_logreg_selected_lambda": new_cv_logreg_lam,
            "exp093_cv_logreg_max_drift_pp": new_logreg_max_drift,
            "exp093_whitened_knn_acc_pct": new_knn_acc,
            "exp093_whitened_knn_max_drift_pp": new_knn_max_drift,
            "resnet18_feature_logreg_rescale_drift_pp": resnet_logreg_rescale_drift_pp,
            "resnet18_feature_ridge_rescale_drift_pp": resnet_ridge_rescale_drift_pp,
            "legacy_rf_reseed_accs_pct": legacy_rf_accs,
            "legacy_rf_max_reseed_drift_pp": legacy_rf_max_reseed_drift,
            "exp093_rf_hygienic_reseed_accs_pct": hygienic_rf_accs,
            "exp093_rf_hygienic_max_reseed_drift_pp": hygienic_rf_max_reseed_drift,
            "exp093_rf_hygienic_diag_rescale_drift_pp": rf_diag_drift_pp,
        },
        "gates": {
            "G0_rescale_threshold_pp": G0_MAX_RESCALE_DRIFT_PP,
            "G0_rf_reseed_threshold_pp": G0_MAX_RF_RESEED_DRIFT_PP,
            "max_linear_logistic_rescale_drift_pp": max_linear_logistic_rescale_drift_pp,
            "max_rf_reseed_drift_pp": hygienic_rf_max_reseed_drift,
            "G0_rescale_pass": g0_rescale_pass,
            "G0_rf_pass": g0_rf_pass,
            "G0_arch_d4_pass": g0_arch_pass,
            "G0_pass": g0_passed,
        },
        "verdict": "G0_PASS_PROBES_HYGIENIC" if g0_passed else "G0_FAIL_FIX_PROBES_BEFORE_GPU",
    }


# ---------------------------------------------------------------------------
# Stage A: ResNet-18 EuroSAT-D4 Map Pretext Gate (G1-G3, 3 Seeds, <= $1.50)
# ---------------------------------------------------------------------------


def evaluate_stageA_gates(
    *,
    g0_pass: bool,
    integrity_ok: bool,
    a_sync_gap_bal_accs: list[float],
    b_inv_gap_bal_accs: list[float],
    untrained_gap_bal_accs: list[float],
    a_sync_re_r2s: list[float],
    b_inv_re_r2s: list[float],
) -> dict[str, Any]:
    """Evaluate preregistered sequential gates G0 -> G1 -> G2 -> G3 with exact seed-level t-CIs."""
    if not integrity_ok:
        return {
            "G0_pass": g0_pass,
            "G1_pass": False,
            "G2_pass": False,
            "G3_pass": False,
            "all_stageA_gates_pass": False,
            "allow_stageB": False,
            "verdict": StageAVerdict.INVALID_INTEGRITY.value,
        }
    if not g0_pass:
        return {
            "G0_pass": False,
            "G1_pass": False,
            "G2_pass": False,
            "G3_pass": False,
            "all_stageA_gates_pass": False,
            "allow_stageB": False,
            "verdict": StageAVerdict.STOP_G0_PROBE_HYGIENE_FAILED.value,
        }

    a_sync_stat = seed_t_summary(a_sync_gap_bal_accs, scale=100.0)
    a_minus_u = paired_seed_contrast(a_sync_gap_bal_accs, untrained_gap_bal_accs, as_pp=True)
    re_a_minus_b = paired_seed_contrast(a_sync_re_r2s, b_inv_re_r2s, as_pp=False)
    inv_b_minus_a = paired_seed_contrast(b_inv_gap_bal_accs, a_sync_gap_bal_accs, as_pp=True)

    g1_abs_ok = float(a_sync_stat["mean"]) >= G1_MIN_ASYNC_BAL_ACC_PCT
    g1_rel_ok = float(a_minus_u["mean"]) >= G1_MIN_ASYNC_OVER_UNTRAINED_PP and (
        a_minus_u["seed_t_ci95_low"] is None or float(a_minus_u["seed_t_ci95_low"]) > 0.0
    )
    g1_pass = bool(g1_abs_ok and g1_rel_ok)

    g2_mean_ok = float(re_a_minus_b["mean"]) >= G2_MIN_DENSE_R2_GAP
    g2_ci_ok = (
        re_a_minus_b["seed_t_ci95_low"] is not None
        and float(re_a_minus_b["seed_t_ci95_low"]) > G2_MIN_DENSE_R2_CI_LO
    )
    g2_pass = bool(g2_mean_ok and g2_ci_ok)

    g3_mean_ok = float(inv_b_minus_a["mean"]) >= G3_MIN_INV_GAP_PP
    g3_ci_ok = (
        inv_b_minus_a["seed_t_ci95_low"] is not None
        and float(inv_b_minus_a["seed_t_ci95_low"]) > G3_MIN_INV_CI_LO_PP
    )
    g3_pass = bool(g3_mean_ok and g3_ci_ok)

    if not g1_pass:
        verdict = StageAVerdict.STOP_G1_COMPETENCE_TOY_SETTING
    elif not g2_pass:
        verdict = StageAVerdict.STOP_G2_THESIS_A_DEAD_DENSE_VALUE
    elif not g3_pass:
        verdict = StageAVerdict.STOP_G3_GAP_ALREADY_FIXES_IT
    else:
        verdict = StageAVerdict.PASS_PROCEED_TO_STAGEB

    all_pass = bool(g0_pass and g1_pass and g2_pass and g3_pass)
    return {
        "G0_pass": True,
        "G1_competence": {
            "pass": g1_pass,
            "threshold_async_bal_acc_pct": G1_MIN_ASYNC_BAL_ACC_PCT,
            "threshold_async_minus_untrained_pp": G1_MIN_ASYNC_OVER_UNTRAINED_PP,
            "A_sync_gap_bal_acc_pct": a_sync_stat,
            "A_sync_minus_untrained_pp": a_minus_u,
            "abs_ok": g1_abs_ok,
            "rel_ok": g1_rel_ok,
        },
        "G2_dense_value": {
            "pass": g2_pass,
            "threshold_r2_gap": G2_MIN_DENSE_R2_GAP,
            "threshold_ci_low": G2_MIN_DENSE_R2_CI_LO,
            "A_sync_minus_B_inv_red_edge_r2": re_a_minus_b,
            "mean_ok": g2_mean_ok,
            "ci_ok": g2_ci_ok,
        },
        "G3_problem_exists": {
            "pass": g3_pass,
            "threshold_inv_gap_pp": G3_MIN_INV_GAP_PP,
            "threshold_ci_low_pp": G3_MIN_INV_CI_LO_PP,
            "B_inv_minus_A_sync_gap_pp": inv_b_minus_a,
            "mean_ok": g3_mean_ok,
            "ci_ok": g3_ci_ok,
        },
        "G1_pass": g1_pass,
        "G2_pass": g2_pass,
        "G3_pass": g3_pass,
        "all_stageA_gates_pass": all_pass,
        "allow_stageB": all_pass,
        "verdict": verdict.value,
    }


def _strip_corr(probe_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        p: {k: v for k, v in d.items() if k != "correct_vec"}
        for p, d in probe_dict.items()
    }


def run_stageA_gate(
    bundle: Exp093DatasetBundle,
    cfg: Exp093Config,
    *,
    is_synthetic: bool = False,
    g0_payload: dict[str, Any] | None = None,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage A (G1-G3 gate on A_sync, B_inv, untrained across 3 seeds)."""
    started = time.monotonic()
    d4_axioms = verify_d4_group_axioms()
    device = torch.device("cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device))
    if device.type == "cpu":
        torch.set_num_threads(cfg.torch_threads)
    else:
        torch.backends.cudnn.benchmark = True

    if g0_payload is None:
        g0_payload = run_g0_probe_check(is_synthetic_smoke=is_synthetic, torch_threads=cfg.torch_threads)
    g0_pass = bool(g0_payload["gates"]["G0_pass"])

    targets = build_exp093_dense_targets(bundle)
    x_all_t = torch.from_numpy(np.ascontiguousarray(bundle.x_rgb, dtype=np.float32))
    train_rows, val_rows, test_rows = bundle.train_rows, bundle.val_rows, bundle.test_rows
    y_val = bundle.labels[val_rows]
    y_test = bundle.labels[test_rows]
    w_val = _class_balanced_weights(y_val, EUROSAT_NUM_CLASSES)
    w_test = _class_balanced_weights(y_test, EUROSAT_NUM_CLASSES)
    boot_idx = np.random.default_rng(9393).integers(0, len(test_rows), size=(cfg.bootstrap_draws, len(test_rows)))

    # Zero-pretext rgb_summary_12 baseline with G0-hygienic probes.
    rgb_res = evaluate_all_probes(
        bundle.rgb_summary_12[val_rows], y_val, w_val,
        bundle.rgb_summary_12[test_rows], y_test, w_test,
        n_classes=EUROSAT_NUM_CLASSES, probe_seed=93000, cfg=cfg, include_rf=True,
    )

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    arms = (StageAModelArm.A_SYNC, StageAModelArm.B_INV, StageAModelArm.UNTRAINED)
    alphas: dict[StageAModelArm, float | None] = {
        StageAModelArm.A_SYNC: 1.0,
        StageAModelArm.B_INV: 0.0,
        StageAModelArm.UNTRAINED: None,
    }

    per_arm_seed_records: dict[str, list[dict[str, Any]]] = {a.value: [] for a in arms}
    corr_store: dict[tuple[str, str, str], list[Float]] = {}  # (arm, view, probe) -> list[corr_vec]
    max_decomp_err = 0.0
    seed_timings_sec: list[float] = []

    for s_idx, seed_id in enumerate(cfg.stageA_seeds):
        s_start = time.monotonic()
        base_seed = 9300 + int(seed_id) * 100
        for a_idx, arm in enumerate(arms):
            t0 = time.monotonic()
            model, pretext_diag = train_map_pretext_model(
                alpha=alphas[arm],
                x_all_t=x_all_t,
                targets=targets,
                train_rows=train_rows,
                test_rows=test_rows,
                seed=base_seed + a_idx * 17,
                cfg=cfg,
                device=device,
            )
            train_sec = time.monotonic() - t0
            if checkpoint_dir is not None and arm is not StageAModelArm.UNTRAINED:
                torch.save(model.trunk.state_dict(), checkpoint_dir / f"stageA_{arm.value}_seed{seed_id}.pt")

            # 1. GAP features (standalone & concatenated with rgb_summary_12).
            z_gap = encode_gap_batched(model.trunk, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
            z_gap_plus_rgb = np.concatenate([z_gap, bundle.rgb_summary_12], axis=1)

            pr_gap = evaluate_all_probes(
                z_gap[val_rows], y_val, w_val, z_gap[test_rows], y_test, w_test,
                n_classes=EUROSAT_NUM_CLASSES, probe_seed=base_seed + 1000 + a_idx * 50, cfg=cfg, include_rf=True,
            )
            pr_cat = evaluate_all_probes(
                z_gap_plus_rgb[val_rows], y_val, w_val, z_gap_plus_rgb[test_rows], y_test, w_test,
                n_classes=EUROSAT_NUM_CLASSES, probe_seed=base_seed + 2000 + a_idx * 50, cfg=cfg, include_rf=False,
            )

            for p_name, p_dict in pr_gap.items():
                corr_store.setdefault((arm.value, "gap", p_name), []).append(p_dict["correct_vec"])
            for p_name, p_dict in pr_cat.items():
                corr_store.setdefault((arm.value, "gap_plus_rgb", p_name), []).append(p_dict["correct_vec"])

            # 2. Non-circular held-out B05-B07 dense refit R^2 (G2).
            re_eval = eval_dense_red_edge_transfer(
                model.trunk, x_all_t, targets, train_rows, test_rows,
                device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
            )

            # 3. Exact D4 ANOVA phase variance on held-out test_rows GAP.
            z_orb_test = encode_gap_d4_orbit(
                model.trunk, x_all_t[test_rows], device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16
            )
            dec = compute_phase_covariance_decomposition(z_orb_test, weights=w_test)
            max_decomp_err = max(max_decomp_err, float(dec.decomp_max_abs_err))

            per_arm_seed_records[arm.value].append({
                "seed_id": int(seed_id),
                "train_seconds": float(train_sec),
                "pretext_diag": pretext_diag,
                "red_edge_dense_transfer": re_eval,
                "d4_held_phase_var_frac": float(dec.phase_var_frac),
                "d4_decomp_max_abs_err": float(dec.decomp_max_abs_err),
                "gap_probes": _strip_corr(pr_gap),
                "gap_plus_rgb_probes": _strip_corr(pr_cat),
            })

        seed_sec = time.monotonic() - s_start
        seed_timings_sec.append(float(seed_sec))
        print(
            f"[EXP-093 Stage A] seed {seed_id} finished in {seed_sec:.1f}s "
            f"(A_sync GAP {PRIMARY_PROBE.value}={per_arm_seed_records['A_sync'][-1]['gap_probes'][PRIMARY_PROBE.value]['balanced_accuracy_pct']:.2f}%, "
            f"B_inv={per_arm_seed_records['B_inv'][-1]['gap_probes'][PRIMARY_PROBE.value]['balanced_accuracy_pct']:.2f}%, "
            f"untr={per_arm_seed_records['untrained'][-1]['gap_probes'][PRIMARY_PROBE.value]['balanced_accuracy_pct']:.2f}%, "
            f"B05-B07 R2 A={per_arm_seed_records['A_sync'][-1]['red_edge_dense_transfer']['red_edge_r2_total']:.4f} vs "
            f"B={per_arm_seed_records['B_inv'][-1]['red_edge_dense_transfer']['red_edge_r2_total']:.4f})",
            flush=True,
        )

    # Aggregate seed-level summaries for every arm & probe.
    arms_summary: dict[str, Any] = {}
    for arm in arms:
        recs = per_arm_seed_records[arm.value]
        gap_sum: dict[str, Any] = {}
        cat_sum: dict[str, Any] = {}
        for p in STAGEA_PROBES:
            pv = p.value
            gap_sum[pv] = seed_t_summary([r["gap_probes"][pv]["balanced_accuracy"] for r in recs], scale=100.0)
            if pv in recs[0]["gap_plus_rgb_probes"]:
                cat_sum[pv] = seed_t_summary([r["gap_plus_rgb_probes"][pv]["balanced_accuracy"] for r in recs], scale=100.0)
        arms_summary[arm.value] = {
            "gap_balanced_acc_pct": gap_sum,
            "gap_plus_rgb_balanced_acc_pct": cat_sum,
            "red_edge_r2_total": seed_t_summary([r["red_edge_dense_transfer"]["red_edge_r2_total"] for r in recs], scale=1.0),
            "red_edge_r2_spatial_only": seed_t_summary([r["red_edge_dense_transfer"]["red_edge_r2_spatial_only"] for r in recs], scale=1.0),
            "red_edge_r2_orient_only": seed_t_summary([r["red_edge_dense_transfer"]["red_edge_r2_orient_only"] for r in recs], scale=1.0),
            "d4_held_phase_var_frac": seed_t_summary([r["d4_held_phase_var_frac"] for r in recs], scale=1.0),
            "per_seed": recs,
        }

    # Paired contrasts across all probes.
    contrasts_out: dict[str, Any] = {}
    for cname, hi_arm, lo_arm in (
        ("B_inv_minus_A_sync__gap", "B_inv", "A_sync"),
        ("A_sync_minus_untrained__gap", "A_sync", "untrained"),
        ("B_inv_minus_untrained__gap", "B_inv", "untrained"),
    ):
        contrasts_out[cname] = {}
        for p in STAGEA_PROBES:
            pv = p.value
            hi_vals = [r["gap_probes"][pv]["balanced_accuracy"] for r in per_arm_seed_records[hi_arm]]
            lo_vals = [r["gap_probes"][pv]["balanced_accuracy"] for r in per_arm_seed_records[lo_arm]]
            contrasts_out[cname][pv] = paired_seed_contrast(
                hi_vals, lo_vals,
                corr_hi_sn=np.stack(corr_store[(hi_arm, "gap", pv)], axis=0),
                corr_lo_sn=np.stack(corr_store[(lo_arm, "gap", pv)], axis=0),
                w_test_bal=w_test,
                boot_idx=boot_idx,
                as_pp=True,
            )

    contrasts_out["A_sync_minus_B_inv__red_edge_r2_total"] = paired_seed_contrast(
        [r["red_edge_dense_transfer"]["red_edge_r2_total"] for r in per_arm_seed_records["A_sync"]],
        [r["red_edge_dense_transfer"]["red_edge_r2_total"] for r in per_arm_seed_records["B_inv"]],
        as_pp=False,
    )
    contrasts_out["A_sync_minus_B_inv__red_edge_r2_orient_only"] = paired_seed_contrast(
        [r["red_edge_dense_transfer"]["red_edge_r2_orient_only"] for r in per_arm_seed_records["A_sync"]],
        [r["red_edge_dense_transfer"]["red_edge_r2_orient_only"] for r in per_arm_seed_records["B_inv"]],
        as_pp=False,
    )

    integrity_ok = bool(
        d4_axioms["closure_verified"]
        and d4_axioms["inverses_verified"]
        and int(bundle.split_audit["split_overlap"]) == 0
        and max_decomp_err <= 1e-6
    )

    gates_out = evaluate_stageA_gates(
        g0_pass=g0_pass,
        integrity_ok=integrity_ok,
        a_sync_gap_bal_accs=[r["gap_probes"][PRIMARY_PROBE.value]["balanced_accuracy"] for r in per_arm_seed_records["A_sync"]],
        b_inv_gap_bal_accs=[r["gap_probes"][PRIMARY_PROBE.value]["balanced_accuracy"] for r in per_arm_seed_records["B_inv"]],
        untrained_gap_bal_accs=[r["gap_probes"][PRIMARY_PROBE.value]["balanced_accuracy"] for r in per_arm_seed_records["untrained"]],
        a_sync_re_r2s=[r["red_edge_dense_transfer"]["red_edge_r2_total"] for r in per_arm_seed_records["A_sync"]],
        b_inv_re_r2s=[r["red_edge_dense_transfer"]["red_edge_r2_total"] for r in per_arm_seed_records["B_inv"]],
    )

    elapsed = time.monotonic() - started
    return {
        "exp_id": "EXP-093",
        "stage": StageChoice.STAGEA_GATE.value,
        "mode": "synthetic_smoke" if is_synthetic else "real",
        "primary_probe": PRIMARY_PROBE.value,
        "hardware": f"{device.type.upper()} / {platform.machine()}",
        "elapsed_seconds": elapsed,
        "compute_hours": elapsed / 3600.0,
        "seed_timings_seconds": seed_timings_sec,
        "execution": {
            "git_sha": _git_sha_safe(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": str(device),
        },
        "config": asdict(cfg),
        "costs": describe_exp093_costs(img_size=int(bundle.x_rgb.shape[-1]), base_channels=cfg.base_channels, gn_groups=cfg.gn_groups),
        "d4_axioms": d4_axioms,
        "target_invariance_max_err": float(targets.max_inv_err),
        "max_decomp_err": float(max_decomp_err),
        "split_audit": bundle.split_audit,
        "provenance": bundle.provenance,
        "g0_summary": g0_payload["gates"],
        "zero_pretext_baselines": {"rgb_summary_12": _strip_corr(rgb_res)},
        "arms": arms_summary,
        "contrasts": contrasts_out,
        "gates": gates_out,
        "verdict": gates_out["verdict"],
    }


# ---------------------------------------------------------------------------
# Stage B: Strict Gate Enforcement + Full 5-Readout / Joint-Trunk Suite (G4-G5)
# ---------------------------------------------------------------------------


def verify_stageA_gate_allows_stageB(stageA_payload: dict[str, Any]) -> tuple[bool, str]:
    """Strictly verify G0 + G1 + G2 + G3 all passed before allowing Stage B GPU execution."""
    gates = stageA_payload.get("gates", {})
    g0 = bool(gates.get("G0_pass", False))
    g1 = bool(gates.get("G1_pass", False))
    g2 = bool(gates.get("G2_pass", False))
    g3 = bool(gates.get("G3_pass", False))
    allow = bool(gates.get("allow_stageB", False)) and g0 and g1 and g2 and g3
    if allow:
        return True, "Stage A gates G0+G1+G2+G3 ALL PASSED; Stage B authorized."
    failed = [name for name, ok in (("G0", g0), ("G1", g1), ("G2", g2), ("G3", g3)) if not ok]
    return (
        False,
        f"Stage B STRICTLY BLOCKED: Stage A verdict={stageA_payload.get('verdict')} "
        f"(failed gates: {failed}). Do not spend Stage B budget.",
    )


def evaluate_stageB_gates(
    *,
    head_unw_accs: list[float],
    gap_1x_accs: list[float],
    gap_8view_accs: list[float],
    b_inv_accs: list[float],
    joint_inv_accs: list[float],
    a_sync_re_r2s: list[float],
    joint_re_r2s: list[float],
) -> dict[str, Any]:
    """Evaluate preregistered G4 (method needed) and G5 (not dominated by joint trunk)."""
    c_vs_gap = paired_seed_contrast(head_unw_accs, gap_1x_accs, as_pp=True)
    c_vs_8v = paired_seed_contrast(head_unw_accs, gap_8view_accs, as_pp=True)

    g4_beats_gap = (
        float(c_vs_gap["mean"]) >= G4_MIN_HEAD_GAIN_PP
        and c_vs_gap["seed_t_ci95_low"] is not None
        and float(c_vs_gap["seed_t_ci95_low"]) > G4_MIN_HEAD_CI_LO_PP
    )
    g4_beats_8view = (
        float(c_vs_8v["mean"]) >= G4_MIN_HEAD_GAIN_PP
        and c_vs_8v["seed_t_ci95_low"] is not None
        and float(c_vs_8v["seed_t_ci95_low"]) > G4_MIN_HEAD_CI_LO_PP
    )
    g4_pass = bool(g4_beats_gap and g4_beats_8view)

    c_joint_inv_def = paired_seed_contrast(b_inv_accs, joint_inv_accs, as_pp=True)
    c_head_vs_joint = paired_seed_contrast(head_unw_accs, joint_inv_accs, as_pp=True)
    c_joint_dense_def = paired_seed_contrast(a_sync_re_r2s, joint_re_r2s, as_pp=False)

    g5_inv_worse = float(c_joint_inv_def["mean"]) >= G5_MIN_JOINT_INV_DEFICIT_PP
    g5_dense_worse = float(c_joint_dense_def["mean"]) >= G5_MIN_JOINT_DENSE_DEFICIT_R2
    g5_pass = bool(g5_inv_worse or g5_dense_worse)

    if not g4_pass:
        verdict = StageBVerdict.METHOD_CLAIM_DROPPED_G4_FAILED
    elif not g5_pass:
        verdict = StageBVerdict.THESIS_A_FROZEN_RELEASED_TRUNKS_ONLY
    else:
        verdict = StageBVerdict.THESIS_A_FULL_CONFIRMED

    return {
        "G4_method_needed": {
            "pass": g4_pass,
            "threshold_pp": G4_MIN_HEAD_GAIN_PP,
            "beats_gap_1x": g4_beats_gap,
            "beats_gap_8view_probe": g4_beats_8view,
            "head_minus_gap_1x_pp": c_vs_gap,
            "head_minus_gap_8view_probe_pp": c_vs_8v,
        },
        "G5_not_dominated_by_joint": {
            "pass": g5_pass,
            "threshold_inv_deficit_pp": G5_MIN_JOINT_INV_DEFICIT_PP,
            "threshold_dense_deficit_r2": G5_MIN_JOINT_DENSE_DEFICIT_R2,
            "joint_inv_worse_ge_2pp": g5_inv_worse,
            "joint_dense_worse_ge_0p05": g5_dense_worse,
            "B_inv_minus_joint_inv_pp": c_joint_inv_def,
            "distilled_head_minus_joint_inv_pp": c_head_vs_joint,
            "A_sync_minus_joint_red_edge_r2": c_joint_dense_def,
        },
        "G4_pass": g4_pass,
        "G5_pass": g5_pass,
        "verdict": verdict.value,
    }


def run_stageB_full(
    bundle: Exp093DatasetBundle,
    cfg: Exp093Config,
    *,
    stageA_payload: dict[str, Any],
    is_synthetic: bool = False,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage B full 5-readout / joint-trunk / aux-competitor suite (ONLY if Stage A passed!)."""
    allowed, reason = verify_stageA_gate_allows_stageB(stageA_payload)
    if not allowed:
        raise RuntimeError(reason)

    started = time.monotonic()
    device = torch.device("cuda" if (cfg.device == "auto" and torch.cuda.is_available()) else ("cpu" if cfg.device == "auto" else cfg.device))
    if device.type == "cpu":
        torch.set_num_threads(cfg.torch_threads)
    else:
        torch.backends.cudnn.benchmark = True

    targets = build_exp093_dense_targets(bundle)
    x_all_t = torch.from_numpy(np.ascontiguousarray(bundle.x_rgb, dtype=np.float32))
    train_rows, val_rows, test_rows = bundle.train_rows, bundle.val_rows, bundle.test_rows
    y_val = bundle.labels[val_rows]
    y_test = bundle.labels[test_rows]
    w_val = _class_balanced_weights(y_val, EUROSAT_NUM_CLASSES)
    w_test = _class_balanced_weights(y_test, EUROSAT_NUM_CLASSES)

    # Pre-expand 8-view labels/weights/groups for Readout 2 (zero CV tile leakage!).
    n_val = len(val_rows)
    y_val_8v = np.repeat(y_val, D4_ORDER)
    w_val_8v = np.repeat(w_val, D4_ORDER) / float(D4_ORDER)
    groups_val_8v = np.repeat(np.arange(n_val, dtype=np.int64), D4_ORDER)
    rgb_val_8v = np.repeat(bundle.rgb_summary_12[val_rows], D4_ORDER, axis=0)

    def _eval_embed_primary_and_secondary(z_all: Float, p_seed: int, *, include_rf: bool = False) -> dict[str, Any]:
        pr = evaluate_all_probes(
            z_all[val_rows], y_val, w_val, z_all[test_rows], y_test, w_test,
            n_classes=EUROSAT_NUM_CLASSES, probe_seed=p_seed, cfg=cfg, include_rf=include_rf,
        )
        z_cat = np.concatenate([z_all, bundle.rgb_summary_12], axis=1)
        pr_cat = evaluate_all_probes(
            z_cat[val_rows], y_val, w_val, z_cat[test_rows], y_test, w_test,
            n_classes=EUROSAT_NUM_CLASSES, probe_seed=p_seed + 13, cfg=cfg, include_rf=False,
        )
        return {"standalone": _strip_corr(pr), "plus_rgb_summary_12": _strip_corr(pr_cat)}

    def _eval_8view_probe(z_val_orb: Float, z_test_1x: Float, p_seed: int) -> dict[str, Any]:
        x_tr_8v = z_val_orb.reshape(n_val * D4_ORDER, -1)
        pr = evaluate_all_probes(
            x_tr_8v, y_val_8v, w_val_8v, z_test_1x, y_test, w_test,
            n_classes=EUROSAT_NUM_CLASSES, probe_seed=p_seed, cfg=cfg, groups=groups_val_8v, include_rf=False,
        )
        x_tr_8v_cat = np.concatenate([x_tr_8v, rgb_val_8v], axis=1)
        x_te_cat = np.concatenate([z_test_1x, bundle.rgb_summary_12[test_rows]], axis=1)
        pr_cat = evaluate_all_probes(
            x_tr_8v_cat, y_val_8v, w_val_8v, x_te_cat, y_test, w_test,
            n_classes=EUROSAT_NUM_CLASSES, probe_seed=p_seed + 13, cfg=cfg, groups=groups_val_8v, include_rf=False,
        )
        return {"standalone": _strip_corr(pr), "plus_rgb_summary_12": _strip_corr(pr_cat)}

    core_records: dict[str, list[dict[str, Any]]] = {
        "A_sync": [],
        "B_inv": [],
        "joint_trunk": [],
    }
    readout_records: dict[str, list[dict[str, Any]]] = {r.value: [] for r in FrozenASyncReadout}

    # --- 1. Core 5-seed models: A_sync (+ 5 readouts & whitening ablation), B_inv, joint_trunk ---
    for seed_id in cfg.stageB_core_seeds:
        base_seed = 9300 + int(seed_id) * 100

        # A_sync (reuse Stage A trunk checkpoint if present).
        a_ckpt = (checkpoint_dir / f"stageA_A_sync_seed{seed_id}.pt") if checkpoint_dir is not None else None
        if a_ckpt is not None and a_ckpt.exists():
            a_trunk = ResNet18D4Trunk(in_ch=3, base_channels=cfg.base_channels, gn_groups=cfg.gn_groups).to(device)
            a_trunk.load_state_dict(torch.load(a_ckpt, map_location=device, weights_only=True))
            a_trunk.eval()
        else:
            a_model, _ = train_map_pretext_model(
                alpha=1.0, x_all_t=x_all_t, targets=targets, train_rows=train_rows, test_rows=test_rows,
                seed=base_seed + 0 * 17, cfg=cfg, device=device,
            )
            a_trunk = a_model.trunk

        a_re = eval_dense_red_edge_transfer(
            a_trunk, x_all_t, targets, train_rows, test_rows,
            device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
        )
        z_a_gap = encode_gap_batched(a_trunk, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
        z_a_orb_all = encode_gap_d4_orbit(a_trunk, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
        z_a_orb_mean = z_a_orb_all.mean(axis=1)
        a_dec = compute_phase_covariance_decomposition(z_a_orb_all[test_rows], weights=w_test)

        # Readout 1: Plain GAP (1x)
        r1 = _eval_embed_primary_and_secondary(z_a_gap, base_seed + 4100)
        readout_records[FrozenASyncReadout.GAP_1X.value].append({
            "seed_id": int(seed_id), "probes": r1, "d4_held_phase_var_frac": float(a_dec.phase_var_frac)
        })

        # Readout 2: GAP + probe trained on all 8 D4 views (1x inference!)
        r2 = _eval_8view_probe(z_a_orb_all[val_rows], z_a_gap[test_rows], base_seed + 4200)
        readout_records[FrozenASyncReadout.GAP_8VIEW_PROBE_1X.value].append({
            "seed_id": int(seed_id), "probes": r2, "d4_held_phase_var_frac": float(a_dec.phase_var_frac)
        })

        # Readout 3: 8x D4 orbit mean (8x inference)
        r3 = _eval_embed_primary_and_secondary(z_a_orb_mean, base_seed + 4300)
        readout_records[FrozenASyncReadout.ORBIT_MEAN_8X.value].append({
            "seed_id": int(seed_id), "probes": r3, "d4_held_phase_var_frac": 0.0
        })

        # Readout 4 (PRIMARY): Distilled small invariant head on frozen A_sync map (unwhitened target)
        tgt_unw, tgt_unw_meta = build_orbit_distill_target(z_a_orb_mean, train_rows, whiten=False)
        head_unw = train_distilled_small_head(
            a_trunk, x_all_t, tgt_unw, train_rows, seed=base_seed + 4400, cfg=cfg, device=device
        )
        z_head_unw = encode_head_on_trunk_batched(
            a_trunk, head_unw, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16
        )
        z_head_unw_orb_te = encode_head_d4_orbit(
            a_trunk, head_unw, x_all_t[test_rows], device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16
        )
        r4_unw = _eval_embed_primary_and_secondary(z_head_unw, base_seed + 4450)
        readout_records[FrozenASyncReadout.DISTILLED_HEAD_UNWHITENED.value].append({
            "seed_id": int(seed_id),
            "probes": r4_unw,
            "target_meta": tgt_unw_meta,
            "distill_test_r2": float(weighted_r2(tgt_unw[test_rows], z_head_unw[test_rows], w_test)),
            "d4_held_phase_var_frac": float(compute_phase_covariance_decomposition(z_head_unw_orb_te, weights=w_test).phase_var_frac),
        })

        # Readout 4 (EXPLICIT WHITENING ABLATION): Distilled small head with PCA-whitened orbit target
        tgt_whi, tgt_whi_meta = build_orbit_distill_target(z_a_orb_mean, train_rows, whiten=True)
        head_whi = train_distilled_small_head(
            a_trunk, x_all_t, tgt_whi, train_rows, seed=base_seed + 4500, cfg=cfg, device=device
        )
        z_head_whi = encode_head_on_trunk_batched(
            a_trunk, head_whi, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16
        )
        z_head_whi_orb_te = encode_head_d4_orbit(
            a_trunk, head_whi, x_all_t[test_rows], device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16
        )
        r4_whi = _eval_embed_primary_and_secondary(z_head_whi, base_seed + 4550)
        readout_records[FrozenASyncReadout.DISTILLED_HEAD_WHITENED.value].append({
            "seed_id": int(seed_id),
            "probes": r4_whi,
            "target_meta": tgt_whi_meta,
            "distill_test_r2": float(weighted_r2(tgt_whi[test_rows], z_head_whi[test_rows], w_test)),
            "d4_held_phase_var_frac": float(compute_phase_covariance_decomposition(z_head_whi_orb_te, weights=w_test).phase_var_frac),
        })

        # Readout 5: Separate 1x ResNet18D4 student (charged at 2.00x serving cost)
        stud_trunk, stud_proj = train_separate_distilled_student(
            x_all_t, tgt_unw, train_rows, seed=base_seed + 4600, cfg=cfg, device=device
        )
        stud_trunk.eval()
        stud_proj.eval()
        s_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for st in range(0, x_all_t.shape[0], cfg.encode_batch_size):
                xb = x_all_t[st : st + cfg.encode_batch_size].to(device, non_blocking=True)
                with _amp_ctx(device, cfg.use_amp_bf16):
                    zb = stud_proj(stud_trunk.forward_gap(xb))
                s_chunks.append(zb.float().cpu().numpy().astype(np.float64))
        z_stud = np.concatenate(s_chunks, axis=0)
        r5 = _eval_embed_primary_and_secondary(z_stud, base_seed + 4650)
        readout_records[FrozenASyncReadout.SEPARATE_STUDENT_2X.value].append({
            "seed_id": int(seed_id),
            "probes": r5,
            "distill_test_r2": float(weighted_r2(tgt_unw[test_rows], z_stud[test_rows], w_test)),
        })

        core_records["A_sync"].append({
            "seed_id": int(seed_id),
            "red_edge_dense_transfer": a_re,
            "d4_held_phase_var_frac": float(a_dec.phase_var_frac),
            "gap_probes": r1,
        })

        # B_inv (reuse Stage A checkpoint if present).
        b_ckpt = (checkpoint_dir / f"stageA_B_inv_seed{seed_id}.pt") if checkpoint_dir is not None else None
        if b_ckpt is not None and b_ckpt.exists():
            b_trunk = ResNet18D4Trunk(in_ch=3, base_channels=cfg.base_channels, gn_groups=cfg.gn_groups).to(device)
            b_trunk.load_state_dict(torch.load(b_ckpt, map_location=device, weights_only=True))
            b_trunk.eval()
        else:
            b_model, _ = train_map_pretext_model(
                alpha=0.0, x_all_t=x_all_t, targets=targets, train_rows=train_rows, test_rows=test_rows,
                seed=base_seed + 1 * 17, cfg=cfg, device=device,
            )
            b_trunk = b_model.trunk

        b_re = eval_dense_red_edge_transfer(
            b_trunk, x_all_t, targets, train_rows, test_rows,
            device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
        )
        z_b_gap = encode_gap_batched(b_trunk, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
        z_b_orb_te = encode_gap_d4_orbit(b_trunk, x_all_t[test_rows], device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
        core_records["B_inv"].append({
            "seed_id": int(seed_id),
            "red_edge_dense_transfer": b_re,
            "d4_held_phase_var_frac": float(compute_phase_covariance_decomposition(z_b_orb_te, weights=w_test).phase_var_frac),
            "gap_probes": _eval_embed_primary_and_secondary(z_b_gap, base_seed + 4700),
        })

        # Joint trunk (5 seeds; G5 competitor).
        j_model = train_joint_trunk_model(
            x_all_t=x_all_t, targets=targets, train_rows=train_rows, seed=base_seed + 4800, cfg=cfg, device=device
        )
        j_re = eval_dense_red_edge_transfer(
            j_model.trunk, x_all_t, targets, train_rows, test_rows,
            device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
        )
        z_j_inv = encode_head_on_trunk_batched(
            j_model.trunk, j_model.inv_head, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16
        )
        z_j_gap = encode_gap_batched(j_model.trunk, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
        z_j_inv_orb_te = encode_head_d4_orbit(
            j_model.trunk, j_model.inv_head, x_all_t[test_rows], device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16
        )
        core_records["joint_trunk"].append({
            "seed_id": int(seed_id),
            "red_edge_dense_transfer": j_re,
            "d4_inv_head_phase_var_frac": float(compute_phase_covariance_decomposition(z_j_inv_orb_te, weights=w_test).phase_var_frac),
            "inv_head_probes": _eval_embed_primary_and_secondary(z_j_inv, base_seed + 4850),
            "gap_probes": _eval_embed_primary_and_secondary(z_j_gap, base_seed + 4870),
        })

    # --- 2. Auxiliary 3-seed arms: vec32_A_sync, vec32_B_inv, A_mix_025, vicreg_d4, supervised_ceiling ---
    aux_records: dict[str, list[dict[str, Any]]] = {
        "vec32_A_sync": [],
        "vec32_B_inv": [],
        "A_mix_025": [],
        "vicreg_d4": [],
        "supervised_ceiling": [],
    }
    for seed_id in cfg.stageB_aux_seeds:
        base_seed = 9300 + int(seed_id) * 100

        # vec32_A_sync & vec32_B_inv
        for v_name, v_alpha, off in (("vec32_A_sync", 1.0, 5100), ("vec32_B_inv", 0.0, 5200)):
            vm = train_vec32_pretext_model(
                alpha=v_alpha, x_all_t=x_all_t, targets=targets, train_rows=train_rows,
                seed=base_seed + off, cfg=cfg, device=device,
            )
            chunks_v: list[np.ndarray] = []
            with torch.no_grad():
                for st in range(0, x_all_t.shape[0], cfg.encode_batch_size):
                    xb = x_all_t[st : st + cfg.encode_batch_size].to(device, non_blocking=True)
                    with _amp_ctx(device, cfg.use_amp_bf16):
                        zb = vm.encode_vec(xb)
                    chunks_v.append(zb.float().cpu().numpy().astype(np.float64))
            z_vec = np.concatenate(chunks_v, axis=0)
            v_re = eval_dense_red_edge_transfer(
                vm.trunk, x_all_t, targets, train_rows, test_rows,
                device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
            )
            aux_records[v_name].append({
                "seed_id": int(seed_id),
                "red_edge_dense_transfer": v_re,
                "vec32_probes": _eval_embed_primary_and_secondary(z_vec, base_seed + off + 20),
            })

        # A_mix_025
        m25, _ = train_map_pretext_model(
            alpha=0.25, x_all_t=x_all_t, targets=targets, train_rows=train_rows, test_rows=test_rows,
            seed=base_seed + 5300, cfg=cfg, device=device,
        )
        z_m25 = encode_gap_batched(m25.trunk, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
        aux_records["A_mix_025"].append({
            "seed_id": int(seed_id),
            "red_edge_dense_transfer": eval_dense_red_edge_transfer(
                m25.trunk, x_all_t, targets, train_rows, test_rows,
                device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
            ),
            "gap_probes": _eval_embed_primary_and_secondary(z_m25, base_seed + 5320),
        })

        # VICReg + D4
        vr = train_vicreg_d4_model(
            x_all_t=x_all_t, train_rows=train_rows, seed=base_seed + 5400, cfg=cfg, device=device
        )
        z_vr = encode_gap_batched(vr.trunk, x_all_t, device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16)
        aux_records["vicreg_d4"].append({
            "seed_id": int(seed_id),
            "red_edge_dense_transfer": eval_dense_red_edge_transfer(
                vr.trunk, x_all_t, targets, train_rows, test_rows,
                device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
            ),
            "gap_probes": _eval_embed_primary_and_secondary(z_vr, base_seed + 5420),
        })

        # Supervised ceiling (label-matched on val_rows)
        sup_trunk, _, sup_bal = train_supervised_ceiling(
            x_all_t=x_all_t, labels=bundle.labels, val_rows=val_rows, test_rows=test_rows,
            w_test_bal=w_test, seed=base_seed + 5500, cfg=cfg, device=device,
        )
        aux_records["supervised_ceiling"].append({
            "seed_id": int(seed_id),
            "end_to_end_balanced_accuracy": float(sup_bal),
            "end_to_end_balanced_accuracy_pct": float(sup_bal * 100.0),
            "red_edge_dense_transfer": eval_dense_red_edge_transfer(
                sup_trunk, x_all_t, targets, train_rows, test_rows,
                device=device, batch_size=cfg.encode_batch_size, use_amp_bf16=cfg.use_amp_bf16,
            ),
        })

    # Summarize 5 readouts + core + aux + G4/G5 gates.
    pv = PRIMARY_PROBE.value

    def _readout_accs(r_enum: FrozenASyncReadout) -> list[float]:
        return [rec["probes"]["standalone"][pv]["balanced_accuracy"] for rec in readout_records[r_enum.value]]

    readouts_summary = {
        r.value: {
            "cv_logreg_bal_acc_pct": seed_t_summary(_readout_accs(r), scale=100.0),
            "cv_logreg_plus_rgb_bal_acc_pct": seed_t_summary(
                [rec["probes"]["plus_rgb_summary_12"][pv]["balanced_accuracy"] for rec in readout_records[r.value]],
                scale=100.0,
            ),
            "per_seed": readout_records[r.value],
        }
        for r in FrozenASyncReadout
    }

    b_inv_accs = [rec["gap_probes"]["standalone"][pv]["balanced_accuracy"] for rec in core_records["B_inv"]]
    joint_inv_accs = [rec["inv_head_probes"]["standalone"][pv]["balanced_accuracy"] for rec in core_records["joint_trunk"]]
    a_sync_re_r2s = [rec["red_edge_dense_transfer"]["red_edge_r2_total"] for rec in core_records["A_sync"]]
    joint_re_r2s = [rec["red_edge_dense_transfer"]["red_edge_r2_total"] for rec in core_records["joint_trunk"]]

    gates_b = evaluate_stageB_gates(
        head_unw_accs=_readout_accs(FrozenASyncReadout.DISTILLED_HEAD_UNWHITENED),
        gap_1x_accs=_readout_accs(FrozenASyncReadout.GAP_1X),
        gap_8view_accs=_readout_accs(FrozenASyncReadout.GAP_8VIEW_PROBE_1X),
        b_inv_accs=b_inv_accs,
        joint_inv_accs=joint_inv_accs,
        a_sync_re_r2s=a_sync_re_r2s,
        joint_re_r2s=joint_re_r2s,
    )

    # Extra informative Stage B contrasts (whitening ablation & vec32 bottleneck check).
    extra_contrasts = {
        "distilled_head_whitened_minus_unwhitened_pp": paired_seed_contrast(
            _readout_accs(FrozenASyncReadout.DISTILLED_HEAD_WHITENED),
            _readout_accs(FrozenASyncReadout.DISTILLED_HEAD_UNWHITENED),
            as_pp=True,
        ),
        "distilled_head_unwhitened_minus_separate_student_2x_pp": paired_seed_contrast(
            _readout_accs(FrozenASyncReadout.DISTILLED_HEAD_UNWHITENED),
            _readout_accs(FrozenASyncReadout.SEPARATE_STUDENT_2X),
            as_pp=True,
        ),
        "vec32_B_inv_minus_vec32_A_sync_pp": paired_seed_contrast(
            [r["vec32_probes"]["standalone"][pv]["balanced_accuracy"] for r in aux_records["vec32_B_inv"]],
            [r["vec32_probes"]["standalone"][pv]["balanced_accuracy"] for r in aux_records["vec32_A_sync"]],
            as_pp=True,
        ),
    }

    elapsed = time.monotonic() - started
    return {
        "exp_id": "EXP-093",
        "stage": StageChoice.STAGEB_FULL.value,
        "mode": "synthetic_smoke" if is_synthetic else "real",
        "primary_probe": pv,
        "hardware": f"{device.type.upper()} / {platform.machine()}",
        "elapsed_seconds": elapsed,
        "compute_hours": elapsed / 3600.0,
        "execution": {
            "git_sha": _git_sha_safe(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": str(device),
        },
        "config": asdict(cfg),
        "costs": describe_exp093_costs(img_size=int(bundle.x_rgb.shape[-1]), base_channels=cfg.base_channels, gn_groups=cfg.gn_groups),
        "stageA_gate_verdict": stageA_payload.get("verdict"),
        "frozen_A_sync_readouts": readouts_summary,
        "core_models_5seed": {
            "A_sync": {
                "red_edge_r2_total": seed_t_summary(a_sync_re_r2s, scale=1.0),
                "per_seed": core_records["A_sync"],
            },
            "B_inv": {
                "gap_bal_acc_pct": seed_t_summary(b_inv_accs, scale=100.0),
                "red_edge_r2_total": seed_t_summary([r["red_edge_dense_transfer"]["red_edge_r2_total"] for r in core_records["B_inv"]], scale=1.0),
                "per_seed": core_records["B_inv"],
            },
            "joint_trunk": {
                "inv_head_bal_acc_pct": seed_t_summary(joint_inv_accs, scale=100.0),
                "red_edge_r2_total": seed_t_summary(joint_re_r2s, scale=1.0),
                "per_seed": core_records["joint_trunk"],
            },
        },
        "aux_models_3seed": {
            k: {
                "primary_bal_acc_pct": (
                    seed_t_summary([r["end_to_end_balanced_accuracy"] for r in recs], scale=100.0)
                    if k == "supervised_ceiling"
                    else seed_t_summary(
                        [
                            (r["vec32_probes"] if k.startswith("vec32_") else r["gap_probes"])["standalone"][pv]["balanced_accuracy"]
                            for r in recs
                        ],
                        scale=100.0,
                    )
                ),
                "red_edge_r2_total": seed_t_summary([r["red_edge_dense_transfer"]["red_edge_r2_total"] for r in recs], scale=1.0),
                "per_seed": recs,
            }
            for k, recs in aux_records.items()
        },
        "extra_contrasts": extra_contrasts,
        "gates": gates_b,
        "verdict": gates_b["verdict"],
    }


# ---------------------------------------------------------------------------
# Markdown Report Renderers & CLI
# ---------------------------------------------------------------------------


def render_stageA_report(payload: dict[str, Any]) -> str:
    g = payload["gates"]
    sa = payload["split_audit"]
    lines = [
        "# EXP-093 Stage A · ResNet18-D4 EuroSAT Map Pretext Gate (G1–G3)",
        "",
        f"- **Mode:** `{payload['mode']}` | **Hardware:** `{payload['hardware']}` | **Elapsed:** `{payload['elapsed_seconds']:.1f}s`",
        f"- **Verdict:** `{payload['verdict']}` | **Allow Stage B:** `{g['allow_stageB']}`",
        f"- **Gates:** `G0={g['G0_pass']}`, `G1={g['G1_pass']}`, `G2={g['G2_pass']}`, `G3={g['G3_pass']}`",
        f"- **Spatially Blocked Split:** `{sa['n_train']}/{sa['n_val_support']}/{sa['n_test_held']}` (`overlap={sa['split_overlap']}`)",
        "",
        "| Arm | GAP `cv_logreg` (% ± seed 95% t-CI) | GAP + `rgb_12` (%) | Held-out `B05–B07` Dense R² | `D4` Phase Var |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for arm in ("A_sync", "B_inv", "untrained"):
        ar = payload["arms"][arm]
        gl = ar["gap_balanced_acc_pct"][PRIMARY_PROBE.value]
        gc = ar["gap_plus_rgb_balanced_acc_pct"][PRIMARY_PROBE.value]
        re = ar["red_edge_r2_total"]
        ph = ar["d4_held_phase_var_frac"]
        lo = gl["seed_t_ci95_low"]
        hi = gl["seed_t_ci95_high"]
        ci_s = f"[{lo:.2f}, {hi:.2f}]" if lo is not None and hi is not None else "n=1"
        lines.append(
            f"| `{arm}` | {gl['mean']:.2f}% `{ci_s}` | {gc['mean']:.2f}% "
            f"| {re['mean']:.4f} | {ph['mean']*100:.2f}% |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def render_stageB_report(payload: dict[str, Any]) -> str:
    g = payload["gates"]
    lines = [
        "# EXP-093 Stage B · 5-Readout Frozen Trunk & Joint-Trunk Gate (G4–G5)",
        "",
        f"- **Mode:** `{payload['mode']}` | **Hardware:** `{payload['hardware']}` | **Elapsed:** `{payload['elapsed_seconds']:.1f}s`",
        f"- **Verdict:** `{payload['verdict']}` | **Gates:** `G4={g['G4_pass']}`, `G5={g['G5_pass']}`",
        "",
        "| Frozen `A_sync` Readout | Serving FLOPs | `cv_logreg` (% ± seed 95% t-CI) | + `rgb_12` (%) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    costs = payload["costs"]["readouts"]
    for r in FrozenASyncReadout:
        rs = payload["frozen_A_sync_readouts"][r.value]["cv_logreg_bal_acc_pct"]
        rc = payload["frozen_A_sync_readouts"][r.value]["cv_logreg_plus_rgb_bal_acc_pct"]
        fl = costs[r.value]["flops_ratio_vs_1x_trunk"]
        lo, hi = rs["seed_t_ci95_low"], rs["seed_t_ci95_high"]
        ci_s = f"[{lo:.2f}, {hi:.2f}]" if lo is not None and hi is not None else "n=1"
        lines.append(f"| `{r.value}` | `{fl:.3f}×` | {rs['mean']:.2f}% `{ci_s}` | {rc['mean']:.2f}% |")
    lines.append("")
    return "\n".join(lines) + "\n"


def _git_sha_safe() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[s.value for s in StageChoice], default=StageChoice.G0_PROBE_CHECK.value)
    parser.add_argument("--mode", choices=[m.value for m in RunMode], default=RunMode.REAL.value)
    parser.add_argument("--stageA-gate-json", type=Path, default=None, help="Required for --stage stageB_full.")
    parser.add_argument("--eurosat-cache-dir", type=Path, default=DEFAULT_EUROSAT_CACHE_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--exp090-eurosat-json", type=Path, default=DEFAULT_EXP090_EUROSAT_JSON)
    parser.add_argument("--output-g0", type=Path, default=DEFAULT_OUTPUT_G0)
    parser.add_argument("--output-stageA", type=Path, default=DEFAULT_OUTPUT_STAGEA)
    parser.add_argument("--output-stageB", type=Path, default=DEFAULT_OUTPUT_STAGEB)
    parser.add_argument("--report-stageA", type=Path, default=DEFAULT_REPORT_STAGEA)
    parser.add_argument("--report-stageB", type=Path, default=DEFAULT_REPORT_STAGEB)
    parser.add_argument("--stageA-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--stageB-core-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--stageB-aux-seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--pretext-epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stage = StageChoice(args.stage)
    is_smoke = RunMode(args.mode) is RunMode.SYNTHETIC_SMOKE
    summary_out: dict[str, Any] = {"exp_id": "EXP-093", "stage": stage.value, "mode": args.mode}

    if is_smoke:
        cfg = Exp093Config(
            stageA_seeds=(0, 1),
            stageB_core_seeds=(0, 1),
            stageB_aux_seeds=(0, 1),
            base_channels=8,
            gn_groups=4,
            pretext_epochs=2,
            joint_epochs=2,
            vicreg_epochs=2,
            supervised_epochs=2,
            distill_head_epochs=2,
            distill_student_epochs=2,
            batch_size=32,
            cv_folds=3,
            knn_k=5,
            rf_n_trees=24,
            rf_max_depth=5,
            rf_n_thresholds=11,
            bootstrap_draws=100,
            encode_batch_size=64,
            torch_threads=2,
            device=args.device,
            use_amp_bf16=False,
        )
    else:
        cfg = Exp093Config(
            stageA_seeds=tuple(args.stageA_seeds),
            stageB_core_seeds=tuple(args.stageB_core_seeds),
            stageB_aux_seeds=tuple(args.stageB_aux_seeds),
            pretext_epochs=args.pretext_epochs,
            joint_epochs=args.pretext_epochs,
            vicreg_epochs=args.pretext_epochs,
            distill_student_epochs=args.pretext_epochs,
            batch_size=args.batch_size,
            torch_threads=args.torch_threads,
            device=args.device,
        )

    g0_payload: dict[str, Any] | None = None
    stageA_payload: dict[str, Any] | None = None

    if stage in (StageChoice.G0_PROBE_CHECK, StageChoice.STAGEA_GATE, StageChoice.ALL):
        g0_payload = run_g0_probe_check(
            is_synthetic_smoke=is_smoke,
            exp090_json_path=args.exp090_eurosat_json,
            torch_threads=cfg.torch_threads,
        )
        _write_json(args.output_g0, g0_payload)
        summary_out["g0_probe_check"] = {
            "verdict": g0_payload["verdict"],
            "G0_pass": g0_payload["gates"]["G0_pass"],
            "max_rescale_drift_pp": g0_payload["gates"]["max_linear_logistic_rescale_drift_pp"],
            "max_rf_reseed_drift_pp": g0_payload["gates"]["max_rf_reseed_drift_pp"],
            "output": str(args.output_g0),
        }
        if not g0_payload["gates"]["G0_pass"] and stage is not StageChoice.G0_PROBE_CHECK:
            print(json.dumps(summary_out))
            print("ERROR: G0 probe hygiene gate FAILED; refusing to launch Stage A/B.", file=sys.stderr)
            return 2

    bundle: Exp093DatasetBundle | None = None
    if stage in (StageChoice.STAGEA_GATE, StageChoice.STAGEB_FULL, StageChoice.ALL):
        # Strictly verify Stage A gate BEFORE loading data when running Stage B standalone!
        if stage is StageChoice.STAGEB_FULL:
            if args.stageA_gate_json is None or not args.stageA_gate_json.exists():
                print("ERROR: --stage stageB_full requires an existing --stageA-gate-json.", file=sys.stderr)
                return 2
            stageA_payload = json.loads(args.stageA_gate_json.read_text(encoding="utf-8"))
            allowed, reason = verify_stageA_gate_allows_stageB(stageA_payload)
            if not allowed:
                blocked = {
                    "exp_id": "EXP-093",
                    "stage": StageChoice.STAGEB_FULL.value,
                    "verdict": StageBVerdict.BLOCKED_STAGEA_FAILED.value,
                    "blocked_reason": reason,
                    "stageA_gate_json": str(args.stageA_gate_json),
                    "stageA_gates": stageA_payload.get("gates", {}),
                }
                _write_json(args.output_stageB, blocked)
                print(json.dumps(blocked))
                print(f"ERROR: {reason}", file=sys.stderr)
                return 3

        bundle = (
            make_synthetic_eurosat_d4_exp093(seed=9300, n_train=60, n_val=40, n_test=40, img_size=32)
            if is_smoke
            else load_real_eurosat_msi_exp093(cache_dir=args.eurosat_cache_dir)
        )

    if stage in (StageChoice.STAGEA_GATE, StageChoice.ALL):
        assert bundle is not None
        stageA_payload = run_stageA_gate(
            bundle, cfg, is_synthetic=is_smoke, g0_payload=g0_payload, checkpoint_dir=args.checkpoint_dir
        )
        _write_json(args.output_stageA, stageA_payload)
        if args.report_stageA is not None:
            args.report_stageA.parent.mkdir(parents=True, exist_ok=True)
            args.report_stageA.write_text(render_stageA_report(stageA_payload), encoding="utf-8")
        summary_out["stageA_gate"] = {
            "verdict": stageA_payload["verdict"],
            "allow_stageB": stageA_payload["gates"]["allow_stageB"],
            "output": str(args.output_stageA),
        }

    if stage in (StageChoice.STAGEB_FULL, StageChoice.ALL):
        assert bundle is not None and stageA_payload is not None
        allowed, reason = verify_stageA_gate_allows_stageB(stageA_payload)
        if not allowed:
            blocked = {
                "exp_id": "EXP-093",
                "stage": StageChoice.STAGEB_FULL.value,
                "verdict": StageBVerdict.BLOCKED_STAGEA_FAILED.value,
                "blocked_reason": reason,
                "stageA_gates": stageA_payload.get("gates", {}),
            }
            _write_json(args.output_stageB, blocked)
            summary_out["stageB_full"] = {"verdict": blocked["verdict"], "blocked_reason": reason}
            print(json.dumps(summary_out))
            return 0 if stage is StageChoice.ALL else 3

        stageB_payload = run_stageB_full(
            bundle, cfg, stageA_payload=stageA_payload, is_synthetic=is_smoke, checkpoint_dir=args.checkpoint_dir
        )
        _write_json(args.output_stageB, stageB_payload)
        if args.report_stageB is not None:
            args.report_stageB.parent.mkdir(parents=True, exist_ok=True)
            args.report_stageB.write_text(render_stageB_report(stageB_payload), encoding="utf-8")
        summary_out["stageB_full"] = {
            "verdict": stageB_payload["verdict"],
            "G4_pass": stageB_payload["gates"]["G4_pass"],
            "G5_pass": stageB_payload["gates"]["G5_pass"],
            "output": str(args.output_stageB),
        }

    print(json.dumps(summary_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
