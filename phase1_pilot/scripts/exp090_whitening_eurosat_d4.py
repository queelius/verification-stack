#!/usr/bin/env python3
"""EXP-090: Whitening & Untrained-Teacher Dissection (IMU) + Non-IMU EuroSAT-D4 Generalization.

Two-stage mechanistic & generality test following EXP-088 and the Round 5 Area Chair audit:

  Stage 1 (`imu_dissect`, $0 local CPU, UCI HAR + MotionSense, 6 cells):
    Full 4 x 3 teacher x distillation-target factorial across `mlp_6`, `cnn1d_6`, `mlp_16`:
      - Teachers (4):
          * `A_sync`              (alpha=1.0 synchronized cross-sensor pretext)
          * `A_mix_025`           (alpha=0.25 fixed pre-specified mixing weight)
          * `B_shift_avg`         (alpha=0.0 shift-averaged pretext)
          * `untrained_rand_init` (fresh random weights, exact same arch, 0 pretext steps)
      - Distillation targets (3, strictly fit-only & zero-label on `fit_rows`):
          * `raw_2d`              (coordinate-standardized [mean, amp] in R^{2d}, unwhitened PCA)
          * `unwhitened_pca_d`    (top-d PCA of raw_2d WITHOUT per-component standardization)
          * `whitened_pca_d`      (top-d PCA WITH unit-variance standardization — matching EXP-088)
      - Direct 16x teacher probes under all 3 exact target projections (`teacher_raw_2d`,
        `teacher_unwhitened_pca_d`, `teacher_whitened_pca_d`) plus `teacher_raw_1x` and
        `teacher_unscaled_2d`, evaluated with `linear_probe`, `quadratic_probe`, `mlp_probe`,
        and scale-invariant `rf_probe` (pure-NumPy Random Forest) to separate:
          (i) probe conditioning vs. student MSE gradient reweighting, and
         (ii) genuine pretext transfer vs. generic random-init orbit pooling.
      - Explicit Stage 1 Kill Gate: kills `A_sync` pretext-rescue novelty if `untrained_rand_init`
        1x students land within 3.0 pp of `A_sync` students in >= 4/6 IMU cells.

  Stage 2 (`eurosat_d4`, GPU <$2 on HF `a100-large`, real EuroSAT 13-band MS):
    Non-IMU generalization under the exact 8-element dihedral group D4 (4 rotations x 2 flips,
    ZERO wrap-around seam!) on `blanchon/EuroSAT_MSI` partitioned strictly by TorchGeo's official
    spatially-blocked split (`16,200` train / `5,400` val-support / `5,400` held-test, 0 overlap):
      - Input: RGB (3 x 64 x 64, Sentinel-2 bands [B04, B03, B02] = indices [3, 2, 1]).
      - Pretext target: held-out NIR/SWIR bands [B08, B8A, B11, B12] = indices [7, 12, 10, 11],
        decomposed into exact D4-invariant spectral summaries (16-D) + D4-equivariant 4x4 spatial
        blocks (64-D), standardized strictly on `spatial-train`.
      - Compact spatial-preserving 2D CNN encoders (`cnn_d16`, `cnn_d32`) with exact D4-equivariant
        AvgPool2d downsampling and GroupNorm (zero batch-stat leakage), crossing 4 teachers
        (`A_sync`, `A_mix_025`, `B_inv`, `untrained_rand_init`) x 3 orbit targets (`raw_2d`,
        `unwhitened_pca_d`, `whitened_pca_d`) under 8x D4 orbit pooling and 1x distillation.
      - Evaluates 10-class land-cover balanced & micro accuracy (`linear_probe`, `mlp_probe`,
        `rf_probe`), exact D4 ANOVA `held_phase_var_frac` (`max_decomp_err < 1e-8`), and
        explicit Stage 2 Kill Gate (raw `B_inv - A_sync < 3.0 pp` or pretext R^2 invalid).

Supports `--stage {imu_dissect,eurosat_d4,both}` and `--mode {synthetic_smoke,real}`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.request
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

from scripts.exp084_nonlinear_sensor_reversal import (
    NEURAL_ARCHS,
    ArchName,
    ArchiveName,
    CNN1DEncoderDecoder,
    MLPEncoderDecoder,
    ProbeName,
    SplitAudit,
    TrainConfig,
    _ms_contrast,
    _uci_contrast,
    assert_disjoint_people,
    fit_mlp_probe,
    make_synthetic_datasets,
    seed_everything,
    standardize_raw_accel,
    verify_shift_averaging_invariance,
)
from scripts.exp086_sensor_subspace_geometry import (
    build_feature_shift_stats,
    compute_phase_covariance_decomposition,
    fit_linear_encoder,
    make_shifted_features_std,
    verify_shifted_feature_exactness,
)
from scripts.exp088_orbit_distill_sweep import (
    Exp088Config,
    _arch_dim,
    _build_pretext_model,
    _distill_batch_size,
    _encode_tensor_batched,
    _encoder_params_and_macs,
    _pretext_epochs,
    encode_all_shifts_cached,
    fit_orbit_distill_student,
    fit_pretext_encoder,
    mix_pretext_targets,
    verify_uci_linear_anchor,
    weighted_r2,
)
from scripts.motion import sense as motion_sense
from scripts.motion import windows as motion_windows
from scripts.motion.learning import RIDGE, balance, classify
from scripts.motion.readout import normalize, quadratic, total_and_parts
from scripts.motion.study import FOLDS, cell_means, roles
from scripts.motion.windows import (
    ACTIVITIES,
    BLOCKS,
    FEATURES,
    LENGTH,
    SUMMARY,
    Float,
    Int,
    Windows,
    features,
    simple,
    standardized,
)

DEFAULT_DATA_DIR = PILOT_DIR / "runs" / "motion"
DEFAULT_EUROSAT_CACHE_DIR = PILOT_DIR / "runs" / "eurosat"
DEFAULT_OUTPUT_IMU = PILOT_DIR / "results" / "exp090_imu_dissect.json"
DEFAULT_OUTPUT_EUROSAT = PILOT_DIR / "results" / "exp090_eurosat_d4.json"
DEFAULT_REPORT_IMU = PILOT_DIR / "runs" / "exp090_imu_dissect_report.md"
DEFAULT_REPORT_EUROSAT = PILOT_DIR / "runs" / "exp090_eurosat_d4_report.md"

# Verified EuroSAT 13-band Sentinel-2 L1C TOA constants (ops-pusher-6 #223):
# 0:B01, 1:B02(B), 2:B03(G), 3:B04(R), 4:B05, 5:B06, 6:B07,
# 7:B08(NIR), 8:B09, 9:B10(Cirrus), 10:B11(SWIR1), 11:B12(SWIR2), 12:B8A(NarrowNIR)
EUROSAT_HF_DATASET = "blanchon/EuroSAT_MSI"
EUROSAT_SPATIAL_SPLIT_BASE_URL = "https://huggingface.co/datasets/torchgeo/eurosat/resolve/main"
EUROSAT_SPATIAL_SPLIT_FILES: dict[str, str] = {
    "train": "eurosat-spatial-train.txt",
    "val": "eurosat-spatial-val.txt",
    "test": "eurosat-spatial-test.txt",
}
EUROSAT_RGB_INDICES: tuple[int, int, int] = (3, 2, 1)
EUROSAT_TARGET_INDICES: tuple[int, int, int, int] = (7, 12, 10, 11)
EUROSAT_CIRRUS_INDEX: int = 9
EUROSAT_NUM_BANDS: int = 13
EUROSAT_IMG_SIZE: int = 64
EUROSAT_NUM_CLASSES: int = 10
EUROSAT_SPATIAL_GRID: int = 4  # 4x4 spatial blocks (16x16 pixels each)
EUROSAT_RADIAL_BANDS: tuple[tuple[float, float], ...] = (
    (0.0, 16.0),       # 0 < r^2 <= 4^2 (low spatial freq)
    (16.0, 144.0),     # 4^2 < r^2 <= 12^2 (mid spatial freq)
    (144.0, 1e9),      # r^2 > 12^2 (high spatial freq)
)
EUROSAT_CLASS_NAMES: tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
D4_ORDER: int = 8


class StageChoice(str, Enum):
    IMU_DISSECT = "imu_dissect"
    EUROSAT_D4 = "eurosat_d4"
    BOTH = "both"


class RunMode(str, Enum):
    SYNTHETIC_SMOKE = "synthetic_smoke"
    REAL = "real"


class IMUTeacherName(str, Enum):
    A_SYNC = "A_sync"
    A_MIX_025 = "A_mix_025"
    B_SHIFT_AVG = "B_shift_avg"
    UNTRAINED_RAND_INIT = "untrained_rand_init"


ALL_IMU_TEACHERS: tuple[IMUTeacherName, ...] = (
    IMUTeacherName.A_SYNC,
    IMUTeacherName.A_MIX_025,
    IMUTeacherName.B_SHIFT_AVG,
    IMUTeacherName.UNTRAINED_RAND_INIT,
)

IMU_TEACHER_ALPHA: dict[IMUTeacherName, float | None] = {
    IMUTeacherName.A_SYNC: 1.0,
    IMUTeacherName.A_MIX_025: 0.25,
    IMUTeacherName.B_SHIFT_AVG: 0.0,
    IMUTeacherName.UNTRAINED_RAND_INIT: None,
}


class EuroSATTeacherName(str, Enum):
    A_SYNC = "A_sync"
    A_MIX_025 = "A_mix_025"
    B_INV = "B_inv"
    UNTRAINED_RAND_INIT = "untrained_rand_init"


ALL_EUROSAT_TEACHERS: tuple[EuroSATTeacherName, ...] = (
    EuroSATTeacherName.A_SYNC,
    EuroSATTeacherName.A_MIX_025,
    EuroSATTeacherName.B_INV,
    EuroSATTeacherName.UNTRAINED_RAND_INIT,
)

EUROSAT_TEACHER_ALPHA: dict[EuroSATTeacherName, float | None] = {
    EuroSATTeacherName.A_SYNC: 1.0,
    EuroSATTeacherName.A_MIX_025: 0.25,
    EuroSATTeacherName.B_INV: 0.0,
    EuroSATTeacherName.UNTRAINED_RAND_INIT: None,
}


class TargetMode(str, Enum):
    RAW_2D = "raw_2d"
    UNWHITENED_PCA_D = "unwhitened_pca_d"
    WHITENED_PCA_D = "whitened_pca_d"


ALL_TARGET_MODES: tuple[TargetMode, ...] = (
    TargetMode.RAW_2D,
    TargetMode.UNWHITENED_PCA_D,
    TargetMode.WHITENED_PCA_D,
)


class RepArmName(str, Enum):
    TEACHER_RAW_1X = "teacher_raw_1x"
    TEACHER_UNSCALED_2D = "teacher_unscaled_2d"
    TEACHER_RAW_2D = "teacher_raw_2d"
    TEACHER_UNWHITENED_PCA_D = "teacher_unwhitened_pca_d"
    TEACHER_WHITENED_PCA_D = "teacher_whitened_pca_d"
    STUDENT_RAW_2D = "student_raw_2d"
    STUDENT_UNWHITENED_PCA_D = "student_unwhitened_pca_d"
    STUDENT_WHITENED_PCA_D = "student_whitened_pca_d"


ALL_REP_ARMS: tuple[RepArmName, ...] = (
    RepArmName.TEACHER_RAW_1X,
    RepArmName.TEACHER_UNSCALED_2D,
    RepArmName.TEACHER_RAW_2D,
    RepArmName.TEACHER_UNWHITENED_PCA_D,
    RepArmName.TEACHER_WHITENED_PCA_D,
    RepArmName.STUDENT_RAW_2D,
    RepArmName.STUDENT_UNWHITENED_PCA_D,
    RepArmName.STUDENT_WHITENED_PCA_D,
)

TARGET_TO_TEACHER_ARM: dict[TargetMode, RepArmName] = {
    TargetMode.RAW_2D: RepArmName.TEACHER_RAW_2D,
    TargetMode.UNWHITENED_PCA_D: RepArmName.TEACHER_UNWHITENED_PCA_D,
    TargetMode.WHITENED_PCA_D: RepArmName.TEACHER_WHITENED_PCA_D,
}

TARGET_TO_STUDENT_ARM: dict[TargetMode, RepArmName] = {
    TargetMode.RAW_2D: RepArmName.STUDENT_RAW_2D,
    TargetMode.UNWHITENED_PCA_D: RepArmName.STUDENT_UNWHITENED_PCA_D,
    TargetMode.WHITENED_PCA_D: RepArmName.STUDENT_WHITENED_PCA_D,
}


class Stage1ProbeName(str, Enum):
    LINEAR = "linear_probe"
    QUADRATIC = "quadratic_probe"
    MLP = "mlp_probe"
    RF = "rf_probe"


ALL_STAGE1_PROBES: tuple[Stage1ProbeName, ...] = (
    Stage1ProbeName.LINEAR,
    Stage1ProbeName.QUADRATIC,
    Stage1ProbeName.MLP,
    Stage1ProbeName.RF,
)


class EuroSATProbeName(str, Enum):
    LINEAR = "linear_probe"
    MLP = "mlp_probe"
    RF = "rf_probe"


ALL_EUROSAT_PROBES: tuple[EuroSATProbeName, ...] = (
    EuroSATProbeName.LINEAR,
    EuroSATProbeName.MLP,
    EuroSATProbeName.RF,
)


class EuroSATArchName(str, Enum):
    CNN_D16 = "cnn_d16"
    CNN_D32 = "cnn_d32"


ALL_EUROSAT_ARCHS: tuple[EuroSATArchName, ...] = (
    EuroSATArchName.CNN_D16,
    EuroSATArchName.CNN_D32,
)


class Stage1Verdict(str, Enum):
    H1_WHITENING_CONFOUND_AND_PRETEXT_VALID = "H1_whitening_confound_and_pretext_valid"
    H1_PRETEXT_VALID_NO_WHITENING_CONFOUND = "H1_pretext_valid_no_whitening_confound"
    H0_KILLED_UNTRAINED_TEACHER_MATCHES = "H0_killed_untrained_teacher_matches"
    ANCHOR_OR_PRETEXT_INVALID = "anchor_or_pretext_invalid"


class Stage2Verdict(str, Enum):
    H2_EUROSAT_D4_GENERALIZATION_CONFIRMED = "H2_eurosat_d4_generalization_confirmed"
    H2_EUROSAT_D4_PARTIAL_REVERSAL_ONLY = "H2_eurosat_d4_partial_reversal_only"
    H3_KILLED_SENSOR_SPECIFIC_RAW_GAP_LT_3PP = "H3_killed_sensor_specific_raw_gap_lt_3pp"
    H0_KILLED_EUROSAT_UNTRAINED_MATCHES = "H0_killed_eurosat_untrained_matches"
    PRETEXT_OR_INTEGRITY_INVALID = "pretext_or_integrity_invalid"


@dataclass(frozen=True)
class Exp090IMUConfig:
    seeds: tuple[int, ...] = (8401, 8402, 8403)
    mlp_hidden: int = 64
    mlp_epochs_uci: int = 25
    mlp_epochs_ms: int = 20
    cnn_epochs_uci: int = 20
    cnn_epochs_ms: int = 16
    distill_epochs_uci: int = 14
    distill_epochs_ms: int = 10
    batch_size_uci: int = 256
    batch_size_ms: int = 512
    cnn_distill_batch_size_uci: int = 512
    cnn_distill_batch_size_ms: int = 1024
    lr: float = 3e-3
    distill_lr: float = 5e-3
    weight_decay: float = 1e-2
    probe_mlp_hidden: int = 32
    probe_mlp_steps: int = 150
    probe_mlp_lr: float = 1e-2
    probe_mlp_wd: float = 1e-2
    rf_n_trees: int = 32
    rf_max_depth: int = 6
    rf_min_samples_leaf: int = 5
    rf_n_thresholds: int = 15
    uci_folds: tuple[int, ...] = (0, 2, 4)
    ms_inner_folds_per_group: int = 1
    bootstrap_draws: int = 20_000
    torch_threads: int = 4
    encode_batch_size: int = 4096

    def to_exp088_config(self) -> Exp088Config:
        return Exp088Config(
            seeds=self.seeds,
            mlp_hidden=self.mlp_hidden,
            mlp_epochs_uci=self.mlp_epochs_uci,
            mlp_epochs_ms=self.mlp_epochs_ms,
            cnn_epochs_uci=self.cnn_epochs_uci,
            cnn_epochs_ms=self.cnn_epochs_ms,
            distill_epochs_uci=self.distill_epochs_uci,
            distill_epochs_ms=self.distill_epochs_ms,
            batch_size_uci=self.batch_size_uci,
            batch_size_ms=self.batch_size_ms,
            cnn_distill_batch_size_uci=self.cnn_distill_batch_size_uci,
            cnn_distill_batch_size_ms=self.cnn_distill_batch_size_ms,
            lr=self.lr,
            distill_lr=self.distill_lr,
            weight_decay=self.weight_decay,
            probe_mlp_hidden=self.probe_mlp_hidden,
            probe_mlp_steps=self.probe_mlp_steps,
            probe_mlp_lr=self.probe_mlp_lr,
            probe_mlp_wd=self.probe_mlp_wd,
            uci_folds=self.uci_folds,
            ms_inner_folds_per_group=self.ms_inner_folds_per_group,
            bootstrap_draws=self.bootstrap_draws,
            torch_threads=self.torch_threads,
            encode_batch_size=self.encode_batch_size,
        )

    def to_exp084_config(self) -> TrainConfig:
        return self.to_exp088_config().to_exp084_config()


@dataclass(frozen=True)
class Exp090EuroSATConfig:
    seeds: tuple[int, ...] = (9001, 9002, 9003)
    pretext_epochs: int = 30
    distill_epochs: int = 24
    batch_size: int = 256
    lr: float = 2e-3
    distill_lr: float = 3e-3
    weight_decay: float = 1e-2
    probe_mlp_hidden: int = 64
    probe_mlp_steps: int = 250
    probe_mlp_lr: float = 1e-2
    probe_mlp_wd: float = 1e-2
    rf_n_trees: int = 32
    rf_max_depth: int = 7
    rf_min_samples_leaf: int = 5
    rf_n_thresholds: int = 15
    bootstrap_draws: int = 4000
    encode_batch_size: int = 512
    torch_threads: int = 4
    device: str = "auto"


@dataclass(frozen=True)
class FactorialOrbitTargets:
    """Strictly unlabeled, fit-only orbit targets separating raw_2d, unwhitened PCA-d, and whitened PCA-d."""
    z_mean_all: Float                  # (N, d)
    z_amp_all: Float                   # (N, d)
    z_unscaled_2d_all: Float           # (N, 2d) raw [mean, amp]
    target_raw_2d_all: Float           # (N, 2d) coordinate-standardized [mean, amp]
    target_unwhitened_pca_d_all: Float # (N, d) top-d PCA WITHOUT per-component scaling
    target_whitened_pca_d_all: Float   # (N, d) top-d PCA WITH unit-variance scaling (EXP-088)
    mu_2d: Float                       # (2d,) fit_rows mean
    sd_2d: Float                       # (2d,) fit_rows std
    pca_basis: Float                   # (2d, d) top-d eigenvectors on fit_rows
    pca_eigvals_all: Float             # (2d,) descending eigenvalues on fit_rows
    pca_eigvals_top_d: Float           # (d,) top-d eigenvalues on fit_rows
    sd_d: Float                        # (d,) per-PC fit_rows std (>= 1e-6)
    pca_explained_var_frac: float
    pca_condition_number: float


def build_factorial_orbit_targets(z_shifts: Float, fit_rows: Int) -> FactorialOrbitTargets:
    """Construct fit-only `raw_2d`, `unwhitened_pca_d`, and `whitened_pca_d` orbit targets.

    ZERO activity/land-cover labels and ZERO support/held rows enter any statistic.
    """
    if z_shifts.ndim != 3:
        raise ValueError(f"Expected z_shifts shape (N, S, d), got {z_shifts.shape}")
    if not np.isfinite(z_shifts).all():
        raise FloatingPointError("Nonfinite z_shifts in build_factorial_orbit_targets")
    if len(fit_rows) == 0:
        raise ValueError("fit_rows must be non-empty")

    d = z_shifts.shape[2]
    z_mean = z_shifts.mean(axis=1)
    z_amp = np.sqrt(np.mean(np.square(z_shifts - z_mean[:, None, :]), axis=1))
    z_unscaled_2d = np.concatenate([z_mean, z_amp], axis=1)

    fit_ma = z_unscaled_2d[fit_rows]
    mu_2d = fit_ma.mean(axis=0)
    sd_2d = np.maximum(fit_ma.std(axis=0), 1e-6)
    target_raw_2d = (z_unscaled_2d - mu_2d[None, :]) / sd_2d[None, :]

    fit_t2d = target_raw_2d[fit_rows]
    cov_fit = (fit_t2d.T @ fit_t2d) / float(len(fit_rows))
    cov_fit = 0.5 * (cov_fit + cov_fit.T)
    eigvals, eigvecs = np.linalg.eigh(cov_fit)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]
    pca_basis = eigvecs[:, :d].astype(np.float64)
    eigvals_top_d = eigvals[:d].astype(np.float64)

    total_var = float(eigvals.sum())
    pca_evf = float(eigvals_top_d.sum() / total_var) if total_var > 1e-15 else 1.0
    cond_num = float(eigvals_top_d[0] / max(float(eigvals_top_d[-1]), 1e-12)) if d > 0 else 1.0

    # Unwhitened PCA-d preserves natural PC variance sqrt(lambda_k) (exact zero-mean on fit_rows).
    target_unwhitened_pca_d = target_raw_2d @ pca_basis
    sd_d = np.maximum(target_unwhitened_pca_d[fit_rows].std(axis=0), 1e-6)
    # Whitened PCA-d divides each PC by its fit-only std -> unit variance per PC (exact EXP-088).
    target_whitened_pca_d = target_unwhitened_pca_d / sd_d[None, :]

    for arr in (target_raw_2d, target_unwhitened_pca_d, target_whitened_pca_d):
        if not np.isfinite(arr).all():
            raise FloatingPointError("Nonfinite factorial orbit targets")

    return FactorialOrbitTargets(
        z_mean_all=z_mean,
        z_amp_all=z_amp,
        z_unscaled_2d_all=z_unscaled_2d,
        target_raw_2d_all=target_raw_2d,
        target_unwhitened_pca_d_all=target_unwhitened_pca_d,
        target_whitened_pca_d_all=target_whitened_pca_d,
        mu_2d=mu_2d,
        sd_2d=sd_2d,
        pca_basis=pca_basis,
        pca_eigvals_all=eigvals.astype(np.float64),
        pca_eigvals_top_d=eigvals_top_d,
        sd_d=sd_d,
        pca_explained_var_frac=pca_evf,
        pca_condition_number=cond_num,
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Scale-Invariant Random Forest & Multi-Class Probes
# ---------------------------------------------------------------------------


@dataclass
class _TreeNode:
    is_leaf: bool
    probs: Float
    feature: int = -1
    threshold: float = 0.0
    left: _TreeNode | None = None
    right: _TreeNode | None = None


def _build_cart_tree(
    x: Float,
    y_oh_w: Float,
    *,
    n_classes: int,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
    max_features: int,
    n_thresholds: int,
    rng: np.random.Generator,
) -> _TreeNode:
    n_samples, n_feats = x.shape
    class_w = y_oh_w.sum(axis=0)
    total_w = float(class_w.sum())
    probs = class_w / total_w if total_w > 0.0 else np.full(n_classes, 1.0 / n_classes)

    if (
        depth >= max_depth
        or n_samples < 2 * min_samples_leaf
        or total_w <= 1e-15
        or int((class_w > 1e-15).sum()) <= 1
    ):
        return _TreeNode(is_leaf=True, probs=probs)

    parent_gini = 1.0 - float(np.sum(np.square(probs)))
    if parent_gini <= 1e-12:
        return _TreeNode(is_leaf=True, probs=probs)

    feat_idx = rng.choice(n_feats, size=min(max_features, n_feats), replace=False)
    best_gain = 1e-12
    best_feat = -1
    best_thr = 0.0
    lo_idx = min_samples_leaf - 1
    hi_idx = n_samples - min_samples_leaf - 1

    for f in feat_idx:
        col = x[:, f]
        order = np.argsort(col, kind="mergesort")
        s_col = col[order]
        if float(s_col[-1] - s_col[0]) <= 1e-12 * max(1.0, abs(float(s_col[-1]))):
            continue
        breaks = np.flatnonzero(s_col[:-1] < s_col[1:])
        breaks = breaks[(breaks >= lo_idx) & (breaks <= hi_idx)]
        if breaks.size == 0:
            continue
        if breaks.size > n_thresholds:
            pick = np.linspace(0, breaks.size - 1, n_thresholds, dtype=np.int64)
            pos = breaks[np.unique(pick)]
        else:
            pos = breaks

        cum_w = np.cumsum(y_oh_w[order], axis=0)
        lw = cum_w[pos]
        rw = class_w[None, :] - lw
        lw_sum = lw.sum(axis=1)
        rw_sum = total_w - lw_sum
        valid = (lw_sum > 1e-15) & (rw_sum > 1e-15)
        if not valid.any():
            continue
        pos = pos[valid]
        lw = lw[valid]
        rw = rw[valid]
        lw_sum = lw_sum[valid]
        rw_sum = rw_sum[valid]
        g_left = 1.0 - np.sum(np.square(lw / lw_sum[:, None]), axis=1)
        g_right = 1.0 - np.sum(np.square(rw / rw_sum[:, None]), axis=1)
        gains = parent_gini - (lw_sum * g_left + rw_sum * g_right) / total_w
        k_best = int(np.argmax(gains))
        g_best = float(gains[k_best])
        if g_best > best_gain:
            p_best = int(pos[k_best])
            best_gain = g_best
            best_feat = int(f)
            best_thr = 0.5 * float(s_col[p_best] + s_col[p_best + 1])

    if best_feat < 0:
        return _TreeNode(is_leaf=True, probs=probs)

    left_mask = x[:, best_feat] <= best_thr
    n_left = int(left_mask.sum())
    if n_left < min_samples_leaf or (n_samples - n_left) < min_samples_leaf:
        return _TreeNode(is_leaf=True, probs=probs)
    right_mask = ~left_mask
    left_node = _build_cart_tree(
        x[left_mask], y_oh_w[left_mask],
        n_classes=n_classes, depth=depth + 1, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, max_features=max_features,
        n_thresholds=n_thresholds, rng=rng,
    )
    right_node = _build_cart_tree(
        x[right_mask], y_oh_w[right_mask],
        n_classes=n_classes, depth=depth + 1, max_depth=max_depth,
        min_samples_leaf=min_samples_leaf, max_features=max_features,
        n_thresholds=n_thresholds, rng=rng,
    )
    return _TreeNode(
        is_leaf=False, probs=probs, feature=best_feat, threshold=best_thr,
        left=left_node, right=right_node,
    )


def _predict_tree_probs(node: _TreeNode, x: Float, n_classes: int) -> Float:
    out = np.empty((len(x), n_classes), dtype=np.float64)

    def _fill(nd: _TreeNode, idx: Int) -> None:
        if idx.size == 0:
            return
        if nd.is_leaf or nd.left is None or nd.right is None:
            out[idx] = nd.probs
            return
        go_left = x[idx, nd.feature] <= nd.threshold
        _fill(nd.left, idx[go_left])
        _fill(nd.right, idx[~go_left])

    _fill(node, np.arange(len(x), dtype=np.int64))
    return out


def fit_rf_probe(
    z_all: Float,
    support_rows: Int,
    support_labels: Int,
    weights: Float,
    held_rows: Int,
    *,
    n_classes: int,
    seed: int,
    n_trees: int = 32,
    max_depth: int = 6,
    min_samples_leaf: int = 5,
    n_thresholds: int = 15,
) -> Int:
    """Deterministic pure-NumPy weighted Random Forest probe (scale-invariant per coordinate)."""
    x_sup = np.asarray(z_all[support_rows], dtype=np.float64)
    y_sup = np.asarray(support_labels, dtype=np.int64)
    w_sup = np.asarray(weights, dtype=np.float64)
    w_sup = w_sup / float(w_sup.sum())
    x_held = np.asarray(z_all[held_rows], dtype=np.float64)

    n_sup, d = x_sup.shape
    max_features = max(2, min(d, int(round(math.sqrt(d)))))
    y_oh_w = np.zeros((n_sup, n_classes), dtype=np.float64)
    y_oh_w[np.arange(n_sup), y_sup] = w_sup
    rng = np.random.default_rng(seed)

    prob_sum = np.zeros((len(x_held), n_classes), dtype=np.float64)
    for _ in range(n_trees):
        boot = rng.integers(0, n_sup, size=n_sup)
        tree = _build_cart_tree(
            x_sup[boot], y_oh_w[boot],
            n_classes=n_classes, depth=0, max_depth=max_depth,
            min_samples_leaf=min_samples_leaf, max_features=max_features,
            n_thresholds=n_thresholds, rng=rng,
        )
        prob_sum += _predict_tree_probs(tree, x_held, n_classes)

    if not np.isfinite(prob_sum).all():
        raise FloatingPointError("Nonfinite probabilities in fit_rf_probe")
    return prob_sum.argmax(axis=1).astype(np.int64)


def evaluate_stage1_probes(
    z_all: Float,
    support_rows: Int,
    support_labels: Int,
    weights: Float,
    held_rows: Int,
    held_labels: Int,
    *,
    probe_seed: int,
    cfg: Exp090IMUConfig,
    exp084_cfg: TrainConfig,
) -> dict[Stage1ProbeName, Float]:
    """Evaluate linear, quadratic, MLP, and scale-invariant RF probes on identical frozen IMU embeddings."""
    lin_pred = classify(z_all[support_rows], support_labels, weights, z_all[held_rows])
    z_quad = quadratic(z_all, support_rows, weights)
    quad_pred = classify(z_quad[support_rows], support_labels, weights, z_quad[held_rows])
    mlp_pred = fit_mlp_probe(
        z_all, support_rows, support_labels, weights, held_rows, seed=probe_seed, cfg=exp084_cfg
    )
    rf_pred = fit_rf_probe(
        z_all, support_rows, support_labels, weights, held_rows,
        n_classes=ACTIVITIES, seed=probe_seed + 777,
        n_trees=cfg.rf_n_trees, max_depth=cfg.rf_max_depth,
        min_samples_leaf=cfg.rf_min_samples_leaf, n_thresholds=cfg.rf_n_thresholds,
    )
    return {
        Stage1ProbeName.LINEAR: (lin_pred == held_labels).astype(np.float64),
        Stage1ProbeName.QUADRATIC: (quad_pred == held_labels).astype(np.float64),
        Stage1ProbeName.MLP: (mlp_pred == held_labels).astype(np.float64),
        Stage1ProbeName.RF: (rf_pred == held_labels).astype(np.float64),
    }


def classify_multiclass(
    support: Float,
    label: Int,
    weights: Float,
    test: Float,
    *,
    n_classes: int,
    ridge: float = RIDGE,
) -> Int:
    """Weighted ridge with common RMS scaling generalized cleanly to `n_classes`."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(w.sum())
    center = w @ support
    centered = support - center
    rms = np.sqrt(w @ np.square(centered).mean(axis=1))
    if not (np.isfinite(rms) and rms > 0.0):
        raise ValueError("Degenerate labeled examples in classify_multiclass")
    z = centered / rms
    targets = np.eye(n_classes, dtype=np.float64)[label]
    bias = w @ targets
    zw = z.T * w
    beta = np.linalg.solve(zw @ z + ridge * np.eye(z.shape[1]), zw @ (targets - bias))
    scores = (test - center) @ beta / rms + bias
    if not np.isfinite(scores).all():
        raise FloatingPointError("Nonfinite scores in classify_multiclass")
    return scores.argmax(axis=1).astype(np.int64)


def fit_mlp_probe_multiclass(
    z_all: Float,
    support_rows: Int,
    support_labels: Int,
    weights: Float,
    held_rows: Int,
    *,
    n_classes: int,
    hidden_dim: int,
    steps: int,
    lr: float,
    wd: float,
    seed: int,
    device: torch.device,
) -> Int:
    """2-layer MLP readout on common-RMS normalized frozen embeddings."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / float(w.sum())
    z_norm = normalize(z_all, support_rows, w)
    d = z_norm.shape[1]
    seed_everything(seed)
    probe = nn.Sequential(
        nn.Linear(d, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, n_classes),
    ).to(device)
    x_sup = torch.from_numpy(np.ascontiguousarray(z_norm[support_rows], dtype=np.float32)).to(device)
    y_sup = torch.from_numpy(np.ascontiguousarray(support_labels, dtype=np.int64)).to(device)
    w_sup = torch.from_numpy(np.ascontiguousarray(w, dtype=np.float32)).to(device)
    x_held = torch.from_numpy(np.ascontiguousarray(z_norm[held_rows], dtype=np.float32)).to(device)

    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    probe.train()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = probe(x_sup)
        loss = (w_sup * F.cross_entropy(logits, y_sup, reduction="none")).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss in fit_mlp_probe_multiclass")
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        logits_held = probe(x_held).cpu().numpy().astype(np.float64)
    if not np.isfinite(logits_held).all():
        raise FloatingPointError("Nonfinite logits in fit_mlp_probe_multiclass")
    return logits_held.argmax(axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Stage 1: IMU Whitening & Untrained-Teacher Dissection (UCI HAR + MotionSense)
# ---------------------------------------------------------------------------


def describe_stage1_arm_costs(arch: ArchName, cfg: Exp090IMUConfig) -> dict[str, dict[str, Any]]:
    """Exact encoder parameter & inference FLOPs/window accounting for every Stage 1 arm."""
    d = _arch_dim(arch)
    p_d, macs_d = _encoder_params_and_macs(arch, d, cfg.mlp_hidden)
    p_2d, macs_2d = _encoder_params_and_macs(arch, 2 * d, cfg.mlp_hidden)
    flops_d = 2 * macs_d
    flops_2d = 2 * macs_2d
    flops_16x = BLOCKS * flops_d

    layout = (
        (RepArmName.TEACHER_RAW_1X, d, p_d, 1, flops_d),
        (RepArmName.TEACHER_UNSCALED_2D, 2 * d, p_d, BLOCKS, flops_16x),
        (RepArmName.TEACHER_RAW_2D, 2 * d, p_d, BLOCKS, flops_16x),
        (RepArmName.TEACHER_UNWHITENED_PCA_D, d, p_d, BLOCKS, flops_16x),
        (RepArmName.TEACHER_WHITENED_PCA_D, d, p_d, BLOCKS, flops_16x),
        (RepArmName.STUDENT_RAW_2D, 2 * d, p_2d, 1, flops_2d),
        (RepArmName.STUDENT_UNWHITENED_PCA_D, d, p_d, 1, flops_d),
        (RepArmName.STUDENT_WHITENED_PCA_D, d, p_d, 1, flops_d),
    )
    out: dict[str, dict[str, Any]] = {}
    for arm, odim, params, passes, flops in layout:
        out[arm.value] = {
            "arm": arm.value,
            "arch": arch.value,
            "output_dim": odim,
            "encoder_params": params,
            "inference_passes": passes,
            "encoder_flops_per_window": flops,
            "flops_ratio_vs_1x_d": float(flops / flops_d),
            "flops_ratio_vs_16x_teacher": float(flops / flops_16x),
        }
    return out


def encode_shifts_subset(
    arch: ArchName,
    encoder: nn.Module,
    *,
    x_feat_shifts_t: list[torch.Tensor],
    x_raw_std_t: torch.Tensor,
    rows: Int,
    out_dim: int,
    batch_size: int = 4096,
) -> Float:
    """Fast S=16 shift encoding restricted strictly to `rows` (e.g. `held_rows`)."""
    n = len(rows)
    z_shifts = np.empty((n, BLOCKS, out_dim), dtype=np.float64)
    if arch is ArchName.CNN1D_6:
        shift_step = LENGTH // BLOCKS
        x_sub = x_raw_std_t[rows].contiguous()
        for s in range(BLOCKS):
            x_s = x_sub if s == 0 else torch.roll(x_sub, shifts=s * shift_step, dims=-1)
            z_shifts[:, s, :] = _encode_tensor_batched(encoder, x_s, batch_size=batch_size)
        return z_shifts

    for s in range(BLOCKS):
        x_s = x_feat_shifts_t[s][rows].contiguous()
        z_shifts[:, s, :] = _encode_tensor_batched(encoder, x_s, batch_size=batch_size)
    return z_shifts


def _build_imu_teacher(
    teacher: IMUTeacherName,
    arch: ArchName,
    x_all_t: torch.Tensor,
    y_sync_fit: Float,
    fit_rows: Int,
    held_rows: Int,
    *,
    d: int,
    seed: int,
    epochs: int,
    batch_size: int,
    exp088_cfg: Exp088Config,
) -> tuple[nn.Module, Float, Float | None]:
    """Train pretext teacher (A_sync / A_mix_025 / B_shift_avg) or return fresh random-init encoder."""
    alpha = IMU_TEACHER_ALPHA[teacher]
    if alpha is None:
        seed_everything(seed)
        model = _build_pretext_model(arch, exp088_cfg.mlp_hidden, d)
        model.eval()
        z_raw = _encode_tensor_batched(model.encoder, x_all_t, batch_size=exp088_cfg.encode_batch_size)
        return model.encoder, z_raw, None

    y_tgt = mix_pretext_targets(y_sync_fit, alpha)
    model, z_raw, y_pred_held = fit_pretext_encoder(
        arch, x_all_t, y_tgt, fit_rows, held_rows,
        bottleneck_dim=d, seed=seed, epochs=epochs, batch_size=batch_size, cfg=exp088_cfg,
    )
    return model.encoder, z_raw, y_pred_held


def _stage1_contrast_specs() -> tuple[tuple[str, IMUTeacherName, RepArmName, IMUTeacherName, RepArmName], ...]:
    """All preregistered Stage 1 paired contrasts separating whitening, teacher probing, and pretext."""
    specs: list[tuple[str, IMUTeacherName, RepArmName, IMUTeacherName, RepArmName]] = []
    # 1. Within-teacher whitening & PCA dissection (all 4 teachers).
    for t in ALL_IMU_TEACHERS:
        tv = t.value
        specs.extend([
            (f"{tv}__student_whitened_minus_unwhitened", t, RepArmName.STUDENT_WHITENED_PCA_D, t, RepArmName.STUDENT_UNWHITENED_PCA_D),
            (f"{tv}__student_unwhitened_pca_minus_raw_2d", t, RepArmName.STUDENT_UNWHITENED_PCA_D, t, RepArmName.STUDENT_RAW_2D),
            (f"{tv}__student_whitened_pca_minus_raw_2d", t, RepArmName.STUDENT_WHITENED_PCA_D, t, RepArmName.STUDENT_RAW_2D),
            (f"{tv}__teacher_whitened_minus_unwhitened", t, RepArmName.TEACHER_WHITENED_PCA_D, t, RepArmName.TEACHER_UNWHITENED_PCA_D),
            (f"{tv}__teacher_unwhitened_pca_minus_raw_2d", t, RepArmName.TEACHER_UNWHITENED_PCA_D, t, RepArmName.TEACHER_RAW_2D),
            (f"{tv}__student_whitened_minus_teacher_whitened", t, RepArmName.STUDENT_WHITENED_PCA_D, t, RepArmName.TEACHER_WHITENED_PCA_D),
            (f"{tv}__student_raw_2d_minus_teacher_raw_1x", t, RepArmName.STUDENT_RAW_2D, t, RepArmName.TEACHER_RAW_1X),
            (f"{tv}__student_unwhitened_pca_d_minus_teacher_raw_1x", t, RepArmName.STUDENT_UNWHITENED_PCA_D, t, RepArmName.TEACHER_RAW_1X),
            (f"{tv}__student_whitened_pca_d_minus_teacher_raw_1x", t, RepArmName.STUDENT_WHITENED_PCA_D, t, RepArmName.TEACHER_RAW_1X),
            (f"{tv}__teacher_raw_2d_minus_teacher_raw_1x", t, RepArmName.TEACHER_RAW_2D, t, RepArmName.TEACHER_RAW_1X),
        ])
    # 2. Cross-teacher pretext vs. untrained_rand_init & alpha=0.25 vs. B_shift_avg contrasts.
    for tm in ALL_TARGET_MODES:
        sa = TARGET_TO_STUDENT_ARM[tm]
        ta = TARGET_TO_TEACHER_ARM[tm]
        specs.extend([
            (f"A_sync_minus_untrained__student_{tm.value}", IMUTeacherName.A_SYNC, sa, IMUTeacherName.UNTRAINED_RAND_INIT, sa),
            (f"A_mix_025_minus_untrained__student_{tm.value}", IMUTeacherName.A_MIX_025, sa, IMUTeacherName.UNTRAINED_RAND_INIT, sa),
            (f"B_shift_avg_minus_untrained__student_{tm.value}", IMUTeacherName.B_SHIFT_AVG, sa, IMUTeacherName.UNTRAINED_RAND_INIT, sa),
            (f"A_sync_minus_untrained__teacher_{tm.value}", IMUTeacherName.A_SYNC, ta, IMUTeacherName.UNTRAINED_RAND_INIT, ta),
            (f"A_mix_025_minus_B_shift_avg__student_{tm.value}", IMUTeacherName.A_MIX_025, sa, IMUTeacherName.B_SHIFT_AVG, sa),
            (f"A_mix_025_minus_A_sync__student_{tm.value}", IMUTeacherName.A_MIX_025, sa, IMUTeacherName.A_SYNC, sa),
        ])
    specs.extend([
        ("B_shift_avg_minus_A_sync__teacher_raw_1x", IMUTeacherName.B_SHIFT_AVG, RepArmName.TEACHER_RAW_1X, IMUTeacherName.A_SYNC, RepArmName.TEACHER_RAW_1X),
        ("A_sync_minus_untrained__teacher_raw_1x", IMUTeacherName.A_SYNC, RepArmName.TEACHER_RAW_1X, IMUTeacherName.UNTRAINED_RAND_INIT, RepArmName.TEACHER_RAW_1X),
    ])
    return tuple(specs)


def run_imu_uci_har(
    train: Windows,
    test: Windows,
    cfg: Exp090IMUConfig,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 4x3 teacher x target dissection on UCI HAR (9 held-out people)."""
    train.validate(21)
    test.validate(9)
    if np.intersect1d(train.person, test.person).size:
        raise ValueError("UCI HAR train/test subject leakage")

    n_train = len(train.label)
    held_rows = np.arange(n_train, n_train + len(test.label))
    accel_all = np.concatenate([train.acceleration, test.acceleration])
    gyro_all = np.concatenate([train.gyro, test.gyro])
    raw_x = features(accel_all)
    raw_y = features(gyro_all)
    raw_s = simple(accel_all)
    verify_shift_averaging_invariance(gyro_all, raw_y)

    test_means = balance(test.person, test.label)
    w_held_bal = test_means.mean(axis=0)
    anchor_check = verify_uci_linear_anchor(raw_x, raw_y, train, test, test_means, is_synthetic=is_synthetic)

    n_seeds = len(cfg.seeds)
    n_folds = len(cfg.uci_folds)
    n_held = len(test.label)
    exp088_cfg = cfg.to_exp088_config()
    exp084_cfg = cfg.to_exp084_config()

    baseline_correct: dict[tuple[str, Stage1ProbeName], Float] = {
        (b, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for b in ("simple_6", "summary_15") for p in ALL_STAGE1_PROBES
    }
    arm_correct: dict[tuple[ArchName, IMUTeacherName, RepArmName, Stage1ProbeName], Float] = {
        (a, t, arm, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for a in NEURAL_ARCHS for t in ALL_IMU_TEACHERS for arm in ALL_REP_ARMS for p in ALL_STAGE1_PROBES
    }
    teacher_gyro_r2: dict[tuple[ArchName, IMUTeacherName], Float] = {
        (a, t): np.zeros((n_seeds, n_folds, 9), dtype=np.float64)
        for a in NEURAL_ARCHS for t in ALL_IMU_TEACHERS if IMU_TEACHER_ALPHA[t] is not None
    }
    diag_keys = (
        "teacher_train_phase_var_frac",
        "teacher_held_phase_var_frac",
        "pca_explained_var_frac",
        "pca_condition_number",
        "student_raw_2d_r2",
        "student_unwhitened_pca_d_r2",
        "student_whitened_pca_d_r2",
        "student_whitened_pca_d_unwhitened_r2",
        "student_raw_2d_held_phase_var_frac",
        "student_unwhitened_pca_d_held_phase_var_frac",
        "student_whitened_pca_d_held_phase_var_frac",
    )
    diag_store: dict[tuple[ArchName, IMUTeacherName, str], Float] = {
        (a, t, k): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for a in NEURAL_ARCHS for t in ALL_IMU_TEACHERS for k in diag_keys
    }

    split_audits: list[dict[str, Any]] = []
    max_decomp_err = 0.0

    for f_idx, fold in enumerate(cfg.uci_folds):
        fit_rows, support_rows = roles(train.person, fold)
        n_rep_p, n_sup_p, n_held_p = assert_disjoint_people(
            train.person[fit_rows], train.person[support_rows], test.person,
            expected_rep=18, expected_support=3, expected_held=9,
        )
        split_audits.append(asdict(SplitAudit(
            archive=ArchiveName.UCI_HAR.value,
            split_id=f"fold_{fold}",
            n_rep_people=n_rep_p,
            n_support_people=n_sup_p,
            n_held_people=n_held_p,
            n_rep_windows=int(len(fit_rows)),
            n_support_windows=int(len(support_rows)),
            n_held_windows=int(len(held_rows)),
            subject_overlap=0,
        )))

        w_sup = balance(train.person[support_rows], train.label[support_rows]).mean(axis=0)
        mu_fit, scale_fit = build_feature_shift_stats(raw_x, fit_rows)
        if f_idx == 0:
            verify_shifted_feature_exactness(accel_all, raw_x, mu_fit, scale_fit)
        x_std = make_shifted_features_std(raw_x, mu_fit, scale_fit, 0)
        y_std = standardized(raw_y, fit_rows)
        s_std = standardized(raw_s, fit_rows)
        sum15_std = x_std[:, :SUMMARY]
        x_raw_std = standardize_raw_accel(accel_all, fit_rows)

        x_feat_shifts_t = [
            torch.from_numpy(np.ascontiguousarray(make_shifted_features_std(raw_x, mu_fit, scale_fit, s), dtype=np.float32))
            for s in range(BLOCKS)
        ]
        x_raw_std_t = torch.from_numpy(np.ascontiguousarray(x_raw_std, dtype=np.float32))
        y_sync_fit = y_std[fit_rows]

        for s_idx, seed in enumerate(cfg.seeds):
            base_seed = seed + 100 * f_idx
            for b_name, b_feat, b_off in (("simple_6", s_std, 10000), ("summary_15", sum15_std, 15000)):
                b_pr = evaluate_stage1_probes(
                    b_feat, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                    probe_seed=base_seed + b_off, cfg=cfg, exp084_cfg=exp084_cfg,
                )
                for p, c_vec in b_pr.items():
                    baseline_correct[(b_name, p)][s_idx, f_idx] = c_vec

            for arch in NEURAL_ARCHS:
                d = _arch_dim(arch)
                x_all_t = x_raw_std_t if arch is ArchName.CNN1D_6 else x_feat_shifts_t[0]
                ep_pre = _pretext_epochs(arch, False, exp088_cfg)
                bs_dist = _distill_batch_size(arch, False, exp088_cfg)

                for t_idx, teacher in enumerate(ALL_IMU_TEACHERS):
                    enc, z_raw, y_pred_held = _build_imu_teacher(
                        teacher, arch, x_all_t, y_sync_fit, fit_rows, held_rows,
                        d=d, seed=base_seed + t_idx * 17, epochs=ep_pre,
                        batch_size=cfg.batch_size_uci, exp088_cfg=exp088_cfg,
                    )
                    if y_pred_held is not None:
                        teacher_gyro_r2[(arch, teacher)][s_idx, f_idx] = total_and_parts(
                            y_std[held_rows], y_pred_held, test_means
                        )["explained"]

                    z_shifts = encode_all_shifts_cached(
                        arch, enc, x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                        out_dim=d, batch_size=cfg.encode_batch_size,
                    )
                    if not np.allclose(z_shifts[:, 0, :], z_raw, atol=1e-5):
                        raise ValueError(f"{arch.value} {teacher.value} shift=0 mismatch on UCI HAR")

                    dec_tr = compute_phase_covariance_decomposition(z_shifts[fit_rows], weights=None)
                    dec_he = compute_phase_covariance_decomposition(z_shifts[held_rows], weights=w_held_bal)
                    max_decomp_err = max(max_decomp_err, dec_tr.decomp_max_abs_err, dec_he.decomp_max_abs_err)
                    diag_store[(arch, teacher, "teacher_train_phase_var_frac")][s_idx, f_idx] = dec_tr.phase_var_frac
                    diag_store[(arch, teacher, "teacher_held_phase_var_frac")][s_idx, f_idx] = dec_he.phase_var_frac

                    ft = build_factorial_orbit_targets(z_shifts, fit_rows)
                    diag_store[(arch, teacher, "pca_explained_var_frac")][s_idx, f_idx] = ft.pca_explained_var_frac
                    diag_store[(arch, teacher, "pca_condition_number")][s_idx, f_idx] = ft.pca_condition_number

                    # Probe teacher representations directly (1x raw + 16x unscaled + 3 exact target spaces).
                    teacher_reps = (
                        (RepArmName.TEACHER_RAW_1X, z_raw, 100),
                        (RepArmName.TEACHER_UNSCALED_2D, ft.z_unscaled_2d_all, 200),
                        (RepArmName.TEACHER_RAW_2D, ft.target_raw_2d_all, 300),
                        (RepArmName.TEACHER_UNWHITENED_PCA_D, ft.target_unwhitened_pca_d_all, 400),
                        (RepArmName.TEACHER_WHITENED_PCA_D, ft.target_whitened_pca_d_all, 500),
                    )
                    for rep_arm, rep_z, p_off in teacher_reps:
                        pr = evaluate_stage1_probes(
                            rep_z, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 20000 + t_idx * 1000 + p_off,
                            cfg=cfg, exp084_cfg=exp084_cfg,
                        )
                        for p, c_vec in pr.items():
                            arm_correct[(arch, teacher, rep_arm, p)][s_idx, f_idx] = c_vec

                    # Train all 3 1x students (raw_2d, unwhitened_pca_d, whitened_pca_d) on fit_rows ONLY.
                    student_specs = (
                        (TargetMode.RAW_2D, 2 * d, ft.target_raw_2d_all, 600),
                        (TargetMode.UNWHITENED_PCA_D, d, ft.target_unwhitened_pca_d_all, 700),
                        (TargetMode.WHITENED_PCA_D, d, ft.target_whitened_pca_d_all, 800),
                    )
                    for tm, odim, tgt_all, p_off in student_specs:
                        stud, z_stud = fit_orbit_distill_student(
                            arch, x_all_t, tgt_all[fit_rows], fit_rows,
                            out_dim=odim, seed=base_seed + 3000 + t_idx * 100 + p_off,
                            epochs=cfg.distill_epochs_uci, batch_size=bs_dist, cfg=exp088_cfg,
                        )
                        r2_own = weighted_r2(tgt_all[held_rows], z_stud[held_rows], w_held_bal)
                        diag_store[(arch, teacher, f"student_{tm.value}_r2")][s_idx, f_idx] = r2_own
                        if tm is TargetMode.WHITENED_PCA_D:
                            # Rescale whitened predictions back to unwhitened PCA space for apples-to-apples R^2.
                            z_unw_pred = z_stud[held_rows] * ft.sd_d[None, :]
                            diag_store[(arch, teacher, "student_whitened_pca_d_unwhitened_r2")][s_idx, f_idx] = (
                                weighted_r2(ft.target_unwhitened_pca_d_all[held_rows], z_unw_pred, w_held_bal)
                            )

                        z_stud_sh_held = encode_shifts_subset(
                            arch, stud, x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                            rows=held_rows, out_dim=odim, batch_size=cfg.encode_batch_size,
                        )
                        dec_st = compute_phase_covariance_decomposition(z_stud_sh_held, weights=w_held_bal)
                        max_decomp_err = max(max_decomp_err, dec_st.decomp_max_abs_err)
                        diag_store[(arch, teacher, f"student_{tm.value}_held_phase_var_frac")][s_idx, f_idx] = (
                            dec_st.phase_var_frac
                        )

                        st_pr = evaluate_stage1_probes(
                            z_stud, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 20000 + t_idx * 1000 + p_off,
                            cfg=cfg, exp084_cfg=exp084_cfg,
                        )
                        st_arm = TARGET_TO_STUDENT_ARM[tm]
                        for p, c_vec in st_pr.items():
                            arm_correct[(arch, teacher, st_arm, p)][s_idx, f_idx] = c_vec

    # Aggregate UCI HAR results
    draws = np.random.default_rng(7600).integers(0, 9, size=(cfg.bootstrap_draws, 9))

    def acc_cube(corr_sfw: Float) -> Float:
        by_cell = np.stack([
            [cell_means(test_means, corr_sfw[s, f]) for f in range(n_folds)]
            for s in range(n_seeds)
        ])
        return by_cell.mean(axis=3)

    baselines_out: dict[str, Any] = {}
    for b_name in ("simple_6", "summary_15"):
        baselines_out[b_name] = {}
        for p in ALL_STAGE1_PROBES:
            ac = acc_cube(baseline_correct[(b_name, p)])
            baselines_out[b_name][p.value] = {
                "accuracy": float(ac.mean()),
                "accuracy_pct": float(ac.mean() * 100.0),
                "seed_accuracies": [float(v) for v in ac.mean(axis=(1, 2))],
                "seed_std": float(ac.mean(axis=(1, 2)).std(ddof=0)),
            }

    contrast_specs = _stage1_contrast_specs()
    arch_results: dict[str, Any] = {}
    for arch in NEURAL_ARCHS:
        cubes = {
            (t, arm, p): acc_cube(arm_correct[(arch, t, arm, p)])
            for t in ALL_IMU_TEACHERS for arm in ALL_REP_ARMS for p in ALL_STAGE1_PROBES
        }
        teachers_out: dict[str, Any] = {}
        for t in ALL_IMU_TEACHERS:
            arms_out: dict[str, Any] = {}
            for arm in ALL_REP_ARMS:
                arms_out[arm.value] = {
                    p.value: {
                        "accuracy": float(cubes[(t, arm, p)].mean()),
                        "accuracy_pct": float(cubes[(t, arm, p)].mean() * 100.0),
                        "seed_accuracies": [float(v) for v in cubes[(t, arm, p)].mean(axis=(1, 2))],
                        "seed_std": float(cubes[(t, arm, p)].mean(axis=(1, 2)).std(ddof=0)),
                    }
                    for p in ALL_STAGE1_PROBES
                }
            diags_out = {k: float(diag_store[(arch, t, k)].mean()) for k in diag_keys}
            if IMU_TEACHER_ALPHA[t] is not None:
                diags_out["pretext_gyro_r2"] = float(teacher_gyro_r2[(arch, t)].mean())
            else:
                diags_out["pretext_gyro_r2"] = None
            teachers_out[t.value] = {
                "alpha": IMU_TEACHER_ALPHA[t],
                "trained": IMU_TEACHER_ALPHA[t] is not None,
                "arms": arms_out,
                "diagnostics": diags_out,
            }

        contrasts_out: dict[str, Any] = {}
        for cname, t_hi, a_hi, t_lo, a_lo in contrast_specs:
            contrasts_out[cname] = {}
            for p in ALL_STAGE1_PROBES:
                delta = cubes[(t_hi, a_hi, p)] - cubes[(t_lo, a_lo, p)]
                flips = arm_correct[(arch, t_hi, a_hi, p)] - arm_correct[(arch, t_lo, a_lo, p)]
                contrasts_out[cname][p.value] = _uci_contrast(delta, draws, flips, test_means)

        # Attach teacher 16x capture fractions for A_sync students.
        for tm in ALL_TARGET_MODES:
            ck = f"A_sync__student_{tm.value}_minus_teacher_raw_1x"
            tk = "A_sync__teacher_raw_2d_minus_teacher_raw_1x"
            for p in ALL_STAGE1_PROBES:
                denom = float(contrasts_out[tk][p.value]["mean"])
                contrasts_out[ck][p.value]["teacher_raw_2d_capture_frac"] = (
                    float(contrasts_out[ck][p.value]["mean"] / denom) if abs(denom) > 1e-12 else 0.0
                )

        arch_results[arch.value] = {
            "arm_costs": describe_stage1_arm_costs(arch, cfg),
            "pretext_A_minus_B_gyro_r2": _uci_contrast(
                teacher_gyro_r2[(arch, IMUTeacherName.A_SYNC)]
                - teacher_gyro_r2[(arch, IMUTeacherName.B_SHIFT_AVG)],
                draws,
            ),
            "A_sync_gyro_r2": float(teacher_gyro_r2[(arch, IMUTeacherName.A_SYNC)].mean()),
            "B_shift_avg_gyro_r2": float(teacher_gyro_r2[(arch, IMUTeacherName.B_SHIFT_AVG)].mean()),
            "teachers": teachers_out,
            "contrasts": contrasts_out,
        }

    return {
        "archive": ArchiveName.UCI_HAR.value,
        "held_out_people": 9,
        "folds_evaluated": list(cfg.uci_folds),
        "seeds": list(cfg.seeds),
        "train_windows": int(len(train.label)),
        "test_windows": int(len(test.label)),
        "max_decomp_err": float(max_decomp_err),
        "anchor_check": anchor_check,
        "zero_pretext_baselines": baselines_out,
        "architectures": arch_results,
        "split_audits": split_audits,
    }


def run_imu_motionsense(
    archive: motion_sense.Archive,
    cfg: Exp090IMUConfig,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run Stage 1 4x3 teacher x target dissection on MotionSense (24 held-out people)."""
    archive.validate()
    groups = np.random.default_rng(7800).permutation(np.arange(1, motion_sense.N + 1)).reshape(8, 3)
    n_seeds = len(cfg.seeds)
    n_inner = cfg.ms_inner_folds_per_group
    if not 1 <= n_inner <= FOLDS:
        raise ValueError(f"ms_inner_folds_per_group must be in 1..{FOLDS}, got {n_inner}")
    exp088_cfg = cfg.to_exp088_config()
    exp084_cfg = cfg.to_exp084_config()

    lin_acc_a = np.zeros((8, n_inner, 3), dtype=np.float64)
    lin_acc_b = np.zeros((8, n_inner, 3), dtype=np.float64)
    lin_r2_a = np.zeros((8, n_inner, 3), dtype=np.float64)
    lin_r2_b = np.zeros((8, n_inner, 3), dtype=np.float64)

    baseline_acc: dict[tuple[str, Stage1ProbeName], Float] = {
        (b, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for b in ("simple_6", "summary_15") for p in ALL_STAGE1_PROBES
    }
    arm_acc: dict[tuple[ArchName, IMUTeacherName, RepArmName, Stage1ProbeName], Float] = {
        (a, t, arm, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for t in ALL_IMU_TEACHERS for arm in ALL_REP_ARMS for p in ALL_STAGE1_PROBES
    }
    teacher_gyro_r2: dict[tuple[ArchName, IMUTeacherName], Float] = {
        (a, t): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for t in ALL_IMU_TEACHERS if IMU_TEACHER_ALPHA[t] is not None
    }
    diag_keys = (
        "teacher_train_phase_var_frac",
        "teacher_held_phase_var_frac",
        "pca_explained_var_frac",
        "pca_condition_number",
        "student_raw_2d_r2",
        "student_unwhitened_pca_d_r2",
        "student_whitened_pca_d_r2",
        "student_whitened_pca_d_unwhitened_r2",
        "student_raw_2d_held_phase_var_frac",
        "student_unwhitened_pca_d_held_phase_var_frac",
        "student_whitened_pca_d_held_phase_var_frac",
    )
    diag_store: dict[tuple[ArchName, IMUTeacherName, str], Float] = {
        (a, t, k): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for a in NEURAL_ARCHS for t in ALL_IMU_TEACHERS for k in diag_keys
    }

    contrast_specs = _stage1_contrast_specs()
    rescues_c: dict[tuple[ArchName, str, Stage1ProbeName], Float] = {
        (a, cname, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for cname, *_ in contrast_specs for p in ALL_STAGE1_PROBES
    }
    damage_c: dict[tuple[ArchName, str, Stage1ProbeName], Float] = {
        (a, cname, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for cname, *_ in contrast_specs for p in ALL_STAGE1_PROBES
    }
    counts_c: dict[tuple[ArchName, str, Stage1ProbeName], list[int]] = {
        (a, cname, p): [0, 0]
        for a in NEURAL_ARCHS for cname, *_ in contrast_specs for p in ALL_STAGE1_PROBES
    }

    split_audits: list[dict[str, Any]] = []
    seen_people: list[int] = []
    seen_windows = 0
    max_decomp_err = 0.0

    for g_idx, ids in enumerate(groups):
        train, test, _ = archive.split(ids)
        seen_people.extend(np.unique(test.person).tolist())
        seen_windows += len(test.person)

        n_train = len(train.label)
        held_rows = np.arange(n_train, n_train + len(test.label))
        accel_all = np.concatenate([train.acceleration, test.acceleration])
        gyro_all = np.concatenate([train.gyro, test.gyro])
        raw_x = features(accel_all)
        raw_y = features(gyro_all)
        raw_s = simple(accel_all)
        if g_idx == 0:
            verify_shift_averaging_invariance(gyro_all, raw_y)
        test_means = balance(test.person, test.label)
        w_held_bal = test_means.mean(axis=0)

        inner_folds = tuple((g_idx + k) % FOLDS for k in range(n_inner))
        for k_idx, fold in enumerate(inner_folds):
            fit_rows, support_rows = roles(train.person, fold)
            n_rep_p, n_sup_p, n_held_p = assert_disjoint_people(
                train.person[fit_rows], train.person[support_rows], test.person,
                expected_rep=18, expected_support=3, expected_held=3,
            )
            split_audits.append(asdict(SplitAudit(
                archive=ArchiveName.MOTIONSENSE.value,
                split_id=f"group_{g_idx}_fold_{fold}",
                n_rep_people=n_rep_p,
                n_support_people=n_sup_p,
                n_held_people=n_held_p,
                n_rep_windows=int(len(fit_rows)),
                n_support_windows=int(len(support_rows)),
                n_held_windows=int(len(held_rows)),
                subject_overlap=0,
            )))

            w_sup = balance(train.person[support_rows], train.label[support_rows]).mean(axis=0)
            mu_fit, scale_fit = build_feature_shift_stats(raw_x, fit_rows)
            if g_idx == 0 and k_idx == 0:
                verify_shifted_feature_exactness(accel_all, raw_x, mu_fit, scale_fit)
            x_std = make_shifted_features_std(raw_x, mu_fit, scale_fit, 0)
            y_std = standardized(raw_y, fit_rows)
            s_std = standardized(raw_s, fit_rows)
            sum15_std = x_std[:, :SUMMARY]
            x_raw_std = standardize_raw_accel(accel_all, fit_rows)
            y_sync_fit = y_std[fit_rows]

            # Matched-subset linear_6 anchor check.
            for tag, alpha_val in (("A", 1.0), ("B", 0.0)):
                yt = mix_pretext_targets(y_sync_fit, alpha_val)
                _, z_l, y_pl = fit_linear_encoder(x_std, yt, fit_rows, held_rows, width=6)
                pred_l = classify(z_l[support_rows], train.label[support_rows], w_sup, z_l[held_rows])
                acc_p = cell_means(test_means, (pred_l == test.label).astype(np.float64)).mean(axis=1)
                r2_p = total_and_parts(y_std[held_rows], y_pl, test_means)["explained"]
                if tag == "A":
                    lin_acc_a[g_idx, k_idx] = acc_p
                    lin_r2_a[g_idx, k_idx] = r2_p
                else:
                    lin_acc_b[g_idx, k_idx] = acc_p
                    lin_r2_b[g_idx, k_idx] = r2_p

            x_feat_shifts_t = [
                torch.from_numpy(np.ascontiguousarray(make_shifted_features_std(raw_x, mu_fit, scale_fit, s), dtype=np.float32))
                for s in range(BLOCKS)
            ]
            x_raw_std_t = torch.from_numpy(np.ascontiguousarray(x_raw_std, dtype=np.float32))

            for s_idx, seed in enumerate(cfg.seeds):
                base_seed = seed + 1000 * g_idx + 100 * k_idx
                for b_name, b_feat, b_off in (("simple_6", s_std, 10000), ("summary_15", sum15_std, 15000)):
                    b_pr = evaluate_stage1_probes(
                        b_feat, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=base_seed + b_off, cfg=cfg, exp084_cfg=exp084_cfg,
                    )
                    for p, c_vec in b_pr.items():
                        baseline_acc[(b_name, p)][s_idx, g_idx, k_idx] = cell_means(test_means, c_vec).mean(axis=1)

                for arch in NEURAL_ARCHS:
                    d = _arch_dim(arch)
                    x_all_t = x_raw_std_t if arch is ArchName.CNN1D_6 else x_feat_shifts_t[0]
                    ep_pre = _pretext_epochs(arch, True, exp088_cfg)
                    bs_dist = _distill_batch_size(arch, True, exp088_cfg)
                    unit_corr: dict[tuple[IMUTeacherName, RepArmName, Stage1ProbeName], Float] = {}

                    for t_idx, teacher in enumerate(ALL_IMU_TEACHERS):
                        enc, z_raw, y_pred_held = _build_imu_teacher(
                            teacher, arch, x_all_t, y_sync_fit, fit_rows, held_rows,
                            d=d, seed=base_seed + t_idx * 17, epochs=ep_pre,
                            batch_size=cfg.batch_size_ms, exp088_cfg=exp088_cfg,
                        )
                        if y_pred_held is not None:
                            teacher_gyro_r2[(arch, teacher)][s_idx, g_idx, k_idx] = total_and_parts(
                                y_std[held_rows], y_pred_held, test_means
                            )["explained"]

                        z_shifts = encode_all_shifts_cached(
                            arch, enc, x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                            out_dim=d, batch_size=cfg.encode_batch_size,
                        )
                        if not np.allclose(z_shifts[:, 0, :], z_raw, atol=1e-5):
                            raise ValueError(f"{arch.value} {teacher.value} shift=0 mismatch on MotionSense")

                        dec_tr = compute_phase_covariance_decomposition(z_shifts[fit_rows], weights=None)
                        dec_he = compute_phase_covariance_decomposition(z_shifts[held_rows], weights=w_held_bal)
                        max_decomp_err = max(max_decomp_err, dec_tr.decomp_max_abs_err, dec_he.decomp_max_abs_err)
                        diag_store[(arch, teacher, "teacher_train_phase_var_frac")][s_idx, g_idx, k_idx] = dec_tr.phase_var_frac
                        diag_store[(arch, teacher, "teacher_held_phase_var_frac")][s_idx, g_idx, k_idx] = dec_he.phase_var_frac

                        ft = build_factorial_orbit_targets(z_shifts, fit_rows)
                        diag_store[(arch, teacher, "pca_explained_var_frac")][s_idx, g_idx, k_idx] = ft.pca_explained_var_frac
                        diag_store[(arch, teacher, "pca_condition_number")][s_idx, g_idx, k_idx] = ft.pca_condition_number

                        teacher_reps = (
                            (RepArmName.TEACHER_RAW_1X, z_raw, 100),
                            (RepArmName.TEACHER_UNSCALED_2D, ft.z_unscaled_2d_all, 200),
                            (RepArmName.TEACHER_RAW_2D, ft.target_raw_2d_all, 300),
                            (RepArmName.TEACHER_UNWHITENED_PCA_D, ft.target_unwhitened_pca_d_all, 400),
                            (RepArmName.TEACHER_WHITENED_PCA_D, ft.target_whitened_pca_d_all, 500),
                        )
                        for rep_arm, rep_z, p_off in teacher_reps:
                            pr = evaluate_stage1_probes(
                                rep_z, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                                probe_seed=base_seed + 20000 + t_idx * 1000 + p_off,
                                cfg=cfg, exp084_cfg=exp084_cfg,
                            )
                            for p, c_vec in pr.items():
                                unit_corr[(teacher, rep_arm, p)] = c_vec
                                arm_acc[(arch, teacher, rep_arm, p)][s_idx, g_idx, k_idx] = (
                                    cell_means(test_means, c_vec).mean(axis=1)
                                )

                        student_specs = (
                            (TargetMode.RAW_2D, 2 * d, ft.target_raw_2d_all, 600),
                            (TargetMode.UNWHITENED_PCA_D, d, ft.target_unwhitened_pca_d_all, 700),
                            (TargetMode.WHITENED_PCA_D, d, ft.target_whitened_pca_d_all, 800),
                        )
                        for tm, odim, tgt_all, p_off in student_specs:
                            stud, z_stud = fit_orbit_distill_student(
                                arch, x_all_t, tgt_all[fit_rows], fit_rows,
                                out_dim=odim, seed=base_seed + 3000 + t_idx * 100 + p_off,
                                epochs=cfg.distill_epochs_ms, batch_size=bs_dist, cfg=exp088_cfg,
                            )
                            r2_own = weighted_r2(tgt_all[held_rows], z_stud[held_rows], w_held_bal)
                            diag_store[(arch, teacher, f"student_{tm.value}_r2")][s_idx, g_idx, k_idx] = r2_own
                            if tm is TargetMode.WHITENED_PCA_D:
                                z_unw_pred = z_stud[held_rows] * ft.sd_d[None, :]
                                diag_store[(arch, teacher, "student_whitened_pca_d_unwhitened_r2")][s_idx, g_idx, k_idx] = (
                                    weighted_r2(ft.target_unwhitened_pca_d_all[held_rows], z_unw_pred, w_held_bal)
                                )

                            z_stud_sh_held = encode_shifts_subset(
                                arch, stud, x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                                rows=held_rows, out_dim=odim, batch_size=cfg.encode_batch_size,
                            )
                            dec_st = compute_phase_covariance_decomposition(z_stud_sh_held, weights=w_held_bal)
                            max_decomp_err = max(max_decomp_err, dec_st.decomp_max_abs_err)
                            diag_store[(arch, teacher, f"student_{tm.value}_held_phase_var_frac")][s_idx, g_idx, k_idx] = (
                                dec_st.phase_var_frac
                            )

                            st_pr = evaluate_stage1_probes(
                                z_stud, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                                probe_seed=base_seed + 20000 + t_idx * 1000 + p_off,
                                cfg=cfg, exp084_cfg=exp084_cfg,
                            )
                            st_arm = TARGET_TO_STUDENT_ARM[tm]
                            for p, c_vec in st_pr.items():
                                unit_corr[(teacher, st_arm, p)] = c_vec
                                arm_acc[(arch, teacher, st_arm, p)][s_idx, g_idx, k_idx] = (
                                    cell_means(test_means, c_vec).mean(axis=1)
                                )

                    for cname, t_hi, a_hi, t_lo, a_lo in contrast_specs:
                        for p in ALL_STAGE1_PROBES:
                            flips = unit_corr[(t_hi, a_hi, p)] - unit_corr[(t_lo, a_lo, p)]
                            rescues_c[(arch, cname, p)][s_idx, g_idx, k_idx] = cell_means(test_means, flips == 1.0).mean(axis=1)
                            damage_c[(arch, cname, p)][s_idx, g_idx, k_idx] = cell_means(test_means, flips == -1.0).mean(axis=1)
                            counts_c[(arch, cname, p)][0] += int((flips > 0).sum())
                            counts_c[(arch, cname, p)][1] += int((flips < 0).sum())

    if sorted(seen_people) != list(range(1, motion_sense.N + 1)) or seen_windows != len(archive.data.person):
        raise ValueError("MotionSense held-out triples failed to partition all 24 people")

    draws = np.random.default_rng(7801).integers(0, 8, size=(cfg.bootstrap_draws, 8))
    lin_delta = (lin_acc_b - lin_acc_a).mean(axis=1).reshape(-1)
    lin_wins = int((lin_delta > 1e-12).sum())
    lin_r2_diff = float((lin_r2_a - lin_r2_b).mean())
    matched_lin_ok = (
        (float(lin_delta.mean()) >= 0.20 and lin_wins >= 22 and lin_r2_diff >= 0.05)
        if not is_synthetic
        else (lin_r2_diff > 0.0)
    )
    anchor_check = {
        "mode": "matched_subset_linear_6",
        "passed": bool(matched_lin_ok),
        "linear_6_B_minus_A_pp": float(lin_delta.mean() * 100.0),
        "linear_6_B_minus_A_wins": lin_wins,
        "linear_6_A_minus_B_gyro_r2_pp": float(lin_r2_diff * 100.0),
    }

    baselines_out = {
        b_name: {
            p.value: {
                "accuracy": float(baseline_acc[(b_name, p)].mean()),
                "accuracy_pct": float(baseline_acc[(b_name, p)].mean() * 100.0),
                "seed_accuracies": [float(v) for v in baseline_acc[(b_name, p)].mean(axis=(1, 2, 3))],
                "seed_std": float(baseline_acc[(b_name, p)].mean(axis=(1, 2, 3)).std(ddof=0)),
            }
            for p in ALL_STAGE1_PROBES
        }
        for b_name in ("simple_6", "summary_15")
    }

    arch_results: dict[str, Any] = {}
    for arch in NEURAL_ARCHS:
        teachers_out: dict[str, Any] = {}
        for t in ALL_IMU_TEACHERS:
            arms_out = {
                arm.value: {
                    p.value: {
                        "accuracy": float(arm_acc[(arch, t, arm, p)].mean()),
                        "accuracy_pct": float(arm_acc[(arch, t, arm, p)].mean() * 100.0),
                        "seed_accuracies": [float(v) for v in arm_acc[(arch, t, arm, p)].mean(axis=(1, 2, 3))],
                        "seed_std": float(arm_acc[(arch, t, arm, p)].mean(axis=(1, 2, 3)).std(ddof=0)),
                    }
                    for p in ALL_STAGE1_PROBES
                }
                for arm in ALL_REP_ARMS
            }
            diags_out = {k: float(diag_store[(arch, t, k)].mean()) for k in diag_keys}
            diags_out["pretext_gyro_r2"] = (
                float(teacher_gyro_r2[(arch, t)].mean()) if IMU_TEACHER_ALPHA[t] is not None else None
            )
            teachers_out[t.value] = {
                "alpha": IMU_TEACHER_ALPHA[t],
                "trained": IMU_TEACHER_ALPHA[t] is not None,
                "arms": arms_out,
                "diagnostics": diags_out,
            }

        contrasts_out: dict[str, Any] = {}
        for cname, t_hi, a_hi, t_lo, a_lo in contrast_specs:
            contrasts_out[cname] = {}
            for p in ALL_STAGE1_PROBES:
                aa, la = counts_c[(arch, cname, p)]
                contrasts_out[cname][p.value] = _ms_contrast(
                    arm_acc[(arch, t_hi, a_hi, p)] - arm_acc[(arch, t_lo, a_lo, p)],
                    draws, rescues_c[(arch, cname, p)], damage_c[(arch, cname, p)], aa, la,
                )

        for tm in ALL_TARGET_MODES:
            ck = f"A_sync__student_{tm.value}_minus_teacher_raw_1x"
            tk = "A_sync__teacher_raw_2d_minus_teacher_raw_1x"
            for p in ALL_STAGE1_PROBES:
                denom = float(contrasts_out[tk][p.value]["mean"])
                contrasts_out[ck][p.value]["teacher_raw_2d_capture_frac"] = (
                    float(contrasts_out[ck][p.value]["mean"] / denom) if abs(denom) > 1e-12 else 0.0
                )

        arch_results[arch.value] = {
            "arm_costs": describe_stage1_arm_costs(arch, cfg),
            "pretext_A_minus_B_gyro_r2": _ms_contrast(
                teacher_gyro_r2[(arch, IMUTeacherName.A_SYNC)]
                - teacher_gyro_r2[(arch, IMUTeacherName.B_SHIFT_AVG)],
                draws,
            ),
            "A_sync_gyro_r2": float(teacher_gyro_r2[(arch, IMUTeacherName.A_SYNC)].mean()),
            "B_shift_avg_gyro_r2": float(teacher_gyro_r2[(arch, IMUTeacherName.B_SHIFT_AVG)].mean()),
            "teachers": teachers_out,
            "contrasts": contrasts_out,
        }

    return {
        "archive": ArchiveName.MOTIONSENSE.value,
        "held_out_people": 24,
        "held_out_groups": 8,
        "inner_folds_per_group": n_inner,
        "seeds": list(cfg.seeds),
        "total_windows": int(len(archive.data.person)),
        "max_decomp_err": float(max_decomp_err),
        "anchor_check": anchor_check,
        "zero_pretext_baselines": baselines_out,
        "architectures": arch_results,
        "split_audits": split_audits,
    }


def evaluate_stage1_verdict(archives_out: dict[str, Any], *, is_synthetic: bool = False) -> dict[str, Any]:
    """Evaluate preregistered EXP-090 Stage 1 whitening & untrained-teacher kill gates."""
    subject_gates = {
        ArchiveName.UCI_HAR.value: 8,
        ArchiveName.MOTIONSENSE.value: 19,
    }
    anchor_ok = True
    all_pretext_valid = True
    max_decomp_err = 0.0
    total_cells = 0

    for arch_key, res in archives_out.items():
        anchor_ok = anchor_ok and bool(res["anchor_check"]["passed"])
        max_decomp_err = max(max_decomp_err, float(res.get("max_decomp_err", 0.0)))
        min_sub = subject_gates[arch_key]
        for arch in NEURAL_ARCHS:
            total_cells += 1
            ar = res["architectures"][arch.value]
            a_r2 = float(ar["A_sync_gyro_r2"])
            diff = ar["pretext_A_minus_B_gyro_r2"]
            ok = (
                (a_r2 > 0.15 and diff["mean"] >= 0.02 and diff["subjects"]["wins"] >= min_sub)
                if not is_synthetic
                else (diff["mean"] > 0.0)
            )
            all_pretext_valid = all_pretext_valid and bool(ok)

    if not anchor_ok or not all_pretext_valid or max_decomp_err > 1e-6:
        return {
            "primary_verdict": Stage1Verdict.ANCHOR_OR_PRETEXT_INVALID.value,
            "anchor_ok": anchor_ok,
            "all_pretext_valid": all_pretext_valid,
            "max_decomp_err": max_decomp_err,
            "stage1_untrained_kill_triggered": True,
            "total_cells": total_cells,
        }

    # Count cells where untrained_rand_init lands within 3.0 pp of A_sync (A_sync - untrained < 3.0 pp)
    untrained_within_3pp_by_target: dict[str, int] = {tm.value: 0 for tm in ALL_TARGET_MODES}
    a_mix_untrained_within_3pp_by_target: dict[str, int] = {tm.value: 0 for tm in ALL_TARGET_MODES}
    whitening_ge_3pp_cells = 0
    unwhitened_beats_raw_2d_cells = 0
    teacher_whitening_gains_pp: list[float] = []
    student_whitening_gains_pp: list[float] = []
    student_whitening_rf_gains_pp: list[float] = []
    teacher_whitening_rf_gains_pp: list[float] = []

    for arch_key, res in archives_out.items():
        for arch in NEURAL_ARCHS:
            c = res["architectures"][arch.value]["contrasts"]
            for tm in ALL_TARGET_MODES:
                delta_a_u = float(c[f"A_sync_minus_untrained__student_{tm.value}"][Stage1ProbeName.LINEAR.value]["mean_pp"])
                if delta_a_u < 3.0:
                    untrained_within_3pp_by_target[tm.value] += 1
                delta_m_u = float(c[f"A_mix_025_minus_untrained__student_{tm.value}"][Stage1ProbeName.LINEAR.value]["mean_pp"])
                if delta_m_u < 3.0:
                    a_mix_untrained_within_3pp_by_target[tm.value] += 1

            w_gain = float(c["A_sync__student_whitened_minus_unwhitened"][Stage1ProbeName.LINEAR.value]["mean_pp"])
            tw_gain = float(c["A_sync__teacher_whitened_minus_unwhitened"][Stage1ProbeName.LINEAR.value]["mean_pp"])
            w_rf = float(c["A_sync__student_whitened_minus_unwhitened"][Stage1ProbeName.RF.value]["mean_pp"])
            tw_rf = float(c["A_sync__teacher_whitened_minus_unwhitened"][Stage1ProbeName.RF.value]["mean_pp"])
            unw_vs_2d = float(c["A_sync__student_unwhitened_pca_minus_raw_2d"][Stage1ProbeName.LINEAR.value]["mean_pp"])

            student_whitening_gains_pp.append(w_gain)
            teacher_whitening_gains_pp.append(tw_gain)
            student_whitening_rf_gains_pp.append(w_rf)
            teacher_whitening_rf_gains_pp.append(tw_rf)
            if w_gain >= 3.0:
                whitening_ge_3pp_cells += 1
            if unw_vs_2d > 0.0:
                unwhitened_beats_raw_2d_cells += 1

    # Preregistered Stage 1 Kill Trigger: >= 4/6 cells (or >= 2/3 of evaluated cells) where untrained lands within 3 pp of A_sync.
    kill_threshold_cells = 4 if total_cells == 6 else max(1, math.ceil((2.0 / 3.0) * total_cells))
    kill_raw_2d = untrained_within_3pp_by_target[TargetMode.RAW_2D.value] >= kill_threshold_cells
    kill_whitened = untrained_within_3pp_by_target[TargetMode.WHITENED_PCA_D.value] >= kill_threshold_cells
    kill_triggered = bool(kill_raw_2d or kill_whitened)

    whitening_confound_confirmed = bool(
        whitening_ge_3pp_cells >= (5 if total_cells == 6 else max(1, total_cells - 1))
    )

    if kill_triggered:
        primary = Stage1Verdict.H0_KILLED_UNTRAINED_TEACHER_MATCHES
    elif whitening_confound_confirmed:
        primary = Stage1Verdict.H1_WHITENING_CONFOUND_AND_PRETEXT_VALID
    else:
        primary = Stage1Verdict.H1_PRETEXT_VALID_NO_WHITENING_CONFOUND

    return {
        "primary_verdict": primary.value,
        "anchor_ok": anchor_ok,
        "all_pretext_valid": all_pretext_valid,
        "max_decomp_err": max_decomp_err,
        "total_cells": total_cells,
        "kill_threshold_cells": kill_threshold_cells,
        "untrained_within_3pp_of_A_sync_cells": untrained_within_3pp_by_target,
        "untrained_within_3pp_of_A_mix_025_cells": a_mix_untrained_within_3pp_by_target,
        "kill_raw_2d_triggered": kill_raw_2d,
        "kill_whitened_pca_d_triggered": kill_whitened,
        "stage1_untrained_kill_triggered": kill_triggered,
        "whitening_beats_unwhitened_ge_3pp_cells": whitening_ge_3pp_cells,
        "whitening_confound_confirmed": whitening_confound_confirmed,
        "unwhitened_pca_beats_raw_2d_cells": unwhitened_beats_raw_2d_cells,
        "mean_A_sync_student_whitening_gain_linear_pp": float(np.mean(student_whitening_gains_pp)),
        "mean_A_sync_teacher_whitening_gain_linear_pp": float(np.mean(teacher_whitening_gains_pp)),
        "mean_A_sync_student_whitening_gain_rf_pp": float(np.mean(student_whitening_rf_gains_pp)),
        "mean_A_sync_teacher_whitening_gain_rf_pp": float(np.mean(teacher_whitening_rf_gains_pp)),
    }


def render_stage1_report(payload: dict[str, Any]) -> str:
    """Render concise Markdown summary directly from computed EXP-090 Stage 1 JSON."""
    v = payload["verdict"]
    lines = [
        "# EXP-090 Stage 1 · IMU Whitening & Untrained-Teacher Dissection",
        "",
        f"- **Mode:** `{payload['mode']}`",
        f"- **Primary Verdict:** `{v['primary_verdict']}`",
        f"- **Stage 1 Untrained Kill Triggered:** `{v['stage1_untrained_kill_triggered']}` "
        f"(cells within 3.0 pp of `A_sync`: `{v.get('untrained_within_3pp_of_A_sync_cells')}`)",
        f"- **Whitening Confound (`>= 3 pp` in `>= 5/6`):** `{v.get('whitening_confound_confirmed')}` "
        f"(`{v.get('whitening_beats_unwhitened_ge_3pp_cells')}/{v.get('total_cells')}` cells; "
        f"student linear mean `{v.get('mean_A_sync_student_whitening_gain_linear_pp', 0.0):+.2f} pp`, "
        f"teacher linear mean `{v.get('mean_A_sync_teacher_whitening_gain_linear_pp', 0.0):+.2f} pp`, "
        f"student RF mean `{v.get('mean_A_sync_student_whitening_gain_rf_pp', 0.0):+.2f} pp`, "
        f"teacher RF mean `{v.get('mean_A_sync_teacher_whitening_gain_rf_pp', 0.0):+.2f} pp`)",
        f"- **Max Variance-Decomposition Error:** `{v['max_decomp_err']:.2e}`",
        f"- **Elapsed Seconds:** `{payload['elapsed_seconds']:.2f}s` (`{payload['hardware']}`)",
        "",
    ]
    for arch_key, res in payload["archives"].items():
        lines.extend([
            f"## Archive: `{arch_key}` ({res['held_out_people']} held-out people)",
            "",
            "| Arch | Teacher | `T_raw 1×` | `T_raw 2d` | `T_unw d` | `T_whi d` | `S_raw 2d` (R²/Ph%) | `S_unw d` (R²/Ph%) | `S_whi d` (R²/Ph%) | `A - Untr` (whi/2d) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
        ])
        for arch in NEURAL_ARCHS:
            ar = res["architectures"][arch.value]
            c = ar["contrasts"]
            au_whi = c["A_sync_minus_untrained__student_whitened_pca_d"]["linear_probe"]["mean_pp"]
            au_2d = c["A_sync_minus_untrained__student_raw_2d"]["linear_probe"]["mean_pp"]
            for t in ALL_IMU_TEACHERS:
                td = ar["teachers"][t.value]
                arms = td["arms"]
                dg = td["diagnostics"]
                au_str = f"{au_whi:+.2f} / {au_2d:+.2f}" if t is IMUTeacherName.A_SYNC else "—"
                lines.append(
                    f"| `{arch.value}` | `{t.value}` "
                    f"| {arms['teacher_raw_1x']['linear_probe']['accuracy_pct']:.2f}% "
                    f"| {arms['teacher_raw_2d']['linear_probe']['accuracy_pct']:.2f}% "
                    f"| {arms['teacher_unwhitened_pca_d']['linear_probe']['accuracy_pct']:.2f}% "
                    f"| {arms['teacher_whitened_pca_d']['linear_probe']['accuracy_pct']:.2f}% "
                    f"| {arms['student_raw_2d']['linear_probe']['accuracy_pct']:.2f}% ({dg['student_raw_2d_r2']:.2f}/{dg['student_raw_2d_held_phase_var_frac']*100:.1f}%) "
                    f"| {arms['student_unwhitened_pca_d']['linear_probe']['accuracy_pct']:.2f}% ({dg['student_unwhitened_pca_d_r2']:.2f}/{dg['student_unwhitened_pca_d_held_phase_var_frac']*100:.1f}%) "
                    f"| {arms['student_whitened_pca_d']['linear_probe']['accuracy_pct']:.2f}% ({dg['student_whitened_pca_d_r2']:.2f}/{dg['student_whitened_pca_d_held_phase_var_frac']*100:.1f}%) "
                    f"| {au_str} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Stage 2: Exact D4 Group Algebra & EuroSAT 13-Band MS Generalization
# ---------------------------------------------------------------------------


def apply_d4_numpy(arr: NDArray[Any], g: int) -> NDArray[Any]:
    """Apply exact dihedral group element g in {0..7} to last two spatial axes (H, W).

    Canonical parameterization: g = 4 * flip + rot90_k, where horizontal flip (last axis)
    is applied first when flip == 1, followed by k counter-clockwise 90-degree rotations.
    Zero wrap-around seam and zero interpolation.
    """
    if not 0 <= g < D4_ORDER:
        raise ValueError(f"D4 group element g must be in 0..7, got {g}")
    if arr.ndim < 2 or arr.shape[-2] != arr.shape[-1]:
        raise ValueError(f"apply_d4_numpy requires square spatial dims (..., H, H), got {arr.shape}")
    out = arr[..., ::-1] if g >= 4 else arr
    k = g & 3
    if k:
        out = np.rot90(out, k=k, axes=(-2, -1))
    return np.ascontiguousarray(out)


def apply_d4_torch(x: torch.Tensor, g: int) -> torch.Tensor:
    """Apply exact dihedral group element g in {0..7} to last two spatial axes (H, W)."""
    if not 0 <= g < D4_ORDER:
        raise ValueError(f"D4 group element g must be in 0..7, got {g}")
    if x.ndim < 2 or x.shape[-2] != x.shape[-1]:
        raise ValueError(f"apply_d4_torch requires square spatial dims (..., H, H), got {tuple(x.shape)}")
    out = torch.flip(x, dims=(-1,)) if g >= 4 else x
    k = g & 3
    if k:
        out = torch.rot90(out, k=k, dims=(-2, -1))
    return out


def d4_orbit_mean_numpy(arr: NDArray[np.floating[Any]]) -> Float:
    """Exact D4 orbit average (1/8) sum_{g in D4} T_g(arr)."""
    acc = np.zeros(arr.shape, dtype=np.float64)
    for g in range(D4_ORDER):
        acc += apply_d4_numpy(arr, g)
    return acc / float(D4_ORDER)


def verify_d4_group_axioms() -> dict[str, Any]:
    """Programmatically verify exact D4 group closure, inverse, associativity, and orbit invariance."""
    rng = np.random.default_rng(9000)
    probe = rng.normal(size=(8, 8))
    orbit = [apply_d4_numpy(probe, g) for g in range(D4_ORDER)]

    # 1. Identity & distinctness (|D4| == 8).
    if not np.array_equal(orbit[0], probe):
        raise ValueError("D4 identity g=0 failed")
    for i in range(D4_ORDER):
        for j in range(i + 1, D4_ORDER):
            if np.allclose(orbit[i], orbit[j], atol=1e-10):
                raise ValueError(f"D4 elements {i} and {j} collapsed")

    # 2. Exact closure & multiplication table.
    mul = np.full((D4_ORDER, D4_ORDER), -1, dtype=np.int64)
    for a in range(D4_ORDER):
        for b in range(D4_ORDER):
            comp = apply_d4_numpy(orbit[b], a)
            for c in range(D4_ORDER):
                if np.allclose(comp, orbit[c], atol=1e-13):
                    mul[a, b] = c
                    break
            if mul[a, b] < 0:
                raise ValueError(f"D4 closure failed for ({a}, {b})")

    # 3. Exact unique inverses & associativity.
    inv = np.full(D4_ORDER, -1, dtype=np.int64)
    for a in range(D4_ORDER):
        for b in range(D4_ORDER):
            if mul[a, b] == 0 and mul[b, a] == 0:
                inv[a] = b
                break
        if inv[a] < 0:
            raise ValueError(f"D4 inverse missing for {a}")
    for a in range(D4_ORDER):
        for b in range(D4_ORDER):
            for c in range(D4_ORDER):
                if mul[mul[a, b], c] != mul[a, mul[b, c]]:
                    raise ValueError(f"D4 associativity failed on ({a}, {b}, {c})")

    # 4. Exact orbit-mean invariance across all h in D4.
    mean_0 = d4_orbit_mean_numpy(probe)
    max_inv_err = max(
        float(np.max(np.abs(d4_orbit_mean_numpy(apply_d4_numpy(probe, h)) - mean_0)))
        for h in range(D4_ORDER)
    )
    if max_inv_err > 1e-12:
        raise ValueError(f"D4 orbit-mean invariance error {max_inv_err:.3e} > 1e-12")

    # 5. Exact PyTorch parity with NumPy for all g in 0..7.
    probe_t = torch.from_numpy(probe)
    max_torch_err = max(
        float(np.max(np.abs(apply_d4_torch(probe_t, g).numpy() - orbit[g])))
        for g in range(D4_ORDER)
    )
    if max_torch_err > 1e-14:
        raise ValueError(f"D4 torch-vs-numpy mismatch {max_torch_err:.3e}")

    return {
        "order": D4_ORDER,
        "closure_verified": True,
        "inverses_verified": True,
        "associativity_verified": True,
        "max_orbit_mean_invariance_err": max_inv_err,
        "max_torch_numpy_parity_err": max_torch_err,
        "inverses": inv.tolist(),
    }


def extract_d4_spectral_summary(imgs: NDArray[np.floating[Any]]) -> Float:
    """Extract exact D4-invariant per-band global mean + 3 radial 2D-FFT log-RMS bands.

    Input shape: (N, C, H, W) with H == W.
    Output shape: (N, 4 * C). Exact D4 invariance verified to < 1e-12 because squared
    wrapped 2D frequency radius k_u^2 + k_v^2 is preserved identically by all 8 D4 symmetries.
    """
    x = np.asarray(imgs, dtype=np.float64)
    if x.ndim != 4 or x.shape[2] != x.shape[3]:
        raise ValueError(f"Expected (N, C, H, H), got {x.shape}")
    n, c, h, _ = x.shape
    means = x.mean(axis=(-2, -1))  # (N, C)
    delta = x - means[..., None, None]

    # Exact wrapped discrete frequency radius squared.
    freq = np.arange(h)
    k = np.minimum(freq, h - freq)
    r2 = k[:, None] ** 2 + k[None, :] ** 2

    # Compute 2D power spectrum in moderate chunks to keep peak memory small.
    bands_out = [np.empty((n, c), dtype=np.float64) for _ in EUROSAT_RADIAL_BANDS]
    masks = [(r2 > lo) & (r2 <= hi) for lo, hi in EUROSAT_RADIAL_BANDS]
    chunk = 1024
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        spec = np.fft.fft2(delta[start:end], axes=(-2, -1))
        power = (spec.real ** 2 + spec.imag ** 2) / float((h * h) ** 2)
        if start == 0:
            # Parseval sanity check on first chunk.
            tot_pow = power.sum(axis=(-2, -1))
            var_chk = delta[start:end].var(axis=(-2, -1))
            if not np.allclose(tot_pow, var_chk, rtol=1e-7, atol=1e-10):
                raise ValueError("2D FFT Parseval energy mismatch in extract_d4_spectral_summary")
        for b_idx, mask in enumerate(masks):
            band_energy = power[:, :, mask].sum(axis=-1)
            bands_out[b_idx][start:end] = np.log(np.sqrt(np.maximum(band_energy, 0.0)) + 1e-8)

    return np.concatenate([means, *bands_out], axis=1)


@dataclass(frozen=True)
class EuroSATTargets:
    """Pretext spectral target bundle for EuroSAT-D4 (80-D: 16 invariant + 64 spatial)."""
    y_summary_std: Float      # (N, 16) D4-invariant
    y_blocks_std: Float       # (N, 4, 4, 4) D4-equivariant spatial blocks
    y_blocks_d4_avg: Float    # (N, 4, 4, 4) exact D4 orbit average of y_blocks_std
    y_full_sync: Float        # (N, 80) [y_summary_std, flatten(y_blocks_std)]
    y_full_inv: Float         # (N, 80) [y_summary_std, flatten(y_blocks_d4_avg)]
    max_inv_check_err: float


def build_eurosat_spectral_targets(nir_swir: NDArray[np.floating[Any]], fit_rows: Int) -> EuroSATTargets:
    """Construct exact D4-decomposed NIR/SWIR pretext targets standardized strictly on `fit_rows`."""
    y = np.asarray(nir_swir, dtype=np.float64)
    if y.ndim != 4 or y.shape[1] != 4 or y.shape[2] != y.shape[3] or (y.shape[2] % EUROSAT_SPATIAL_GRID != 0):
        raise ValueError(f"Expected (N, 4, H, H) divisible by {EUROSAT_SPATIAL_GRID}, got {y.shape}")
    n, c, h, _ = y.shape
    g = EUROSAT_SPATIAL_GRID
    patch = h // g

    raw_sum = extract_d4_spectral_summary(y)  # (N, 16)
    sum_mu = raw_sum[fit_rows].mean(axis=0)
    sum_sd = np.maximum(raw_sum[fit_rows].std(axis=0), 1e-6)
    y_summary_std = (raw_sum - sum_mu[None, :]) / sum_sd[None, :]

    # Mean-subtracted 4x4 spatial blocks standardized with ONE common scale per band (preserves D4!).
    band_means = y.mean(axis=(-2, -1), keepdims=True)
    delta = y - band_means
    blocks = delta.reshape(n, c, g, patch, g, patch).mean(axis=(3, 5))  # (N, 4, 4, 4)
    fit_blocks = blocks[fit_rows]
    # Center by exact D4-invariant per-band spatial mean (0 by construction, verified via orbit mean).
    b_mu = fit_blocks.mean(axis=(0, 2, 3), keepdims=True)
    b_sd = np.maximum(fit_blocks.std(axis=(0, 2, 3), keepdims=True), 1e-6)
    y_blocks_std = (blocks - b_mu) / b_sd
    y_blocks_d4_avg = d4_orbit_mean_numpy(y_blocks_std)

    # Verify exact D4 invariance of y_blocks_d4_avg on sample rows.
    sample = y_blocks_d4_avg[: min(32, n)]
    max_inv_err = max(
        float(np.max(np.abs(apply_d4_numpy(sample, h_idx) - sample)))
        for h_idx in range(D4_ORDER)
    )
    if max_inv_err > 1e-11:
        raise ValueError(f"EuroSAT y_blocks_d4_avg failed D4 invariance: err={max_inv_err:.3e}")

    y_full_sync = np.concatenate([y_summary_std, y_blocks_std.reshape(n, -1)], axis=1)
    y_full_inv = np.concatenate([y_summary_std, y_blocks_d4_avg.reshape(n, -1)], axis=1)
    return EuroSATTargets(
        y_summary_std=y_summary_std,
        y_blocks_std=y_blocks_std,
        y_blocks_d4_avg=y_blocks_d4_avg,
        y_full_sync=y_full_sync,
        y_full_inv=y_full_inv,
        max_inv_check_err=max_inv_err,
    )


def eurosat_target_r2_breakdown(y_true_sync: Float, y_pred: Float, y_true_inv: Float) -> dict[str, float]:
    """Compute unweighted R^2 across total (80-D), invariant summary (16-D), spatial (64-D), and orient-only."""
    r2_tot = weighted_r2(y_true_sync, y_pred)
    r2_sum = weighted_r2(y_true_sync[:, :16], y_pred[:, :16])
    r2_spa = weighted_r2(y_true_sync[:, 16:], y_pred[:, 16:])
    # Orientation-only component Y_orient = Y_A - Y_B (orthogonal to D4-invariant subspace).
    y_orient_true = y_true_sync[:, 16:] - y_true_inv[:, 16:]
    y_orient_pred = y_pred[:, 16:] - d4_orbit_mean_numpy(
        y_pred[:, 16:].reshape(-1, 4, EUROSAT_SPATIAL_GRID, EUROSAT_SPATIAL_GRID)
    ).reshape(len(y_pred), -1)
    r2_ori = weighted_r2(y_orient_true, y_orient_pred)
    return {
        "r2_total": r2_tot,
        "r2_summary_16": r2_sum,
        "r2_spatial_64": r2_spa,
        "r2_orient_only": r2_ori,
    }


@dataclass(frozen=True)
class EuroSATDatasetBundle:
    x_rgb: NDArray[np.float32]        # (N, 3, 64, 64) standardized strictly on train_rows
    y_nir_swir: NDArray[np.float32]   # (N, 4, 64, 64) standardized strictly on train_rows
    rgb_summary_12: Float             # (N, 12) D4-invariant zero-pretext RGB baseline
    labels: Int                       # (N,) in 0..9
    train_rows: Int
    val_rows: Int
    test_rows: Int
    split_audit: dict[str, Any]
    provenance: dict[str, Any]


def _validate_eurosat_disjoint_splits(
    train_stems: set[str],
    val_stems: set[str],
    test_stems: set[str],
    labels: Int,
    train_rows: Int,
    val_rows: Int,
    test_rows: Int,
) -> dict[str, Any]:
    ov_tv = len(train_stems & val_stems)
    ov_tt = len(train_stems & test_stems)
    ov_vt = len(val_stems & test_stems)
    total_ov = ov_tv + ov_tt + ov_vt
    if total_ov != 0:
        raise ValueError(f"EuroSAT spatial split leakage: train&val={ov_tv}, train&test={ov_tt}, val&test={ov_vt}")
    for name, rows in (("train", train_rows), ("val", val_rows), ("test", test_rows)):
        present = np.unique(labels[rows])
        if not np.array_equal(present, np.arange(EUROSAT_NUM_CLASSES)):
            raise ValueError(f"EuroSAT {name} split missing classes: present={present.tolist()}")
    return {
        "n_train": int(len(train_rows)),
        "n_val_support": int(len(val_rows)),
        "n_test_held": int(len(test_rows)),
        "split_overlap": 0,
        "train_class_counts": np.bincount(labels[train_rows], minlength=EUROSAT_NUM_CLASSES).tolist(),
        "val_class_counts": np.bincount(labels[val_rows], minlength=EUROSAT_NUM_CLASSES).tolist(),
        "test_class_counts": np.bincount(labels[test_rows], minlength=EUROSAT_NUM_CLASSES).tolist(),
    }


def make_synthetic_eurosat_d4(
    *,
    seed: int = 9000,
    n_train: int = 160,
    n_val: int = 80,
    n_test: int = 80,
    img_size: int = EUROSAT_IMG_SIZE,
) -> EuroSATDatasetBundle:
    """Deterministic synthetic 10-class EuroSAT-D4 bundle with correlated spatial RGB->NIR/SWIR."""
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

    # Class spectral prototypes (3 RGB + 4 NIR/SWIR).
    rgb_proto = rng.normal(0.0, 1.2, size=(EUROSAT_NUM_CLASSES, 3))
    nir_proto = rng.normal(0.0, 1.2, size=(EUROSAT_NUM_CLASSES, 4))

    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, img_size), np.linspace(-1.0, 1.0, img_size), indexing="ij")
    base_orient_1 = xx + 0.5 * yy
    base_orient_2 = (xx > 0.0).astype(np.float64) - 0.5
    base_radial = np.sqrt(xx ** 2 + yy ** 2) - 0.7

    x_rgb_raw = np.empty((n_total, 3, img_size, img_size), dtype=np.float32)
    y_nir_raw = np.empty((n_total, 4, img_size, img_size), dtype=np.float32)

    for i in range(n_total):
        c = int(labels[i])
        g = int(rng.integers(0, D4_ORDER))
        amp1 = float(rng.normal(0.0, 1.4))
        amp2 = float(rng.normal(0.0, 1.2))
        rad_amp = float(0.4 * ((c % 3) - 1) + rng.normal(0.0, 0.3))
        spatial = apply_d4_numpy(amp1 * base_orient_1 + amp2 * base_orient_2, g) + rad_amp * base_radial
        # Shared spatial structure between RGB and NIR/SWIR makes A_sync strictly better on spatial R^2.
        for ch in range(3):
            w_sp = 1.0 if ch != 2 else -0.8
            x_rgb_raw[i, ch] = (
                rgb_proto[c, ch]
                + w_sp * spatial
                + rng.normal(0.0, 0.35, size=(img_size, img_size))
            ).astype(np.float32)
        for ch in range(4):
            w_sp = 1.1 if ch % 2 == 0 else -0.9
            y_nir_raw[i, ch] = (
                nir_proto[c, ch]
                + w_sp * spatial
                + rng.normal(0.0, 0.25, size=(img_size, img_size))
            ).astype(np.float32)

    # Standardize strictly on train_rows.
    x_mu = x_rgb_raw[train_rows].mean(axis=(0, 2, 3), keepdims=True)
    x_sd = np.maximum(x_rgb_raw[train_rows].std(axis=(0, 2, 3), keepdims=True), 1e-6)
    x_rgb = ((x_rgb_raw - x_mu) / x_sd).astype(np.float32)

    y_mu = y_nir_raw[train_rows].mean(axis=(0, 2, 3), keepdims=True)
    y_sd = np.maximum(y_nir_raw[train_rows].std(axis=(0, 2, 3), keepdims=True), 1e-6)
    y_nir = ((y_nir_raw - y_mu) / y_sd).astype(np.float32)

    raw_rgb_sum = extract_d4_spectral_summary(x_rgb)
    rgb_mu = raw_rgb_sum[train_rows].mean(axis=0)
    rgb_sd = np.maximum(raw_rgb_sum[train_rows].std(axis=0), 1e-6)
    rgb_summary_12 = (raw_rgb_sum - rgb_mu[None, :]) / rgb_sd[None, :]

    train_stems = {f"syn_train_{i}" for i in train_rows}
    val_stems = {f"syn_val_{i}" for i in val_rows}
    test_stems = {f"syn_test_{i}" for i in test_rows}
    split_audit = _validate_eurosat_disjoint_splits(
        train_stems, val_stems, test_stems, labels, train_rows, val_rows, test_rows
    )
    return EuroSATDatasetBundle(
        x_rgb=x_rgb,
        y_nir_swir=y_nir,
        rgb_summary_12=rgb_summary_12,
        labels=labels,
        train_rows=train_rows,
        val_rows=val_rows,
        test_rows=test_rows,
        split_audit=split_audit,
        provenance={"mode": "synthetic_smoke", "seed": seed, "img_size": img_size},
    )


def _fetch_spatial_split_stems(cache_dir: Path) -> tuple[dict[str, set[str]], dict[str, str]]:
    """Download & SHA-256 hash TorchGeo's official ungated spatially-blocked EuroSAT split files."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    stems_by_split: dict[str, set[str]] = {}
    sha_by_split: dict[str, str] = {}
    for split_name, fname in EUROSAT_SPATIAL_SPLIT_FILES.items():
        local_path = cache_dir / fname
        if not local_path.exists():
            url = f"{EUROSAT_SPATIAL_SPLIT_BASE_URL}/{fname}"
            urllib.request.urlretrieve(url, local_path)
        raw_bytes = local_path.read_bytes()
        sha_by_split[split_name] = hashlib.sha256(raw_bytes).hexdigest()
        lines = [ln.strip() for ln in raw_bytes.decode("utf-8").splitlines() if ln.strip()]
        stems = {Path(ln).stem for ln in lines}
        if len(stems) != len(lines):
            raise ValueError(f"Duplicate stems in {fname}")
        stems_by_split[split_name] = stems
    return stems_by_split, sha_by_split


def load_real_eurosat_msi(cache_dir: Path = DEFAULT_EUROSAT_CACHE_DIR) -> EuroSATDatasetBundle:
    """Load real ungated `blanchon/EuroSAT_MSI` with official TorchGeo spatially-blocked splits."""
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
    labels = np.empty(n_expected, dtype=np.int64)
    cirrus_means: list[float] = []
    nir_means: list[float] = []
    nir_b8a_corr_pairs: list[tuple[float, float]] = []

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    seen_stems: set[str] = set()
    cursor = 0

    for split_key in sorted(ds_dict.keys()):
        split_ds = ds_dict[split_key]
        for row in split_ds:
            stem = Path(str(row["filename"])).stem
            if stem in seen_stems:
                raise ValueError(f"Duplicate EuroSAT filename stem: {stem}")
            seen_stems.add(stem)

            if stem in stems_by_split["train"]:
                train_idx.append(cursor)
            elif stem in stems_by_split["val"]:
                val_idx.append(cursor)
            elif stem in stems_by_split["test"]:
                test_idx.append(cursor)
            else:
                raise ValueError(f"EuroSAT sample {stem} not found in TorchGeo spatial split files")

            arr = np.asarray(row["image"], dtype=np.float32)
            if arr.shape == (EUROSAT_IMG_SIZE, EUROSAT_IMG_SIZE, EUROSAT_NUM_BANDS):
                arr = np.transpose(arr, (2, 0, 1))
            elif arr.shape != (EUROSAT_NUM_BANDS, EUROSAT_IMG_SIZE, EUROSAT_IMG_SIZE):
                raise ValueError(f"Unexpected EuroSAT image shape {arr.shape} for {stem}")

            x_rgb_raw[cursor] = arr[list(EUROSAT_RGB_INDICES)]
            y_nir_raw[cursor] = arr[list(EUROSAT_TARGET_INDICES)]
            labels[cursor] = int(row["label"])

            if cursor < 512:
                cirrus_means.append(float(arr[EUROSAT_CIRRUS_INDEX].mean()))
                b08_m = float(arr[7].mean())
                b8a_m = float(arr[12].mean())
                nir_means.append(b08_m)
                nir_b8a_corr_pairs.append((b08_m, b8a_m))
            cursor += 1

    if cursor != n_expected:
        raise ValueError(f"Expected {n_expected} EuroSAT_MSI samples, matched {cursor}")

    # Programmatic channel-order sanity guard (prevents silent band-index corruption).
    mean_cirrus = float(np.mean(cirrus_means))
    mean_nir = float(np.mean(nir_means))
    b08_v = np.array([p[0] for p in nir_b8a_corr_pairs], dtype=np.float64)
    b8a_v = np.array([p[1] for p in nir_b8a_corr_pairs], dtype=np.float64)
    b08_b8a_r = float(np.corrcoef(b08_v, b8a_v)[0, 1])
    if not (mean_cirrus < 200.0 and mean_nir > 300.0 and b08_b8a_r > 0.85):
        raise ValueError(
            f"EuroSAT Sentinel-2 channel-order sanity guard failed: "
            f"cirrus={mean_cirrus:.1f}, nir={mean_nir:.1f}, corr(B08,B8A)={b08_b8a_r:.3f}"
        )

    train_rows = np.asarray(train_idx, dtype=np.int64)
    val_rows = np.asarray(val_idx, dtype=np.int64)
    test_rows = np.asarray(test_idx, dtype=np.int64)
    split_audit = _validate_eurosat_disjoint_splits(
        stems_by_split["train"], stems_by_split["val"], stems_by_split["test"],
        labels, train_rows, val_rows, test_rows,
    )

    # Per-band z-score strictly on spatial-train.
    x_mu = x_rgb_raw[train_rows].mean(axis=(0, 2, 3), keepdims=True)
    x_sd = np.maximum(x_rgb_raw[train_rows].std(axis=(0, 2, 3), keepdims=True), 1e-6)
    x_rgb = ((x_rgb_raw - x_mu) / x_sd).astype(np.float32)

    y_mu = y_nir_raw[train_rows].mean(axis=(0, 2, 3), keepdims=True)
    y_sd = np.maximum(y_nir_raw[train_rows].std(axis=(0, 2, 3), keepdims=True), 1e-6)
    y_nir = ((y_nir_raw - y_mu) / y_sd).astype(np.float32)

    raw_rgb_sum = extract_d4_spectral_summary(x_rgb)
    rgb_mu = raw_rgb_sum[train_rows].mean(axis=0)
    rgb_sd = np.maximum(raw_rgb_sum[train_rows].std(axis=0), 1e-6)
    rgb_summary_12 = (raw_rgb_sum - rgb_mu[None, :]) / rgb_sd[None, :]

    return EuroSATDatasetBundle(
        x_rgb=x_rgb,
        y_nir_swir=y_nir,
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
            "target_indices": list(EUROSAT_TARGET_INDICES),
            "channel_guard": {
                "mean_cirrus_b10_dn": mean_cirrus,
                "mean_nir_b08_dn": mean_nir,
                "corr_b08_b8a": b08_b8a_r,
            },
        },
    )


class EuroSATCNN2DEncoderDecoder(nn.Module):
    """Spatial-preserving 2D CNN with exact D4-equivariant AvgPool2d downsampling and GroupNorm.

    Zero BatchNorm running-stat drift or cross-sample leakage: every sample is encoded
    independently, preserving exact D4 orbit-mean invariance to float32 precision (< 1e-6).
    """

    def __init__(self, bottleneck_dim: int, out_dim: int = 80, img_size: int = EUROSAT_IMG_SIZE) -> None:
        super().__init__()
        if img_size % 16 != 0:
            raise ValueError(f"img_size must be divisible by 16, got {img_size}")
        self.bottleneck_dim = bottleneck_dim
        self.out_dim = out_dim
        final_hw = img_size // 16  # 4 for 64x64
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 24),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # 64 -> 32
            nn.Conv2d(24, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # 32 -> 16
            nn.Conv2d(32, 48, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 48),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # 16 -> 8
            nn.Conv2d(48, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.AvgPool2d(kernel_size=2, stride=2),  # 8 -> 4
            nn.Flatten(),
            nn.Linear(32 * final_hw * final_hw, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, bottleneck_dim),
        )
        self.decoder = nn.Linear(bottleneck_dim, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def _eurosat_arch_dim(arch: EuroSATArchName) -> int:
    return 16 if arch is EuroSATArchName.CNN_D16 else 32


def describe_eurosat_arm_costs(arch: EuroSATArchName, img_size: int = EUROSAT_IMG_SIZE) -> dict[str, dict[str, Any]]:
    """Exact encoder parameter & inference FLOPs/image accounting for EuroSAT-D4."""
    d = _eurosat_arch_dim(arch)
    final_hw = img_size // 16

    def params_and_macs(odim: int) -> tuple[int, int]:
        m = EuroSATCNN2DEncoderDecoder(odim, out_dim=80, img_size=img_size)
        params = sum(p.numel() for p in m.encoder.parameters())
        s0, s1, s2, s3 = img_size, img_size // 2, img_size // 4, img_size // 8
        conv_macs = (
            3 * 24 * 9 * s0 * s0
            + 24 * 32 * 9 * s1 * s1
            + 32 * 48 * 9 * s2 * s2
            + 48 * 32 * 9 * s3 * s3
        )
        fc_macs = (32 * final_hw * final_hw) * 128 + 128 * odim
        return params, conv_macs + fc_macs

    p_d, macs_d = params_and_macs(d)
    p_2d, macs_2d = params_and_macs(2 * d)
    flops_d = 2 * macs_d
    flops_2d = 2 * macs_2d
    flops_8x = D4_ORDER * flops_d

    layout = (
        (RepArmName.TEACHER_RAW_1X, d, p_d, 1, flops_d),
        (RepArmName.TEACHER_UNSCALED_2D, 2 * d, p_d, D4_ORDER, flops_8x),
        (RepArmName.TEACHER_RAW_2D, 2 * d, p_d, D4_ORDER, flops_8x),
        (RepArmName.TEACHER_UNWHITENED_PCA_D, d, p_d, D4_ORDER, flops_8x),
        (RepArmName.TEACHER_WHITENED_PCA_D, d, p_d, D4_ORDER, flops_8x),
        (RepArmName.STUDENT_RAW_2D, 2 * d, p_2d, 1, flops_2d),
        (RepArmName.STUDENT_UNWHITENED_PCA_D, d, p_d, 1, flops_d),
        (RepArmName.STUDENT_WHITENED_PCA_D, d, p_d, 1, flops_d),
    )
    out: dict[str, dict[str, Any]] = {}
    for arm, odim, params, passes, flops in layout:
        out[arm.value] = {
            "arm": arm.value,
            "arch": arch.value,
            "output_dim": odim,
            "encoder_params": params,
            "inference_passes": passes,
            "encoder_flops_per_image": flops,
            "flops_ratio_vs_1x_d": float(flops / flops_d),
            "flops_ratio_vs_8x_teacher": float(flops / flops_8x),
        }
    return out


def _encode_eurosat_batched(
    encoder: nn.Module,
    x_t: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 512,
) -> Float:
    encoder.eval()
    n = x_t.shape[0]
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = x_t[start : start + batch_size].to(device, non_blocking=True)
            zb = encoder(xb).cpu().numpy().astype(np.float64)
            chunks.append(zb)
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite embeddings in _encode_eurosat_batched")
    return out


def encode_d4_orbit(
    encoder: nn.Module,
    x_t: torch.Tensor,
    *,
    out_dim: int,
    device: torch.device,
    batch_size: int = 512,
) -> Float:
    """Encode every image across all 8 exact D4 dihedral symmetries -> shape (N, 8, out_dim)."""
    n = x_t.shape[0]
    z_orbit = np.empty((n, D4_ORDER, out_dim), dtype=np.float64)
    encoder.eval()
    with torch.no_grad():
        for g in range(D4_ORDER):
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                xb = apply_d4_torch(x_t[start:end].to(device, non_blocking=True), g)
                z_orbit[start:end, g, :] = encoder(xb).cpu().numpy().astype(np.float64)
    if not np.isfinite(z_orbit).all():
        raise FloatingPointError("Nonfinite embeddings in encode_d4_orbit")
    return z_orbit


def _apply_random_d4_batch(
    xb: torch.Tensor,
    yb_blocks: torch.Tensor | None,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply i.i.d. per-sample random g_i in D4 simultaneously to input xb and optional target blocks."""
    bs = xb.shape[0]
    gs = torch.randint(0, D4_ORDER, (bs,), generator=gen, device="cpu")
    x_out = torch.empty_like(xb)
    y_out = torch.empty_like(yb_blocks) if yb_blocks is not None else None
    for g in range(D4_ORDER):
        idx = torch.nonzero(gs == g, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        idx_dev = idx.to(xb.device)
        x_out[idx_dev] = apply_d4_torch(xb[idx_dev], g)
        if y_out is not None and yb_blocks is not None:
            y_out[idx_dev] = apply_d4_torch(yb_blocks[idx_dev], g)
    return x_out, y_out


def fit_eurosat_pretext_teacher(
    teacher: EuroSATTeacherName,
    arch: EuroSATArchName,
    x_all_t: torch.Tensor,
    targets: EuroSATTargets,
    train_rows: Int,
    test_rows: Int,
    *,
    seed: int,
    cfg: Exp090EuroSATConfig,
    device: torch.device,
) -> tuple[nn.Module, Float, Float | None]:
    """Train EuroSAT D4 pretext encoder on `train_rows` ONLY (or return untrained random init)."""
    d = _eurosat_arch_dim(arch)
    img_size = int(x_all_t.shape[-1])
    alpha = EUROSAT_TEACHER_ALPHA[teacher]
    seed_everything(seed)
    model = EuroSATCNN2DEncoderDecoder(d, out_dim=80, img_size=img_size).to(device)

    if alpha is None:
        model.eval()
        z_raw = _encode_eurosat_batched(model.encoder, x_all_t, device=device, batch_size=cfg.encode_batch_size)
        return model.encoder, z_raw, None

    x_tr = x_all_t[train_rows].to(device)
    y_sum_tr = torch.from_numpy(np.ascontiguousarray(targets.y_summary_std[train_rows], dtype=np.float32)).to(device)
    y_blk_tr = torch.from_numpy(np.ascontiguousarray(targets.y_blocks_std[train_rows], dtype=np.float32)).to(device)
    y_inv_tr = torch.from_numpy(np.ascontiguousarray(targets.y_blocks_d4_avg[train_rows], dtype=np.float32)).to(device)

    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.pretext_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 17)

    model.train()
    for _ in range(cfg.pretext_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            xb = x_tr[idx]
            ysb = y_sum_tr[idx]
            if alpha == 0.0:
                xb_aug, _ = _apply_random_d4_batch(xb, None, gen)
                y_blk_tgt = y_inv_tr[idx]
            else:
                xb_aug, y_blk_rot = _apply_random_d4_batch(xb, y_blk_tr[idx], gen)
                assert y_blk_rot is not None
                y_blk_tgt = y_blk_rot if alpha == 1.0 else ((1.0 - alpha) * y_inv_tr[idx] + alpha * y_blk_rot)

            yb_tgt = torch.cat([ysb, y_blk_tgt.reshape(len(idx), -1)], dim=1)
            opt.zero_grad(set_to_none=True)
            pred = model(xb_aug)
            loss = F.mse_loss(pred, yb_tgt)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite EuroSAT pretext loss in {arch.value}/{teacher.value}")
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    z_raw = _encode_eurosat_batched(model.encoder, x_all_t, device=device, batch_size=cfg.encode_batch_size)
    with torch.no_grad():
        z_test_t = torch.from_numpy(np.ascontiguousarray(z_raw[test_rows], dtype=np.float32)).to(device)
        y_pred_test = model.decode(z_test_t).cpu().numpy().astype(np.float64)
    if not np.isfinite(y_pred_test).all():
        raise FloatingPointError(f"Nonfinite EuroSAT test predictions in {arch.value}/{teacher.value}")
    return model.encoder, z_raw, y_pred_test


def fit_eurosat_distill_student(
    arch: EuroSATArchName,
    x_all_t: torch.Tensor,
    target_fit: Float,
    train_rows: Int,
    *,
    out_dim: int,
    seed: int,
    cfg: Exp090EuroSATConfig,
    device: torch.device,
) -> tuple[nn.Module, Float]:
    """Train 1x-pass EuroSAT student via unlabeled MSE on `train_rows` ONLY with exact D4 augmentation.

    Because the orbit target [mean, amp] is exactly D4-invariant, applying random g in D4 to
    training input x_i with fixed target(x_i) uses zero labels and zero val/test leakage.
    """
    img_size = int(x_all_t.shape[-1])
    seed_everything(seed)
    student = EuroSATCNN2DEncoderDecoder(out_dim, out_dim=80, img_size=img_size).encoder.to(device)

    x_tr = x_all_t[train_rows].to(device)
    y_tr = torch.from_numpy(np.ascontiguousarray(target_fit, dtype=np.float32)).to(device)
    n_fit = x_tr.shape[0]
    bs = min(cfg.batch_size, n_fit)

    opt = torch.optim.AdamW(student.parameters(), lr=cfg.distill_lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.distill_epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 31)

    student.train()
    for _ in range(cfg.distill_epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs].to(device)
            xb_aug, _ = _apply_random_d4_batch(x_tr[idx], None, gen)
            opt.zero_grad(set_to_none=True)
            pred = student(xb_aug)
            loss = F.mse_loss(pred, y_tr[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite EuroSAT distill loss in {arch.value}")
            loss.backward()
            opt.step()
        sched.step()

    student.eval()
    z_all = _encode_eurosat_batched(student, x_all_t, device=device, batch_size=cfg.encode_batch_size)
    return student, z_all


def _class_balanced_weights(labels: Int, n_classes: int) -> Float:
    counts = np.bincount(labels, minlength=n_classes)
    if (counts == 0).any():
        raise ValueError(f"Empty class in balanced weights: {counts.tolist()}")
    w = 1.0 / (float(n_classes) * counts[labels])
    return w / float(w.sum())


def _eurosat_contrast(
    corr_hi_sn: Float,  # (n_seeds, n_test)
    corr_lo_sn: Float,  # (n_seeds, n_test)
    w_test_bal: Float,  # (n_test,) summing to 1.0
    boot_idx: Int,      # (B, n_test)
) -> dict[str, Any]:
    """Paired class-balanced macro-accuracy contrast with bootstrap CI and rescue/damage reconciliation."""
    flips = corr_hi_sn - corr_lo_sn  # in {-1, 0, +1}
    seed_deltas = flips @ w_test_bal
    mean = float(seed_deltas.mean())
    rescues = float(((flips == 1.0).astype(np.float64) @ w_test_bal).mean())
    damage = float(((flips == -1.0).astype(np.float64) @ w_test_bal).mean())
    if abs((rescues - damage) - mean) > 1e-10:
        raise ValueError(f"EuroSAT rescues-damage ({rescues - damage}) != mean ({mean})")

    mean_flip_per_tile = flips.mean(axis=0)
    # Bootstrap weighted mean over held-out tiles.
    boot_w = w_test_bal[boot_idx]
    boot_vals = np.sum(mean_flip_per_tile[boot_idx] * boot_w, axis=1) / np.sum(boot_w, axis=1)
    lo, hi = np.quantile(boot_vals, (0.025, 0.975))
    added = int((flips > 0).sum())
    lost = int((flips < 0).sum())
    return {
        "mean": mean,
        "mean_pp": mean * 100.0,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci95_low_pp": float(lo * 100.0),
        "ci95_high_pp": float(hi * 100.0),
        "rescues": rescues,
        "damage": damage,
        "net_weighted": rescues - damage,
        "added_correct_total": added,
        "lost_correct_total": lost,
        "net_tiles_total": added - lost,
        "seed_means": [float(v) for v in seed_deltas],
        "seed_std": float(seed_deltas.std(ddof=0)),
    }


def _eurosat_contrast_specs() -> tuple[tuple[str, EuroSATTeacherName, RepArmName, EuroSATTeacherName, RepArmName], ...]:
    specs: list[tuple[str, EuroSATTeacherName, RepArmName, EuroSATTeacherName, RepArmName]] = [
        ("B_inv_minus_A_sync__teacher_raw_1x", EuroSATTeacherName.B_INV, RepArmName.TEACHER_RAW_1X, EuroSATTeacherName.A_SYNC, RepArmName.TEACHER_RAW_1X),
        ("A_mix_025_minus_A_sync__teacher_raw_1x", EuroSATTeacherName.A_MIX_025, RepArmName.TEACHER_RAW_1X, EuroSATTeacherName.A_SYNC, RepArmName.TEACHER_RAW_1X),
        ("A_sync_minus_untrained__teacher_raw_1x", EuroSATTeacherName.A_SYNC, RepArmName.TEACHER_RAW_1X, EuroSATTeacherName.UNTRAINED_RAND_INIT, RepArmName.TEACHER_RAW_1X),
    ]
    for t in ALL_EUROSAT_TEACHERS:
        tv = t.value
        specs.extend([
            (f"{tv}__teacher_raw_2d_minus_teacher_raw_1x", t, RepArmName.TEACHER_RAW_2D, t, RepArmName.TEACHER_RAW_1X),
            (f"{tv}__student_raw_2d_minus_teacher_raw_1x", t, RepArmName.STUDENT_RAW_2D, t, RepArmName.TEACHER_RAW_1X),
            (f"{tv}__student_unwhitened_pca_d_minus_teacher_raw_1x", t, RepArmName.STUDENT_UNWHITENED_PCA_D, t, RepArmName.TEACHER_RAW_1X),
            (f"{tv}__student_whitened_pca_d_minus_teacher_raw_1x", t, RepArmName.STUDENT_WHITENED_PCA_D, t, RepArmName.TEACHER_RAW_1X),
            (f"{tv}__student_whitened_minus_unwhitened", t, RepArmName.STUDENT_WHITENED_PCA_D, t, RepArmName.STUDENT_UNWHITENED_PCA_D),
            (f"{tv}__student_unwhitened_pca_minus_raw_2d", t, RepArmName.STUDENT_UNWHITENED_PCA_D, t, RepArmName.STUDENT_RAW_2D),
            (f"{tv}__teacher_whitened_minus_unwhitened", t, RepArmName.TEACHER_WHITENED_PCA_D, t, RepArmName.TEACHER_UNWHITENED_PCA_D),
        ])
    for tm in ALL_TARGET_MODES:
        sa = TARGET_TO_STUDENT_ARM[tm]
        ta = TARGET_TO_TEACHER_ARM[tm]
        specs.extend([
            (f"A_sync_minus_untrained__student_{tm.value}", EuroSATTeacherName.A_SYNC, sa, EuroSATTeacherName.UNTRAINED_RAND_INIT, sa),
            (f"A_mix_025_minus_untrained__student_{tm.value}", EuroSATTeacherName.A_MIX_025, sa, EuroSATTeacherName.UNTRAINED_RAND_INIT, sa),
            (f"B_inv_minus_untrained__student_{tm.value}", EuroSATTeacherName.B_INV, sa, EuroSATTeacherName.UNTRAINED_RAND_INIT, sa),
            (f"A_sync_minus_untrained__teacher_{tm.value}", EuroSATTeacherName.A_SYNC, ta, EuroSATTeacherName.UNTRAINED_RAND_INIT, ta),
            (f"A_mix_025_minus_B_inv__student_{tm.value}", EuroSATTeacherName.A_MIX_025, sa, EuroSATTeacherName.B_INV, sa),
        ])
    return tuple(specs)


def evaluate_stage2_verdict(eurosat_out: dict[str, Any], *, is_synthetic: bool = False) -> dict[str, Any]:
    """Evaluate preregistered EXP-090 Stage 2 non-IMU EuroSAT-D4 generality & kill gates."""
    d4_ok = bool(eurosat_out["d4_axioms"]["closure_verified"] and eurosat_out["d4_axioms"]["inverses_verified"])
    split_ok = int(eurosat_out["split_audit"]["split_overlap"]) == 0
    max_decomp_err = float(eurosat_out["max_decomp_err"])

    pretext_valid = True
    raw_gaps_pp: dict[str, float] = {}
    capture_raw_2d: dict[str, float] = {}
    capture_whitened_d: dict[str, float] = {}
    untrained_delta_raw_2d_pp: dict[str, float] = {}
    untrained_delta_whitened_pp: dict[str, float] = {}
    whitening_gain_pp: dict[str, float] = {}
    a_sync_phase_var: dict[str, float] = {}
    b_inv_phase_var: dict[str, float] = {}

    for arch in ALL_EUROSAT_ARCHS:
        ar = eurosat_out["architectures"][arch.value]
        a_r2 = float(ar["teachers"][EuroSATTeacherName.A_SYNC.value]["diagnostics"]["pretext_r2_total"])
        b_r2 = float(ar["teachers"][EuroSATTeacherName.B_INV.value]["diagnostics"]["pretext_r2_total"])
        a_ori = float(ar["teachers"][EuroSATTeacherName.A_SYNC.value]["diagnostics"]["pretext_r2_orient_only"])
        ok = (
            (a_r2 > 0.15 and (a_r2 - b_r2) >= 0.02 and a_ori > 0.05)
            if not is_synthetic
            else (a_r2 > b_r2)
        )
        pretext_valid = pretext_valid and bool(ok)

        c = ar["contrasts"]
        raw_gaps_pp[arch.value] = float(c["B_inv_minus_A_sync__teacher_raw_1x"][EuroSATProbeName.LINEAR.value]["mean_pp"])
        capture_raw_2d[arch.value] = float(
            c["A_sync__student_raw_2d_minus_teacher_raw_1x"][EuroSATProbeName.LINEAR.value]["teacher_8x_capture_frac"]
        )
        capture_whitened_d[arch.value] = float(
            c["A_sync__student_whitened_pca_d_minus_teacher_raw_1x"][EuroSATProbeName.LINEAR.value]["teacher_8x_capture_frac"]
        )
        untrained_delta_raw_2d_pp[arch.value] = float(
            c["A_sync_minus_untrained__student_raw_2d"][EuroSATProbeName.LINEAR.value]["mean_pp"]
        )
        untrained_delta_whitened_pp[arch.value] = float(
            c["A_sync_minus_untrained__student_whitened_pca_d"][EuroSATProbeName.LINEAR.value]["mean_pp"]
        )
        whitening_gain_pp[arch.value] = float(
            c["A_sync__student_whitened_minus_unwhitened"][EuroSATProbeName.LINEAR.value]["mean_pp"]
        )
        a_sync_phase_var[arch.value] = float(
            ar["teachers"][EuroSATTeacherName.A_SYNC.value]["diagnostics"]["teacher_held_phase_var_frac"]
        )
        b_inv_phase_var[arch.value] = float(
            ar["teachers"][EuroSATTeacherName.B_INV.value]["diagnostics"]["teacher_held_phase_var_frac"]
        )

    if not d4_ok or not split_ok or not pretext_valid or max_decomp_err > 1e-6:
        return {
            "primary_verdict": Stage2Verdict.PRETEXT_OR_INTEGRITY_INVALID.value,
            "d4_ok": d4_ok,
            "split_ok": split_ok,
            "pretext_valid": pretext_valid,
            "max_decomp_err": max_decomp_err,
            "stage2_non_imu_kill_triggered": True,
            "raw_B_inv_minus_A_sync_pp": raw_gaps_pp,
        }

    mean_raw_gap_pp = float(np.mean(list(raw_gaps_pp.values())))
    max_raw_gap_pp = float(np.max(list(raw_gaps_pp.values())))
    all_arch_raw_gap_ge_3pp = all(v >= 3.0 for v in raw_gaps_pp.values())
    any_arch_raw_gap_ge_3pp = any(v >= 3.0 for v in raw_gaps_pp.values())

    # Preregistered Stage 2 Kill Gate: kill non-IMU generality if mean raw B_inv - A_sync < 3.0 pp.
    kill_raw_gap = mean_raw_gap_pp < 3.0
    # Check 85% 1x capture & untrained-teacher margin.
    all_capture_ge_85 = all(
        max(capture_raw_2d[a.value], capture_whitened_d[a.value]) >= 0.85 for a in ALL_EUROSAT_ARCHS
    )
    untrained_matches_all = all(
        untrained_delta_raw_2d_pp[a.value] < 3.0 and untrained_delta_whitened_pp[a.value] < 3.0
        for a in ALL_EUROSAT_ARCHS
    )

    if kill_raw_gap:
        primary = Stage2Verdict.H3_KILLED_SENSOR_SPECIFIC_RAW_GAP_LT_3PP
    elif untrained_matches_all:
        primary = Stage2Verdict.H0_KILLED_EUROSAT_UNTRAINED_MATCHES
    elif all_capture_ge_85:
        primary = Stage2Verdict.H2_EUROSAT_D4_GENERALIZATION_CONFIRMED
    else:
        primary = Stage2Verdict.H2_EUROSAT_D4_PARTIAL_REVERSAL_ONLY

    return {
        "primary_verdict": primary.value,
        "d4_ok": d4_ok,
        "split_ok": split_ok,
        "pretext_valid": pretext_valid,
        "max_decomp_err": max_decomp_err,
        "raw_B_inv_minus_A_sync_pp": raw_gaps_pp,
        "mean_raw_B_inv_minus_A_sync_pp": mean_raw_gap_pp,
        "max_raw_B_inv_minus_A_sync_pp": max_raw_gap_pp,
        "all_arch_raw_gap_ge_3pp": all_arch_raw_gap_ge_3pp,
        "any_arch_raw_gap_ge_3pp": any_arch_raw_gap_ge_3pp,
        "stage2_non_imu_kill_triggered": bool(kill_raw_gap),
        "student_raw_2d_8x_capture_frac": capture_raw_2d,
        "student_whitened_d_8x_capture_frac": capture_whitened_d,
        "all_arch_capture_ge_85pct": all_capture_ge_85,
        "A_sync_minus_untrained_student_raw_2d_pp": untrained_delta_raw_2d_pp,
        "A_sync_minus_untrained_student_whitened_d_pp": untrained_delta_whitened_pp,
        "A_sync_student_whitening_gain_pp": whitening_gain_pp,
        "A_sync_held_phase_var_frac": a_sync_phase_var,
        "B_inv_held_phase_var_frac": b_inv_phase_var,
    }


def run_eurosat_d4(
    bundle: EuroSATDatasetBundle,
    cfg: Exp090EuroSATConfig,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Execute full Stage 2 EuroSAT-D4 4x3 teacher x target generalization suite."""
    started = time.monotonic()
    d4_axioms = verify_d4_group_axioms()

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    if device.type == "cpu":
        torch.set_num_threads(cfg.torch_threads)

    targets = build_eurosat_spectral_targets(bundle.y_nir_swir, bundle.train_rows)
    x_all_t = torch.from_numpy(np.ascontiguousarray(bundle.x_rgb, dtype=np.float32))

    train_rows = bundle.train_rows
    val_rows = bundle.val_rows
    test_rows = bundle.test_rows
    y_val = bundle.labels[val_rows]
    y_test = bundle.labels[test_rows]
    w_val_bal = _class_balanced_weights(y_val, EUROSAT_NUM_CLASSES)
    w_test_bal = _class_balanced_weights(y_test, EUROSAT_NUM_CLASSES)

    n_seeds = len(cfg.seeds)
    n_test = len(test_rows)
    img_size = int(bundle.x_rgb.shape[-1])
    boot_idx = np.random.default_rng(9090).integers(0, n_test, size=(cfg.bootstrap_draws, n_test))

    def eval_probes_eurosat(z_all: Float, p_seed: int) -> dict[EuroSATProbeName, Float]:
        lin = classify_multiclass(
            z_all[val_rows], y_val, w_val_bal, z_all[test_rows], n_classes=EUROSAT_NUM_CLASSES
        )
        mlp = fit_mlp_probe_multiclass(
            z_all, val_rows, y_val, w_val_bal, test_rows,
            n_classes=EUROSAT_NUM_CLASSES, hidden_dim=cfg.probe_mlp_hidden,
            steps=cfg.probe_mlp_steps, lr=cfg.probe_mlp_lr, wd=cfg.probe_mlp_wd,
            seed=p_seed, device=device,
        )
        rf = fit_rf_probe(
            z_all, val_rows, y_val, w_val_bal, test_rows,
            n_classes=EUROSAT_NUM_CLASSES, seed=p_seed + 777,
            n_trees=cfg.rf_n_trees, max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf, n_thresholds=cfg.rf_n_thresholds,
        )
        return {
            EuroSATProbeName.LINEAR: (lin == y_test).astype(np.float64),
            EuroSATProbeName.MLP: (mlp == y_test).astype(np.float64),
            EuroSATProbeName.RF: (rf == y_test).astype(np.float64),
        }

    # Zero-pretext D4-invariant RGB summary baseline.
    rgb_base_corr: dict[EuroSATProbeName, Float] = {
        p: np.zeros((n_seeds, n_test), dtype=np.float64) for p in ALL_EUROSAT_PROBES
    }
    for s_idx, seed in enumerate(cfg.seeds):
        b_pr = eval_probes_eurosat(bundle.rgb_summary_12, seed + 50000)
        for p, c_vec in b_pr.items():
            rgb_base_corr[p][s_idx] = c_vec

    baselines_out = {
        "rgb_summary_12": {
            p.value: {
                "balanced_accuracy": float(np.clip((rgb_base_corr[p] @ w_test_bal).mean(), 0.0, 1.0)),
                "balanced_accuracy_pct": float(np.clip((rgb_base_corr[p] @ w_test_bal).mean(), 0.0, 1.0) * 100.0),
                "micro_accuracy": float(np.clip(rgb_base_corr[p].mean(), 0.0, 1.0)),
                "micro_accuracy_pct": float(np.clip(rgb_base_corr[p].mean(), 0.0, 1.0) * 100.0),
                "seed_balanced_accuracies": [float(v) for v in np.clip(rgb_base_corr[p] @ w_test_bal, 0.0, 1.0)],
            }
            for p in ALL_EUROSAT_PROBES
        }
    }

    contrast_specs = _eurosat_contrast_specs()
    max_decomp_err = 0.0
    arch_results: dict[str, Any] = {}

    diag_keys = (
        "teacher_train_phase_var_frac",
        "teacher_held_phase_var_frac",
        "pca_explained_var_frac",
        "pca_condition_number",
        "student_raw_2d_r2",
        "student_unwhitened_pca_d_r2",
        "student_whitened_pca_d_r2",
        "student_whitened_pca_d_unwhitened_r2",
        "student_raw_2d_held_phase_var_frac",
        "student_unwhitened_pca_d_held_phase_var_frac",
        "student_whitened_pca_d_held_phase_var_frac",
        "pretext_r2_total",
        "pretext_r2_summary_16",
        "pretext_r2_spatial_64",
        "pretext_r2_orient_only",
    )

    for arch in ALL_EUROSAT_ARCHS:
        d = _eurosat_arch_dim(arch)
        arm_corr: dict[tuple[EuroSATTeacherName, RepArmName, EuroSATProbeName], Float] = {
            (t, arm, p): np.zeros((n_seeds, n_test), dtype=np.float64)
            for t in ALL_EUROSAT_TEACHERS for arm in ALL_REP_ARMS for p in ALL_EUROSAT_PROBES
        }
        diag_store: dict[tuple[EuroSATTeacherName, str], list[float]] = {
            (t, k): [] for t in ALL_EUROSAT_TEACHERS for k in diag_keys
        }

        for s_idx, seed in enumerate(cfg.seeds):
            for t_idx, teacher in enumerate(ALL_EUROSAT_TEACHERS):
                enc, z_raw, y_pred_test = fit_eurosat_pretext_teacher(
                    teacher, arch, x_all_t, targets, train_rows, test_rows,
                    seed=seed + t_idx * 37, cfg=cfg, device=device,
                )
                if y_pred_test is not None:
                    r2_d = eurosat_target_r2_breakdown(
                        targets.y_full_sync[test_rows], y_pred_test, targets.y_full_inv[test_rows]
                    )
                    diag_store[(teacher, "pretext_r2_total")].append(r2_d["r2_total"])
                    diag_store[(teacher, "pretext_r2_summary_16")].append(r2_d["r2_summary_16"])
                    diag_store[(teacher, "pretext_r2_spatial_64")].append(r2_d["r2_spatial_64"])
                    diag_store[(teacher, "pretext_r2_orient_only")].append(r2_d["r2_orient_only"])

                z_orbit = encode_d4_orbit(
                    enc, x_all_t, out_dim=d, device=device, batch_size=cfg.encode_batch_size
                )
                if not np.allclose(z_orbit[:, 0, :], z_raw, atol=1e-4):
                    raise ValueError(f"EuroSAT {arch.value}/{teacher.value} D4 g=0 mismatch")

                dec_tr = compute_phase_covariance_decomposition(z_orbit[train_rows], weights=None)
                dec_he = compute_phase_covariance_decomposition(z_orbit[test_rows], weights=w_test_bal)
                max_decomp_err = max(max_decomp_err, dec_tr.decomp_max_abs_err, dec_he.decomp_max_abs_err)
                diag_store[(teacher, "teacher_train_phase_var_frac")].append(dec_tr.phase_var_frac)
                diag_store[(teacher, "teacher_held_phase_var_frac")].append(dec_he.phase_var_frac)

                ft = build_factorial_orbit_targets(z_orbit, train_rows)
                diag_store[(teacher, "pca_explained_var_frac")].append(ft.pca_explained_var_frac)
                diag_store[(teacher, "pca_condition_number")].append(ft.pca_condition_number)

                teacher_reps = (
                    (RepArmName.TEACHER_RAW_1X, z_raw, 100),
                    (RepArmName.TEACHER_UNSCALED_2D, ft.z_unscaled_2d_all, 200),
                    (RepArmName.TEACHER_RAW_2D, ft.target_raw_2d_all, 300),
                    (RepArmName.TEACHER_UNWHITENED_PCA_D, ft.target_unwhitened_pca_d_all, 400),
                    (RepArmName.TEACHER_WHITENED_PCA_D, ft.target_whitened_pca_d_all, 500),
                )
                for rep_arm, rep_z, p_off in teacher_reps:
                    pr = eval_probes_eurosat(rep_z, seed + 20000 + t_idx * 1000 + p_off)
                    for p, c_vec in pr.items():
                        arm_corr[(teacher, rep_arm, p)][s_idx] = c_vec

                student_specs = (
                    (TargetMode.RAW_2D, 2 * d, ft.target_raw_2d_all, 600),
                    (TargetMode.UNWHITENED_PCA_D, d, ft.target_unwhitened_pca_d_all, 700),
                    (TargetMode.WHITENED_PCA_D, d, ft.target_whitened_pca_d_all, 800),
                )
                for tm, odim, tgt_all, p_off in student_specs:
                    stud, z_stud = fit_eurosat_distill_student(
                        arch, x_all_t, tgt_all[train_rows], train_rows,
                        out_dim=odim, seed=seed + 3000 + t_idx * 100 + p_off,
                        cfg=cfg, device=device,
                    )
                    r2_own = weighted_r2(tgt_all[test_rows], z_stud[test_rows], w_test_bal)
                    diag_store[(teacher, f"student_{tm.value}_r2")].append(r2_own)
                    if tm is TargetMode.WHITENED_PCA_D:
                        z_unw_pred = z_stud[test_rows] * ft.sd_d[None, :]
                        diag_store[(teacher, "student_whitened_pca_d_unwhitened_r2")].append(
                            weighted_r2(ft.target_unwhitened_pca_d_all[test_rows], z_unw_pred, w_test_bal)
                        )

                    z_stud_orb_test = encode_d4_orbit(
                        stud, x_all_t[test_rows], out_dim=odim, device=device, batch_size=cfg.encode_batch_size
                    )
                    dec_st = compute_phase_covariance_decomposition(z_stud_orb_test, weights=w_test_bal)
                    max_decomp_err = max(max_decomp_err, dec_st.decomp_max_abs_err)
                    diag_store[(teacher, f"student_{tm.value}_held_phase_var_frac")].append(dec_st.phase_var_frac)

                    st_pr = eval_probes_eurosat(z_stud, seed + 20000 + t_idx * 1000 + p_off)
                    st_arm = TARGET_TO_STUDENT_ARM[tm]
                    for p, c_vec in st_pr.items():
                        arm_corr[(teacher, st_arm, p)][s_idx] = c_vec

        teachers_out: dict[str, Any] = {}
        for t in ALL_EUROSAT_TEACHERS:
            arms_out: dict[str, Any] = {}
            for arm in ALL_REP_ARMS:
                arms_out[arm.value] = {}
                for p in ALL_EUROSAT_PROBES:
                    bal_s = np.clip(arm_corr[(t, arm, p)] @ w_test_bal, 0.0, 1.0)
                    mic_s = np.clip(arm_corr[(t, arm, p)].mean(axis=1), 0.0, 1.0)
                    arms_out[arm.value][p.value] = {
                        "balanced_accuracy": float(bal_s.mean()),
                        "balanced_accuracy_pct": float(bal_s.mean() * 100.0),
                        "micro_accuracy": float(mic_s.mean()),
                        "micro_accuracy_pct": float(mic_s.mean() * 100.0),
                        "seed_balanced_accuracies": [float(v) for v in bal_s],
                        "seed_std": float(bal_s.std(ddof=0)),
                    }
            diags_out = {
                k: (float(np.mean(diag_store[(t, k)])) if diag_store[(t, k)] else None)
                for k in diag_keys
            }
            teachers_out[t.value] = {
                "alpha": EUROSAT_TEACHER_ALPHA[t],
                "trained": EUROSAT_TEACHER_ALPHA[t] is not None,
                "arms": arms_out,
                "diagnostics": diags_out,
            }

        contrasts_out: dict[str, Any] = {}
        for cname, t_hi, a_hi, t_lo, a_lo in contrast_specs:
            contrasts_out[cname] = {
                p.value: _eurosat_contrast(
                    arm_corr[(t_hi, a_hi, p)], arm_corr[(t_lo, a_lo, p)], w_test_bal, boot_idx
                )
                for p in ALL_EUROSAT_PROBES
            }

        for tm in ALL_TARGET_MODES:
            ck = f"A_sync__student_{tm.value}_minus_teacher_raw_1x"
            tk = "A_sync__teacher_raw_2d_minus_teacher_raw_1x"
            for p in ALL_EUROSAT_PROBES:
                denom = float(contrasts_out[tk][p.value]["mean"])
                contrasts_out[ck][p.value]["teacher_8x_capture_frac"] = (
                    float(contrasts_out[ck][p.value]["mean"] / denom) if abs(denom) > 1e-12 else 0.0
                )

        arch_results[arch.value] = {
            "arm_costs": describe_eurosat_arm_costs(arch, img_size=img_size),
            "teachers": teachers_out,
            "contrasts": contrasts_out,
        }

    elapsed = time.monotonic() - started
    out_payload: dict[str, Any] = {
        "exp_id": "EXP-090",
        "stage": StageChoice.EUROSAT_D4.value,
        "schema_type": "diagnostic_summary",
        "mode": "synthetic_smoke" if is_synthetic else "real",
        "hardware": f"{device.type.upper()} / {platform.machine()}",
        "compute_hours": elapsed / 3600.0,
        "elapsed_seconds": elapsed,
        "execution": {
            "git_sha": _git_sha_safe(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "device": str(device),
        },
        "config": asdict(cfg),
        "d4_axioms": d4_axioms,
        "target_invariance_max_err": float(targets.max_inv_check_err),
        "max_decomp_err": float(max_decomp_err),
        "split_audit": bundle.split_audit,
        "provenance": bundle.provenance,
        "zero_pretext_baselines": baselines_out,
        "architectures": arch_results,
    }
    out_payload["verdict"] = evaluate_stage2_verdict(out_payload, is_synthetic=is_synthetic)
    return out_payload


def render_stage2_report(payload: dict[str, Any]) -> str:
    """Render concise Markdown summary directly from computed EXP-090 Stage 2 EuroSAT-D4 JSON."""
    v = payload["verdict"]
    sa = payload["split_audit"]
    lines = [
        "# EXP-090 Stage 2 · Non-IMU EuroSAT-D4 Generalization",
        "",
        f"- **Mode:** `{payload['mode']}`",
        f"- **Primary Verdict:** `{v['primary_verdict']}`",
        f"- **Stage 2 Non-IMU Kill Triggered:** `{v['stage2_non_imu_kill_triggered']}` "
        f"(raw `B_inv - A_sync`: `{v.get('raw_B_inv_minus_A_sync_pp')}`, "
        f"mean `{v.get('mean_raw_B_inv_minus_A_sync_pp', 0.0):+.2f} pp`)",
        f"- **Spatially Blocked Split:** `train={sa['n_train']} / val_support={sa['n_val_support']} / test_held={sa['n_test_held']}` (`overlap={sa['split_overlap']}`)",
        f"- **Max D4 ANOVA Decomposition Error:** `{v['max_decomp_err']:.2e}`",
        f"- **Elapsed Seconds:** `{payload['elapsed_seconds']:.2f}s` (`{payload['hardware']}`)",
        "",
        f"- **Zero-Pretext `rgb_summary_12` (Balanced Macro Acc):** "
        f"Linear `{payload['zero_pretext_baselines']['rgb_summary_12']['linear_probe']['balanced_accuracy_pct']:.2f}%`, "
        f"MLP `{payload['zero_pretext_baselines']['rgb_summary_12']['mlp_probe']['balanced_accuracy_pct']:.2f}%`, "
        f"RF `{payload['zero_pretext_baselines']['rgb_summary_12']['rf_probe']['balanced_accuracy_pct']:.2f}%`",
        "",
        "| Arch | Teacher | Pretext R² (tot/ori) | `T_raw 1×` (Ph%) | `T_8× 2d` | `T_8× unw` | `T_8× whi` | `S_1× 2d` (cap%) | `S_1× unw` | `S_1× whi` (cap%) |",
        "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for arch in ALL_EUROSAT_ARCHS:
        ar = payload["architectures"][arch.value]
        c = ar["contrasts"]
        cap_2d = c["A_sync__student_raw_2d_minus_teacher_raw_1x"]["linear_probe"]["teacher_8x_capture_frac"] * 100.0
        cap_whi = c["A_sync__student_whitened_pca_d_minus_teacher_raw_1x"]["linear_probe"]["teacher_8x_capture_frac"] * 100.0
        for t in ALL_EUROSAT_TEACHERS:
            td = ar["teachers"][t.value]
            arms = td["arms"]
            dg = td["diagnostics"]
            r2_str = (
                f"{dg['pretext_r2_total']*100:.1f}% / {dg['pretext_r2_orient_only']*100:.1f}%"
                if dg["pretext_r2_total"] is not None
                else "untrained"
            )
            c2 = f" ({cap_2d:.0f}%)" if t is EuroSATTeacherName.A_SYNC else ""
            cw = f" ({cap_whi:.0f}%)" if t is EuroSATTeacherName.A_SYNC else ""
            lines.append(
                f"| `{arch.value}` | `{t.value}` | {r2_str} "
                f"| {arms['teacher_raw_1x']['linear_probe']['balanced_accuracy_pct']:.2f}% ({dg['teacher_held_phase_var_frac']*100:.1f}%) "
                f"| {arms['teacher_raw_2d']['linear_probe']['balanced_accuracy_pct']:.2f}% "
                f"| {arms['teacher_unwhitened_pca_d']['linear_probe']['balanced_accuracy_pct']:.2f}% "
                f"| {arms['teacher_whitened_pca_d']['linear_probe']['balanced_accuracy_pct']:.2f}% "
                f"| {arms['student_raw_2d']['linear_probe']['balanced_accuracy_pct']:.2f}%{c2} "
                f"| {arms['student_unwhitened_pca_d']['linear_probe']['balanced_accuracy_pct']:.2f}% "
                f"| {arms['student_whitened_pca_d']['linear_probe']['balanced_accuracy_pct']:.2f}%{cw} |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Top-Level Orchestration & CLI
# ---------------------------------------------------------------------------


def _git_sha_safe() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_stage1_imu(
    cfg: Exp090IMUConfig,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    synthetic_smoke: bool = False,
    archives: tuple[ArchiveName, ...] = (ArchiveName.UCI_HAR, ArchiveName.MOTIONSENSE),
) -> dict[str, Any]:
    """Execute Stage 1 IMU whitening & untrained-teacher dissection."""
    started = time.monotonic()
    torch.set_num_threads(cfg.torch_threads)
    archives_out: dict[str, Any] = {}
    inputs_provenance: dict[str, str] = {}

    if synthetic_smoke:
        (uci_train, uci_test), ms_archive = make_synthetic_datasets(seed=9000)
        if ArchiveName.UCI_HAR in archives:
            archives_out[ArchiveName.UCI_HAR.value] = run_imu_uci_har(uci_train, uci_test, cfg, is_synthetic=True)
        if ArchiveName.MOTIONSENSE in archives:
            archives_out[ArchiveName.MOTIONSENSE.value] = run_imu_motionsense(ms_archive, cfg, is_synthetic=True)
        inputs_provenance["synthetic_smoke"] = "seed=9000"
    else:
        if ArchiveName.UCI_HAR in archives:
            uci_train, uci_test = motion_windows.load(data_dir / "uci-har.zip")
            archives_out[ArchiveName.UCI_HAR.value] = run_imu_uci_har(uci_train, uci_test, cfg, is_synthetic=False)
            inputs_provenance[motion_windows.URL] = motion_windows.SHA
        if ArchiveName.MOTIONSENSE in archives:
            ms_archive = motion_sense.load_archive(data_dir / "motionsense.zip")
            archives_out[ArchiveName.MOTIONSENSE.value] = run_imu_motionsense(ms_archive, cfg, is_synthetic=False)
            inputs_provenance[motion_sense.URL] = motion_sense.SHA

    verdict = evaluate_stage1_verdict(archives_out, is_synthetic=synthetic_smoke)
    elapsed = time.monotonic() - started
    return {
        "exp_id": "EXP-090",
        "stage": StageChoice.IMU_DISSECT.value,
        "schema_type": "diagnostic_summary",
        "mode": "synthetic_smoke" if synthetic_smoke else "real",
        "hardware": f"CPU / {platform.machine()}",
        "compute_hours": elapsed / 3600.0,
        "elapsed_seconds": elapsed,
        "execution": {
            "git_sha": _git_sha_safe(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": cfg.torch_threads,
        },
        "inputs": inputs_provenance,
        "config": asdict(cfg),
        "verdict": verdict,
        "archives": archives_out,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[s.value for s in StageChoice], default=StageChoice.BOTH.value)
    parser.add_argument("--mode", choices=[m.value for m in RunMode], default=RunMode.REAL.value)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--eurosat-cache-dir", type=Path, default=DEFAULT_EUROSAT_CACHE_DIR)
    parser.add_argument("--output-imu", type=Path, default=DEFAULT_OUTPUT_IMU)
    parser.add_argument("--output-eurosat", type=Path, default=DEFAULT_OUTPUT_EUROSAT)
    parser.add_argument("--report-imu", type=Path, default=DEFAULT_REPORT_IMU)
    parser.add_argument("--report-eurosat", type=Path, default=DEFAULT_REPORT_EUROSAT)
    parser.add_argument("--archives", nargs="+", choices=[a.value for a in ArchiveName],
                        default=[a.value for a in ArchiveName])
    parser.add_argument("--seeds", nargs="+", type=int, default=[8401, 8402, 8403])
    parser.add_argument("--eurosat-seeds", nargs="+", type=int, default=[9001, 9002, 9003])
    parser.add_argument("--uci-folds", nargs="+", type=int, default=[0, 2, 4])
    parser.add_argument("--ms-inner-folds", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stage = StageChoice(args.stage)
    is_smoke = RunMode(args.mode) is RunMode.SYNTHETIC_SMOKE
    summary_out: dict[str, Any] = {"exp_id": "EXP-090", "stage": stage.value, "mode": args.mode}

    if stage in (StageChoice.IMU_DISSECT, StageChoice.BOTH):
        if is_smoke:
            imu_cfg = Exp090IMUConfig(
                seeds=(8401,),
                mlp_hidden=24,
                mlp_epochs_uci=4,
                mlp_epochs_ms=4,
                cnn_epochs_uci=4,
                cnn_epochs_ms=4,
                distill_epochs_uci=3,
                distill_epochs_ms=3,
                batch_size_uci=128,
                batch_size_ms=128,
                cnn_distill_batch_size_uci=256,
                cnn_distill_batch_size_ms=256,
                lr=1e-2,
                distill_lr=1e-2,
                probe_mlp_hidden=12,
                probe_mlp_steps=4,
                rf_n_trees=8,
                rf_max_depth=4,
                rf_n_thresholds=7,
                uci_folds=(0,),
                ms_inner_folds_per_group=1,
                bootstrap_draws=200,
                torch_threads=2,
            )
        else:
            imu_cfg = Exp090IMUConfig(
                seeds=tuple(args.seeds),
                uci_folds=tuple(args.uci_folds),
                ms_inner_folds_per_group=args.ms_inner_folds,
                bootstrap_draws=args.bootstrap_draws,
                torch_threads=args.torch_threads,
            )
        selected_archives = tuple(ArchiveName(a) for a in args.archives)
        imu_payload = run_stage1_imu(
            imu_cfg, data_dir=args.data_dir, synthetic_smoke=is_smoke, archives=selected_archives
        )
        args.output_imu.parent.mkdir(parents=True, exist_ok=True)
        args.output_imu.write_text(
            json.dumps(imu_payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if args.report_imu is not None:
            args.report_imu.parent.mkdir(parents=True, exist_ok=True)
            args.report_imu.write_text(render_stage1_report(imu_payload), encoding="utf-8")
        summary_out["imu_dissect"] = {
            "verdict": imu_payload["verdict"]["primary_verdict"],
            "kill_triggered": imu_payload["verdict"]["stage1_untrained_kill_triggered"],
            "elapsed_seconds": round(imu_payload["elapsed_seconds"], 3),
            "output": str(args.output_imu),
        }

    if stage in (StageChoice.EUROSAT_D4, StageChoice.BOTH):
        if is_smoke:
            es_cfg = Exp090EuroSATConfig(
                seeds=(9001,),
                pretext_epochs=4,
                distill_epochs=3,
                batch_size=64,
                lr=5e-3,
                distill_lr=8e-3,
                probe_mlp_hidden=16,
                probe_mlp_steps=6,
                rf_n_trees=8,
                rf_max_depth=4,
                rf_n_thresholds=7,
                bootstrap_draws=200,
                encode_batch_size=128,
                torch_threads=2,
                device=args.device,
            )
            bundle = make_synthetic_eurosat_d4(seed=9000, n_train=80, n_val=40, n_test=40, img_size=32)
        else:
            es_cfg = Exp090EuroSATConfig(
                seeds=tuple(args.eurosat_seeds),
                bootstrap_draws=min(args.bootstrap_draws, 4000),
                torch_threads=args.torch_threads,
                device=args.device,
            )
            bundle = load_real_eurosat_msi(cache_dir=args.eurosat_cache_dir)
        es_payload = run_eurosat_d4(bundle, es_cfg, is_synthetic=is_smoke)
        args.output_eurosat.parent.mkdir(parents=True, exist_ok=True)
        args.output_eurosat.write_text(
            json.dumps(es_payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if args.report_eurosat is not None:
            args.report_eurosat.parent.mkdir(parents=True, exist_ok=True)
            args.report_eurosat.write_text(render_stage2_report(es_payload), encoding="utf-8")
        summary_out["eurosat_d4"] = {
            "verdict": es_payload["verdict"]["primary_verdict"],
            "kill_triggered": es_payload["verdict"]["stage2_non_imu_kill_triggered"],
            "elapsed_seconds": round(es_payload["elapsed_seconds"], 3),
            "output": str(args.output_eurosat),
        }

    print(json.dumps(summary_out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
