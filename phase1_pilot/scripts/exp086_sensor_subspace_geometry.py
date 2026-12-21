#!/usr/bin/env python3
"""EXP-086: Sensor Subspace Geometry & Causal Phase-Subspace Projection ($0 Local CPU).

Diagnoses the geometric mechanism behind the EXP-084 nonlinear sensor reversal — including
why widening `mlp_6 -> mlp_16` improves both `A_sync` and `B_shift_avg` linearly while
widening the `B - A` gap — and tests strictly label-free, inference-time causal repairs on
frozen encoders WITHOUT retraining encoder weights.

Reuses the exact EXP-084 pinned archives, SHA-256 checksums, preprocessing, person-disjoint
splits, and encoder architectures (`linear_6`, `mlp_6`, `cnn1d_6`, `mlp_16`), plus zero-
pretext `simple_6` and `summary_15` baselines:
  - UCI HAR (`uci-har.zip`): 21 train / 9 held-out people, exact 7 folds.
  - MotionSense (`motionsense.zip`): 24 people in 8 disjoint held-out triples (seed 7800).

Key measurements & controls (incorporating Area Chair Round 4 review):
  1. Manipulation check & exact circular-shift variance decomposition (S=16 complete orbit
     for 63-D feature encoders; divide by S with no finite-S correction):
       Sigma_total == Sigma_phase + Sigma_inv  (verified < 1e-8 elementwise)
       phase_var_frac = Tr(Sigma_phase) / Tr(Sigma_total)
  2. Roy-Vetterli effective rank `eff_rank` AND normalized `eff_rank / d` on Sigma_total,
     Sigma_phase, Sigma_inv, plus phase-weighted effective dimension.
  3. Scale-dependent `Tr(S_B)/Tr(S_T)` AND scale-invariant Pillai's trace `Tr(S_T^+ S_B)`
     (verifying S_B + S_W == S_T to < 1e-8) across raw, shift-averaged, projected, whitened,
     Wiener-filtered, and circular-shift RMS phase-amplitude components.
  4. CNN wrap-around seam controls (`cnn1d_6`):
       - `cnn_s128_audit`: compares S=16 8-sample shifts vs full S=128 1-sample shifts.
       - `cnn_noncircular_crop`: 9 seam-free contiguous reflect-padded time offsets (0..16
         samples, spanning one stride-16 period with zero wrap-around boundary seam), with
         matching `crop_proj_phase_auto` and `crop_shift_avg` evaluations.
  5. Causal inference-time interventions applied to BOTH `A_sync` and `B_shift_avg`
     (reporting difference-in-differences `(A' - A) - (B' - B)` under linear, quadratic,
     and MLP probes; headline `k*` locked by label-free train-only 80%-phase-variance rule):
       - `proj_phase_auto` (top-k* of train-only Sigma_phase^train) & full `k=1..d-1` curve
       - `proj_total_auto` (top-k* of train-only Sigma_total^train control)
       - `proj_random_auto` (matched-rank Haar-random projection control)
       - `proj_bottom_auto` (bottom-k* phase double-dissociation control)
       - `whiten_total` (train-only ZCA whitening)
       - `wiener_phase` (train-only linear MMSE phase filter (Sigma_tot + eps I)^-1 Sigma_inv)
       - `embed_shift_avg` (16x passes: (1/S) sum_s f(T_s(x))) & `input_shift_avg`
       - `embed_shift_mean_and_amp` ([z_bar, a] amplitude-modulated phase diagnostic)

Supports `--synthetic-smoke` (<15s, zero external files) for deterministic L0/L1 checks.
"""

from __future__ import annotations

import argparse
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

# Prevent OpenBLAS/MKL thread spin-locking on thousands of small (6x6..152x152) ridge solves;
# PyTorch still uses `cfg.torch_threads` for batched neural training & shift inference.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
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
    ALL_ARCHS,
    ALL_OBJECTIVES,
    ALL_PROBES,
    EXP076_ANCHOR,
    NEURAL_ARCHS,
    ArchName,
    ArchiveName,
    CNN1DEncoderDecoder,
    MLPEncoderDecoder,
    ObjectiveName,
    ProbeName,
    SplitAudit,
    TrainConfig,
    _ms_contrast,
    _uci_contrast,
    assert_disjoint_people,
    describe_architecture,
    evaluate_frozen_probes,
    make_synthetic_datasets,
    seed_everything,
    shift_average_targets,
    standardize_raw_accel,
    verify_shift_averaging_invariance,
)
from scripts.motion import sense as motion_sense
from scripts.motion import windows as motion_windows
from scripts.motion.learning import Prediction, Projection, assignments, balance, classify
from scripts.motion.readout import total_and_parts
from scripts.motion.study import FOLDS, cell_means, roles
from scripts.motion.windows import (
    ACTIVITIES,
    AXES,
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
DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp086_sensor_subspace_geometry.json"
DEFAULT_REPORT_PATH = PILOT_DIR / "runs" / "exp086_report.md"

CNN_CROP_OFFSETS: tuple[int, ...] = (0, 4, 8, 12, 16, 20, 24, 28, 32)
CNN_CROP_LEN: int = 96
CNN_CROP_PAD: int = 16  # 96 + 2*16 == 128 == LENGTH


class InterventionName(str, Enum):
    RAW = "raw"
    PROJ_PHASE_AUTO = "proj_phase_auto"
    PROJ_TOTAL_AUTO = "proj_total_auto"
    PROJ_RANDOM_AUTO = "proj_random_auto"
    PROJ_BOTTOM_AUTO = "proj_bottom_auto"
    WHITEN_TOTAL = "whiten_total"
    WIENER_PHASE = "wiener_phase"
    EMBED_SHIFT_AVG = "embed_shift_avg"
    INPUT_SHIFT_AVG = "input_shift_avg"
    EMBED_SHIFT_MEAN_AND_AMP = "embed_shift_mean_and_amp"


class Verdict(str, Enum):
    ALL_H1_H2_H3_CONFIRMED = "H1_H2_H3_confirmed"
    H1_H2_CONFIRMED_H3_PARTIAL = "H1_H2_confirmed_H3_partial"
    H1_MANIPULATION_ONLY = "H1_manipulation_only"
    H0_ACTIVITY_INFO_ERASED = "H0_activity_info_erased"
    PARTIAL_MIXED = "partial_mixed"
    ANCHOR_OR_PRETEXT_INVALID = "anchor_or_pretext_invalid"


ALL_INTERVENTIONS: tuple[InterventionName, ...] = (
    InterventionName.RAW,
    InterventionName.PROJ_PHASE_AUTO,
    InterventionName.PROJ_TOTAL_AUTO,
    InterventionName.PROJ_RANDOM_AUTO,
    InterventionName.PROJ_BOTTOM_AUTO,
    InterventionName.WHITEN_TOTAL,
    InterventionName.WIENER_PHASE,
    InterventionName.EMBED_SHIFT_AVG,
    InterventionName.INPUT_SHIFT_AVG,
    InterventionName.EMBED_SHIFT_MEAN_AND_AMP,
)

REPAIR_INTERVENTIONS: tuple[InterventionName, ...] = tuple(
    it for it in ALL_INTERVENTIONS if it is not InterventionName.RAW
)

CNN_CROP_INTERVENTIONS: tuple[str, ...] = (
    "crop_proj_phase_auto",
    "crop_shift_avg",
)


@dataclass(frozen=True)
class Exp086Config:
    seeds: tuple[int, ...] = (8401, 8402, 8403)
    mlp_hidden: int = 64
    mlp_epochs_uci: int = 30
    mlp_epochs_ms: int = 24
    cnn_epochs_uci: int = 25
    cnn_epochs_ms: int = 20
    batch_size_uci: int = 256
    batch_size_ms: int = 512
    lr: float = 3e-3
    weight_decay: float = 1e-2
    probe_mlp_hidden: int = 32
    probe_mlp_steps: int = 150
    probe_mlp_lr: float = 1e-2
    probe_mlp_wd: float = 1e-2
    uci_folds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
    ms_inner_folds_per_group: int = 1
    bootstrap_draws: int = 20_000
    torch_threads: int = 4
    auto_phase_var_threshold: float = 0.80
    auto_min_residual_dims: int = 1
    encode_batch_size: int = 4096
    cnn_s128_max_windows: int = 256

    def to_exp084_config(self) -> TrainConfig:
        return TrainConfig(
            seeds=self.seeds,
            mlp_hidden=self.mlp_hidden,
            mlp_epochs_uci=self.mlp_epochs_uci,
            mlp_epochs_ms=self.mlp_epochs_ms,
            cnn_epochs_uci=self.cnn_epochs_uci,
            cnn_epochs_ms=self.cnn_epochs_ms,
            batch_size_uci=self.batch_size_uci,
            batch_size_ms=self.batch_size_ms,
            lr=self.lr,
            weight_decay=self.weight_decay,
            probe_mlp_hidden=self.probe_mlp_hidden,
            probe_mlp_steps=self.probe_mlp_steps,
            probe_mlp_lr=self.probe_mlp_lr,
            probe_mlp_wd=self.probe_mlp_wd,
            uci_folds=self.uci_folds,
            ms_inner_folds_per_group=self.ms_inner_folds_per_group,
            bootstrap_draws=self.bootstrap_draws,
            torch_threads=self.torch_threads,
            verify_full_ms_anchor=False,
        )


@dataclass(frozen=True)
class PhaseDecomposition:
    sigma_total: Float
    sigma_phase: Float
    sigma_inv: Float
    sigma_unshifted: Float
    mu_global: Float
    var_total: float
    var_phase: float
    var_inv: float
    var_unshifted: float
    phase_var_frac: float
    inv_var_frac: float
    eff_rank_total: float
    eff_rank_phase: float
    eff_rank_inv: float
    eff_rank_total_norm: float
    eff_rank_phase_norm: float
    eff_rank_inv_norm: float
    phase_weighted_rank: float
    phase_weighted_rank_norm: float
    decomp_max_abs_err: float


@dataclass(frozen=True)
class TrainOperators:
    mu_train: Float  # (d,) global train mean
    eigvecs_phase: Float  # (d, d) descending phase eigenvectors
    eigvals_phase: Float  # (d,) descending >= 0
    eigvecs_total: Float  # (d, d) descending total-variance eigenvectors
    eigvals_total: Float  # (d,) descending >= 0
    whiten_matrix: Float  # (d, d) ZCA whitening (Sigma_total + eps I)^{-1/2}
    wiener_matrix: Float  # (d, d) linear MMSE (Sigma_total + eps I)^{-1} Sigma_inv
    k_auto: int
    cum_phase_var: Float  # (d,) cumulative fraction of train phase variance
    train_phase_var_frac: float


@dataclass(frozen=True)
class FisherResult:
    fisher_ratio: float  # Tr(S_B) / Tr(S_T) in [0, 1] (scale-dependent)
    pillai_trace: float  # Tr(S_T^+ S_B) in [0, min(d, C-1)] (scale-invariant)
    tr_sb: float
    tr_sw: float
    tr_st: float
    scatter_max_abs_err: float


def effective_rank(cov: Float, tol: float = 1e-15) -> float:
    """Roy-Vetterli spectral entropy effective rank exp(H(lambda / sum(lambda)))."""
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        raise ValueError(f"Expected square covariance matrix, got {cov.shape}")
    sym = 0.5 * (cov + cov.T)
    if not np.isfinite(sym).all():
        raise FloatingPointError("Nonfinite covariance matrix in effective_rank")
    eigvals = np.linalg.eigvalsh(sym)
    eigvals = np.clip(eigvals, 0.0, None)
    total = float(eigvals.sum())
    if not np.isfinite(total) or total <= tol:
        return 0.0
    probs = eigvals / total
    mask = probs > tol
    entropy = -float(np.sum(probs[mask] * np.log(probs[mask])))
    return float(math.exp(max(0.0, entropy)))


def compute_phase_covariance_decomposition(
    z_shifts: Float,
    weights: Float | None = None,
) -> PhaseDecomposition:
    """Exact Law-of-Total-Covariance decomposition across S shifts (dividing by S).

    Given Z_{i, s} in R^d for windows i = 0..M-1 and shifts s = 0..S-1 with
    non-negative weights w_i (sum w_i = 1):
      z_bar_i    = (1/S) sum_s Z_{i,s}
      mu         = sum_i w_i z_bar_i
      Sigma_tot  = sum_i w_i (1/S) sum_s (Z_{i,s} - mu)(Z_{i,s} - mu)^T
      Sigma_ph   = sum_i w_i (1/S) sum_s (Z_{i,s} - z_bar_i)(Z_{i,s} - z_bar_i)^T
      Sigma_inv  = sum_i w_i (z_bar_i - mu)(z_bar_i - mu)^T
    Identically: Sigma_tot == Sigma_ph + Sigma_inv.
    """
    if z_shifts.ndim != 3:
        raise ValueError(f"Expected z_shifts shape (M, S, d), got {z_shifts.shape}")
    if not np.isfinite(z_shifts).all():
        raise FloatingPointError("Nonfinite z_shifts in variance decomposition")
    m, s, d = z_shifts.shape
    if m == 0 or s == 0 or d == 0:
        raise ValueError(f"Empty z_shifts shape {z_shifts.shape}")

    if weights is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (m,) or (w < 0).any() or not np.isfinite(w).all():
            raise ValueError("Invalid window weights")
        w_sum = float(w.sum())
        if w_sum <= 0.0:
            raise ValueError("Zero total weight")
        w = w / w_sum

    z = np.asarray(z_shifts, dtype=np.float64)
    z_bar = z.mean(axis=1)
    mu = w @ z_bar

    diff_inv = z_bar - mu[None, :]
    sigma_inv = (diff_inv * w[:, None]).T @ diff_inv

    resid_phase = z - z_bar[:, None, :]
    ws = np.repeat(w / float(s), s)
    resid_flat = resid_phase.reshape(m * s, d)
    sigma_phase = (resid_flat * ws[:, None]).T @ resid_flat

    diff_total = (z - mu[None, None, :]).reshape(m * s, d)
    sigma_total = (diff_total * ws[:, None]).T @ diff_total

    sigma_inv = 0.5 * (sigma_inv + sigma_inv.T)
    sigma_phase = 0.5 * (sigma_phase + sigma_phase.T)
    sigma_total = 0.5 * (sigma_total + sigma_total.T)

    decomp_err = float(np.max(np.abs((sigma_phase + sigma_inv) - sigma_total)))
    if decomp_err > 1e-8 * max(1.0, float(np.max(np.abs(sigma_total)))):
        raise ValueError(
            f"Exact variance decomposition Sigma_phase + Sigma_inv == Sigma_total failed: "
            f"max_abs_err={decomp_err:.3e}"
        )

    z0 = z[:, 0, :]
    mu0 = w @ z0
    diff0 = z0 - mu0[None, :]
    cov0 = (diff0 * w[:, None]).T @ diff0
    sigma_unshifted = 0.5 * (cov0 + cov0.T)

    var_total = float(np.trace(sigma_total))
    var_phase = float(np.trace(sigma_phase))
    var_inv = float(np.trace(sigma_inv))
    var_unshifted = float(np.trace(sigma_unshifted))
    if abs((var_phase + var_inv) - var_total) > 1e-8 * max(1.0, var_total):
        raise ValueError("Trace identity Var_phase + Var_inv == Var_total violated")

    if var_total > 1e-15:
        phase_var_frac = float(np.clip(var_phase / var_total, 0.0, 1.0))
        inv_var_frac = float(np.clip(var_inv / var_total, 0.0, 1.0))
    else:
        phase_var_frac = 0.0
        inv_var_frac = 0.0

    er_total = effective_rank(sigma_total)
    er_phase = effective_rank(sigma_phase)
    er_inv = effective_rank(sigma_inv)
    inv_d = 1.0 / float(d)

    return PhaseDecomposition(
        sigma_total=sigma_total,
        sigma_phase=sigma_phase,
        sigma_inv=sigma_inv,
        sigma_unshifted=sigma_unshifted,
        mu_global=mu,
        var_total=var_total,
        var_phase=var_phase,
        var_inv=var_inv,
        var_unshifted=var_unshifted,
        phase_var_frac=phase_var_frac,
        inv_var_frac=inv_var_frac,
        eff_rank_total=er_total,
        eff_rank_phase=er_phase,
        eff_rank_inv=er_inv,
        eff_rank_total_norm=er_total * inv_d,
        eff_rank_phase_norm=er_phase * inv_d,
        eff_rank_inv_norm=er_inv * inv_d,
        phase_weighted_rank=er_phase * phase_var_frac,
        phase_weighted_rank_norm=er_phase * phase_var_frac * inv_d,
        decomp_max_abs_err=decomp_err,
    )


def compute_fisher_ratio(
    z: Float,
    labels: Int,
    weights: Float | None = None,
    n_classes: int = ACTIVITIES,
) -> FisherResult:
    """Compute both Tr(S_B)/Tr(S_T) and scale-invariant Pillai's trace Tr(S_T^+ S_B)."""
    if z.ndim != 2 or len(z) != len(labels):
        raise ValueError(f"Incompatible z {z.shape} and labels {labels.shape}")
    if not np.isfinite(z).all():
        raise FloatingPointError("Nonfinite embeddings in compute_fisher_ratio")
    m, d = z.shape
    if weights is None:
        w = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / float(w.sum())

    z64 = np.asarray(z, dtype=np.float64)
    mu = w @ z64
    sb = np.zeros((d, d), dtype=np.float64)
    sw = np.zeros((d, d), dtype=np.float64)
    for c in range(n_classes):
        mask = labels == c
        if not np.any(mask):
            continue
        wc = float(w[mask].sum())
        if wc <= 0.0:
            continue
        mu_c = (w[mask] @ z64[mask]) / wc
        diff_c = mu_c - mu
        sb += wc * np.outer(diff_c, diff_c)
        resid_c = z64[mask] - mu_c[None, :]
        sw += (resid_c * w[mask, None]).T @ resid_c

    diff_t = z64 - mu[None, :]
    st = (diff_t * w[:, None]).T @ diff_t
    sb = 0.5 * (sb + sb.T)
    sw = 0.5 * (sw + sw.T)
    st = 0.5 * (st + st.T)

    scatter_err = float(np.max(np.abs((sb + sw) - st)))
    if scatter_err > 1e-8 * max(1.0, float(np.max(np.abs(st)))):
        raise ValueError(f"Fisher scatter identity S_B + S_W == S_T violated: {scatter_err:.3e}")

    tr_sb = max(0.0, float(np.trace(sb)))
    tr_sw = max(0.0, float(np.trace(sw)))
    tr_st = max(0.0, float(np.trace(st)))
    ratio = float(np.clip(tr_sb / tr_st, 0.0, 1.0)) if tr_st > 1e-15 else 0.0

    # Scale-invariant Pillai's trace: Tr(S_T^+ S_B) via eigendecomposition of S_T.
    vals_t, vecs_t = np.linalg.eigh(st)
    max_eig = float(vals_t.max()) if vals_t.size > 0 else 0.0
    if max_eig <= 1e-15:
        pillai = 0.0
    else:
        keep = vals_t > 1e-10 * max_eig
        q = vecs_t[:, keep]
        lam = vals_t[keep]
        # Tr(S_T^+ S_B) = sum_j (q_j^T S_B q_j) / lam_j
        sb_diag = np.einsum("ij,ik,kj->j", q, sb, q)
        pillai = float(np.clip(np.sum(sb_diag / lam), 0.0, float(min(d, n_classes - 1))))

    return FisherResult(
        fisher_ratio=ratio,
        pillai_trace=pillai,
        tr_sb=tr_sb,
        tr_sw=tr_sw,
        tr_st=tr_st,
        scatter_max_abs_err=scatter_err,
    )


def fit_train_operators(
    z_shifts_fit: Float,
    *,
    auto_threshold: float = 0.80,
    min_residual_dims: int = 1,
) -> TrainOperators:
    """Fit all unsupervised linear operators STRICTLY on training-subject unlabeled shifts.

    Zero labels, zero support subjects, zero held-out evaluation subjects enter this function.
    """
    decomp = compute_phase_covariance_decomposition(z_shifts_fit, weights=None)
    d = z_shifts_fit.shape[2]

    vals_p, vecs_p = np.linalg.eigh(decomp.sigma_phase)
    ord_p = np.argsort(vals_p)[::-1]
    eigvals_phase = np.clip(vals_p[ord_p], 0.0, None)
    eigvecs_phase = vecs_p[:, ord_p]

    vals_t, vecs_t = np.linalg.eigh(decomp.sigma_total)
    ord_t = np.argsort(vals_t)[::-1]
    eigvals_total = np.clip(vals_t[ord_t], 0.0, None)
    eigvecs_total = vecs_t[:, ord_t]

    phase_sum = float(eigvals_phase.sum())
    if phase_sum <= 1e-12 * max(decomp.var_total, 1.0):
        cum = np.zeros(d, dtype=np.float64)
        k_auto = 0
    else:
        cum = np.cumsum(eigvals_phase) / phase_sum
        max_k = max(1, d - min_residual_dims)
        hits = np.flatnonzero(cum >= auto_threshold)
        raw_k = int(hits[0] + 1) if hits.size > 0 else max_k
        k_auto = int(min(max(1, raw_k), max_k))

    # ZCA whitening: (Sigma_total + eps I)^{-1/2}
    eps = 1e-4 * max(decomp.var_total / float(d), 1e-8)
    inv_sqrt = 1.0 / np.sqrt(eigvals_total + eps)
    whiten_matrix = (eigvecs_total * inv_sqrt[None, :]) @ eigvecs_total.T

    # Unsupervised linear MMSE / Wiener phase filter: (Sigma_total + eps I)^{-1} Sigma_inv
    wiener_matrix = np.linalg.solve(decomp.sigma_total + eps * np.eye(d), decomp.sigma_inv)

    return TrainOperators(
        mu_train=decomp.mu_global,
        eigvecs_phase=eigvecs_phase,
        eigvals_phase=eigvals_phase,
        eigvecs_total=eigvecs_total,
        eigvals_total=eigvals_total,
        whiten_matrix=whiten_matrix,
        wiener_matrix=wiener_matrix,
        k_auto=k_auto,
        cum_phase_var=cum,
        train_phase_var_frac=decomp.phase_var_frac,
    )


def project_out_subspace(z: Float, basis_cols: Float) -> Float:
    """Orthogonally project out span(basis_cols) from z: z @ (I - Q Q^T)."""
    if basis_cols.shape[1] == 0:
        return z.copy()
    return z - (z @ basis_cols) @ basis_cols.T


def apply_linear_map(z: Float, mu_train: Float, mat: Float) -> Float:
    """Apply train-only linear operator (z - mu_train) @ mat."""
    return (z - mu_train[None, :]) @ mat


def random_orthonormal_subspace(d: int, k: int, seed: int) -> Float:
    """Deterministic Haar-random orthonormal basis Q in R^{d x k}."""
    if k <= 0:
        return np.zeros((d, 0), dtype=np.float64)
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(d, k))
    q, _ = np.linalg.qr(mat, mode="reduced")
    return q[:, :k].astype(np.float64)


def build_feature_shift_stats(raw_x: Float, fit_rows: Int) -> tuple[Float, Float]:
    """Exact training-only mean and roll-symmetric scale matching `windows.standardized`."""
    fit = raw_x[fit_rows]
    mu = fit.mean(axis=0)
    scale = fit.std(axis=0)
    if fit.shape[1] != FEATURES:
        raise ValueError(f"Expected {FEATURES} features, got {fit.shape[1]}")
    temporal = fit[:, SUMMARY:].reshape(len(fit), AXES, BLOCKS)
    scale[SUMMARY:] = np.repeat(temporal.std(axis=(0, 2)), BLOCKS)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Nonpositive feature scale")
    return mu, scale


def make_shifted_features_std(raw_x: Float, mu_fit: Float, scale_fit: Float, shift: int) -> Float:
    """Exact standardized 63-D features for circular time shift `shift * 8` samples."""
    if shift == 0:
        return (raw_x - mu_fit) / scale_fit
    rolled = raw_x.copy()
    rolled[:, SUMMARY:] = np.roll(
        raw_x[:, SUMMARY:].reshape(-1, AXES, BLOCKS), shift, axis=2
    ).reshape(-1, AXES * BLOCKS)
    return (rolled - mu_fit) / scale_fit


def verify_shifted_feature_exactness(
    accel: Float, raw_x: Float, mu_fit: Float, scale_fit: Float
) -> None:
    """Verify analytic shift roll matches literal raw-signal roll + feature recomputation."""
    step = max(1, len(accel) // 16)
    sub_a = accel[::step]
    sub_x = raw_x[::step]
    for shift in (1, 5, 11):
        analytic = make_shifted_features_std(sub_x, mu_fit, scale_fit, shift)
        literal = (features(np.roll(sub_a, shift * (LENGTH // BLOCKS), axis=-1)) - mu_fit) / scale_fit
        if not np.allclose(analytic, literal, atol=1e-9, rtol=1e-9):
            raise ValueError(f"Shifted feature construction disagrees with raw roll at shift={shift}")


def fit_linear_encoder(
    x_all: Float,
    y_fit_target: Float,
    fit_rows: Int,
    held_rows: Int,
    width: int = 6,
) -> tuple[Projection, Float, Float]:
    """Exact closed-form reduced-rank encoder from EXP-076/078/084."""
    model = Prediction.fit(x_all[fit_rows])
    proj = model.predict(y_fit_target)
    z_all = proj.encode(x_all, width)
    y_pred_held = z_all[held_rows] @ proj.decoder[:width]
    if not np.isfinite(z_all).all() or not np.isfinite(y_pred_held).all():
        raise FloatingPointError("Nonfinite linear encoder output")
    return proj, z_all, y_pred_held


def fit_neural_encoder(
    arch: ArchName,
    x_all: Float,
    y_fit_target: Float,
    fit_rows: Int,
    held_rows: Int,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    cfg: Exp086Config,
) -> tuple[nn.Module, Float, Float]:
    """Exact EXP-084 nonlinear encoder training returning frozen `model`, `z_all`, `y_pred_held`."""
    seed_everything(seed)
    if arch is ArchName.MLP_6:
        model: nn.Module = MLPEncoderDecoder(FEATURES, cfg.mlp_hidden, 6, FEATURES)
    elif arch is ArchName.MLP_16:
        model = MLPEncoderDecoder(FEATURES, cfg.mlp_hidden, 16, FEATURES)
    elif arch is ArchName.CNN1D_6:
        model = CNN1DEncoderDecoder(6, cfg.mlp_hidden, FEATURES)
    else:
        raise ValueError(f"Expected neural arch, got {arch}")

    x_all_t = torch.from_numpy(np.ascontiguousarray(x_all, dtype=np.float32))
    x_fit_t = x_all_t[fit_rows]
    y_fit_t = torch.from_numpy(np.ascontiguousarray(y_fit_target, dtype=np.float32))
    n_fit = x_fit_t.shape[0]
    bs = min(batch_size, n_fit)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 17)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs]
            opt.zero_grad(set_to_none=True)
            pred = model(x_fit_t[idx])
            loss = F.mse_loss(pred, y_fit_t[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"NaN/Inf pretext loss in {arch.value} (seed={seed})")
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        z_all = model.encode(x_all_t).cpu().numpy().astype(np.float64)
        y_pred_held = (
            model.decode(torch.from_numpy(z_all[held_rows].astype(np.float32)))
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    if not np.isfinite(z_all).all() or not np.isfinite(y_pred_held).all():
        raise FloatingPointError(f"Nonfinite frozen embeddings/predictions in {arch.value}")
    return model, z_all, y_pred_held


def encode_batched(model: nn.Module, x_np: Float, batch_size: int = 4096) -> Float:
    """Frozen-encoder batched forward pass with `torch.no_grad()`."""
    model.eval()
    n = len(x_np)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(x_np[start : start + batch_size], dtype=np.float32))
            zb = model.encode(xb).cpu().numpy().astype(np.float64)
            chunks.append(zb)
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite embeddings in encode_batched")
    return out


def encode_all_shifts(
    arch: ArchName,
    encoder_obj: Projection | nn.Module,
    *,
    raw_x: Float,
    mu_fit: Float,
    scale_fit: Float,
    x_raw_std: Float,
    batch_size: int = 4096,
) -> tuple[Float, Float]:
    """Evaluate frozen encoder on all S=16 circular shifts AND on shift-averaged input."""
    n = len(raw_x)
    shift_step = LENGTH // BLOCKS

    if arch is ArchName.LINEAR_6:
        assert isinstance(encoder_obj, Projection)
        d = 6
        z_shifts = np.empty((n, BLOCKS, d), dtype=np.float64)
        for s in range(BLOCKS):
            xs = make_shifted_features_std(raw_x, mu_fit, scale_fit, s)
            z_shifts[:, s, :] = encoder_obj.encode(xs, d)
        avg_raw = raw_x.copy()
        avg_raw[:, SUMMARY:] = 0.0
        x_in_avg = (avg_raw - mu_fit) / scale_fit
        z_input_avg = encoder_obj.encode(x_in_avg, d)
        return z_shifts, z_input_avg

    assert isinstance(encoder_obj, nn.Module)
    d = 16 if arch is ArchName.MLP_16 else 6
    z_shifts = np.empty((n, BLOCKS, d), dtype=np.float64)

    if arch is ArchName.CNN1D_6:
        for s in range(BLOCKS):
            x_s = x_raw_std if s == 0 else np.roll(x_raw_std, s * shift_step, axis=-1)
            z_shifts[:, s, :] = encode_batched(encoder_obj, x_s, batch_size=batch_size)
        x_raw_avg = np.tile(
            x_raw_std.reshape(n, AXES, BLOCKS, shift_step).mean(axis=2, keepdims=True),
            (1, 1, BLOCKS, 1),
        ).reshape(n, AXES, LENGTH)
        z_input_avg = encode_batched(encoder_obj, x_raw_avg, batch_size=batch_size)
        return z_shifts, z_input_avg

    for s in range(BLOCKS):
        xs = make_shifted_features_std(raw_x, mu_fit, scale_fit, s)
        z_shifts[:, s, :] = encode_batched(encoder_obj, xs, batch_size=batch_size)
    avg_raw = raw_x.copy()
    avg_raw[:, SUMMARY:] = 0.0
    x_in_avg = (avg_raw - mu_fit) / scale_fit
    z_input_avg = encode_batched(encoder_obj, x_in_avg, batch_size=batch_size)
    return z_shifts, z_input_avg


def encode_cnn_noncircular_crops(
    model: nn.Module,
    x_raw_std: Float,
    *,
    batch_size: int = 4096,
) -> Float:
    """Seam-free contiguous time-offset control for `cnn1d_6` (9 offsets 0..32, reflect-padded).

    Avoids circular wrap-around boundary discontinuities while spanning 32 samples
    (0.64s at 50 Hz ≈ 1 gait cycle and 2× the CNN's stride-16 period).
    """
    n = len(x_raw_std)
    z_crops = np.empty((n, len(CNN_CROP_OFFSETS), 6), dtype=np.float64)
    for idx, off in enumerate(CNN_CROP_OFFSETS):
        cropped = x_raw_std[:, :, off : off + CNN_CROP_LEN]
        padded = np.pad(cropped, ((0, 0), (0, 0), (CNN_CROP_PAD, CNN_CROP_PAD)), mode="reflect")
        z_crops[:, idx, :] = encode_batched(model, padded, batch_size=batch_size)
    return z_crops


def audit_cnn_s16_vs_s128(
    model: nn.Module,
    x_raw_std_held: Float,
    w_held: Float,
    *,
    max_windows: int = 256,
    batch_size: int = 4096,
) -> dict[str, float]:
    """Compare S=16 (8-sample stride) vs full S=128 (1-sample stride) circular shifts on `cnn1d_6`."""
    n_held = len(x_raw_std_held)
    step = max(1, n_held // max_windows)
    sub_idx = np.arange(0, n_held, step)[:max_windows]
    x_sub = x_raw_std_held[sub_idx]
    w_sub = w_held[sub_idx]
    m_sub = len(x_sub)

    z_128 = np.empty((m_sub, LENGTH, 6), dtype=np.float64)
    for s in range(LENGTH):
        x_s = x_sub if s == 0 else np.roll(x_sub, s, axis=-1)
        z_128[:, s, :] = encode_batched(model, x_s, batch_size=batch_size)

    dec_128 = compute_phase_covariance_decomposition(z_128, weights=w_sub)
    dec_16 = compute_phase_covariance_decomposition(z_128[:, :: (LENGTH // BLOCKS), :], weights=w_sub)
    return {
        "n_windows": float(m_sub),
        "phase_var_frac_s16": dec_16.phase_var_frac,
        "phase_var_frac_s128": dec_128.phase_var_frac,
        "abs_diff_phase_var_frac": abs(dec_16.phase_var_frac - dec_128.phase_var_frac),
        "eff_rank_phase_s16": dec_16.eff_rank_phase,
        "eff_rank_phase_s128": dec_128.eff_rank_phase,
        "abs_diff_eff_rank_phase": abs(dec_16.eff_rank_phase - dec_128.eff_rank_phase),
        "eff_rank_total_s16": dec_16.eff_rank_total,
        "eff_rank_total_s128": dec_128.eff_rank_total,
        "max_decomp_err": max(dec_16.decomp_max_abs_err, dec_128.decomp_max_abs_err),
    }


def _classify_correct(
    z_all: Float,
    support_rows: Int,
    support_labels: Int,
    w_sup: Float,
    held_rows: Int,
    held_labels: Int,
) -> Float:
    pred = classify(z_all[support_rows], support_labels, w_sup, z_all[held_rows])
    return (pred == held_labels).astype(np.float64)


def evaluate_encoder_geometry_and_interventions(
    z_shifts: Float,
    z_input_avg: Float,
    fit_rows: Int,
    support_rows: Int,
    support_labels: Int,
    w_sup: Float,
    held_rows: Int,
    held_labels: Int,
    test_means: Float,
    *,
    control_seed: int,
    probe_seed: int,
    cfg: Exp086Config,
    exp084_cfg: TrainConfig,
    z_cnn_crops: Float | None = None,
) -> dict[str, Any]:
    """Compute all geometric diagnostics & causal zero-retraining interventions for one frozen encoder.

    Strict zero-leakage: `TrainOperators` is fit EXCLUSIVELY on `z_shifts[fit_rows]` (unlabeled).
    """
    n_held_people = test_means.shape[0] // ACTIVITIES
    d = z_shifts.shape[2]

    # 1. Train-only unsupervised linear operators (ZERO labels, ZERO support/held leakage!).
    ops = fit_train_operators(
        z_shifts[fit_rows],
        auto_threshold=cfg.auto_phase_var_threshold,
        min_residual_dims=cfg.auto_min_residual_dims,
    )
    k_auto = ops.k_auto

    # 2. Construct shift-invariant mean, phase residual, and circular-shift RMS amplitude.
    z_unshifted = z_shifts[:, 0, :]
    z_bar = z_shifts.mean(axis=1)
    z_phase_resid_0 = z_unshifted - z_bar
    z_phase_amp = np.sqrt(np.mean(np.square(z_shifts - z_bar[:, None, :]), axis=1))
    z_mean_and_amp = np.concatenate([z_bar, z_phase_amp], axis=1)

    # 3. Apply train-only linear interventions & matched-rank controls.
    v_top_phase = ops.eigvecs_phase[:, :k_auto]
    v_top_total = ops.eigvecs_total[:, :k_auto]
    v_bot_phase = ops.eigvecs_phase[:, d - k_auto :] if k_auto > 0 else ops.eigvecs_phase[:, :0]
    q_rand_auto = random_orthonormal_subspace(d, k_auto, seed=control_seed)

    z_by_int: dict[InterventionName, Float] = {
        InterventionName.RAW: z_unshifted,
        InterventionName.PROJ_PHASE_AUTO: project_out_subspace(z_unshifted, v_top_phase),
        InterventionName.PROJ_TOTAL_AUTO: project_out_subspace(z_unshifted, v_top_total),
        InterventionName.PROJ_RANDOM_AUTO: project_out_subspace(z_unshifted, q_rand_auto),
        InterventionName.PROJ_BOTTOM_AUTO: project_out_subspace(z_unshifted, v_bot_phase),
        InterventionName.WHITEN_TOTAL: apply_linear_map(z_unshifted, ops.mu_train, ops.whiten_matrix),
        InterventionName.WIENER_PHASE: apply_linear_map(z_unshifted, ops.mu_train, ops.wiener_matrix),
        InterventionName.EMBED_SHIFT_AVG: z_bar,
        InterventionName.INPUT_SHIFT_AVG: z_input_avg,
        InterventionName.EMBED_SHIFT_MEAN_AND_AMP: z_mean_and_amp,
    }

    # 4. Evaluate linear, quadratic, AND MLP probes after EVERY intervention!
    correct_by_int_probe: dict[tuple[InterventionName, ProbeName], Float] = {}
    for i_idx, it in enumerate(ALL_INTERVENTIONS):
        p_out = evaluate_frozen_probes(
            z_by_int[it],
            support_rows,
            support_labels,
            w_sup,
            held_rows,
            held_labels,
            probe_seed=probe_seed + i_idx * 7,
            cfg=exp084_cfg,
        )
        for p_name, c_vec in p_out.items():
            correct_by_int_probe[(it, p_name)] = c_vec

    # 5. Full k-sweep (k = 1..d-1): linear probe accuracy + phase removed & invariant collateral.
    w_held_bal = test_means.mean(axis=0)
    z_held_shifts = z_shifts[held_rows]
    pooled_decomp = compute_phase_covariance_decomposition(z_held_shifts, weights=w_held_bal)

    k_sweep_acc_phase = np.zeros(d - 1, dtype=np.float64)
    k_sweep_acc_total = np.zeros(d - 1, dtype=np.float64)
    k_sweep_acc_rand = np.zeros(d - 1, dtype=np.float64)
    k_sweep_acc_bot = np.zeros(d - 1, dtype=np.float64)
    k_sweep_phase_removed = np.zeros(d - 1, dtype=np.float64)
    k_sweep_inv_collateral = np.zeros(d - 1, dtype=np.float64)

    for k in range(1, d):
        vk = ops.eigvecs_phase[:, :k]
        vt = ops.eigvecs_total[:, :k]
        vb = ops.eigvecs_phase[:, d - k :]
        qr = random_orthonormal_subspace(d, k, seed=control_seed + 1000 + k)

        k_sweep_acc_phase[k - 1] = float(cell_means(test_means, _classify_correct(
            project_out_subspace(z_unshifted, vk), support_rows, support_labels, w_sup, held_rows, held_labels
        )).mean())
        k_sweep_acc_total[k - 1] = float(cell_means(test_means, _classify_correct(
            project_out_subspace(z_unshifted, vt), support_rows, support_labels, w_sup, held_rows, held_labels
        )).mean())
        k_sweep_acc_rand[k - 1] = float(cell_means(test_means, _classify_correct(
            project_out_subspace(z_unshifted, qr), support_rows, support_labels, w_sup, held_rows, held_labels
        )).mean())
        k_sweep_acc_bot[k - 1] = float(cell_means(test_means, _classify_correct(
            project_out_subspace(z_unshifted, vb), support_rows, support_labels, w_sup, held_rows, held_labels
        )).mean())

        if pooled_decomp.var_phase > 1e-15:
            k_sweep_phase_removed[k - 1] = float(
                np.trace(vk.T @ pooled_decomp.sigma_phase @ vk) / pooled_decomp.var_phase
            )
        if pooled_decomp.var_inv > 1e-15:
            k_sweep_inv_collateral[k - 1] = float(
                np.trace(vk.T @ pooled_decomp.sigma_inv @ vk) / pooled_decomp.var_inv
            )

    # 6. Pooled held-out Fisher (both Tr(S_B)/Tr(S_T) and scale-invariant Tr(S_T^+ S_B)).
    fisher_targets = {
        "unshifted": z_unshifted[held_rows],
        "shift_inv": z_bar[held_rows],
        "phase_resid": z_phase_resid_0[held_rows],
        "proj_phase_auto": z_by_int[InterventionName.PROJ_PHASE_AUTO][held_rows],
        "whiten_total": z_by_int[InterventionName.WHITEN_TOTAL][held_rows],
        "wiener_phase": z_by_int[InterventionName.WIENER_PHASE][held_rows],
        "phase_amp": z_phase_amp[held_rows],
        "mean_and_amp": z_mean_and_amp[held_rows],
    }
    pooled_fisher: dict[str, float] = {}
    pooled_pillai: dict[str, float] = {}
    for fname, zf in fisher_targets.items():
        fr = compute_fisher_ratio(zf, held_labels, w_held_bal)
        pooled_fisher[fname] = fr.fisher_ratio
        pooled_pillai[fname] = fr.pillai_trace

    # 7. Per-person geometric diagnostics (for subject W/T/L counts & cluster bootstrap CIs).
    per_person: dict[str, Float] = {
        k: np.zeros(n_held_people, dtype=np.float64) for k in GEOM_PERSON_KEYS
    }
    max_decomp_err = pooled_decomp.decomp_max_abs_err
    for p_idx in range(n_held_people):
        w_p = test_means[p_idx * ACTIVITIES : (p_idx + 1) * ACTIVITIES].mean(axis=0)
        mask_p = w_p > 0.0
        w_sub = w_p[mask_p]
        sub_rows = held_rows[mask_p]
        sub_labels = held_labels[mask_p]

        dec_p = compute_phase_covariance_decomposition(z_shifts[sub_rows], weights=w_sub)
        max_decomp_err = max(max_decomp_err, dec_p.decomp_max_abs_err)
        per_person["phase_var_frac"][p_idx] = dec_p.phase_var_frac
        per_person["inv_var_frac"][p_idx] = dec_p.inv_var_frac
        per_person["var_total"][p_idx] = dec_p.var_total
        per_person["var_phase"][p_idx] = dec_p.var_phase
        per_person["var_inv"][p_idx] = dec_p.var_inv
        per_person["eff_rank_total"][p_idx] = dec_p.eff_rank_total
        per_person["eff_rank_phase"][p_idx] = dec_p.eff_rank_phase
        per_person["eff_rank_inv"][p_idx] = dec_p.eff_rank_inv
        per_person["eff_rank_total_norm"][p_idx] = dec_p.eff_rank_total_norm
        per_person["eff_rank_phase_norm"][p_idx] = dec_p.eff_rank_phase_norm
        per_person["eff_rank_inv_norm"][p_idx] = dec_p.eff_rank_inv_norm
        per_person["phase_weighted_rank"][p_idx] = dec_p.phase_weighted_rank
        per_person["phase_weighted_rank_norm"][p_idx] = dec_p.phase_weighted_rank_norm

        fr_u = compute_fisher_ratio(z_unshifted[sub_rows], sub_labels, w_sub)
        fr_i = compute_fisher_ratio(z_bar[sub_rows], sub_labels, w_sub)
        fr_r = compute_fisher_ratio(z_phase_resid_0[sub_rows], sub_labels, w_sub)
        fr_p = compute_fisher_ratio(z_by_int[InterventionName.PROJ_PHASE_AUTO][sub_rows], sub_labels, w_sub)
        fr_w = compute_fisher_ratio(z_by_int[InterventionName.WHITEN_TOTAL][sub_rows], sub_labels, w_sub)
        fr_a = compute_fisher_ratio(z_phase_amp[sub_rows], sub_labels, w_sub)

        per_person["fisher_unshifted"][p_idx] = fr_u.fisher_ratio
        per_person["fisher_inv"][p_idx] = fr_i.fisher_ratio
        per_person["fisher_phase_resid"][p_idx] = fr_r.fisher_ratio
        per_person["fisher_proj_auto"][p_idx] = fr_p.fisher_ratio
        per_person["fisher_whiten"][p_idx] = fr_w.fisher_ratio
        per_person["fisher_phase_amp"][p_idx] = fr_a.fisher_ratio

        per_person["pillai_unshifted"][p_idx] = fr_u.pillai_trace
        per_person["pillai_inv"][p_idx] = fr_i.pillai_trace
        per_person["pillai_proj_auto"][p_idx] = fr_p.pillai_trace
        per_person["pillai_whiten"][p_idx] = fr_w.pillai_trace

    # 8. Optional seam-free non-circular crop control for `cnn1d_6`.
    cnn_crop_out: dict[str, Any] | None = None
    if z_cnn_crops is not None:
        crop_ops = fit_train_operators(
            z_cnn_crops[fit_rows],
            auto_threshold=cfg.auto_phase_var_threshold,
            min_residual_dims=cfg.auto_min_residual_dims,
        )
        crop_decomp = compute_phase_covariance_decomposition(z_cnn_crops[held_rows], weights=w_held_bal)
        max_decomp_err = max(max_decomp_err, crop_decomp.decomp_max_abs_err)
        z_crop_proj = project_out_subspace(z_unshifted, crop_ops.eigvecs_phase[:, : crop_ops.k_auto])
        z_crop_avg = z_cnn_crops.mean(axis=1)
        crop_correct: dict[tuple[str, ProbeName], Float] = {}
        for c_idx, (cname, zc) in enumerate((
            ("crop_proj_phase_auto", z_crop_proj),
            ("crop_shift_avg", z_crop_avg),
        )):
            p_out = evaluate_frozen_probes(
                zc, support_rows, support_labels, w_sup, held_rows, held_labels,
                probe_seed=probe_seed + 500 + c_idx * 7, cfg=exp084_cfg,
            )
            for p_name, c_vec in p_out.items():
                crop_correct[(cname, p_name)] = c_vec
        cnn_crop_out = {
            "k_auto": crop_ops.k_auto,
            "phase_var_frac": crop_decomp.phase_var_frac,
            "eff_rank_total": crop_decomp.eff_rank_total,
            "eff_rank_phase": crop_decomp.eff_rank_phase,
            "eff_rank_phase_norm": crop_decomp.eff_rank_phase_norm,
            "correct": crop_correct,
        }

    return {
        "correct": correct_by_int_probe,
        "k_auto": k_auto,
        "train_phase_var_frac": ops.train_phase_var_frac,
        "pooled_decomp": {
            "var_total": pooled_decomp.var_total,
            "var_phase": pooled_decomp.var_phase,
            "var_inv": pooled_decomp.var_inv,
            "var_unshifted": pooled_decomp.var_unshifted,
            "phase_var_frac": pooled_decomp.phase_var_frac,
            "inv_var_frac": pooled_decomp.inv_var_frac,
            "eff_rank_total": pooled_decomp.eff_rank_total,
            "eff_rank_phase": pooled_decomp.eff_rank_phase,
            "eff_rank_inv": pooled_decomp.eff_rank_inv,
            "eff_rank_total_norm": pooled_decomp.eff_rank_total_norm,
            "eff_rank_phase_norm": pooled_decomp.eff_rank_phase_norm,
            "eff_rank_inv_norm": pooled_decomp.eff_rank_inv_norm,
            "phase_weighted_rank": pooled_decomp.phase_weighted_rank,
            "phase_weighted_rank_norm": pooled_decomp.phase_weighted_rank_norm,
        },
        "pooled_fisher": pooled_fisher,
        "pooled_pillai": pooled_pillai,
        "per_person": per_person,
        "k_sweep": {
            "acc_phase": k_sweep_acc_phase,
            "acc_total": k_sweep_acc_total,
            "acc_rand": k_sweep_acc_rand,
            "acc_bot": k_sweep_acc_bot,
            "phase_removed": k_sweep_phase_removed,
            "inv_collateral": k_sweep_inv_collateral,
        },
        "cnn_crop": cnn_crop_out,
        "max_decomp_err": float(max_decomp_err),
    }


GEOM_PERSON_KEYS: tuple[str, ...] = (
    "phase_var_frac",
    "inv_var_frac",
    "var_total",
    "var_phase",
    "var_inv",
    "eff_rank_total",
    "eff_rank_phase",
    "eff_rank_inv",
    "eff_rank_total_norm",
    "eff_rank_phase_norm",
    "eff_rank_inv_norm",
    "phase_weighted_rank",
    "phase_weighted_rank_norm",
    "fisher_unshifted",
    "fisher_inv",
    "fisher_phase_resid",
    "fisher_proj_auto",
    "fisher_whiten",
    "fisher_phase_amp",
    "pillai_unshifted",
    "pillai_inv",
    "pillai_proj_auto",
    "pillai_whiten",
)

POOLED_DECOMP_KEYS: tuple[str, ...] = (
    "var_total",
    "var_phase",
    "var_inv",
    "var_unshifted",
    "phase_var_frac",
    "inv_var_frac",
    "eff_rank_total",
    "eff_rank_phase",
    "eff_rank_inv",
    "eff_rank_total_norm",
    "eff_rank_phase_norm",
    "eff_rank_inv_norm",
    "phase_weighted_rank",
    "phase_weighted_rank_norm",
)

POOLED_FISHER_KEYS: tuple[str, ...] = (
    "unshifted",
    "shift_inv",
    "phase_resid",
    "proj_phase_auto",
    "whiten_total",
    "wiener_phase",
    "phase_amp",
    "mean_and_amp",
)

KSWEEP_KEYS: tuple[str, ...] = (
    "acc_phase",
    "acc_total",
    "acc_rand",
    "acc_bot",
    "phase_removed",
    "inv_collateral",
)


def _arch_dim(arch: ArchName) -> int:
    return 16 if arch is ArchName.MLP_16 else 6


def run_uci_har(
    train: Windows,
    test: Windows,
    cfg: Exp086Config,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full EXP-086 geometry + causal intervention matrix on UCI HAR (9 held-out people)."""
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
    n_seeds = len(cfg.seeds)
    n_folds = len(cfg.uci_folds)
    n_held = len(test.label)
    exp084_cfg = cfg.to_exp084_config()

    correct: dict[tuple[ArchName, ObjectiveName, InterventionName, ProbeName], Float] = {
        (a, o, it, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for it in ALL_INTERVENTIONS for p in ALL_PROBES
    }
    baseline_correct: dict[tuple[str, ProbeName], Float] = {
        (b, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for b in ("simple_6", "summary_15") for p in ALL_PROBES
    }
    cnn_crop_correct: dict[tuple[ObjectiveName, str, ProbeName], Float] = {
        (o, c, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for o in ALL_OBJECTIVES for c in CNN_CROP_INTERVENTIONS for p in ALL_PROBES
    }
    cnn_crop_geom: dict[tuple[ObjectiveName, str], Float] = {
        (o, k): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for o in ALL_OBJECTIVES for k in ("k_auto", "phase_var_frac", "eff_rank_total", "eff_rank_phase", "eff_rank_phase_norm")
    }
    cnn_s128_records: dict[ObjectiveName, list[dict[str, float]]] = {o: [] for o in ALL_OBJECTIVES}

    pretext_r2: dict[tuple[ArchName, ObjectiveName], Float] = {
        (a, o): np.zeros((n_seeds, n_folds, 9), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    geom_person: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, n_folds, 9), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in GEOM_PERSON_KEYS
    }
    pooled_decomp_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in POOLED_DECOMP_KEYS
    }
    pooled_fisher_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in POOLED_FISHER_KEYS
    }
    pooled_pillai_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in POOLED_FISHER_KEYS
    }
    k_auto_store: dict[tuple[ArchName, ObjectiveName], Int] = {
        (a, o): np.zeros((n_seeds, n_folds), dtype=np.int64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    train_phase_frac_store: dict[tuple[ArchName, ObjectiveName], Float] = {
        (a, o): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    k_sweep_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, n_folds, _arch_dim(a) - 1), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in KSWEEP_KEYS
    }

    split_audits: list[dict[str, Any]] = []
    max_decomp_err = 0.0

    for f_idx, fold in enumerate(cfg.uci_folds):
        fit_rows, support_rows = roles(train.person, fold)
        n_rep_p, n_sup_p, n_held_p = assert_disjoint_people(
            train.person[fit_rows],
            train.person[support_rows],
            test.person,
            expected_rep=18,
            expected_support=3,
            expected_held=9,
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

        targets = {
            ObjectiveName.A_SYNC: y_std[fit_rows],
            ObjectiveName.B_SHIFT_AVG: shift_average_targets(y_std[fit_rows]),
        }
        exp076_b = assignments(y_std[fit_rows], train.person[fit_rows], train.label[fit_rows])["B"]
        if not np.array_equal(targets[ObjectiveName.B_SHIFT_AVG], exp076_b):
            raise ValueError("B_shift_avg target differs from EXP-076 assignments()['B']")

        linear_cache: dict[ObjectiveName, tuple[Projection, Float, Float, Float, Float]] = {}
        for obj in ALL_OBJECTIVES:
            proj, z_all, y_pred_held = fit_linear_encoder(x_std, targets[obj], fit_rows, held_rows, width=6)
            z_sh, z_in_avg = encode_all_shifts(
                ArchName.LINEAR_6, proj, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit,
                x_raw_std=x_raw_std, batch_size=cfg.encode_batch_size,
            )
            if not np.allclose(z_sh[:, 0, :], z_all, atol=1e-10):
                raise ValueError("linear_6 shift=0 does not match unshifted z_all")
            if not np.allclose(z_sh.mean(axis=1), z_in_avg, atol=1e-9):
                raise ValueError("linear_6 embed_shift_avg does not equal input_shift_avg")
            linear_cache[obj] = (proj, z_all, y_pred_held, z_sh, z_in_avg)

        for s_idx, seed in enumerate(cfg.seeds):
            for b_name, b_feat, b_off in (("simple_6", s_std, 10000), ("summary_15", sum15_std, 15000)):
                b_probes = evaluate_frozen_probes(
                    b_feat, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                    probe_seed=seed + b_off + f_idx, cfg=exp084_cfg,
                )
                for p_name, c_vec in b_probes.items():
                    baseline_correct[(b_name, p_name)][s_idx, f_idx] = c_vec

            for arch in ALL_ARCHS:
                for obj in ALL_OBJECTIVES:
                    z_crops: Float | None = None
                    if arch is ArchName.LINEAR_6:
                        _, z_all, y_pred_held, z_shifts, z_in_avg = linear_cache[obj]
                    elif arch is ArchName.CNN1D_6:
                        model, z_all, y_pred_held = fit_neural_encoder(
                            arch, x_raw_std, targets[obj], fit_rows, held_rows,
                            seed=seed + 100 * f_idx,
                            epochs=cfg.cnn_epochs_uci,
                            batch_size=cfg.batch_size_uci,
                            cfg=cfg,
                        )
                        z_shifts, z_in_avg = encode_all_shifts(
                            arch, model, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit,
                            x_raw_std=x_raw_std, batch_size=cfg.encode_batch_size,
                        )
                        z_crops = encode_cnn_noncircular_crops(model, x_raw_std, batch_size=cfg.encode_batch_size)
                        s128 = audit_cnn_s16_vs_s128(
                            model, x_raw_std[held_rows], w_held_bal,
                            max_windows=cfg.cnn_s128_max_windows, batch_size=cfg.encode_batch_size,
                        )
                        max_decomp_err = max(max_decomp_err, s128["max_decomp_err"])
                        cnn_s128_records[obj].append(s128)
                    else:
                        model, z_all, y_pred_held = fit_neural_encoder(
                            arch, x_std, targets[obj], fit_rows, held_rows,
                            seed=seed + 100 * f_idx,
                            epochs=cfg.mlp_epochs_uci,
                            batch_size=cfg.batch_size_uci,
                            cfg=cfg,
                        )
                        z_shifts, z_in_avg = encode_all_shifts(
                            arch, model, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit,
                            x_raw_std=x_raw_std, batch_size=cfg.encode_batch_size,
                        )

                    if not np.allclose(z_shifts[:, 0, :], z_all, atol=1e-5):
                        raise ValueError(f"{arch.value} shift=0 mismatch vs unshifted z_all")

                    parts = total_and_parts(y_std[held_rows], y_pred_held, test_means)
                    pretext_r2[(arch, obj)][s_idx, f_idx] = parts["explained"]

                    ev = evaluate_encoder_geometry_and_interventions(
                        z_shifts, z_in_avg, fit_rows, support_rows, train.label[support_rows],
                        w_sup, held_rows, test.label, test_means,
                        control_seed=seed + 50000 + 100 * f_idx + ALL_ARCHS.index(arch) * 10,
                        probe_seed=seed + 20000 + 100 * f_idx,
                        cfg=cfg,
                        exp084_cfg=exp084_cfg,
                        z_cnn_crops=z_crops,
                    )
                    max_decomp_err = max(max_decomp_err, ev["max_decomp_err"])
                    k_auto_store[(arch, obj)][s_idx, f_idx] = ev["k_auto"]
                    train_phase_frac_store[(arch, obj)][s_idx, f_idx] = ev["train_phase_var_frac"]
                    for (it, p_name), c_vec in ev["correct"].items():
                        correct[(arch, obj, it, p_name)][s_idx, f_idx] = c_vec
                    for k in GEOM_PERSON_KEYS:
                        geom_person[(arch, obj, k)][s_idx, f_idx] = ev["per_person"][k]
                    for k in POOLED_DECOMP_KEYS:
                        pooled_decomp_store[(arch, obj, k)][s_idx, f_idx] = ev["pooled_decomp"][k]
                    for k in POOLED_FISHER_KEYS:
                        pooled_fisher_store[(arch, obj, k)][s_idx, f_idx] = ev["pooled_fisher"][k]
                        pooled_pillai_store[(arch, obj, k)][s_idx, f_idx] = ev["pooled_pillai"][k]
                    for k in KSWEEP_KEYS:
                        k_sweep_store[(arch, obj, k)][s_idx, f_idx] = ev["k_sweep"][k]

                    if ev["cnn_crop"] is not None:
                        cc = ev["cnn_crop"]
                        for gk in ("k_auto", "phase_var_frac", "eff_rank_total", "eff_rank_phase", "eff_rank_phase_norm"):
                            cnn_crop_geom[(obj, gk)][s_idx, f_idx] = float(cc[gk])
                        for (cname, p_name), c_vec in cc["correct"].items():
                            cnn_crop_correct[(obj, cname, p_name)][s_idx, f_idx] = c_vec

    # Aggregate UCI HAR metrics and paired contrasts.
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
        for p in ALL_PROBES:
            ac = acc_cube(baseline_correct[(b_name, p)])
            baselines_out[b_name][p.value] = {
                "accuracy": float(ac.mean()),
                "accuracy_pct": float(ac.mean() * 100.0),
                "seed_accuracies": [float(v) for v in ac.mean(axis=(1, 2))],
                "seed_std": float(ac.mean(axis=(1, 2)).std(ddof=0)),
            }

    arch_results: dict[str, Any] = {}
    for arch in ALL_ARCHS:
        d = _arch_dim(arch)
        acc_map: dict[tuple[ObjectiveName, InterventionName, ProbeName], Float] = {
            (o, it, p): acc_cube(correct[(arch, o, it, p)])
            for o in ALL_OBJECTIVES for it in ALL_INTERVENTIONS for p in ALL_PROBES
        }
        obj_out: dict[str, Any] = {}
        for obj in ALL_OBJECTIVES:
            k_arr = k_auto_store[(arch, obj)]
            obj_out[obj.value] = {
                "gyro_r2": float(pretext_r2[(arch, obj)].mean()),
                "gyro_r2_pct": float(pretext_r2[(arch, obj)].mean() * 100.0),
                "train_phase_var_frac": float(train_phase_frac_store[(arch, obj)].mean()),
                "k_auto": {"mean": float(k_arr.mean()), "min": int(k_arr.min()), "max": int(k_arr.max())},
                "pooled_geometry": {
                    k: float(pooled_decomp_store[(arch, obj, k)].mean()) for k in POOLED_DECOMP_KEYS
                },
                "pooled_fisher": {
                    k: float(pooled_fisher_store[(arch, obj, k)].mean()) for k in POOLED_FISHER_KEYS
                },
                "pooled_pillai": {
                    k: float(pooled_pillai_store[(arch, obj, k)].mean()) for k in POOLED_FISHER_KEYS
                },
                "per_person_geometry_mean": {
                    k: float(geom_person[(arch, obj, k)].mean()) for k in GEOM_PERSON_KEYS
                },
                "interventions": {
                    it.value: {
                        p.value: {
                            "accuracy": float(acc_map[(obj, it, p)].mean()),
                            "accuracy_pct": float(acc_map[(obj, it, p)].mean() * 100.0),
                            "seed_accuracies": [float(v) for v in acc_map[(obj, it, p)].mean(axis=(1, 2))],
                            "seed_std": float(acc_map[(obj, it, p)].mean(axis=(1, 2)).std(ddof=0)),
                        }
                        for p in ALL_PROBES
                    }
                    for it in ALL_INTERVENTIONS
                },
                "k_sweep": {
                    "k_values": list(range(1, d)),
                    **{
                        k: [float(v) for v in k_sweep_store[(arch, obj, k)].mean(axis=(0, 1))]
                        for k in KSWEEP_KEYS
                    },
                },
            }

        raw_gap_by_probe: dict[str, Any] = {}
        for p in ALL_PROBES:
            rg = acc_map[(ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)] - acc_map[(ObjectiveName.A_SYNC, InterventionName.RAW, p)]
            rf = correct[(arch, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)] - correct[(arch, ObjectiveName.A_SYNC, InterventionName.RAW, p)]
            raw_gap_by_probe[p.value] = _uci_contrast(rg, draws, rf, test_means)

        raw_lin_gap_mean = float(raw_gap_by_probe[ProbeName.LINEAR.value]["mean"])

        repairs_out: dict[str, Any] = {}
        for it in REPAIR_INTERVENTIONS:
            by_probe: dict[str, Any] = {}
            for p in ALL_PROBES:
                a_gain = acc_map[(ObjectiveName.A_SYNC, it, p)] - acc_map[(ObjectiveName.A_SYNC, InterventionName.RAW, p)]
                b_gain = acc_map[(ObjectiveName.B_SHIFT_AVG, it, p)] - acc_map[(ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)]
                resid_gap = acc_map[(ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)] - acc_map[(ObjectiveName.A_SYNC, it, p)]
                flips_a = correct[(arch, ObjectiveName.A_SYNC, it, p)] - correct[(arch, ObjectiveName.A_SYNC, InterventionName.RAW, p)]
                flips_b = correct[(arch, ObjectiveName.B_SHIFT_AVG, it, p)] - correct[(arch, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)]
                a_gain_c = _uci_contrast(a_gain, draws, flips_a, test_means)
                denom = float(raw_gap_by_probe[p.value]["mean"])
                a_gain_c["gap_recovery_frac"] = float(a_gain_c["mean"] / denom) if abs(denom) > 1e-12 else 0.0
                by_probe[p.value] = {
                    "A_gain_vs_raw": a_gain_c,
                    "B_gain_vs_raw": _uci_contrast(b_gain, draws, flips_b, test_means),
                    "did_A_minus_B_gain": _uci_contrast(a_gain - b_gain, draws),
                    "residual_B_raw_minus_A_repaired": _uci_contrast(resid_gap, draws),
                }
            repairs_out[it.value] = by_probe

        proj_vs_controls = {}
        for tag, ctrl_it in (
            ("vs_random", InterventionName.PROJ_RANDOM_AUTO),
            ("vs_total", InterventionName.PROJ_TOTAL_AUTO),
            ("vs_bottom", InterventionName.PROJ_BOTTOM_AUTO),
        ):
            proj_vs_controls[tag] = _uci_contrast(
                acc_map[(ObjectiveName.A_SYNC, InterventionName.PROJ_PHASE_AUTO, ProbeName.LINEAR)]
                - acc_map[(ObjectiveName.A_SYNC, ctrl_it, ProbeName.LINEAR)],
                draws,
                correct[(arch, ObjectiveName.A_SYNC, InterventionName.PROJ_PHASE_AUTO, ProbeName.LINEAR)]
                - correct[(arch, ObjectiveName.A_SYNC, ctrl_it, ProbeName.LINEAR)],
                test_means,
            )

        geom_contrasts = {
            "phase_var_frac_A_minus_B": _uci_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "phase_var_frac")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "phase_var_frac")],
                draws,
            ),
            "eff_rank_phase_A_minus_B": _uci_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "eff_rank_phase")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase")],
                draws,
            ),
            "eff_rank_phase_norm_A_minus_B": _uci_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "eff_rank_phase_norm")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase_norm")],
                draws,
            ),
            "phase_weighted_rank_A_minus_B": _uci_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "phase_weighted_rank")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")],
                draws,
            ),
            "A_fisher_inv_minus_unshifted": _uci_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "fisher_inv")]
                - geom_person[(arch, ObjectiveName.A_SYNC, "fisher_unshifted")],
                draws,
            ),
            "A_pillai_inv_minus_unshifted": _uci_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "pillai_inv")]
                - geom_person[(arch, ObjectiveName.A_SYNC, "pillai_unshifted")],
                draws,
            ),
            "A_fisher_proj_auto_minus_unshifted": _uci_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "fisher_proj_auto")]
                - geom_person[(arch, ObjectiveName.A_SYNC, "fisher_unshifted")],
                draws,
            ),
        }

        entry: dict[str, Any] = {
            "spec": asdict(describe_architecture(arch, exp084_cfg)),
            "objectives": obj_out,
            "pretext_A_minus_B_gyro_r2": _uci_contrast(
                pretext_r2[(arch, ObjectiveName.A_SYNC)] - pretext_r2[(arch, ObjectiveName.B_SHIFT_AVG)],
                draws,
            ),
            "raw_activity_B_minus_A": raw_gap_by_probe,
            "geometry_contrasts": geom_contrasts,
            "causal_repairs": repairs_out,
            "proj_phase_auto_controls": proj_vs_controls,
        }

        if arch is ArchName.CNN1D_6:
            cnn_controls: dict[str, Any] = {"s16_vs_s128": {}, "noncircular_crop": {"objectives": {}, "repairs": {}}}
            for obj in ALL_OBJECTIVES:
                recs = cnn_s128_records[obj]
                cnn_controls["s16_vs_s128"][obj.value] = {
                    k: float(np.mean([r[k] for r in recs]))
                    for k in ("phase_var_frac_s16", "phase_var_frac_s128", "abs_diff_phase_var_frac",
                              "eff_rank_phase_s16", "eff_rank_phase_s128", "abs_diff_eff_rank_phase",
                              "eff_rank_total_s16", "eff_rank_total_s128")
                }
                cnn_controls["noncircular_crop"]["objectives"][obj.value] = {
                    gk: float(cnn_crop_geom[(obj, gk)].mean())
                    for gk in ("k_auto", "phase_var_frac", "eff_rank_total", "eff_rank_phase", "eff_rank_phase_norm")
                }
            for cname in CNN_CROP_INTERVENTIONS:
                cnn_controls["noncircular_crop"]["repairs"][cname] = {}
                for p in ALL_PROBES:
                    ac_a = acc_cube(cnn_crop_correct[(ObjectiveName.A_SYNC, cname, p)])
                    ac_b = acc_cube(cnn_crop_correct[(ObjectiveName.B_SHIFT_AVG, cname, p)])
                    a_gain = ac_a - acc_map[(ObjectiveName.A_SYNC, InterventionName.RAW, p)]
                    b_gain = ac_b - acc_map[(ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)]
                    fa = cnn_crop_correct[(ObjectiveName.A_SYNC, cname, p)] - correct[(arch, ObjectiveName.A_SYNC, InterventionName.RAW, p)]
                    fb = cnn_crop_correct[(ObjectiveName.B_SHIFT_AVG, cname, p)] - correct[(arch, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)]
                    ag = _uci_contrast(a_gain, draws, fa, test_means)
                    ag["gap_recovery_frac"] = float(ag["mean"] / raw_lin_gap_mean) if (p is ProbeName.LINEAR and abs(raw_lin_gap_mean) > 1e-12) else None
                    cnn_controls["noncircular_crop"]["repairs"][cname][p.value] = {
                        "A_accuracy_pct": float(ac_a.mean() * 100.0),
                        "B_accuracy_pct": float(ac_b.mean() * 100.0),
                        "A_gain_vs_raw": ag,
                        "B_gain_vs_raw": _uci_contrast(b_gain, draws, fb, test_means),
                        "did_A_minus_B_gain": _uci_contrast(a_gain - b_gain, draws),
                    }
            entry["cnn_seam_controls"] = cnn_controls

        arch_results[arch.value] = entry

    # Widening d=6 -> d=16 geometry & linear-accuracy decomposition (mlp_16 minus mlp_6).
    acc_lin_a6 = acc_cube(correct[(ArchName.MLP_6, ObjectiveName.A_SYNC, InterventionName.RAW, ProbeName.LINEAR)])
    acc_lin_a16 = acc_cube(correct[(ArchName.MLP_16, ObjectiveName.A_SYNC, InterventionName.RAW, ProbeName.LINEAR)])
    acc_lin_b6 = acc_cube(correct[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, ProbeName.LINEAR)])
    acc_lin_b16 = acc_cube(correct[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, ProbeName.LINEAR)])

    d16_expansion = {
        "A_raw_linear_acc_mlp16_minus_mlp6": _uci_contrast(acc_lin_a16 - acc_lin_a6, draws),
        "B_raw_linear_acc_mlp16_minus_mlp6": _uci_contrast(acc_lin_b16 - acc_lin_b6, draws),
        "gap_B_minus_A_mlp16_minus_mlp6": _uci_contrast((acc_lin_b16 - acc_lin_a16) - (acc_lin_b6 - acc_lin_a6), draws),
        "A_eff_rank_phase_mlp16_minus_mlp6": _uci_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "eff_rank_phase")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "eff_rank_phase")],
            draws,
        ),
        "B_eff_rank_phase_mlp16_minus_mlp6": _uci_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase")],
            draws,
        ),
        "A_eff_rank_inv_mlp16_minus_mlp6": _uci_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "eff_rank_inv")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "eff_rank_inv")],
            draws,
        ),
        "B_eff_rank_inv_mlp16_minus_mlp6": _uci_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "eff_rank_inv")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "eff_rank_inv")],
            draws,
        ),
        "A_phase_weighted_rank_mlp16_minus_mlp6": _uci_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "phase_weighted_rank")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "phase_weighted_rank")],
            draws,
        ),
        "B_phase_weighted_rank_mlp16_minus_mlp6": _uci_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")],
            draws,
        ),
        "did_phase_weighted_rank_A_minus_B": _uci_contrast(
            (
                geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "phase_weighted_rank")]
                - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "phase_weighted_rank")]
            )
            - (
                geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")]
                - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")]
            ),
            draws,
        ),
    }

    lin = arch_results[ArchName.LINEAR_6.value]
    if not is_synthetic and cfg.uci_folds == (0, 1, 2, 3, 4, 5, 6):
        measured = {
            "A_acc": lin["objectives"]["A_sync"]["interventions"]["raw"]["linear_probe"]["accuracy"],
            "B_acc": lin["objectives"]["B_shift_avg"]["interventions"]["raw"]["linear_probe"]["accuracy"],
            "B_minus_A_acc": lin["raw_activity_B_minus_A"]["linear_probe"]["mean"],
            "A_explained": lin["objectives"]["A_sync"]["gyro_r2"],
            "B_explained": lin["objectives"]["B_shift_avg"]["gyro_r2"],
            "A_q_acc": lin["objectives"]["A_sync"]["interventions"]["raw"]["quadratic_probe"]["accuracy"],
            "B_q_acc": lin["objectives"]["B_shift_avg"]["interventions"]["raw"]["quadratic_probe"]["accuracy"],
        }
        max_err = max(abs(measured[k] - EXP076_ANCHOR[k]) for k in EXP076_ANCHOR)
        anchor_check = {
            "mode": "exact_exp076_exp077_7fold",
            "passed": bool(max_err <= 1e-6 and lin["raw_activity_B_minus_A"]["linear_probe"]["subjects"]["wins"] == 9),
            "max_abs_err": float(max_err),
            "measured": measured,
            "reference": EXP076_ANCHOR,
        }
    else:
        anchor_check = {
            "mode": "synthetic_or_subset",
            "passed": bool(lin["pretext_A_minus_B_gyro_r2"]["mean"] > 0.0),
            "max_abs_err": None,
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
        "d16_phase_expansion": d16_expansion,
        "split_audits": split_audits,
    }


def run_motionsense(
    archive: motion_sense.Archive,
    cfg: Exp086Config,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full EXP-086 geometry + causal intervention matrix on MotionSense (24 people)."""
    archive.validate()
    groups = np.random.default_rng(7800).permutation(np.arange(1, motion_sense.N + 1)).reshape(8, 3)
    n_seeds = len(cfg.seeds)
    n_inner = cfg.ms_inner_folds_per_group
    if not 1 <= n_inner <= FOLDS:
        raise ValueError(f"ms_inner_folds_per_group must be in 1..{FOLDS}, got {n_inner}")
    exp084_cfg = cfg.to_exp084_config()

    acc_store: dict[tuple[ArchName, ObjectiveName, InterventionName, ProbeName], Float] = {
        (a, o, it, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for it in ALL_INTERVENTIONS for p in ALL_PROBES
    }
    baseline_acc: dict[tuple[str, ProbeName], Float] = {
        (b, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for b in ("simple_6", "summary_15") for p in ALL_PROBES
    }
    cnn_crop_acc: dict[tuple[ObjectiveName, str, ProbeName], Float] = {
        (o, c, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for o in ALL_OBJECTIVES for c in CNN_CROP_INTERVENTIONS for p in ALL_PROBES
    }
    cnn_crop_rescues: dict[tuple[ObjectiveName, str, ProbeName], Float] = {
        (o, c, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for o in ALL_OBJECTIVES for c in CNN_CROP_INTERVENTIONS for p in ALL_PROBES
    }
    cnn_crop_damage: dict[tuple[ObjectiveName, str, ProbeName], Float] = {
        (o, c, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for o in ALL_OBJECTIVES for c in CNN_CROP_INTERVENTIONS for p in ALL_PROBES
    }
    cnn_crop_counts: dict[tuple[ObjectiveName, str, ProbeName], list[int]] = {
        (o, c, p): [0, 0]
        for o in ALL_OBJECTIVES for c in CNN_CROP_INTERVENTIONS for p in ALL_PROBES
    }
    cnn_crop_geom: dict[tuple[ObjectiveName, str], Float] = {
        (o, k): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for o in ALL_OBJECTIVES for k in ("k_auto", "phase_var_frac", "eff_rank_total", "eff_rank_phase", "eff_rank_phase_norm")
    }
    cnn_s128_records: dict[ObjectiveName, list[dict[str, float]]] = {o: [] for o in ALL_OBJECTIVES}

    pretext_r2: dict[tuple[ArchName, ObjectiveName], Float] = {
        (a, o): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    geom_person: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in GEOM_PERSON_KEYS
    }
    pooled_decomp_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in POOLED_DECOMP_KEYS
    }
    pooled_fisher_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in POOLED_FISHER_KEYS
    }
    pooled_pillai_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in POOLED_FISHER_KEYS
    }
    k_auto_store: dict[tuple[ArchName, ObjectiveName], Int] = {
        (a, o): np.zeros((n_seeds, 8, n_inner), dtype=np.int64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    train_phase_frac_store: dict[tuple[ArchName, ObjectiveName], Float] = {
        (a, o): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    k_sweep_store: dict[tuple[ArchName, ObjectiveName, str], Float] = {
        (a, o, k): np.zeros((n_seeds, 8, n_inner, _arch_dim(a) - 1), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for k in KSWEEP_KEYS
    }

    rescues_raw_ba = {(a, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64) for a in ALL_ARCHS for p in ALL_PROBES}
    damage_raw_ba = {(a, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64) for a in ALL_ARCHS for p in ALL_PROBES}
    counts_raw_ba = {(a, p): [0, 0] for a in ALL_ARCHS for p in ALL_PROBES}

    rescues_rep: dict[tuple[ArchName, ObjectiveName, InterventionName, ProbeName], Float] = {
        (a, o, it, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for it in REPAIR_INTERVENTIONS for p in ALL_PROBES
    }
    damage_rep: dict[tuple[ArchName, ObjectiveName, InterventionName, ProbeName], Float] = {
        (a, o, it, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for it in REPAIR_INTERVENTIONS for p in ALL_PROBES
    }
    counts_rep: dict[tuple[ArchName, ObjectiveName, InterventionName, ProbeName], list[int]] = {
        (a, o, it, p): [0, 0]
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for it in REPAIR_INTERVENTIONS for p in ALL_PROBES
    }

    ctrl_tags = (
        ("vs_random", InterventionName.PROJ_RANDOM_AUTO),
        ("vs_total", InterventionName.PROJ_TOTAL_AUTO),
        ("vs_bottom", InterventionName.PROJ_BOTTOM_AUTO),
    )
    rescues_ctrl = {(a, t): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64) for a in ALL_ARCHS for t, _ in ctrl_tags}
    damage_ctrl = {(a, t): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64) for a in ALL_ARCHS for t, _ in ctrl_tags}
    counts_ctrl = {(a, t): [0, 0] for a in ALL_ARCHS for t, _ in ctrl_tags}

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
                train.person[fit_rows],
                train.person[support_rows],
                test.person,
                expected_rep=18,
                expected_support=3,
                expected_held=3,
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

            targets = {
                ObjectiveName.A_SYNC: y_std[fit_rows],
                ObjectiveName.B_SHIFT_AVG: shift_average_targets(y_std[fit_rows]),
            }

            linear_cache: dict[ObjectiveName, tuple[Projection, Float, Float, Float, Float]] = {}
            for obj in ALL_OBJECTIVES:
                proj, z_all, y_pred_held = fit_linear_encoder(x_std, targets[obj], fit_rows, held_rows, width=6)
                z_sh, z_in_avg = encode_all_shifts(
                    ArchName.LINEAR_6, proj, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit,
                    x_raw_std=x_raw_std, batch_size=cfg.encode_batch_size,
                )
                linear_cache[obj] = (proj, z_all, y_pred_held, z_sh, z_in_avg)

            for s_idx, seed in enumerate(cfg.seeds):
                base_seed = seed + 1000 * g_idx + 100 * k_idx
                for b_name, b_feat, b_off in (("simple_6", s_std, 10000), ("summary_15", sum15_std, 15000)):
                    b_probes = evaluate_frozen_probes(
                        b_feat, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=base_seed + b_off, cfg=exp084_cfg,
                    )
                    for p_name, c_vec in b_probes.items():
                        baseline_acc[(b_name, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, c_vec).mean(axis=1)

                for arch in ALL_ARCHS:
                    corr_by_obj: dict[ObjectiveName, dict[tuple[InterventionName, ProbeName], Float]] = {}
                    for obj in ALL_OBJECTIVES:
                        z_crops: Float | None = None
                        if arch is ArchName.LINEAR_6:
                            _, z_all, y_pred_held, z_shifts, z_in_avg = linear_cache[obj]
                        elif arch is ArchName.CNN1D_6:
                            model, z_all, y_pred_held = fit_neural_encoder(
                                arch, x_raw_std, targets[obj], fit_rows, held_rows,
                                seed=base_seed,
                                epochs=cfg.cnn_epochs_ms,
                                batch_size=cfg.batch_size_ms,
                                cfg=cfg,
                            )
                            z_shifts, z_in_avg = encode_all_shifts(
                                arch, model, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit,
                                x_raw_std=x_raw_std, batch_size=cfg.encode_batch_size,
                            )
                            z_crops = encode_cnn_noncircular_crops(model, x_raw_std, batch_size=cfg.encode_batch_size)
                            s128 = audit_cnn_s16_vs_s128(
                                model, x_raw_std[held_rows], w_held_bal,
                                max_windows=cfg.cnn_s128_max_windows, batch_size=cfg.encode_batch_size,
                            )
                            max_decomp_err = max(max_decomp_err, s128["max_decomp_err"])
                            cnn_s128_records[obj].append(s128)
                        else:
                            model, z_all, y_pred_held = fit_neural_encoder(
                                arch, x_std, targets[obj], fit_rows, held_rows,
                                seed=base_seed,
                                epochs=cfg.mlp_epochs_ms,
                                batch_size=cfg.batch_size_ms,
                                cfg=cfg,
                            )
                            z_shifts, z_in_avg = encode_all_shifts(
                                arch, model, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit,
                                x_raw_std=x_raw_std, batch_size=cfg.encode_batch_size,
                            )

                        if not np.allclose(z_shifts[:, 0, :], z_all, atol=1e-5):
                            raise ValueError(f"{arch.value} shift=0 mismatch on MotionSense")

                        parts = total_and_parts(y_std[held_rows], y_pred_held, test_means)
                        pretext_r2[(arch, obj)][s_idx, g_idx, k_idx] = parts["explained"]

                        ev = evaluate_encoder_geometry_and_interventions(
                            z_shifts, z_in_avg, fit_rows, support_rows, train.label[support_rows],
                            w_sup, held_rows, test.label, test_means,
                            control_seed=base_seed + 50000 + ALL_ARCHS.index(arch) * 10,
                            probe_seed=base_seed + 20000,
                            cfg=cfg,
                            exp084_cfg=exp084_cfg,
                            z_cnn_crops=z_crops,
                        )
                        max_decomp_err = max(max_decomp_err, ev["max_decomp_err"])
                        k_auto_store[(arch, obj)][s_idx, g_idx, k_idx] = ev["k_auto"]
                        train_phase_frac_store[(arch, obj)][s_idx, g_idx, k_idx] = ev["train_phase_var_frac"]
                        corr_by_obj[obj] = ev["correct"]

                        for (it, p_name), c_vec in ev["correct"].items():
                            acc_store[(arch, obj, it, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, c_vec).mean(axis=1)
                        for p_name in ALL_PROBES:
                            c_raw = ev["correct"][(InterventionName.RAW, p_name)]
                            for it in REPAIR_INTERVENTIONS:
                                flips = ev["correct"][(it, p_name)] - c_raw
                                rescues_rep[(arch, obj, it, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, flips == 1.0).mean(axis=1)
                                damage_rep[(arch, obj, it, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, flips == -1.0).mean(axis=1)
                                counts_rep[(arch, obj, it, p_name)][0] += int((flips > 0).sum())
                                counts_rep[(arch, obj, it, p_name)][1] += int((flips < 0).sum())

                        for k in GEOM_PERSON_KEYS:
                            geom_person[(arch, obj, k)][s_idx, g_idx, k_idx] = ev["per_person"][k]
                        for k in POOLED_DECOMP_KEYS:
                            pooled_decomp_store[(arch, obj, k)][s_idx, g_idx, k_idx] = ev["pooled_decomp"][k]
                        for k in POOLED_FISHER_KEYS:
                            pooled_fisher_store[(arch, obj, k)][s_idx, g_idx, k_idx] = ev["pooled_fisher"][k]
                            pooled_pillai_store[(arch, obj, k)][s_idx, g_idx, k_idx] = ev["pooled_pillai"][k]
                        for k in KSWEEP_KEYS:
                            k_sweep_store[(arch, obj, k)][s_idx, g_idx, k_idx] = ev["k_sweep"][k]

                        if ev["cnn_crop"] is not None:
                            cc = ev["cnn_crop"]
                            for gk in ("k_auto", "phase_var_frac", "eff_rank_total", "eff_rank_phase", "eff_rank_phase_norm"):
                                cnn_crop_geom[(obj, gk)][s_idx, g_idx, k_idx] = float(cc[gk])
                            for (cname, p_name), c_vec in cc["correct"].items():
                                cnn_crop_acc[(obj, cname, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, c_vec).mean(axis=1)
                                fl = c_vec - ev["correct"][(InterventionName.RAW, p_name)]
                                cnn_crop_rescues[(obj, cname, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, fl == 1.0).mean(axis=1)
                                cnn_crop_damage[(obj, cname, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, fl == -1.0).mean(axis=1)
                                cnn_crop_counts[(obj, cname, p_name)][0] += int((fl > 0).sum())
                                cnn_crop_counts[(obj, cname, p_name)][1] += int((fl < 0).sum())

                    for p_name in ALL_PROBES:
                        flips_ba = corr_by_obj[ObjectiveName.B_SHIFT_AVG][(InterventionName.RAW, p_name)] - corr_by_obj[ObjectiveName.A_SYNC][(InterventionName.RAW, p_name)]
                        rescues_raw_ba[(arch, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, flips_ba == 1.0).mean(axis=1)
                        damage_raw_ba[(arch, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, flips_ba == -1.0).mean(axis=1)
                        counts_raw_ba[(arch, p_name)][0] += int((flips_ba > 0).sum())
                        counts_raw_ba[(arch, p_name)][1] += int((flips_ba < 0).sum())

                    for tag, ctrl_it in ctrl_tags:
                        fl = (
                            corr_by_obj[ObjectiveName.A_SYNC][(InterventionName.PROJ_PHASE_AUTO, ProbeName.LINEAR)]
                            - corr_by_obj[ObjectiveName.A_SYNC][(ctrl_it, ProbeName.LINEAR)]
                        )
                        rescues_ctrl[(arch, tag)][s_idx, g_idx, k_idx] = cell_means(test_means, fl == 1.0).mean(axis=1)
                        damage_ctrl[(arch, tag)][s_idx, g_idx, k_idx] = cell_means(test_means, fl == -1.0).mean(axis=1)
                        counts_ctrl[(arch, tag)][0] += int((fl > 0).sum())
                        counts_ctrl[(arch, tag)][1] += int((fl < 0).sum())

    if sorted(seen_people) != list(range(1, motion_sense.N + 1)) or seen_windows != len(archive.data.person):
        raise ValueError("MotionSense held-out triples failed to partition all 24 people")

    draws = np.random.default_rng(7801).integers(0, 8, size=(cfg.bootstrap_draws, 8))

    baselines_out = {
        b_name: {
            p.value: {
                "accuracy": float(baseline_acc[(b_name, p)].mean()),
                "accuracy_pct": float(baseline_acc[(b_name, p)].mean() * 100.0),
                "seed_accuracies": [float(v) for v in baseline_acc[(b_name, p)].mean(axis=(1, 2, 3))],
                "seed_std": float(baseline_acc[(b_name, p)].mean(axis=(1, 2, 3)).std(ddof=0)),
            }
            for p in ALL_PROBES
        }
        for b_name in ("simple_6", "summary_15")
    }

    arch_results: dict[str, Any] = {}
    for arch in ALL_ARCHS:
        d = _arch_dim(arch)
        obj_out: dict[str, Any] = {}
        for obj in ALL_OBJECTIVES:
            k_arr = k_auto_store[(arch, obj)]
            obj_out[obj.value] = {
                "gyro_r2": float(pretext_r2[(arch, obj)].mean()),
                "gyro_r2_pct": float(pretext_r2[(arch, obj)].mean() * 100.0),
                "train_phase_var_frac": float(train_phase_frac_store[(arch, obj)].mean()),
                "k_auto": {"mean": float(k_arr.mean()), "min": int(k_arr.min()), "max": int(k_arr.max())},
                "pooled_geometry": {
                    k: float(pooled_decomp_store[(arch, obj, k)].mean()) for k in POOLED_DECOMP_KEYS
                },
                "pooled_fisher": {
                    k: float(pooled_fisher_store[(arch, obj, k)].mean()) for k in POOLED_FISHER_KEYS
                },
                "pooled_pillai": {
                    k: float(pooled_pillai_store[(arch, obj, k)].mean()) for k in POOLED_FISHER_KEYS
                },
                "per_person_geometry_mean": {
                    k: float(geom_person[(arch, obj, k)].mean()) for k in GEOM_PERSON_KEYS
                },
                "interventions": {
                    it.value: {
                        p.value: {
                            "accuracy": float(acc_store[(arch, obj, it, p)].mean()),
                            "accuracy_pct": float(acc_store[(arch, obj, it, p)].mean() * 100.0),
                            "seed_accuracies": [float(v) for v in acc_store[(arch, obj, it, p)].mean(axis=(1, 2, 3))],
                            "seed_std": float(acc_store[(arch, obj, it, p)].mean(axis=(1, 2, 3)).std(ddof=0)),
                        }
                        for p in ALL_PROBES
                    }
                    for it in ALL_INTERVENTIONS
                },
                "k_sweep": {
                    "k_values": list(range(1, d)),
                    **{
                        k: [float(v) for v in k_sweep_store[(arch, obj, k)].mean(axis=(0, 1, 2))]
                        for k in KSWEEP_KEYS
                    },
                },
            }

        raw_gap_by_probe: dict[str, Any] = {}
        for p in ALL_PROBES:
            rg = acc_store[(arch, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)] - acc_store[(arch, ObjectiveName.A_SYNC, InterventionName.RAW, p)]
            aa, la = counts_raw_ba[(arch, p)]
            raw_gap_by_probe[p.value] = _ms_contrast(rg, draws, rescues_raw_ba[(arch, p)], damage_raw_ba[(arch, p)], aa, la)
        raw_lin_gap_mean = float(raw_gap_by_probe[ProbeName.LINEAR.value]["mean"])

        repairs_out: dict[str, Any] = {}
        for it in REPAIR_INTERVENTIONS:
            by_probe: dict[str, Any] = {}
            for p in ALL_PROBES:
                a_gain = acc_store[(arch, ObjectiveName.A_SYNC, it, p)] - acc_store[(arch, ObjectiveName.A_SYNC, InterventionName.RAW, p)]
                b_gain = acc_store[(arch, ObjectiveName.B_SHIFT_AVG, it, p)] - acc_store[(arch, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)]
                resid_gap = acc_store[(arch, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)] - acc_store[(arch, ObjectiveName.A_SYNC, it, p)]
                aa, la = counts_rep[(arch, ObjectiveName.A_SYNC, it, p)]
                ab, lb = counts_rep[(arch, ObjectiveName.B_SHIFT_AVG, it, p)]
                a_gain_c = _ms_contrast(a_gain, draws, rescues_rep[(arch, ObjectiveName.A_SYNC, it, p)], damage_rep[(arch, ObjectiveName.A_SYNC, it, p)], aa, la)
                denom = float(raw_gap_by_probe[p.value]["mean"])
                a_gain_c["gap_recovery_frac"] = float(a_gain_c["mean"] / denom) if abs(denom) > 1e-12 else 0.0
                by_probe[p.value] = {
                    "A_gain_vs_raw": a_gain_c,
                    "B_gain_vs_raw": _ms_contrast(b_gain, draws, rescues_rep[(arch, ObjectiveName.B_SHIFT_AVG, it, p)], damage_rep[(arch, ObjectiveName.B_SHIFT_AVG, it, p)], ab, lb),
                    "did_A_minus_B_gain": _ms_contrast(a_gain - b_gain, draws),
                    "residual_B_raw_minus_A_repaired": _ms_contrast(resid_gap, draws),
                }
            repairs_out[it.value] = by_probe

        proj_vs_controls = {}
        for tag, ctrl_it in ctrl_tags:
            ac, lc = counts_ctrl[(arch, tag)]
            proj_vs_controls[tag] = _ms_contrast(
                acc_store[(arch, ObjectiveName.A_SYNC, InterventionName.PROJ_PHASE_AUTO, ProbeName.LINEAR)]
                - acc_store[(arch, ObjectiveName.A_SYNC, ctrl_it, ProbeName.LINEAR)],
                draws, rescues_ctrl[(arch, tag)], damage_ctrl[(arch, tag)], ac, lc,
            )

        geom_contrasts = {
            "phase_var_frac_A_minus_B": _ms_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "phase_var_frac")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "phase_var_frac")],
                draws,
            ),
            "eff_rank_phase_A_minus_B": _ms_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "eff_rank_phase")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase")],
                draws,
            ),
            "eff_rank_phase_norm_A_minus_B": _ms_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "eff_rank_phase_norm")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase_norm")],
                draws,
            ),
            "phase_weighted_rank_A_minus_B": _ms_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "phase_weighted_rank")]
                - geom_person[(arch, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")],
                draws,
            ),
            "A_fisher_inv_minus_unshifted": _ms_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "fisher_inv")]
                - geom_person[(arch, ObjectiveName.A_SYNC, "fisher_unshifted")],
                draws,
            ),
            "A_pillai_inv_minus_unshifted": _ms_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "pillai_inv")]
                - geom_person[(arch, ObjectiveName.A_SYNC, "pillai_unshifted")],
                draws,
            ),
            "A_fisher_proj_auto_minus_unshifted": _ms_contrast(
                geom_person[(arch, ObjectiveName.A_SYNC, "fisher_proj_auto")]
                - geom_person[(arch, ObjectiveName.A_SYNC, "fisher_unshifted")],
                draws,
            ),
        }

        entry: dict[str, Any] = {
            "spec": asdict(describe_architecture(arch, exp084_cfg)),
            "objectives": obj_out,
            "pretext_A_minus_B_gyro_r2": _ms_contrast(
                pretext_r2[(arch, ObjectiveName.A_SYNC)] - pretext_r2[(arch, ObjectiveName.B_SHIFT_AVG)],
                draws,
            ),
            "raw_activity_B_minus_A": raw_gap_by_probe,
            "geometry_contrasts": geom_contrasts,
            "causal_repairs": repairs_out,
            "proj_phase_auto_controls": proj_vs_controls,
        }

        if arch is ArchName.CNN1D_6:
            cnn_controls: dict[str, Any] = {"s16_vs_s128": {}, "noncircular_crop": {"objectives": {}, "repairs": {}}}
            for obj in ALL_OBJECTIVES:
                recs = cnn_s128_records[obj]
                cnn_controls["s16_vs_s128"][obj.value] = {
                    k: float(np.mean([r[k] for r in recs]))
                    for k in ("phase_var_frac_s16", "phase_var_frac_s128", "abs_diff_phase_var_frac",
                              "eff_rank_phase_s16", "eff_rank_phase_s128", "abs_diff_eff_rank_phase",
                              "eff_rank_total_s16", "eff_rank_total_s128")
                }
                cnn_controls["noncircular_crop"]["objectives"][obj.value] = {
                    gk: float(cnn_crop_geom[(obj, gk)].mean())
                    for gk in ("k_auto", "phase_var_frac", "eff_rank_total", "eff_rank_phase", "eff_rank_phase_norm")
                }
            for cname in CNN_CROP_INTERVENTIONS:
                cnn_controls["noncircular_crop"]["repairs"][cname] = {}
                for p in ALL_PROBES:
                    ac_a = cnn_crop_acc[(ObjectiveName.A_SYNC, cname, p)]
                    ac_b = cnn_crop_acc[(ObjectiveName.B_SHIFT_AVG, cname, p)]
                    a_gain = ac_a - acc_store[(arch, ObjectiveName.A_SYNC, InterventionName.RAW, p)]
                    b_gain = ac_b - acc_store[(arch, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, p)]
                    aa, la = cnn_crop_counts[(ObjectiveName.A_SYNC, cname, p)]
                    ab, lb = cnn_crop_counts[(ObjectiveName.B_SHIFT_AVG, cname, p)]
                    ag = _ms_contrast(a_gain, draws, cnn_crop_rescues[(ObjectiveName.A_SYNC, cname, p)], cnn_crop_damage[(ObjectiveName.A_SYNC, cname, p)], aa, la)
                    ag["gap_recovery_frac"] = float(ag["mean"] / raw_lin_gap_mean) if (p is ProbeName.LINEAR and abs(raw_lin_gap_mean) > 1e-12) else None
                    cnn_controls["noncircular_crop"]["repairs"][cname][p.value] = {
                        "A_accuracy_pct": float(ac_a.mean() * 100.0),
                        "B_accuracy_pct": float(ac_b.mean() * 100.0),
                        "A_gain_vs_raw": ag,
                        "B_gain_vs_raw": _ms_contrast(b_gain, draws, cnn_crop_rescues[(ObjectiveName.B_SHIFT_AVG, cname, p)], cnn_crop_damage[(ObjectiveName.B_SHIFT_AVG, cname, p)], ab, lb),
                        "did_A_minus_B_gain": _ms_contrast(a_gain - b_gain, draws),
                    }
            entry["cnn_seam_controls"] = cnn_controls

        arch_results[arch.value] = entry

    acc_lin_a6 = acc_store[(ArchName.MLP_6, ObjectiveName.A_SYNC, InterventionName.RAW, ProbeName.LINEAR)]
    acc_lin_a16 = acc_store[(ArchName.MLP_16, ObjectiveName.A_SYNC, InterventionName.RAW, ProbeName.LINEAR)]
    acc_lin_b6 = acc_store[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, ProbeName.LINEAR)]
    acc_lin_b16 = acc_store[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, InterventionName.RAW, ProbeName.LINEAR)]

    d16_expansion = {
        "A_raw_linear_acc_mlp16_minus_mlp6": _ms_contrast(acc_lin_a16 - acc_lin_a6, draws),
        "B_raw_linear_acc_mlp16_minus_mlp6": _ms_contrast(acc_lin_b16 - acc_lin_b6, draws),
        "gap_B_minus_A_mlp16_minus_mlp6": _ms_contrast((acc_lin_b16 - acc_lin_a16) - (acc_lin_b6 - acc_lin_a6), draws),
        "A_eff_rank_phase_mlp16_minus_mlp6": _ms_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "eff_rank_phase")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "eff_rank_phase")],
            draws,
        ),
        "B_eff_rank_phase_mlp16_minus_mlp6": _ms_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "eff_rank_phase")],
            draws,
        ),
        "A_eff_rank_inv_mlp16_minus_mlp6": _ms_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "eff_rank_inv")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "eff_rank_inv")],
            draws,
        ),
        "B_eff_rank_inv_mlp16_minus_mlp6": _ms_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "eff_rank_inv")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "eff_rank_inv")],
            draws,
        ),
        "A_phase_weighted_rank_mlp16_minus_mlp6": _ms_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "phase_weighted_rank")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "phase_weighted_rank")],
            draws,
        ),
        "B_phase_weighted_rank_mlp16_minus_mlp6": _ms_contrast(
            geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")]
            - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")],
            draws,
        ),
        "did_phase_weighted_rank_A_minus_B": _ms_contrast(
            (
                geom_person[(ArchName.MLP_16, ObjectiveName.A_SYNC, "phase_weighted_rank")]
                - geom_person[(ArchName.MLP_6, ObjectiveName.A_SYNC, "phase_weighted_rank")]
            )
            - (
                geom_person[(ArchName.MLP_16, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")]
                - geom_person[(ArchName.MLP_6, ObjectiveName.B_SHIFT_AVG, "phase_weighted_rank")]
            ),
            draws,
        ),
    }

    lin = arch_results[ArchName.LINEAR_6.value]
    matched_lin_ok = (
        lin["raw_activity_B_minus_A"]["linear_probe"]["mean"] >= 0.20
        and lin["raw_activity_B_minus_A"]["linear_probe"]["subjects"]["wins"] >= 22
        and lin["pretext_A_minus_B_gyro_r2"]["mean"] >= 0.05
    ) if not is_synthetic else (lin["pretext_A_minus_B_gyro_r2"]["mean"] > 0.0)

    return {
        "archive": ArchiveName.MOTIONSENSE.value,
        "held_out_people": 24,
        "held_out_groups": 8,
        "inner_folds_per_group": n_inner,
        "seeds": list(cfg.seeds),
        "total_windows": int(len(archive.data.person)),
        "max_decomp_err": float(max_decomp_err),
        "anchor_check": {"mode": "matched_subset_linear_6", "passed": bool(matched_lin_ok)},
        "zero_pretext_baselines": baselines_out,
        "architectures": arch_results,
        "d16_phase_expansion": d16_expansion,
        "split_audits": split_audits,
    }


def evaluate_verdict(archives_out: dict[str, Any], *, is_synthetic: bool = False) -> dict[str, Any]:
    """Evaluate preregistered EXP-086 competing hypotheses without post-hoc re-binning."""
    subject_gates = {
        ArchiveName.UCI_HAR.value: 8,
        ArchiveName.MOTIONSENSE.value: 19,
    }

    anchor_ok = True
    all_pretext_valid = True
    max_decomp_err = 0.0

    for arch_key, res in archives_out.items():
        anchor_ok = anchor_ok and bool(res["anchor_check"]["passed"])
        max_decomp_err = max(max_decomp_err, float(res.get("max_decomp_err", 0.0)))
        min_sub = subject_gates[arch_key]
        for arch in NEURAL_ARCHS:
            ar = res["architectures"][arch.value]
            a_r2 = ar["objectives"]["A_sync"]["gyro_r2"]
            diff = ar["pretext_A_minus_B_gyro_r2"]
            ok = (
                (a_r2 > 0.15 and diff["mean"] >= 0.02 and diff["subjects"]["wins"] >= min_sub)
                if not is_synthetic
                else (diff["mean"] > 0.0)
            )
            all_pretext_valid = all_pretext_valid and bool(ok)

    if not anchor_ok or not all_pretext_valid or max_decomp_err > 1e-6:
        return {
            "primary_verdict": Verdict.ANCHOR_OR_PRETEXT_INVALID.value,
            "anchor_ok": anchor_ok,
            "all_pretext_valid": all_pretext_valid,
            "max_decomp_err": max_decomp_err,
            "h1_phase_variance_dominance": False,
            "h2_d16_phase_expansion": False,
            "h3_causal_phase_projection_recovery": False,
            "h3a_embed_shift_avg_recovery": False,
            "h3b_proj_phase_auto_recovery": False,
            "h0_activity_info_erased": False,
        }

    h1_dom = True
    h2_exp = True
    h3a_shift_avg = True
    h3b_proj_auto = True
    h0_erased = True

    for arch_key, res in archives_out.items():
        min_sub = subject_gates[arch_key]
        for arch in NEURAL_ARCHS:
            ar = res["architectures"][arch.value]
            gc = ar["geometry_contrasts"]

            # H1 (manipulation check + Fisher gain): A_sync has >= +15 pp more circular-shift
            # phase variance than B_shift_avg AND shift-averaging raises linear Fisher ratio.
            pv = gc["phase_var_frac_A_minus_B"]
            fi = gc["A_fisher_inv_minus_unshifted"]
            if not (
                pv["mean"] >= 0.15
                and pv["subjects"]["wins"] >= min_sub
                and fi["mean"] > 0.0
                and fi["subjects"]["wins"] >= min_sub
            ):
                h1_dom = False

            # H3a: embed_shift_avg recovers >= +5 pp & >= 40% of raw B-A gap with >= +3 pp DiD over B.
            esa = ar["causal_repairs"][InterventionName.EMBED_SHIFT_AVG.value][ProbeName.LINEAR.value]
            esa_g = esa["A_gain_vs_raw"]
            esa_did = esa["did_A_minus_B_gain"]
            if not (
                esa_g["mean"] >= 0.05
                and esa_g["gap_recovery_frac"] >= 0.40
                and esa_g["subjects"]["wins"] >= min_sub
                and esa_did["mean"] >= 0.03
            ):
                h3a_shift_avg = False

            # H3b: train-only proj_phase_auto improves A_sync >= +3 pp with >= +3 pp over random-k
            # AND positive DiD over B_shift_avg.
            ppa_cell = ar["causal_repairs"][InterventionName.PROJ_PHASE_AUTO.value][ProbeName.LINEAR.value]
            ppa = ppa_cell["A_gain_vs_raw"]
            ppa_did = ppa_cell["did_A_minus_B_gain"]
            pvr = ar["proj_phase_auto_controls"]["vs_random"]
            if not (
                ppa["mean"] >= 0.03
                and ppa["subjects"]["wins"] >= min_sub
                and pvr["mean"] >= 0.03
                and pvr["subjects"]["wins"] >= min_sub
                and ppa_did["mean"] >= 0.02
            ):
                h3b_proj_auto = False

            # H0 null: neither embed_shift_avg nor proj_phase_auto recovers >= 20% & >= +2 pp.
            if (
                (esa_g["mean"] >= 0.02 and esa_g["gap_recovery_frac"] >= 0.20)
                or (ppa["mean"] >= 0.02 and ppa["gap_recovery_frac"] >= 0.20)
            ):
                h0_erased = False

        # H2: widening mlp_6 -> mlp_16 expands A_sync eff_rank_phase >= +1.5 AND beats B on DiD
        # phase-weighted effective rank expansion.
        d16 = res["d16_phase_expansion"]
        er_a = d16["A_eff_rank_phase_mlp16_minus_mlp6"]
        did_pwr = d16["did_phase_weighted_rank_A_minus_B"]
        if not (
            er_a["mean"] >= 1.5
            and er_a["subjects"]["wins"] >= min_sub
            and did_pwr["mean"] > 0.0
            and did_pwr["subjects"]["wins"] >= min_sub
        ):
            h2_exp = False

    h3_any = h3a_shift_avg or h3b_proj_auto

    if h0_erased:
        primary = Verdict.H0_ACTIVITY_INFO_ERASED
    elif h1_dom and h2_exp and h3_any:
        primary = Verdict.ALL_H1_H2_H3_CONFIRMED
    elif h1_dom and h2_exp:
        primary = Verdict.H1_H2_CONFIRMED_H3_PARTIAL
    elif h1_dom:
        primary = Verdict.H1_MANIPULATION_ONLY
    else:
        primary = Verdict.PARTIAL_MIXED

    return {
        "primary_verdict": primary.value,
        "anchor_ok": anchor_ok,
        "all_pretext_valid": all_pretext_valid,
        "max_decomp_err": max_decomp_err,
        "h1_phase_variance_dominance": h1_dom,
        "h2_d16_phase_expansion": h2_exp,
        "h3_causal_phase_projection_recovery": h3_any,
        "h3a_embed_shift_avg_recovery": h3a_shift_avg,
        "h3b_proj_phase_auto_recovery": h3b_proj_auto,
        "h0_activity_info_erased": h0_erased,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render concise Markdown summary directly from computed EXP-086 JSON metrics."""
    v = payload["verdict"]
    lines = [
        "# EXP-086 · Sensor Subspace Geometry & Causal Phase-Subspace Projection",
        "",
        f"- **Mode:** `{payload['mode']}`",
        f"- **Primary Verdict:** `{v['primary_verdict']}`",
        f"- **Gates:** `H1_manip={v['h1_phase_variance_dominance']}`, "
        f"`H2_d16_exp={v['h2_d16_phase_expansion']}`, "
        f"`H3a_shift_avg={v['h3a_embed_shift_avg_recovery']}`, "
        f"`H3b_proj_auto={v['h3b_proj_phase_auto_recovery']}`, "
        f"`H0_erased={v['h0_activity_info_erased']}`",
        f"- **Max Variance-Decomposition Error:** `{v['max_decomp_err']:.2e}`",
        f"- **Elapsed Seconds:** `{payload['elapsed_seconds']:.2f}s` (`{payload['hardware']}`)",
        "",
    ]
    for arch_key, res in payload["archives"].items():
        zb = res["zero_pretext_baselines"]
        lines.extend([
            f"## Archive: `{arch_key}` ({res['held_out_people']} held-out people)",
            "",
            f"- **Zero-pretext baselines (Linear / Quad / MLP):** "
            f"`simple_6` = `{zb['simple_6']['linear_probe']['accuracy_pct']:.2f}% / "
            f"{zb['simple_6']['quadratic_probe']['accuracy_pct']:.2f}% / "
            f"{zb['simple_6']['mlp_probe']['accuracy_pct']:.2f}%` · "
            f"`summary_15` = `{zb['summary_15']['linear_probe']['accuracy_pct']:.2f}% / "
            f"{zb['summary_15']['quadratic_probe']['accuracy_pct']:.2f}% / "
            f"{zb['summary_15']['mlp_probe']['accuracy_pct']:.2f}%`",
            "",
            "### 1. Frozen Subspace Geometry (`A_sync` vs `B_shift_avg`)",
            "",
            "| Arch | `d` | A / B Phase Var% | A `eff_rank_ph` (`/d`) | B `eff_rank_ph` (`/d`) | A Fisher `raw->inv` | A Pillai `raw->inv` | B Fisher / Pillai |",
            "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ])
        for arch in ALL_ARCHS:
            ar = res["architectures"][arch.value]
            oa = ar["objectives"]["A_sync"]
            ob = ar["objectives"]["B_shift_avg"]
            ga, gb = oa["pooled_geometry"], ob["pooled_geometry"]
            fa, fb = oa["pooled_fisher"], ob["pooled_fisher"]
            pa, pb = oa["pooled_pillai"], ob["pooled_pillai"]
            lines.append(
                f"| `{arch.value}` | {ar['spec']['bottleneck_dim']} "
                f"| {ga['phase_var_frac']*100:.1f}% / {gb['phase_var_frac']*100:.1f}% "
                f"| {ga['eff_rank_phase']:.2f} ({ga['eff_rank_phase_norm']:.2f}) "
                f"| {gb['eff_rank_phase']:.2f} ({gb['eff_rank_phase_norm']:.2f}) "
                f"| {fa['unshifted']:.3f} -> {fa['shift_inv']:.3f} "
                f"| {pa['unshifted']:.2f} -> {pa['shift_inv']:.2f} "
                f"| {fb['unshifted']:.3f} / {pb['unshifted']:.2f} |"
            )

        lines.extend([
            "",
            "### 2. Causal Inference-Time Repairs on Frozen `A_sync` (Linear Probe, DiD vs `B_shift_avg`)",
            "",
            "| Arch | Raw `B−A` | `k*` | `proj_phase` ΔA (DiD) | `proj_tot` ΔA | `proj_rand` ΔA | `whiten` ΔA | `wiener` ΔA | `embed_avg` ΔA (rec%, DiD) | `[mean,amp]` ΔA |",
            "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        ])
        for arch in ALL_ARCHS:
            ar = res["architectures"][arch.value]
            gap = ar["raw_activity_B_minus_A"]["linear_probe"]["mean_pp"]
            k_m = ar["objectives"]["A_sync"]["k_auto"]["mean"]
            rp = ar["causal_repairs"]
            ppa = rp["proj_phase_auto"]["linear_probe"]
            pta = rp["proj_total_auto"]["linear_probe"]["A_gain_vs_raw"]["mean_pp"]
            pra = rp["proj_random_auto"]["linear_probe"]["A_gain_vs_raw"]["mean_pp"]
            wh = rp["whiten_total"]["linear_probe"]["A_gain_vs_raw"]["mean_pp"]
            wi = rp["wiener_phase"]["linear_probe"]["A_gain_vs_raw"]["mean_pp"]
            esa = rp["embed_shift_avg"]["linear_probe"]
            maa = rp["embed_shift_mean_and_amp"]["linear_probe"]["A_gain_vs_raw"]["mean_pp"]
            lines.append(
                f"| `{arch.value}` | {gap:+.2f} | {k_m:.1f} "
                f"| {ppa['A_gain_vs_raw']['mean_pp']:+.2f} ({ppa['did_A_minus_B_gain']['mean_pp']:+.2f}) "
                f"| {pta:+.2f} | {pra:+.2f} | {wh:+.2f} | {wi:+.2f} "
                f"| {esa['A_gain_vs_raw']['mean_pp']:+.2f} ({esa['A_gain_vs_raw']['gap_recovery_frac']*100:.0f}%, {esa['did_A_minus_B_gain']['mean_pp']:+.2f}) "
                f"| {maa:+.2f} |"
            )

        cnn_c = res["architectures"][ArchName.CNN1D_6.value]["cnn_seam_controls"]
        s128_a = cnn_c["s16_vs_s128"]["A_sync"]
        cr_a = cnn_c["noncircular_crop"]["objectives"]["A_sync"]
        cr_avg = cnn_c["noncircular_crop"]["repairs"]["crop_shift_avg"]["linear_probe"]["A_gain_vs_raw"]["mean_pp"]
        cr_prj = cnn_c["noncircular_crop"]["repairs"]["crop_proj_phase_auto"]["linear_probe"]["A_gain_vs_raw"]["mean_pp"]
        lines.extend([
            "",
            f"- **CNN seam controls (`cnn1d_6` `A_sync`):** "
            f"`S=16` vs `S=128` phase var = `{s128_a['phase_var_frac_s16']*100:.1f}%` vs `{s128_a['phase_var_frac_s128']*100:.1f}%` "
            f"(`|diff|={s128_a['abs_diff_phase_var_frac']*100:.2f} pp`); "
            f"seam-free non-circular crops (`9` offsets) phase var = `{cr_a['phase_var_frac']*100:.1f}%`, "
            f"`crop_proj_phase_auto` ΔA = `{cr_prj:+.2f} pp`, `crop_shift_avg` ΔA = `{cr_avg:+.2f} pp`.",
            "",
        ])
    return "\n".join(lines) + "\n"


def _git_sha_safe() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_experiment(
    cfg: Exp086Config,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    synthetic_smoke: bool = False,
    archives: tuple[ArchiveName, ...] = (ArchiveName.UCI_HAR, ArchiveName.MOTIONSENSE),
) -> dict[str, Any]:
    """Execute EXP-086 across requested archives and return JSON-ready payload."""
    started = time.monotonic()
    torch.set_num_threads(cfg.torch_threads)

    archives_out: dict[str, Any] = {}
    inputs_provenance: dict[str, str] = {}

    if synthetic_smoke:
        (uci_train, uci_test), ms_archive = make_synthetic_datasets(seed=8600)
        if ArchiveName.UCI_HAR in archives:
            archives_out[ArchiveName.UCI_HAR.value] = run_uci_har(uci_train, uci_test, cfg, is_synthetic=True)
        if ArchiveName.MOTIONSENSE in archives:
            archives_out[ArchiveName.MOTIONSENSE.value] = run_motionsense(ms_archive, cfg, is_synthetic=True)
        inputs_provenance["synthetic_smoke"] = "seed=8600"
    else:
        if ArchiveName.UCI_HAR in archives:
            uci_path = data_dir / "uci-har.zip"
            uci_train, uci_test = motion_windows.load(uci_path)
            archives_out[ArchiveName.UCI_HAR.value] = run_uci_har(uci_train, uci_test, cfg, is_synthetic=False)
            inputs_provenance[motion_windows.URL] = motion_windows.SHA
        if ArchiveName.MOTIONSENSE in archives:
            ms_path = data_dir / "motionsense.zip"
            ms_archive = motion_sense.load_archive(ms_path)
            archives_out[ArchiveName.MOTIONSENSE.value] = run_motionsense(ms_archive, cfg, is_synthetic=False)
            inputs_provenance[motion_sense.URL] = motion_sense.SHA

    verdict = evaluate_verdict(archives_out, is_synthetic=synthetic_smoke)
    elapsed = time.monotonic() - started
    return {
        "exp_id": "EXP-086",
        "schema_type": "diagnostic_summary",
        "mode": "synthetic_smoke" if synthetic_smoke else "real_archives",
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
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Directory containing uci-har.zip and motionsense.zip")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH,
                        help="Path to write JSON metrics artifact")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH,
                        help="Path to write Markdown report summary")
    parser.add_argument("--synthetic-smoke", action="store_true",
                        help="Run fast deterministic synthetic L1 smoke (<15s, zero external files)")
    parser.add_argument("--archives", nargs="+", choices=[a.value for a in ArchiveName],
                        default=[a.value for a in ArchiveName],
                        help="Archives to evaluate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[8401, 8402, 8403])
    parser.add_argument("--uci-folds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6])
    parser.add_argument("--ms-inner-folds", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    parser.add_argument("--auto-phase-thresh", type=float, default=0.80)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        cfg = Exp086Config(
            seeds=(8401,),
            mlp_hidden=32,
            mlp_epochs_uci=4,
            mlp_epochs_ms=4,
            cnn_epochs_uci=3,
            cnn_epochs_ms=3,
            batch_size_uci=512,
            batch_size_ms=512,
            lr=1e-2,
            probe_mlp_hidden=16,
            probe_mlp_steps=5,
            uci_folds=(0,),
            ms_inner_folds_per_group=1,
            bootstrap_draws=200,
            torch_threads=1,
            auto_phase_var_threshold=args.auto_phase_thresh,
            cnn_s128_max_windows=32,
        )
    else:
        cfg = Exp086Config(
            seeds=tuple(args.seeds),
            uci_folds=tuple(args.uci_folds),
            ms_inner_folds_per_group=args.ms_inner_folds,
            bootstrap_draws=args.bootstrap_draws,
            torch_threads=args.torch_threads,
            auto_phase_var_threshold=args.auto_phase_thresh,
        )

    selected_archives = tuple(ArchiveName(a) for a in args.archives)
    payload = run_experiment(
        cfg,
        data_dir=args.data_dir,
        synthetic_smoke=args.synthetic_smoke,
        archives=selected_archives,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(render_markdown_report(payload), encoding="utf-8")
    print(json.dumps({
        "exp_id": payload["exp_id"],
        "mode": payload["mode"],
        "verdict": payload["verdict"]["primary_verdict"],
        "anchor_ok": payload["verdict"]["anchor_ok"],
        "all_pretext_valid": payload["verdict"]["all_pretext_valid"],
        "max_decomp_err": payload["verdict"]["max_decomp_err"],
        "elapsed_seconds": round(payload["elapsed_seconds"], 3),
        "output": str(args.output),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
