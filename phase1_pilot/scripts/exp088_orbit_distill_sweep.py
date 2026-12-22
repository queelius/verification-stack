#!/usr/bin/env python3
"""EXP-088: Pretext Mixing Phase-Transition Curve & 1x-FLOPs Orbit-Distillation Rescue ($0 Local CPU).

Pushes EXP-086's orbit-pooling discovery to its causal and practical conclusion on UCI HAR
(9 held-out people) and MotionSense (24 held-out people in 8 disjoint triples):

  1. 1x-FLOPs Unlabeled Orbit-Distillation Rescue & Matched-Dimension Controls (alpha=1.0):
     - `orbit_distill_1x_2d`: single-pass student (same arch family, dim 2d) trained via
       unlabeled MSE to frozen A_sync teacher's 16x orbit `[mean, amp]` strictly on
       representation-subject windows (ZERO activity labels, ZERO support/eval leakage).
     - `orbit_distill_1x_d`: exact matched-dim (d) & exact 1.000x-FLOPs student distilled
       to unlabeled fit-only PCA-d projection of standardized teacher `[mean, amp]`.
     - `B_shift_avg_2d`: matched output-dim (2d) B_shift_avg control ruling out 2d-vs-d
       probe-dimension artifacts.
     - `aux_orbit_joint` (`2d` full `[z_sync, z_inv]` & `d` invariant `z_inv`): 1-stage
       pretext fix jointly optimizing A_sync gyro MSE + unlabeled orbit-invariance penalty
       `lambda_inv * ||z_inv(x) - z_inv(T_s(x))||^2` without requiring y_B.
     - Benchmarked against 16x teacher ceilings (`teacher_orbit_16x_mean`,
       `teacher_orbit_16x_mean_amp`) and zero-pretext `simple_6` & `summary_15` baselines
       under frozen linear, quadratic, and MLP probes.

  2. Continuous Pretext Mixing Phase-Transition Curve (alpha in {0.0, 0.25, 0.5, 0.75, 1.0}):
     - Interpolates Y_alpha = (1 - alpha) * Y_B + alpha * Y_A across `mlp_6`, `cnn1d_6`,
       and `mlp_16` on both archives (3 seeds: 8401, 8402, 8403).
     - Tracks pretext gyro R^2, strictly unlabeled `train_phase_var_frac` &
       `held_phase_var_frac` & `eff_rank_phase / d` (exact Law of Total Covariance
       `max_decomp_err < 1e-8`), single-pass linear/quad/MLP accuracy, 16x teacher
       `[mean, amp]`, and 1x `orbit_distill_1x_2d` accuracy across alpha.
     - Quantifies whether purely unlabeled `phase_var_frac` monotonically predicts the
       single-pass linear accuracy drop (Spearman rho) BEFORE touching any labels.

Supports `--synthetic-smoke` (<10s, zero external files) for deterministic L0/L1 checks.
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

# Prevent OpenBLAS/MKL thread spin-locking on small ridge solves while PyTorch uses torch_threads.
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
    ALL_PROBES,
    EXP076_ANCHOR,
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
    evaluate_frozen_probes,
    make_synthetic_datasets,
    seed_everything,
    shift_average_targets,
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
from scripts.motion import sense as motion_sense
from scripts.motion import windows as motion_windows
from scripts.motion.learning import assignments, balance, classify
from scripts.motion.readout import quadratic, total_and_parts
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
DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp088_orbit_distill_sweep.json"
DEFAULT_REPORT_PATH = PILOT_DIR / "runs" / "exp088_report.md"

ALPHAS: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)


def alpha_key(alpha: float) -> str:
    """Canonical dictionary key for mixing weight alpha."""
    return f"{alpha:.2f}"


class ArmName(str, Enum):
    A_SYNC_RAW = "A_sync_raw"
    B_SHIFT_AVG_D = "B_shift_avg_d"
    B_SHIFT_AVG_2D = "B_shift_avg_2d"
    TEACHER_ORBIT_16X_MEAN = "teacher_orbit_16x_mean"
    TEACHER_ORBIT_16X_MEAN_AMP = "teacher_orbit_16x_mean_amp"
    ORBIT_DISTILL_1X_2D = "orbit_distill_1x_2d"
    ORBIT_DISTILL_1X_D = "orbit_distill_1x_d"
    AUX_ORBIT_JOINT_2D = "aux_orbit_joint_2d"
    AUX_ORBIT_JOINT_INV_D = "aux_orbit_joint_inv_d"


ALL_RESCUE_ARMS: tuple[ArmName, ...] = (
    ArmName.A_SYNC_RAW,
    ArmName.B_SHIFT_AVG_D,
    ArmName.B_SHIFT_AVG_2D,
    ArmName.TEACHER_ORBIT_16X_MEAN,
    ArmName.TEACHER_ORBIT_16X_MEAN_AMP,
    ArmName.ORBIT_DISTILL_1X_2D,
    ArmName.ORBIT_DISTILL_1X_D,
    ArmName.AUX_ORBIT_JOINT_2D,
    ArmName.AUX_ORBIT_JOINT_INV_D,
)


class Verdict(str, Enum):
    H1_H2_H3_CONFIRMED = "H1_H2_H3_confirmed"
    H1_H3_CONFIRMED_H2_PARTIAL = "H1_H3_confirmed_H2_partial"
    H1_DISTILL_RECOVERED_ONLY = "H1_distill_recovered_only"
    H3_EARLY_WARNING_ONLY = "H3_early_warning_only"
    H0_16X_REQUIRED_OR_DIM_ARTIFACT = "H0_16x_passes_required_or_dim_artifact"
    PARTIAL_MIXED = "partial_mixed"
    ANCHOR_OR_PRETEXT_INVALID = "anchor_or_pretext_invalid"


@dataclass(frozen=True)
class Exp088Config:
    seeds: tuple[int, ...] = (8401, 8402, 8403)
    alphas: tuple[float, ...] = ALPHAS
    mlp_hidden: int = 64
    mlp_epochs_uci: int = 25
    mlp_epochs_ms: int = 20
    cnn_epochs_uci: int = 20
    cnn_epochs_ms: int = 16
    distill_epochs_uci: int = 14
    distill_epochs_ms: int = 10
    aux_epochs_uci: int = 18
    aux_epochs_ms: int = 14
    batch_size_uci: int = 256
    batch_size_ms: int = 512
    cnn_distill_batch_size_uci: int = 512
    cnn_distill_batch_size_ms: int = 1024
    lr: float = 3e-3
    distill_lr: float = 5e-3
    weight_decay: float = 1e-2
    aux_lambda_inv: float = 1.0
    aux_inv_head_weight: float = 0.5
    probe_mlp_hidden: int = 32
    probe_mlp_steps: int = 150
    probe_mlp_lr: float = 1e-2
    probe_mlp_wd: float = 1e-2
    uci_folds: tuple[int, ...] = (0, 2, 4)
    ms_inner_folds_per_group: int = 1
    bootstrap_draws: int = 20_000
    torch_threads: int = 4
    encode_batch_size: int = 4096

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
class ArmCostSpec:
    arm: str
    arch: str
    output_dim: int
    encoder_params: int
    inference_passes: int
    encoder_flops_per_window: int
    flops_ratio_vs_a_raw: float
    flops_ratio_vs_16x_teacher: float


@dataclass(frozen=True)
class OrbitDistillTargets:
    z_mean_all: Float       # (N_all, d)
    z_amp_all: Float        # (N_all, d)
    z_mean_amp_all: Float   # (N_all, 2d)
    target_2d_all: Float    # (N_all, 2d) standardized strictly on fit_rows
    target_d_all: Float     # (N_all, d) fit-only PCA projection of target_2d_all
    mu_2d: Float            # (2d,) fit_rows mean
    sd_2d: Float            # (2d,) fit_rows std
    pca_basis: Float        # (2d, d) fit_rows top-d eigenvectors
    pca_explained_var_frac: float


class AuxOrbitJointModel(nn.Module):
    """1-stage encoder jointly optimizing A_sync gyro prediction + unlabeled orbit invariance.

    Output z in R^{2d} splits cleanly into:
      - z_sync = z[:, :d]  (captures residual synchronized temporal phase)
      - z_inv  = z[:, d:]  (regularized via ||z_inv(x) - z_inv(T_s(x))||^2 while predicting y_A)
    Uses ZERO y_B targets and ZERO activity labels.
    """

    def __init__(self, arch: ArchName, hidden_dim: int, half_dim: int, out_dim: int = FEATURES) -> None:
        super().__init__()
        self.arch = arch
        self.half_dim = half_dim
        full_dim = 2 * half_dim
        if arch in (ArchName.MLP_6, ArchName.MLP_16):
            self.encoder = MLPEncoderDecoder(FEATURES, hidden_dim, full_dim, out_dim).encoder
        elif arch is ArchName.CNN1D_6:
            self.encoder = CNN1DEncoderDecoder(full_dim, hidden_dim, out_dim).encoder
        else:
            raise ValueError(f"Unsupported arch for AuxOrbitJointModel: {arch}")
        self.decoder_inv = nn.Linear(half_dim, out_dim)
        self.decoder_sync = nn.Linear(half_dim, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward_heads(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        z_sync = z[:, : self.half_dim]
        z_inv = z[:, self.half_dim :]
        y_inv = self.decoder_inv(z_inv)
        y_full = y_inv + self.decoder_sync(z_sync)
        return z, z_inv, y_inv, y_full


def _arch_dim(arch: ArchName) -> int:
    return 16 if arch is ArchName.MLP_16 else 6


def _encoder_params_and_macs(arch: ArchName, out_dim: int, hidden_dim: int) -> tuple[int, int]:
    if arch in (ArchName.MLP_6, ArchName.MLP_16):
        m = MLPEncoderDecoder(FEATURES, hidden_dim, out_dim, FEATURES)
        params = sum(p.numel() for p in m.encoder.parameters())
        macs = FEATURES * hidden_dim + hidden_dim * hidden_dim + hidden_dim * out_dim
        return params, macs
    if arch is ArchName.CNN1D_6:
        m = CNN1DEncoderDecoder(out_dim, hidden_dim, FEATURES)
        params = sum(p.numel() for p in m.encoder.parameters())
        conv_macs = 3 * 16 * 9 * 32 + 16 * 24 * 5 * 16 + 24 * 24 * 3 * 8
        fc_macs = 192 * hidden_dim + hidden_dim * out_dim
        return params, conv_macs + fc_macs
    raise ValueError(f"Expected neural arch, got {arch}")


def describe_all_arm_costs(arch: ArchName, cfg: Exp088Config) -> dict[str, dict[str, Any]]:
    """Exact encoder parameter & inference FLOPs/window accounting for every Part-A arm."""
    d = _arch_dim(arch)
    p_d, macs_d = _encoder_params_and_macs(arch, d, cfg.mlp_hidden)
    p_2d, macs_2d = _encoder_params_and_macs(arch, 2 * d, cfg.mlp_hidden)
    flops_d = 2 * macs_d
    flops_2d = 2 * macs_2d
    flops_16x = BLOCKS * flops_d

    layout = (
        (ArmName.A_SYNC_RAW, d, p_d, 1, flops_d),
        (ArmName.B_SHIFT_AVG_D, d, p_d, 1, flops_d),
        (ArmName.B_SHIFT_AVG_2D, 2 * d, p_2d, 1, flops_2d),
        (ArmName.TEACHER_ORBIT_16X_MEAN, d, p_d, BLOCKS, flops_16x),
        (ArmName.TEACHER_ORBIT_16X_MEAN_AMP, 2 * d, p_d, BLOCKS, flops_16x),
        (ArmName.ORBIT_DISTILL_1X_2D, 2 * d, p_2d, 1, flops_2d),
        (ArmName.ORBIT_DISTILL_1X_D, d, p_d, 1, flops_d),
        (ArmName.AUX_ORBIT_JOINT_2D, 2 * d, p_2d, 1, flops_2d),
        (ArmName.AUX_ORBIT_JOINT_INV_D, d, p_2d, 1, flops_2d),
    )
    out: dict[str, dict[str, Any]] = {}
    for arm, odim, params, passes, flops in layout:
        out[arm.value] = asdict(ArmCostSpec(
            arm=arm.value,
            arch=arch.value,
            output_dim=odim,
            encoder_params=params,
            inference_passes=passes,
            encoder_flops_per_window=flops,
            flops_ratio_vs_a_raw=float(flops / flops_d),
            flops_ratio_vs_16x_teacher=float(flops / flops_16x),
        ))
    return out


def mix_pretext_targets(y_sync_fit: Float, alpha: float) -> Float:
    """Interpolate continuously between B_shift_avg (alpha=0) and A_sync (alpha=1).

    Y_alpha = (1 - alpha) * Y_B + alpha * Y_A.
    Because Y_B[:, :15] == Y_A[:, :15] and Y_B[:, 15:] == 0, summary targets stay fixed
    while signed temporal targets scale linearly by alpha.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    y_b = shift_average_targets(y_sync_fit)
    if alpha == 0.0:
        return y_b
    if alpha == 1.0:
        return y_sync_fit.copy()
    return (1.0 - alpha) * y_b + alpha * y_sync_fit


def _average_ranks(arr: Float) -> Float:
    """Tie-aware average ranks matching scipy.stats.rankdata(method='average')."""
    x = np.asarray(arr, dtype=np.float64)
    n = x.size
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(x: Float | list[float], y: Float | list[float]) -> float:
    """Exact tie-aware Spearman rank correlation in [-1, 1]; returns 0.0 on constant input."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size or xa.size < 2:
        raise ValueError(f"Incompatible shapes for spearman_rho: {xa.shape}, {ya.shape}")
    if not np.isfinite(xa).all() or not np.isfinite(ya).all():
        raise FloatingPointError("Nonfinite values in spearman_rho")
    rx = _average_ranks(xa)
    ry = _average_ranks(ya)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0))


def build_orbit_distill_targets(z_shifts: Float, fit_rows: Int) -> OrbitDistillTargets:
    """Construct strictly unlabeled, fit-only standardized `[mean, amp]` and PCA-`d` targets.

    ZERO activity labels and ZERO support/held windows influence mu_2d, sd_2d, or pca_basis.
    """
    if z_shifts.ndim != 3:
        raise ValueError(f"Expected z_shifts (N, S, d), got {z_shifts.shape}")
    if not np.isfinite(z_shifts).all():
        raise FloatingPointError("Nonfinite z_shifts in build_orbit_distill_targets")
    d = z_shifts.shape[2]
    z_mean = z_shifts.mean(axis=1)
    z_amp = np.sqrt(np.mean(np.square(z_shifts - z_mean[:, None, :]), axis=1))
    z_mean_amp = np.concatenate([z_mean, z_amp], axis=1)

    fit_ma = z_mean_amp[fit_rows]
    mu_2d = fit_ma.mean(axis=0)
    sd_2d = np.maximum(fit_ma.std(axis=0), 1e-6)
    target_2d_all = (z_mean_amp - mu_2d[None, :]) / sd_2d[None, :]

    fit_t2d = target_2d_all[fit_rows]
    cov_fit = (fit_t2d.T @ fit_t2d) / float(len(fit_rows))
    cov_fit = 0.5 * (cov_fit + cov_fit.T)
    eigvals, eigvecs = np.linalg.eigh(cov_fit)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    eigvecs = eigvecs[:, order]
    pca_basis = eigvecs[:, :d].astype(np.float64)
    total_var = float(eigvals.sum())
    pca_evf = float(eigvals[:d].sum() / total_var) if total_var > 1e-15 else 1.0

    proj_all = target_2d_all @ pca_basis
    sd_d = np.maximum(proj_all[fit_rows].std(axis=0), 1e-6)
    target_d_all = proj_all / sd_d[None, :]

    if not np.isfinite(target_2d_all).all() or not np.isfinite(target_d_all).all():
        raise FloatingPointError("Nonfinite distillation targets")

    return OrbitDistillTargets(
        z_mean_all=z_mean,
        z_amp_all=z_amp,
        z_mean_amp_all=z_mean_amp,
        target_2d_all=target_2d_all,
        target_d_all=target_d_all,
        mu_2d=mu_2d,
        sd_2d=sd_2d,
        pca_basis=pca_basis,
        pca_explained_var_frac=pca_evf,
    )


def weighted_r2(y_true: Float, y_pred: Float, weights: Float | None = None) -> float:
    """Weighted multivariate R^2 = 1 - E[||y - y_hat||^2] / E[||y - E[y]||^2]."""
    if y_true.shape != y_pred.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise FloatingPointError("Nonfinite values in weighted_r2")
    n = len(y_true)
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / float(w.sum())
    mu = w @ y_true
    ss_tot = float(np.sum(w[:, None] * np.square(y_true - mu[None, :])))
    if ss_tot <= 1e-15:
        return 0.0
    ss_res = float(np.sum(w[:, None] * np.square(y_true - y_pred)))
    return float(1.0 - ss_res / ss_tot)


def _build_pretext_model(arch: ArchName, hidden_dim: int, bottleneck_dim: int) -> nn.Module:
    if arch in (ArchName.MLP_6, ArchName.MLP_16):
        return MLPEncoderDecoder(FEATURES, hidden_dim, bottleneck_dim, FEATURES)
    if arch is ArchName.CNN1D_6:
        return CNN1DEncoderDecoder(bottleneck_dim, hidden_dim, FEATURES)
    raise ValueError(f"Expected neural arch, got {arch}")


def _encode_tensor_batched(encoder: nn.Module, x_t: torch.Tensor, batch_size: int = 4096) -> Float:
    encoder.eval()
    n = x_t.shape[0]
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            zb = encoder(x_t[start : start + batch_size]).cpu().numpy().astype(np.float64)
            chunks.append(zb)
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite embeddings in _encode_tensor_batched")
    return out


def encode_all_shifts_cached(
    arch: ArchName,
    encoder: nn.Module,
    *,
    x_feat_shifts_t: list[torch.Tensor],
    x_raw_std_t: torch.Tensor,
    out_dim: int,
    batch_size: int = 4096,
) -> Float:
    """Fast frozen-encoder S=16 circular-shift inference using pre-cached float32 tensors."""
    n = x_raw_std_t.shape[0]
    z_shifts = np.empty((n, BLOCKS, out_dim), dtype=np.float64)
    if arch is ArchName.CNN1D_6:
        shift_step = LENGTH // BLOCKS
        for s in range(BLOCKS):
            x_s = x_raw_std_t if s == 0 else torch.roll(x_raw_std_t, shifts=s * shift_step, dims=-1)
            z_shifts[:, s, :] = _encode_tensor_batched(encoder, x_s, batch_size=batch_size)
        return z_shifts

    for s in range(BLOCKS):
        z_shifts[:, s, :] = _encode_tensor_batched(encoder, x_feat_shifts_t[s], batch_size=batch_size)
    return z_shifts


def fit_pretext_encoder(
    arch: ArchName,
    x_all_t: torch.Tensor,
    y_fit_target: Float,
    fit_rows: Int,
    held_rows: Int,
    *,
    bottleneck_dim: int,
    seed: int,
    epochs: int,
    batch_size: int,
    cfg: Exp088Config,
) -> tuple[nn.Module, Float, Float]:
    """Train nonlinear pretext encoder-decoder strictly on `fit_rows` with contiguous slicing."""
    seed_everything(seed)
    model = _build_pretext_model(arch, cfg.mlp_hidden, bottleneck_dim)
    x_fit_t = x_all_t[fit_rows].contiguous()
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
        x_sh = x_fit_t[perm]
        y_sh = y_fit_t[perm]
        for start in range(0, n_fit, bs):
            opt.zero_grad(set_to_none=True)
            pred = model(x_sh[start : start + bs])
            loss = F.mse_loss(pred, y_sh[start : start + bs])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"NaN/Inf pretext loss in {arch.value} (seed={seed})")
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    z_all = _encode_tensor_batched(model.encoder, x_all_t, batch_size=cfg.encode_batch_size)
    with torch.no_grad():
        y_pred_held = (
            model.decode(torch.from_numpy(np.ascontiguousarray(z_all[held_rows], dtype=np.float32)))
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    if not np.isfinite(y_pred_held).all():
        raise FloatingPointError(f"Nonfinite held gyro prediction in {arch.value}")
    return model, z_all, y_pred_held


def fit_orbit_distill_student(
    arch: ArchName,
    x_all_t: torch.Tensor,
    target_fit: Float,
    fit_rows: Int,
    *,
    out_dim: int,
    seed: int,
    epochs: int,
    batch_size: int,
    cfg: Exp088Config,
) -> tuple[nn.Module, Float]:
    """Train a 1x-FLOPs single-pass student via unlabeled MSE to teacher orbit targets.

    Strict zero-label & zero-leakage: receives ONLY `x_all_t[fit_rows]` and `target_fit`
    (representation subjects only; zero activity labels, zero support/held rows).
    """
    if len(target_fit) != len(fit_rows) or target_fit.shape[1] != out_dim:
        raise ValueError(f"target_fit shape {target_fit.shape} mismatch vs ({len(fit_rows)}, {out_dim})")
    seed_everything(seed)
    student = _build_pretext_model(arch, cfg.mlp_hidden, out_dim).encoder
    x_fit_t = x_all_t[fit_rows].contiguous()
    y_fit_t = torch.from_numpy(np.ascontiguousarray(target_fit, dtype=np.float32))
    n_fit = x_fit_t.shape[0]
    bs = min(batch_size, n_fit)

    opt = torch.optim.AdamW(student.parameters(), lr=cfg.distill_lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 31)

    student.train()
    for _ in range(epochs):
        perm = torch.randperm(n_fit, generator=gen)
        x_sh = x_fit_t[perm]
        y_sh = y_fit_t[perm]
        for start in range(0, n_fit, bs):
            opt.zero_grad(set_to_none=True)
            pred = student(x_sh[start : start + bs])
            loss = F.mse_loss(pred, y_sh[start : start + bs])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"NaN/Inf distillation loss in {arch.value} (seed={seed})")
            loss.backward()
            opt.step()
        sched.step()

    student.eval()
    z_all = _encode_tensor_batched(student, x_all_t, batch_size=cfg.encode_batch_size)
    return student, z_all


def fit_aux_orbit_joint(
    arch: ArchName,
    x_all_t: torch.Tensor,
    x_feat_shifts_fit_t: list[torch.Tensor] | None,
    y_sync_fit: Float,
    fit_rows: Int,
    held_rows: Int,
    *,
    half_dim: int,
    seed: int,
    epochs: int,
    batch_size: int,
    cfg: Exp088Config,
) -> tuple[AuxOrbitJointModel, Float, Float]:
    """Train 1-stage joint encoder on A_sync gyro MSE + unlabeled orbit-invariance regularizer.

    Uses ONLY observed synchronized (x, y_A) pairs on `fit_rows` + random circular input shifts
    T_s(x). Never touches y_B, never touches activity labels, never touches support/held rows.
    """
    seed_everything(seed)
    model = AuxOrbitJointModel(arch, cfg.mlp_hidden, half_dim, FEATURES)
    x_fit_t = x_all_t[fit_rows].contiguous()
    y_fit_t = torch.from_numpy(np.ascontiguousarray(y_sync_fit, dtype=np.float32))
    n_fit = x_fit_t.shape[0]
    bs = min(batch_size, n_fit)
    shift_step = LENGTH // BLOCKS

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    gen = torch.Generator()
    gen.manual_seed(seed + 47)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_fit, generator=gen)
        for start in range(0, n_fit, bs):
            idx = perm[start : start + bs]
            xb = x_fit_t[idx]
            yb = y_fit_t[idx]
            s = int(torch.randint(1, BLOCKS, (1,), generator=gen).item())
            if arch is ArchName.CNN1D_6:
                xb_shift = torch.roll(xb, shifts=s * shift_step, dims=-1)
            else:
                assert x_feat_shifts_fit_t is not None
                xb_shift = x_feat_shifts_fit_t[s][idx]

            opt.zero_grad(set_to_none=True)
            _, z_inv, y_inv, y_full = model.forward_heads(xb)
            z_inv_shift = model.encode(xb_shift)[:, half_dim:]
            loss_full = F.mse_loss(y_full, yb)
            loss_inv_head = F.mse_loss(y_inv, yb)
            loss_orbit = F.mse_loss(z_inv, z_inv_shift)
            loss = loss_full + cfg.aux_inv_head_weight * loss_inv_head + cfg.aux_lambda_inv * loss_orbit
            if not torch.isfinite(loss):
                raise FloatingPointError(f"NaN/Inf aux_orbit_joint loss in {arch.value} (seed={seed})")
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    z_all = _encode_tensor_batched(model.encoder, x_all_t, batch_size=cfg.encode_batch_size)
    with torch.no_grad():
        zh = torch.from_numpy(np.ascontiguousarray(z_all[held_rows], dtype=np.float32))
        y_pred_held = (
            model.decoder_inv(zh[:, half_dim:]) + model.decoder_sync(zh[:, :half_dim])
        ).cpu().numpy().astype(np.float64)
    if not np.isfinite(y_pred_held).all():
        raise FloatingPointError(f"Nonfinite held prediction in aux_orbit_joint ({arch.value})")
    return model, z_all, y_pred_held


def verify_uci_linear_anchor(
    raw_x: Float,
    raw_y: Float,
    train: Windows,
    test: Windows,
    test_means: Float,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Exact 7-fold closed-form `linear_6` reproduction check against EXP-076 & EXP-077."""
    n_train = len(train.label)
    held_rows = np.arange(n_train, n_train + len(test.label))
    folds = (0,) if is_synthetic else tuple(range(FOLDS))
    acc_a, acc_b, acc_aq, acc_bq, exp_a, exp_b = [], [], [], [], [], []
    for fold in folds:
        fit_rows, support_rows = roles(train.person, fold)
        assert_disjoint_people(
            train.person[fit_rows], train.person[support_rows], test.person,
            expected_rep=18, expected_support=3, expected_held=9,
        )
        w_sup = balance(train.person[support_rows], train.label[support_rows]).mean(axis=0)
        x_std = standardized(raw_x, fit_rows)
        y_std = standardized(raw_y, fit_rows)
        y_a = y_std[fit_rows]
        y_b = shift_average_targets(y_a)
        if fold == 0:
            exp076_b = assignments(y_a, train.person[fit_rows], train.label[fit_rows])["B"]
            if not np.array_equal(y_b, exp076_b):
                raise ValueError("B_shift_avg target differs from EXP-076 assignments()['B']")
        for tag, yt in (("A", y_a), ("B", y_b)):
            _, z_all, y_pred = fit_linear_encoder(x_std, yt, fit_rows, held_rows, width=6)
            lin = classify(z_all[support_rows], train.label[support_rows], w_sup, z_all[held_rows])
            zq = quadratic(z_all, support_rows, w_sup)
            quad = classify(zq[support_rows], train.label[support_rows], w_sup, zq[held_rows])
            lin_p = cell_means(test_means, (lin == test.label).astype(np.float64)).mean(axis=1)
            quad_p = cell_means(test_means, (quad == test.label).astype(np.float64)).mean(axis=1)
            r2_p = total_and_parts(y_std[held_rows], y_pred, test_means)["explained"]
            if tag == "A":
                acc_a.append(lin_p)
                acc_aq.append(quad_p)
                exp_a.append(r2_p)
            else:
                acc_b.append(lin_p)
                acc_bq.append(quad_p)
                exp_b.append(r2_p)

    a_arr, b_arr = np.stack(acc_a), np.stack(acc_b)
    aq_arr, bq_arr = np.stack(acc_aq), np.stack(acc_bq)
    ea_arr, eb_arr = np.stack(exp_a), np.stack(exp_b)
    by_person = (b_arr - a_arr).mean(axis=0)
    wins = int((by_person > 1e-12).sum())

    if not is_synthetic:
        measured = {
            "A_acc": float(a_arr.mean()),
            "B_acc": float(b_arr.mean()),
            "B_minus_A_acc": float((b_arr - a_arr).mean()),
            "A_explained": float(ea_arr.mean()),
            "B_explained": float(eb_arr.mean()),
            "A_q_acc": float(aq_arr.mean()),
            "B_q_acc": float(bq_arr.mean()),
        }
        max_err = max(abs(measured[k] - EXP076_ANCHOR[k]) for k in EXP076_ANCHOR)
        return {
            "mode": "exact_exp076_exp077_7fold",
            "passed": bool(max_err <= 1e-6 and wins == 9),
            "max_abs_err": float(max_err),
            "measured": measured,
            "reference": EXP076_ANCHOR,
        }
    return {
        "mode": "synthetic_anchor",
        "passed": bool((ea_arr - eb_arr).mean() > 0.0),
        "max_abs_err": None,
    }


def _per_person_phase_metrics(
    z_shifts: Float,
    held_rows: Int,
    test_means: Float,
) -> tuple[Float, Float, Float, float]:
    """Compute per-person unlabeled phase_var_frac, eff_rank_phase_norm, phase_weighted_rank_norm."""
    n_people = test_means.shape[0] // ACTIVITIES
    pvf = np.zeros(n_people, dtype=np.float64)
    erpn = np.zeros(n_people, dtype=np.float64)
    pwrn = np.zeros(n_people, dtype=np.float64)
    max_err = 0.0
    for p_idx in range(n_people):
        w_p = test_means[p_idx * ACTIVITIES : (p_idx + 1) * ACTIVITIES].mean(axis=0)
        mask = w_p > 0.0
        dec = compute_phase_covariance_decomposition(z_shifts[held_rows[mask]], weights=w_p[mask])
        max_err = max(max_err, dec.decomp_max_abs_err)
        pvf[p_idx] = dec.phase_var_frac
        erpn[p_idx] = dec.eff_rank_phase_norm
        pwrn[p_idx] = dec.phase_weighted_rank_norm
    return pvf, erpn, pwrn, max_err


def _summarize_early_warning_for_arch(
    *,
    alphas: tuple[float, ...],
    train_pvf_curve: list[float],
    held_pvf_curve: list[float],
    train_erpn_curve: list[float],
    held_erpn_curve: list[float],
    train_pwrn_curve: list[float],
    held_pwrn_curve: list[float],
    lin_acc_curve: list[float],
    gyro_r2_curve: list[float],
    distill_lin_acc_curve: list[float],
    per_person_held_pvf: Float,  # shape (n_alphas, n_people)
    per_person_lin_acc: Float,   # shape (n_alphas, n_people)
) -> dict[str, Any]:
    """Compute curve-level and per-subject Spearman early-warning correlations across alpha."""
    n_people = per_person_lin_acc.shape[1]
    person_rhos = np.array([
        spearman_rho(per_person_held_pvf[:, p], per_person_lin_acc[:, p])
        for p in range(n_people)
    ], dtype=np.float64)
    neg_count = int((person_rhos < -1e-12).sum())
    strong_neg_count = int((person_rhos <= -0.5).sum())
    pos_count = int((person_rhos > 1e-12).sum())
    ties_count = int(n_people - neg_count - pos_count)

    return {
        "curve_spearman_train_phase_var_vs_linear_acc": spearman_rho(train_pvf_curve, lin_acc_curve),
        "curve_spearman_held_phase_var_vs_linear_acc": spearman_rho(held_pvf_curve, lin_acc_curve),
        "curve_spearman_train_eff_rank_norm_vs_linear_acc": spearman_rho(train_erpn_curve, lin_acc_curve),
        "curve_spearman_held_eff_rank_norm_vs_linear_acc": spearman_rho(held_erpn_curve, lin_acc_curve),
        "curve_spearman_train_phase_weighted_rank_vs_linear_acc": spearman_rho(train_pwrn_curve, lin_acc_curve),
        "curve_spearman_held_phase_weighted_rank_vs_linear_acc": spearman_rho(held_pwrn_curve, lin_acc_curve),
        "curve_spearman_alpha_vs_linear_acc": spearman_rho(list(alphas), lin_acc_curve),
        "curve_spearman_alpha_vs_gyro_r2": spearman_rho(list(alphas), gyro_r2_curve),
        "curve_spearman_alpha_vs_distill_1x_linear_acc": spearman_rho(list(alphas), distill_lin_acc_curve),
        "per_subject_held_phase_var_vs_linear_acc": {
            "mean_rho": float(person_rhos.mean()),
            "median_rho": float(np.median(person_rhos)),
            "negative_subjects": neg_count,
            "strong_negative_le_minus05_subjects": strong_neg_count,
            "ties": ties_count,
            "positive_subjects": pos_count,
            "total": n_people,
        },
    }


def _pretext_epochs(arch: ArchName, is_ms: bool, cfg: Exp088Config) -> int:
    if arch is ArchName.CNN1D_6:
        return cfg.cnn_epochs_ms if is_ms else cfg.cnn_epochs_uci
    return cfg.mlp_epochs_ms if is_ms else cfg.mlp_epochs_uci


def _distill_batch_size(arch: ArchName, is_ms: bool, cfg: Exp088Config) -> int:
    if arch is ArchName.CNN1D_6:
        return cfg.cnn_distill_batch_size_ms if is_ms else cfg.cnn_distill_batch_size_uci
    return cfg.batch_size_ms if is_ms else cfg.batch_size_uci


def run_uci_har(
    train: Windows,
    test: Windows,
    cfg: Exp088Config,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full EXP-088 alpha-sweep & 1x orbit-distillation rescue on UCI HAR (9 held-out people)."""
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
    n_alphas = len(cfg.alphas)
    n_held = len(test.label)
    exp084_cfg = cfg.to_exp084_config()

    baseline_correct: dict[tuple[str, ProbeName], Float] = {
        (b, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for b in ("simple_6", "summary_15") for p in ALL_PROBES
    }
    # Part B alpha-sweep stores:
    alpha_raw_correct: dict[tuple[ArchName, int, ProbeName], Float] = {
        (a, ai, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas) for p in ALL_PROBES
    }
    alpha_teacher_lin_correct: dict[tuple[ArchName, int], Float] = {
        (a, ai): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
    }
    alpha_distill_lin_correct: dict[tuple[ArchName, int], Float] = {
        (a, ai): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
    }
    alpha_gyro_r2: dict[tuple[ArchName, int], Float] = {
        (a, ai): np.zeros((n_seeds, n_folds, 9), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
    }
    alpha_geom_pooled: dict[tuple[ArchName, int, str], Float] = {
        (a, ai, k): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
        for k in (
            "train_phase_var_frac", "held_phase_var_frac",
            "train_eff_rank_phase_norm", "held_eff_rank_phase_norm",
            "train_phase_weighted_rank_norm", "held_phase_weighted_rank_norm",
            "distill_2d_r2",
        )
    }
    alpha_geom_person: dict[tuple[ArchName, int, str], Float] = {
        (a, ai, k): np.zeros((n_seeds, n_folds, 9), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
        for k in ("held_phase_var_frac", "held_eff_rank_phase_norm", "held_phase_weighted_rank_norm")
    }

    # Part A rescue-arm stores (at alpha=1.0 / alpha=0.0):
    arm_correct: dict[tuple[ArchName, ArmName, ProbeName], Float] = {
        (a, arm, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for a in NEURAL_ARCHS for arm in ALL_RESCUE_ARMS for p in ALL_PROBES
    }
    arm_diag: dict[tuple[ArchName, str], Float] = {
        (a, k): np.zeros((n_seeds, n_folds), dtype=np.float64)
        for a in NEURAL_ARCHS
        for k in (
            "distill_2d_r2", "distill_d_r2", "distill_d_pca_evf",
            "distill_2d_student_phase_var_frac", "distill_d_student_phase_var_frac",
            "aux_joint_gyro_r2", "aux_joint_sync_phase_var_frac", "aux_joint_inv_phase_var_frac",
            "b2d_gyro_r2",
        )
    }

    split_audits: list[dict[str, Any]] = []
    max_decomp_err = 0.0
    idx_alpha0 = cfg.alphas.index(0.0)
    idx_alpha1 = cfg.alphas.index(1.0)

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

        # Pre-cache float32 shifted feature tensors once per fold.
        x_feat_shifts_t = [
            torch.from_numpy(np.ascontiguousarray(make_shifted_features_std(raw_x, mu_fit, scale_fit, s), dtype=np.float32))
            for s in range(BLOCKS)
        ]
        x_feat_shifts_fit_t = [t[fit_rows].contiguous() for t in x_feat_shifts_t]
        x_raw_std_t = torch.from_numpy(np.ascontiguousarray(x_raw_std, dtype=np.float32))
        y_sync_fit = y_std[fit_rows]
        alpha_targets = [mix_pretext_targets(y_sync_fit, a) for a in cfg.alphas]

        for s_idx, seed in enumerate(cfg.seeds):
            base_seed = seed + 100 * f_idx
            for b_name, b_feat, b_off in (("simple_6", s_std, 10000), ("summary_15", sum15_std, 15000)):
                b_probes = evaluate_frozen_probes(
                    b_feat, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                    probe_seed=base_seed + b_off, cfg=exp084_cfg,
                )
                for p_name, c_vec in b_probes.items():
                    baseline_correct[(b_name, p_name)][s_idx, f_idx] = c_vec

            for arch in NEURAL_ARCHS:
                d = _arch_dim(arch)
                x_all_t = x_raw_std_t if arch is ArchName.CNN1D_6 else x_feat_shifts_t[0]
                ep_pre = _pretext_epochs(arch, False, cfg)
                bs_dist = _distill_batch_size(arch, False, cfg)

                # --- Part B: Continuous alpha sweep (0.0 -> 1.0) ---
                for ai, alpha in enumerate(cfg.alphas):
                    model, z_raw, y_pred_held = fit_pretext_encoder(
                        arch, x_all_t, alpha_targets[ai], fit_rows, held_rows,
                        bottleneck_dim=d,
                        seed=base_seed + ai * 13,
                        epochs=ep_pre,
                        batch_size=cfg.batch_size_uci,
                        cfg=cfg,
                    )
                    z_shifts = encode_all_shifts_cached(
                        arch, model.encoder,
                        x_feat_shifts_t=x_feat_shifts_t,
                        x_raw_std_t=x_raw_std_t,
                        out_dim=d,
                        batch_size=cfg.encode_batch_size,
                    )
                    if not np.allclose(z_shifts[:, 0, :], z_raw, atol=1e-5):
                        raise ValueError(f"{arch.value} alpha={alpha} shift=0 mismatch")

                    parts = total_and_parts(y_std[held_rows], y_pred_held, test_means)
                    alpha_gyro_r2[(arch, ai)][s_idx, f_idx] = parts["explained"]

                    dec_tr = compute_phase_covariance_decomposition(z_shifts[fit_rows], weights=None)
                    dec_he = compute_phase_covariance_decomposition(z_shifts[held_rows], weights=w_held_bal)
                    pvf_p, erpn_p, pwrn_p, p_err = _per_person_phase_metrics(z_shifts, held_rows, test_means)
                    max_decomp_err = max(max_decomp_err, dec_tr.decomp_max_abs_err, dec_he.decomp_max_abs_err, p_err)

                    alpha_geom_pooled[(arch, ai, "train_phase_var_frac")][s_idx, f_idx] = dec_tr.phase_var_frac
                    alpha_geom_pooled[(arch, ai, "held_phase_var_frac")][s_idx, f_idx] = dec_he.phase_var_frac
                    alpha_geom_pooled[(arch, ai, "train_eff_rank_phase_norm")][s_idx, f_idx] = dec_tr.eff_rank_phase_norm
                    alpha_geom_pooled[(arch, ai, "held_eff_rank_phase_norm")][s_idx, f_idx] = dec_he.eff_rank_phase_norm
                    alpha_geom_pooled[(arch, ai, "train_phase_weighted_rank_norm")][s_idx, f_idx] = dec_tr.phase_weighted_rank_norm
                    alpha_geom_pooled[(arch, ai, "held_phase_weighted_rank_norm")][s_idx, f_idx] = dec_he.phase_weighted_rank_norm
                    alpha_geom_person[(arch, ai, "held_phase_var_frac")][s_idx, f_idx] = pvf_p
                    alpha_geom_person[(arch, ai, "held_eff_rank_phase_norm")][s_idx, f_idx] = erpn_p
                    alpha_geom_person[(arch, ai, "held_phase_weighted_rank_norm")][s_idx, f_idx] = pwrn_p

                    # Unlabeled fit-only orbit targets & 1x distilled student across every alpha!
                    odt = build_orbit_distill_targets(z_shifts, fit_rows)
                    stud_2d, z_dist_2d = fit_orbit_distill_student(
                        arch, x_all_t, odt.target_2d_all[fit_rows], fit_rows,
                        out_dim=2 * d,
                        seed=base_seed + 3000 + ai * 13,
                        epochs=cfg.distill_epochs_uci,
                        batch_size=bs_dist,
                        cfg=cfg,
                    )
                    r2_d2d = weighted_r2(odt.target_2d_all[held_rows], z_dist_2d[held_rows], w_held_bal)
                    alpha_geom_pooled[(arch, ai, "distill_2d_r2")][s_idx, f_idx] = r2_d2d

                    raw_pr = evaluate_frozen_probes(
                        z_raw, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=base_seed + 20000 + ai * 31, cfg=exp084_cfg,
                    )
                    for p in ALL_PROBES:
                        alpha_raw_correct[(arch, ai, p)][s_idx, f_idx] = raw_pr[p]

                    if ai == idx_alpha0:
                        for p in ALL_PROBES:
                            arm_correct[(arch, ArmName.B_SHIFT_AVG_D, p)][s_idx, f_idx] = raw_pr[p]

                    if ai == idx_alpha1:
                        tea_pr = evaluate_frozen_probes(
                            odt.z_mean_amp_all, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 25000 + ai * 31, cfg=exp084_cfg,
                        )
                        dis_pr = evaluate_frozen_probes(
                            z_dist_2d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 30000 + ai * 31, cfg=exp084_cfg,
                        )
                        alpha_teacher_lin_correct[(arch, ai)][s_idx, f_idx] = tea_pr[ProbeName.LINEAR]
                        alpha_distill_lin_correct[(arch, ai)][s_idx, f_idx] = dis_pr[ProbeName.LINEAR]
                        for p in ALL_PROBES:
                            arm_correct[(arch, ArmName.A_SYNC_RAW, p)][s_idx, f_idx] = raw_pr[p]
                            arm_correct[(arch, ArmName.TEACHER_ORBIT_16X_MEAN_AMP, p)][s_idx, f_idx] = tea_pr[p]
                            arm_correct[(arch, ArmName.ORBIT_DISTILL_1X_2D, p)][s_idx, f_idx] = dis_pr[p]
                    else:
                        t_lin = classify(
                            odt.z_mean_amp_all[support_rows], train.label[support_rows], w_sup,
                            odt.z_mean_amp_all[held_rows],
                        )
                        d_lin = classify(
                            z_dist_2d[support_rows], train.label[support_rows], w_sup,
                            z_dist_2d[held_rows],
                        )
                        alpha_teacher_lin_correct[(arch, ai)][s_idx, f_idx] = (t_lin == test.label).astype(np.float64)
                        alpha_distill_lin_correct[(arch, ai)][s_idx, f_idx] = (d_lin == test.label).astype(np.float64)

                    if ai == idx_alpha1:

                        # 16x teacher mean-only (d-dim) baseline.
                        tmean_pr = evaluate_frozen_probes(
                            odt.z_mean_all, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 35000, cfg=exp084_cfg,
                        )
                        for p in ALL_PROBES:
                            arm_correct[(arch, ArmName.TEACHER_ORBIT_16X_MEAN, p)][s_idx, f_idx] = tmean_pr[p]

                        # Audit 1x orbit_distill_1x_2d student's own held-out phase variance!
                        z_s2d_sh = encode_all_shifts_cached(
                            arch, stud_2d,
                            x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                            out_dim=2 * d, batch_size=cfg.encode_batch_size,
                        )
                        dec_s2d = compute_phase_covariance_decomposition(z_s2d_sh[held_rows], weights=w_held_bal)
                        max_decomp_err = max(max_decomp_err, dec_s2d.decomp_max_abs_err)
                        arm_diag[(arch, "distill_2d_r2")][s_idx, f_idx] = r2_d2d
                        arm_diag[(arch, "distill_2d_student_phase_var_frac")][s_idx, f_idx] = dec_s2d.phase_var_frac

                        # Matched-dim (d) 1x student: orbit_distill_1x_d (exact 1.000x FLOPs & params!).
                        stud_d, z_dist_d = fit_orbit_distill_student(
                            arch, x_all_t, odt.target_d_all[fit_rows], fit_rows,
                            out_dim=d,
                            seed=base_seed + 4000,
                            epochs=cfg.distill_epochs_uci,
                            batch_size=bs_dist,
                            cfg=cfg,
                        )
                        z_sd_sh = encode_all_shifts_cached(
                            arch, stud_d,
                            x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                            out_dim=d, batch_size=cfg.encode_batch_size,
                        )
                        dec_sd = compute_phase_covariance_decomposition(z_sd_sh[held_rows], weights=w_held_bal)
                        max_decomp_err = max(max_decomp_err, dec_sd.decomp_max_abs_err)
                        arm_diag[(arch, "distill_d_r2")][s_idx, f_idx] = weighted_r2(
                            odt.target_d_all[held_rows], z_dist_d[held_rows], w_held_bal
                        )
                        arm_diag[(arch, "distill_d_pca_evf")][s_idx, f_idx] = odt.pca_explained_var_frac
                        arm_diag[(arch, "distill_d_student_phase_var_frac")][s_idx, f_idx] = dec_sd.phase_var_frac
                        dd_pr = evaluate_frozen_probes(
                            z_dist_d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 38000, cfg=exp084_cfg,
                        )
                        for p in ALL_PROBES:
                            arm_correct[(arch, ArmName.ORBIT_DISTILL_1X_D, p)][s_idx, f_idx] = dd_pr[p]

                # --- Part A Control (b): Matched-dim B_shift_avg_2d ---
                _, z_b2d, y_b2d_pred = fit_pretext_encoder(
                    arch, x_all_t, alpha_targets[idx_alpha0], fit_rows, held_rows,
                    bottleneck_dim=2 * d,
                    seed=base_seed + 5000,
                    epochs=ep_pre,
                    batch_size=cfg.batch_size_uci,
                    cfg=cfg,
                )
                arm_diag[(arch, "b2d_gyro_r2")][s_idx, f_idx] = float(
                    total_and_parts(y_std[held_rows], y_b2d_pred, test_means)["explained"].mean()
                )
                b2d_pr = evaluate_frozen_probes(
                    z_b2d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                    probe_seed=base_seed + 42000, cfg=exp084_cfg,
                )
                for p in ALL_PROBES:
                    arm_correct[(arch, ArmName.B_SHIFT_AVG_2D, p)][s_idx, f_idx] = b2d_pr[p]

                # --- Part A Control (c): 1-stage aux_orbit_joint (A_sync + orbit invariance) ---
                aux_model, z_aux_2d, y_aux_pred = fit_aux_orbit_joint(
                    arch, x_all_t,
                    None if arch is ArchName.CNN1D_6 else x_feat_shifts_fit_t,
                    y_sync_fit, fit_rows, held_rows,
                    half_dim=d,
                    seed=base_seed + 6000,
                    epochs=cfg.aux_epochs_uci,
                    batch_size=bs_dist,
                    cfg=cfg,
                )
                arm_diag[(arch, "aux_joint_gyro_r2")][s_idx, f_idx] = float(
                    total_and_parts(y_std[held_rows], y_aux_pred, test_means)["explained"].mean()
                )
                z_aux_sh = encode_all_shifts_cached(
                    arch, aux_model.encoder,
                    x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                    out_dim=2 * d, batch_size=cfg.encode_batch_size,
                )
                dec_aux_sync = compute_phase_covariance_decomposition(z_aux_sh[held_rows, :, :d], weights=w_held_bal)
                dec_aux_inv = compute_phase_covariance_decomposition(z_aux_sh[held_rows, :, d:], weights=w_held_bal)
                max_decomp_err = max(max_decomp_err, dec_aux_sync.decomp_max_abs_err, dec_aux_inv.decomp_max_abs_err)
                arm_diag[(arch, "aux_joint_sync_phase_var_frac")][s_idx, f_idx] = dec_aux_sync.phase_var_frac
                arm_diag[(arch, "aux_joint_inv_phase_var_frac")][s_idx, f_idx] = dec_aux_inv.phase_var_frac

                aux2d_pr = evaluate_frozen_probes(
                    z_aux_2d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                    probe_seed=base_seed + 46000, cfg=exp084_cfg,
                )
                auxinv_pr = evaluate_frozen_probes(
                    z_aux_2d[:, d:], support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                    probe_seed=base_seed + 49000, cfg=exp084_cfg,
                )
                for p in ALL_PROBES:
                    arm_correct[(arch, ArmName.AUX_ORBIT_JOINT_2D, p)][s_idx, f_idx] = aux2d_pr[p]
                    arm_correct[(arch, ArmName.AUX_ORBIT_JOINT_INV_D, p)][s_idx, f_idx] = auxinv_pr[p]

    # --- Aggregate UCI HAR metrics ---
    draws = np.random.default_rng(7600).integers(0, 9, size=(cfg.bootstrap_draws, 9))

    def acc_cube(corr_sfw: Float) -> Float:
        by_cell = np.stack([
            [cell_means(test_means, corr_sfw[s, f]) for f in range(n_folds)]
            for s in range(n_seeds)
        ])
        return by_cell.mean(axis=3)

    baselines_out: dict[str, Any] = {}
    baseline_cubes: dict[tuple[str, ProbeName], Float] = {}
    for b_name in ("simple_6", "summary_15"):
        baselines_out[b_name] = {}
        for p in ALL_PROBES:
            ac = acc_cube(baseline_correct[(b_name, p)])
            baseline_cubes[(b_name, p)] = ac
            baselines_out[b_name][p.value] = {
                "accuracy": float(ac.mean()),
                "accuracy_pct": float(ac.mean() * 100.0),
                "seed_accuracies": [float(v) for v in ac.mean(axis=(1, 2))],
                "seed_std": float(ac.mean(axis=(1, 2)).std(ddof=0)),
            }

    arch_results: dict[str, Any] = {}
    pooled_alpha_train_pvf: list[float] = []
    pooled_alpha_held_pvf: list[float] = []
    pooled_alpha_lin_acc: list[float] = []

    for arch in NEURAL_ARCHS:
        # 1. Alpha-sweep summary & unlabeled early warning.
        alpha_curve_out: dict[str, Any] = {}
        tr_pvf_c, he_pvf_c, tr_er_c, he_er_c, tr_pw_c, he_pw_c = [], [], [], [], [], []
        lin_acc_c, gyro_c, dis_lin_c = [], [], []
        per_person_pvf_mat = np.zeros((n_alphas, 9), dtype=np.float64)
        per_person_lin_mat = np.zeros((n_alphas, 9), dtype=np.float64)

        for ai, alpha in enumerate(cfg.alphas):
            ak = alpha_key(alpha)
            raw_p_out = {}
            for p in ALL_PROBES:
                ac_r = acc_cube(alpha_raw_correct[(arch, ai, p)])
                raw_p_out[p.value] = {"accuracy": float(ac_r.mean()), "accuracy_pct": float(ac_r.mean() * 100.0)}
                if p is ProbeName.LINEAR:
                    lin_acc_c.append(float(ac_r.mean()))
                    per_person_lin_mat[ai] = ac_r.mean(axis=(0, 1))
            ac_t_lin = acc_cube(alpha_teacher_lin_correct[(arch, ai)])
            ac_d_lin = acc_cube(alpha_distill_lin_correct[(arch, ai)])
            dis_lin_c.append(float(ac_d_lin.mean()))
            tea_p_out = {ProbeName.LINEAR.value: {"accuracy": float(ac_t_lin.mean()), "accuracy_pct": float(ac_t_lin.mean() * 100.0)}}
            dis_p_out = {ProbeName.LINEAR.value: {"accuracy": float(ac_d_lin.mean()), "accuracy_pct": float(ac_d_lin.mean() * 100.0)}}

            tr_pvf = float(alpha_geom_pooled[(arch, ai, "train_phase_var_frac")].mean())
            he_pvf = float(alpha_geom_pooled[(arch, ai, "held_phase_var_frac")].mean())
            tr_er = float(alpha_geom_pooled[(arch, ai, "train_eff_rank_phase_norm")].mean())
            he_er = float(alpha_geom_pooled[(arch, ai, "held_eff_rank_phase_norm")].mean())
            tr_pw = float(alpha_geom_pooled[(arch, ai, "train_phase_weighted_rank_norm")].mean())
            he_pw = float(alpha_geom_pooled[(arch, ai, "held_phase_weighted_rank_norm")].mean())
            g_r2 = float(alpha_gyro_r2[(arch, ai)].mean())

            tr_pvf_c.append(tr_pvf)
            he_pvf_c.append(he_pvf)
            tr_er_c.append(tr_er)
            he_er_c.append(he_er)
            tr_pw_c.append(tr_pw)
            he_pw_c.append(he_pw)
            gyro_c.append(g_r2)
            per_person_pvf_mat[ai] = alpha_geom_person[(arch, ai, "held_phase_var_frac")].mean(axis=(0, 1))

            pooled_alpha_train_pvf.append(tr_pvf)
            pooled_alpha_held_pvf.append(he_pvf)
            pooled_alpha_lin_acc.append(lin_acc_c[-1])

            alpha_curve_out[ak] = {
                "alpha": float(alpha),
                "gyro_r2": g_r2,
                "gyro_r2_pct": g_r2 * 100.0,
                "train_phase_var_frac": tr_pvf,
                "held_phase_var_frac": he_pvf,
                "train_eff_rank_phase_norm": tr_er,
                "held_eff_rank_phase_norm": he_er,
                "train_phase_weighted_rank_norm": tr_pw,
                "held_phase_weighted_rank_norm": he_pw,
                "distill_2d_r2": float(alpha_geom_pooled[(arch, ai, "distill_2d_r2")].mean()),
                "single_pass_raw": raw_p_out,
                "teacher_orbit_16x_mean_amp": tea_p_out,
                "orbit_distill_1x_2d": dis_p_out,
            }

        early_warning = _summarize_early_warning_for_arch(
            alphas=cfg.alphas,
            train_pvf_curve=tr_pvf_c,
            held_pvf_curve=he_pvf_c,
            train_erpn_curve=tr_er_c,
            held_erpn_curve=he_er_c,
            train_pwrn_curve=tr_pw_c,
            held_pwrn_curve=he_pw_c,
            lin_acc_curve=lin_acc_c,
            gyro_r2_curve=gyro_c,
            distill_lin_acc_curve=dis_lin_c,
            per_person_held_pvf=per_person_pvf_mat,
            per_person_lin_acc=per_person_lin_mat,
        )

        # 2. Part A rescue-arm summaries & paired contrasts.
        arm_cubes = {
            (arm, p): acc_cube(arm_correct[(arch, arm, p)])
            for arm in ALL_RESCUE_ARMS for p in ALL_PROBES
        }
        arms_out: dict[str, Any] = {}
        for arm in ALL_RESCUE_ARMS:
            arms_out[arm.value] = {
                p.value: {
                    "accuracy": float(arm_cubes[(arm, p)].mean()),
                    "accuracy_pct": float(arm_cubes[(arm, p)].mean() * 100.0),
                    "seed_accuracies": [float(v) for v in arm_cubes[(arm, p)].mean(axis=(1, 2))],
                    "seed_std": float(arm_cubes[(arm, p)].mean(axis=(1, 2)).std(ddof=0)),
                }
                for p in ALL_PROBES
            }

        def pair_contrast(arm_hi: ArmName, arm_lo: ArmName) -> dict[str, Any]:
            out_p: dict[str, Any] = {}
            for p in ALL_PROBES:
                delta = arm_cubes[(arm_hi, p)] - arm_cubes[(arm_lo, p)]
                flips = arm_correct[(arch, arm_hi, p)] - arm_correct[(arch, arm_lo, p)]
                out_p[p.value] = _uci_contrast(delta, draws, flips, test_means)
            return out_p

        def vs_baseline_contrast(arm_hi: ArmName, base_name: str) -> dict[str, Any]:
            out_p: dict[str, Any] = {}
            for p in ALL_PROBES:
                delta = arm_cubes[(arm_hi, p)] - baseline_cubes[(base_name, p)]
                flips = arm_correct[(arch, arm_hi, p)] - baseline_correct[(base_name, p)]
                out_p[p.value] = _uci_contrast(delta, draws, flips, test_means)
            return out_p

        # Compute distillation capture fraction relative to 16x teacher [mean, amp] gain over A_sync_raw.
        teacher_gain = pair_contrast(ArmName.TEACHER_ORBIT_16X_MEAN_AMP, ArmName.A_SYNC_RAW)
        dist2d_gain = pair_contrast(ArmName.ORBIT_DISTILL_1X_2D, ArmName.A_SYNC_RAW)
        distd_gain = pair_contrast(ArmName.ORBIT_DISTILL_1X_D, ArmName.A_SYNC_RAW)
        aux2d_gain = pair_contrast(ArmName.AUX_ORBIT_JOINT_2D, ArmName.A_SYNC_RAW)
        auxinv_gain = pair_contrast(ArmName.AUX_ORBIT_JOINT_INV_D, ArmName.A_SYNC_RAW)
        for p in ALL_PROBES:
            denom = float(teacher_gain[p.value]["mean"])
            for gdict in (dist2d_gain, distd_gain, aux2d_gain, auxinv_gain):
                gdict[p.value]["teacher_16x_capture_frac"] = (
                    float(gdict[p.value]["mean"] / denom) if abs(denom) > 1e-12 else 0.0
                )

        arch_results[arch.value] = {
            "arm_costs": describe_all_arm_costs(arch, cfg),
            "pretext_A_minus_B_gyro_r2": _uci_contrast(
                alpha_gyro_r2[(arch, idx_alpha1)] - alpha_gyro_r2[(arch, idx_alpha0)], draws
            ),
            "alpha_1_gyro_r2": float(alpha_gyro_r2[(arch, idx_alpha1)].mean()),
            "alpha_0_gyro_r2": float(alpha_gyro_r2[(arch, idx_alpha0)].mean()),
            "alpha_sweep": alpha_curve_out,
            "early_warning": early_warning,
            "rescue_arms": arms_out,
            "rescue_diagnostics": {k: float(arm_diag[(arch, k)].mean()) for k in (
                "distill_2d_r2", "distill_d_r2", "distill_d_pca_evf",
                "distill_2d_student_phase_var_frac", "distill_d_student_phase_var_frac",
                "aux_joint_gyro_r2", "aux_joint_sync_phase_var_frac", "aux_joint_inv_phase_var_frac",
                "b2d_gyro_r2",
            )},
            "contrasts": {
                "raw_B_d_minus_A_raw": pair_contrast(ArmName.B_SHIFT_AVG_D, ArmName.A_SYNC_RAW),
                "B_2d_minus_B_d": pair_contrast(ArmName.B_SHIFT_AVG_2D, ArmName.B_SHIFT_AVG_D),
                "teacher_16x_mean_amp_minus_A_raw": teacher_gain,
                "orbit_distill_1x_2d_minus_A_raw": dist2d_gain,
                "orbit_distill_1x_d_minus_A_raw": distd_gain,
                "aux_orbit_joint_2d_minus_A_raw": aux2d_gain,
                "aux_orbit_joint_inv_d_minus_A_raw": auxinv_gain,
                "orbit_distill_1x_2d_minus_B_d": pair_contrast(ArmName.ORBIT_DISTILL_1X_2D, ArmName.B_SHIFT_AVG_D),
                "orbit_distill_1x_2d_minus_B_2d": pair_contrast(ArmName.ORBIT_DISTILL_1X_2D, ArmName.B_SHIFT_AVG_2D),
                "orbit_distill_1x_d_minus_B_d": pair_contrast(ArmName.ORBIT_DISTILL_1X_D, ArmName.B_SHIFT_AVG_D),
                "orbit_distill_1x_2d_minus_teacher_16x": pair_contrast(
                    ArmName.ORBIT_DISTILL_1X_2D, ArmName.TEACHER_ORBIT_16X_MEAN_AMP
                ),
                "orbit_distill_1x_2d_minus_aux_joint_2d": pair_contrast(
                    ArmName.ORBIT_DISTILL_1X_2D, ArmName.AUX_ORBIT_JOINT_2D
                ),
                "orbit_distill_1x_2d_minus_summary_15": vs_baseline_contrast(
                    ArmName.ORBIT_DISTILL_1X_2D, "summary_15"
                ),
                "orbit_distill_1x_2d_minus_simple_6": vs_baseline_contrast(
                    ArmName.ORBIT_DISTILL_1X_2D, "simple_6"
                ),
                "aux_orbit_joint_2d_minus_B_2d": pair_contrast(
                    ArmName.AUX_ORBIT_JOINT_2D, ArmName.B_SHIFT_AVG_2D
                ),
            },
        }

    return {
        "archive": ArchiveName.UCI_HAR.value,
        "held_out_people": 9,
        "folds_evaluated": list(cfg.uci_folds),
        "seeds": list(cfg.seeds),
        "alphas": list(cfg.alphas),
        "train_windows": int(len(train.label)),
        "test_windows": int(len(test.label)),
        "max_decomp_err": float(max_decomp_err),
        "anchor_check": anchor_check,
        "zero_pretext_baselines": baselines_out,
        "pooled_early_warning": {
            "n_operating_points": len(pooled_alpha_lin_acc),
            "spearman_train_phase_var_vs_linear_acc": spearman_rho(pooled_alpha_train_pvf, pooled_alpha_lin_acc),
            "spearman_held_phase_var_vs_linear_acc": spearman_rho(pooled_alpha_held_pvf, pooled_alpha_lin_acc),
        },
        "architectures": arch_results,
        "split_audits": split_audits,
    }


def run_motionsense(
    archive: motion_sense.Archive,
    cfg: Exp088Config,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full EXP-088 alpha-sweep & 1x orbit-distillation rescue on MotionSense (24 people)."""
    archive.validate()
    groups = np.random.default_rng(7800).permutation(np.arange(1, motion_sense.N + 1)).reshape(8, 3)
    n_seeds = len(cfg.seeds)
    n_inner = cfg.ms_inner_folds_per_group
    n_alphas = len(cfg.alphas)
    if not 1 <= n_inner <= FOLDS:
        raise ValueError(f"ms_inner_folds_per_group must be in 1..{FOLDS}, got {n_inner}")
    exp084_cfg = cfg.to_exp084_config()

    # Matched-subset linear_6 anchor tracking across the 8 disjoint triples.
    lin_acc_a = np.zeros((8, n_inner, 3), dtype=np.float64)
    lin_acc_b = np.zeros((8, n_inner, 3), dtype=np.float64)
    lin_r2_a = np.zeros((8, n_inner, 3), dtype=np.float64)
    lin_r2_b = np.zeros((8, n_inner, 3), dtype=np.float64)

    baseline_acc: dict[tuple[str, ProbeName], Float] = {
        (b, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for b in ("simple_6", "summary_15") for p in ALL_PROBES
    }
    alpha_raw_acc: dict[tuple[ArchName, int, ProbeName], Float] = {
        (a, ai, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas) for p in ALL_PROBES
    }
    alpha_teacher_lin_acc: dict[tuple[ArchName, int], Float] = {
        (a, ai): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
    }
    alpha_distill_lin_acc: dict[tuple[ArchName, int], Float] = {
        (a, ai): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
    }
    alpha_gyro_r2: dict[tuple[ArchName, int], Float] = {
        (a, ai): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
    }
    alpha_geom_pooled: dict[tuple[ArchName, int, str], Float] = {
        (a, ai, k): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
        for k in (
            "train_phase_var_frac", "held_phase_var_frac",
            "train_eff_rank_phase_norm", "held_eff_rank_phase_norm",
            "train_phase_weighted_rank_norm", "held_phase_weighted_rank_norm",
            "distill_2d_r2",
        )
    }
    alpha_geom_person: dict[tuple[ArchName, int, str], Float] = {
        (a, ai, k): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for ai in range(n_alphas)
        for k in ("held_phase_var_frac", "held_eff_rank_phase_norm", "held_phase_weighted_rank_norm")
    }

    arm_acc: dict[tuple[ArchName, ArmName, ProbeName], Float] = {
        (a, arm, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for arm in ALL_RESCUE_ARMS for p in ALL_PROBES
    }
    arm_diag: dict[tuple[ArchName, str], Float] = {
        (a, k): np.zeros((n_seeds, 8, n_inner), dtype=np.float64)
        for a in NEURAL_ARCHS
        for k in (
            "distill_2d_r2", "distill_d_r2", "distill_d_pca_evf",
            "distill_2d_student_phase_var_frac", "distill_d_student_phase_var_frac",
            "aux_joint_gyro_r2", "aux_joint_sync_phase_var_frac", "aux_joint_inv_phase_var_frac",
            "b2d_gyro_r2",
        )
    }

    # Window-level paired rescues/damage for all primary MotionSense contrasts.
    contrast_specs: tuple[tuple[str, ArmName, ArmName | str], ...] = (
        ("raw_B_d_minus_A_raw", ArmName.B_SHIFT_AVG_D, ArmName.A_SYNC_RAW),
        ("B_2d_minus_B_d", ArmName.B_SHIFT_AVG_2D, ArmName.B_SHIFT_AVG_D),
        ("teacher_16x_mean_amp_minus_A_raw", ArmName.TEACHER_ORBIT_16X_MEAN_AMP, ArmName.A_SYNC_RAW),
        ("orbit_distill_1x_2d_minus_A_raw", ArmName.ORBIT_DISTILL_1X_2D, ArmName.A_SYNC_RAW),
        ("orbit_distill_1x_d_minus_A_raw", ArmName.ORBIT_DISTILL_1X_D, ArmName.A_SYNC_RAW),
        ("aux_orbit_joint_2d_minus_A_raw", ArmName.AUX_ORBIT_JOINT_2D, ArmName.A_SYNC_RAW),
        ("aux_orbit_joint_inv_d_minus_A_raw", ArmName.AUX_ORBIT_JOINT_INV_D, ArmName.A_SYNC_RAW),
        ("orbit_distill_1x_2d_minus_B_d", ArmName.ORBIT_DISTILL_1X_2D, ArmName.B_SHIFT_AVG_D),
        ("orbit_distill_1x_2d_minus_B_2d", ArmName.ORBIT_DISTILL_1X_2D, ArmName.B_SHIFT_AVG_2D),
        ("orbit_distill_1x_d_minus_B_d", ArmName.ORBIT_DISTILL_1X_D, ArmName.B_SHIFT_AVG_D),
        ("orbit_distill_1x_2d_minus_teacher_16x", ArmName.ORBIT_DISTILL_1X_2D, ArmName.TEACHER_ORBIT_16X_MEAN_AMP),
        ("orbit_distill_1x_2d_minus_aux_joint_2d", ArmName.ORBIT_DISTILL_1X_2D, ArmName.AUX_ORBIT_JOINT_2D),
        ("orbit_distill_1x_2d_minus_summary_15", ArmName.ORBIT_DISTILL_1X_2D, "summary_15"),
        ("orbit_distill_1x_2d_minus_simple_6", ArmName.ORBIT_DISTILL_1X_2D, "simple_6"),
        ("aux_orbit_joint_2d_minus_B_2d", ArmName.AUX_ORBIT_JOINT_2D, ArmName.B_SHIFT_AVG_2D),
    )
    rescues_c: dict[tuple[ArchName, str, ProbeName], Float] = {
        (a, cname, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for cname, _, _ in contrast_specs for p in ALL_PROBES
    }
    damage_c: dict[tuple[ArchName, str, ProbeName], Float] = {
        (a, cname, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in NEURAL_ARCHS for cname, _, _ in contrast_specs for p in ALL_PROBES
    }
    counts_c: dict[tuple[ArchName, str, ProbeName], list[int]] = {
        (a, cname, p): [0, 0]
        for a in NEURAL_ARCHS for cname, _, _ in contrast_specs for p in ALL_PROBES
    }

    split_audits: list[dict[str, Any]] = []
    seen_people: list[int] = []
    seen_windows = 0
    max_decomp_err = 0.0
    idx_alpha0 = cfg.alphas.index(0.0)
    idx_alpha1 = cfg.alphas.index(1.0)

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

            y_sync_fit = y_std[fit_rows]
            alpha_targets = [mix_pretext_targets(y_sync_fit, a) for a in cfg.alphas]

            # Fast linear_6 anchor on this triple.
            for tag, yt in (("A", alpha_targets[idx_alpha1]), ("B", alpha_targets[idx_alpha0])):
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
            x_feat_shifts_fit_t = [t[fit_rows].contiguous() for t in x_feat_shifts_t]
            x_raw_std_t = torch.from_numpy(np.ascontiguousarray(x_raw_std, dtype=np.float32))

            for s_idx, seed in enumerate(cfg.seeds):
                base_seed = seed + 1000 * g_idx + 100 * k_idx
                base_corr_unit: dict[tuple[str, ProbeName], Float] = {}
                for b_name, b_feat, b_off in (("simple_6", s_std, 10000), ("summary_15", sum15_std, 15000)):
                    b_probes = evaluate_frozen_probes(
                        b_feat, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=base_seed + b_off, cfg=exp084_cfg,
                    )
                    for p_name, c_vec in b_probes.items():
                        base_corr_unit[(b_name, p_name)] = c_vec
                        baseline_acc[(b_name, p_name)][s_idx, g_idx, k_idx] = cell_means(test_means, c_vec).mean(axis=1)

                for arch in NEURAL_ARCHS:
                    d = _arch_dim(arch)
                    x_all_t = x_raw_std_t if arch is ArchName.CNN1D_6 else x_feat_shifts_t[0]
                    ep_pre = _pretext_epochs(arch, True, cfg)
                    bs_dist = _distill_batch_size(arch, True, cfg)
                    arm_corr_unit: dict[tuple[ArmName, ProbeName], Float] = {}

                    for ai, alpha in enumerate(cfg.alphas):
                        model, z_raw, y_pred_held = fit_pretext_encoder(
                            arch, x_all_t, alpha_targets[ai], fit_rows, held_rows,
                            bottleneck_dim=d,
                            seed=base_seed + ai * 13,
                            epochs=ep_pre,
                            batch_size=cfg.batch_size_ms,
                            cfg=cfg,
                        )
                        z_shifts = encode_all_shifts_cached(
                            arch, model.encoder,
                            x_feat_shifts_t=x_feat_shifts_t,
                            x_raw_std_t=x_raw_std_t,
                            out_dim=d,
                            batch_size=cfg.encode_batch_size,
                        )
                        if not np.allclose(z_shifts[:, 0, :], z_raw, atol=1e-5):
                            raise ValueError(f"{arch.value} alpha={alpha} shift=0 mismatch on MotionSense")

                        parts = total_and_parts(y_std[held_rows], y_pred_held, test_means)
                        alpha_gyro_r2[(arch, ai)][s_idx, g_idx, k_idx] = parts["explained"]

                        dec_tr = compute_phase_covariance_decomposition(z_shifts[fit_rows], weights=None)
                        dec_he = compute_phase_covariance_decomposition(z_shifts[held_rows], weights=w_held_bal)
                        pvf_p, erpn_p, pwrn_p, p_err = _per_person_phase_metrics(z_shifts, held_rows, test_means)
                        max_decomp_err = max(max_decomp_err, dec_tr.decomp_max_abs_err, dec_he.decomp_max_abs_err, p_err)

                        alpha_geom_pooled[(arch, ai, "train_phase_var_frac")][s_idx, g_idx, k_idx] = dec_tr.phase_var_frac
                        alpha_geom_pooled[(arch, ai, "held_phase_var_frac")][s_idx, g_idx, k_idx] = dec_he.phase_var_frac
                        alpha_geom_pooled[(arch, ai, "train_eff_rank_phase_norm")][s_idx, g_idx, k_idx] = dec_tr.eff_rank_phase_norm
                        alpha_geom_pooled[(arch, ai, "held_eff_rank_phase_norm")][s_idx, g_idx, k_idx] = dec_he.eff_rank_phase_norm
                        alpha_geom_pooled[(arch, ai, "train_phase_weighted_rank_norm")][s_idx, g_idx, k_idx] = dec_tr.phase_weighted_rank_norm
                        alpha_geom_pooled[(arch, ai, "held_phase_weighted_rank_norm")][s_idx, g_idx, k_idx] = dec_he.phase_weighted_rank_norm
                        alpha_geom_person[(arch, ai, "held_phase_var_frac")][s_idx, g_idx, k_idx] = pvf_p
                        alpha_geom_person[(arch, ai, "held_eff_rank_phase_norm")][s_idx, g_idx, k_idx] = erpn_p
                        alpha_geom_person[(arch, ai, "held_phase_weighted_rank_norm")][s_idx, g_idx, k_idx] = pwrn_p

                        odt = build_orbit_distill_targets(z_shifts, fit_rows)
                        stud_2d, z_dist_2d = fit_orbit_distill_student(
                            arch, x_all_t, odt.target_2d_all[fit_rows], fit_rows,
                            out_dim=2 * d,
                            seed=base_seed + 3000 + ai * 13,
                            epochs=cfg.distill_epochs_ms,
                            batch_size=bs_dist,
                            cfg=cfg,
                        )
                        r2_d2d = weighted_r2(odt.target_2d_all[held_rows], z_dist_2d[held_rows], w_held_bal)
                        alpha_geom_pooled[(arch, ai, "distill_2d_r2")][s_idx, g_idx, k_idx] = r2_d2d

                        raw_pr = evaluate_frozen_probes(
                            z_raw, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 20000 + ai * 31, cfg=exp084_cfg,
                        )
                        for p in ALL_PROBES:
                            alpha_raw_acc[(arch, ai, p)][s_idx, g_idx, k_idx] = cell_means(test_means, raw_pr[p]).mean(axis=1)

                        if ai == idx_alpha0:
                            for p in ALL_PROBES:
                                arm_corr_unit[(ArmName.B_SHIFT_AVG_D, p)] = raw_pr[p]

                        if ai == idx_alpha1:
                            tea_pr = evaluate_frozen_probes(
                                odt.z_mean_amp_all, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                                probe_seed=base_seed + 25000 + ai * 31, cfg=exp084_cfg,
                            )
                            dis_pr = evaluate_frozen_probes(
                                z_dist_2d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                                probe_seed=base_seed + 30000 + ai * 31, cfg=exp084_cfg,
                            )
                            alpha_teacher_lin_acc[(arch, ai)][s_idx, g_idx, k_idx] = cell_means(
                                test_means, tea_pr[ProbeName.LINEAR]
                            ).mean(axis=1)
                            alpha_distill_lin_acc[(arch, ai)][s_idx, g_idx, k_idx] = cell_means(
                                test_means, dis_pr[ProbeName.LINEAR]
                            ).mean(axis=1)
                            for p in ALL_PROBES:
                                arm_corr_unit[(ArmName.A_SYNC_RAW, p)] = raw_pr[p]
                                arm_corr_unit[(ArmName.TEACHER_ORBIT_16X_MEAN_AMP, p)] = tea_pr[p]
                                arm_corr_unit[(ArmName.ORBIT_DISTILL_1X_2D, p)] = dis_pr[p]
                        else:
                            t_lin = classify(
                                odt.z_mean_amp_all[support_rows], train.label[support_rows], w_sup,
                                odt.z_mean_amp_all[held_rows],
                            )
                            d_lin = classify(
                                z_dist_2d[support_rows], train.label[support_rows], w_sup,
                                z_dist_2d[held_rows],
                            )
                            alpha_teacher_lin_acc[(arch, ai)][s_idx, g_idx, k_idx] = cell_means(
                                test_means, (t_lin == test.label).astype(np.float64)
                            ).mean(axis=1)
                            alpha_distill_lin_acc[(arch, ai)][s_idx, g_idx, k_idx] = cell_means(
                                test_means, (d_lin == test.label).astype(np.float64)
                            ).mean(axis=1)

                        if ai == idx_alpha1:

                            tmean_pr = evaluate_frozen_probes(
                                odt.z_mean_all, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                                probe_seed=base_seed + 35000, cfg=exp084_cfg,
                            )
                            for p in ALL_PROBES:
                                arm_corr_unit[(ArmName.TEACHER_ORBIT_16X_MEAN, p)] = tmean_pr[p]

                            z_s2d_sh = encode_all_shifts_cached(
                                arch, stud_2d,
                                x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                                out_dim=2 * d, batch_size=cfg.encode_batch_size,
                            )
                            dec_s2d = compute_phase_covariance_decomposition(z_s2d_sh[held_rows], weights=w_held_bal)
                            max_decomp_err = max(max_decomp_err, dec_s2d.decomp_max_abs_err)
                            arm_diag[(arch, "distill_2d_r2")][s_idx, g_idx, k_idx] = r2_d2d
                            arm_diag[(arch, "distill_2d_student_phase_var_frac")][s_idx, g_idx, k_idx] = dec_s2d.phase_var_frac

                            stud_d, z_dist_d = fit_orbit_distill_student(
                                arch, x_all_t, odt.target_d_all[fit_rows], fit_rows,
                                out_dim=d,
                                seed=base_seed + 4000,
                                epochs=cfg.distill_epochs_ms,
                                batch_size=bs_dist,
                                cfg=cfg,
                            )
                            z_sd_sh = encode_all_shifts_cached(
                                arch, stud_d,
                                x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                                out_dim=d, batch_size=cfg.encode_batch_size,
                            )
                            dec_sd = compute_phase_covariance_decomposition(z_sd_sh[held_rows], weights=w_held_bal)
                            max_decomp_err = max(max_decomp_err, dec_sd.decomp_max_abs_err)
                            arm_diag[(arch, "distill_d_r2")][s_idx, g_idx, k_idx] = weighted_r2(
                                odt.target_d_all[held_rows], z_dist_d[held_rows], w_held_bal
                            )
                            arm_diag[(arch, "distill_d_pca_evf")][s_idx, g_idx, k_idx] = odt.pca_explained_var_frac
                            arm_diag[(arch, "distill_d_student_phase_var_frac")][s_idx, g_idx, k_idx] = dec_sd.phase_var_frac
                            dd_pr = evaluate_frozen_probes(
                                z_dist_d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                                probe_seed=base_seed + 38000, cfg=exp084_cfg,
                            )
                            for p in ALL_PROBES:
                                arm_corr_unit[(ArmName.ORBIT_DISTILL_1X_D, p)] = dd_pr[p]

                    # Part A Control (b): Matched-dim B_shift_avg_2d.
                    _, z_b2d, y_b2d_pred = fit_pretext_encoder(
                        arch, x_all_t, alpha_targets[idx_alpha0], fit_rows, held_rows,
                        bottleneck_dim=2 * d,
                        seed=base_seed + 5000,
                        epochs=ep_pre,
                        batch_size=cfg.batch_size_ms,
                        cfg=cfg,
                    )
                    arm_diag[(arch, "b2d_gyro_r2")][s_idx, g_idx, k_idx] = float(
                        total_and_parts(y_std[held_rows], y_b2d_pred, test_means)["explained"].mean()
                    )
                    b2d_pr = evaluate_frozen_probes(
                        z_b2d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=base_seed + 42000, cfg=exp084_cfg,
                    )
                    for p in ALL_PROBES:
                        arm_corr_unit[(ArmName.B_SHIFT_AVG_2D, p)] = b2d_pr[p]

                    # Part A Control (c): 1-stage aux_orbit_joint.
                    aux_model, z_aux_2d, y_aux_pred = fit_aux_orbit_joint(
                        arch, x_all_t,
                        None if arch is ArchName.CNN1D_6 else x_feat_shifts_fit_t,
                        y_sync_fit, fit_rows, held_rows,
                        half_dim=d,
                        seed=base_seed + 6000,
                        epochs=cfg.aux_epochs_ms,
                        batch_size=bs_dist,
                        cfg=cfg,
                    )
                    arm_diag[(arch, "aux_joint_gyro_r2")][s_idx, g_idx, k_idx] = float(
                        total_and_parts(y_std[held_rows], y_aux_pred, test_means)["explained"].mean()
                    )
                    z_aux_sh = encode_all_shifts_cached(
                        arch, aux_model.encoder,
                        x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t,
                        out_dim=2 * d, batch_size=cfg.encode_batch_size,
                    )
                    dec_aux_sync = compute_phase_covariance_decomposition(z_aux_sh[held_rows, :, :d], weights=w_held_bal)
                    dec_aux_inv = compute_phase_covariance_decomposition(z_aux_sh[held_rows, :, d:], weights=w_held_bal)
                    max_decomp_err = max(max_decomp_err, dec_aux_sync.decomp_max_abs_err, dec_aux_inv.decomp_max_abs_err)
                    arm_diag[(arch, "aux_joint_sync_phase_var_frac")][s_idx, g_idx, k_idx] = dec_aux_sync.phase_var_frac
                    arm_diag[(arch, "aux_joint_inv_phase_var_frac")][s_idx, g_idx, k_idx] = dec_aux_inv.phase_var_frac

                    aux2d_pr = evaluate_frozen_probes(
                        z_aux_2d, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=base_seed + 46000, cfg=exp084_cfg,
                    )
                    auxinv_pr = evaluate_frozen_probes(
                        z_aux_2d[:, d:], support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=base_seed + 49000, cfg=exp084_cfg,
                    )
                    for p in ALL_PROBES:
                        arm_corr_unit[(ArmName.AUX_ORBIT_JOINT_2D, p)] = aux2d_pr[p]
                        arm_corr_unit[(ArmName.AUX_ORBIT_JOINT_INV_D, p)] = auxinv_pr[p]

                    # Record per-arm accuracies and paired window flips for every contrast.
                    for arm in ALL_RESCUE_ARMS:
                        for p in ALL_PROBES:
                            arm_acc[(arch, arm, p)][s_idx, g_idx, k_idx] = cell_means(
                                test_means, arm_corr_unit[(arm, p)]
                            ).mean(axis=1)

                    for cname, hi_arm, lo_ref in contrast_specs:
                        for p in ALL_PROBES:
                            c_hi = arm_corr_unit[(hi_arm, p)]
                            c_lo = arm_corr_unit[(lo_ref, p)] if isinstance(lo_ref, ArmName) else base_corr_unit[(lo_ref, p)]
                            flips = c_hi - c_lo
                            rescues_c[(arch, cname, p)][s_idx, g_idx, k_idx] = cell_means(test_means, flips == 1.0).mean(axis=1)
                            damage_c[(arch, cname, p)][s_idx, g_idx, k_idx] = cell_means(test_means, flips == -1.0).mean(axis=1)
                            counts_c[(arch, cname, p)][0] += int((flips > 0).sum())
                            counts_c[(arch, cname, p)][1] += int((flips < 0).sum())

    if sorted(seen_people) != list(range(1, motion_sense.N + 1)) or seen_windows != len(archive.data.person):
        raise ValueError("MotionSense held-out triples failed to partition all 24 people")

    draws = np.random.default_rng(7801).integers(0, 8, size=(cfg.bootstrap_draws, 8))

    # MotionSense matched-subset linear_6 anchor check.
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
            for p in ALL_PROBES
        }
        for b_name in ("simple_6", "summary_15")
    }

    arch_results: dict[str, Any] = {}
    pooled_alpha_train_pvf: list[float] = []
    pooled_alpha_held_pvf: list[float] = []
    pooled_alpha_lin_acc: list[float] = []

    for arch in NEURAL_ARCHS:
        alpha_curve_out: dict[str, Any] = {}
        tr_pvf_c, he_pvf_c, tr_er_c, he_er_c, tr_pw_c, he_pw_c = [], [], [], [], [], []
        lin_acc_c, gyro_c, dis_lin_c = [], [], []
        per_person_pvf_mat = np.zeros((n_alphas, 24), dtype=np.float64)
        per_person_lin_mat = np.zeros((n_alphas, 24), dtype=np.float64)

        for ai, alpha in enumerate(cfg.alphas):
            ak = alpha_key(alpha)
            raw_p_out = {}
            for p in ALL_PROBES:
                ac_r = alpha_raw_acc[(arch, ai, p)]
                raw_p_out[p.value] = {"accuracy": float(ac_r.mean()), "accuracy_pct": float(ac_r.mean() * 100.0)}
                if p is ProbeName.LINEAR:
                    lin_acc_c.append(float(ac_r.mean()))
                    per_person_lin_mat[ai] = ac_r.mean(axis=(0, 2)).reshape(-1)
            ac_t_lin = alpha_teacher_lin_acc[(arch, ai)]
            ac_d_lin = alpha_distill_lin_acc[(arch, ai)]
            dis_lin_c.append(float(ac_d_lin.mean()))
            tea_p_out = {ProbeName.LINEAR.value: {"accuracy": float(ac_t_lin.mean()), "accuracy_pct": float(ac_t_lin.mean() * 100.0)}}
            dis_p_out = {ProbeName.LINEAR.value: {"accuracy": float(ac_d_lin.mean()), "accuracy_pct": float(ac_d_lin.mean() * 100.0)}}

            tr_pvf = float(alpha_geom_pooled[(arch, ai, "train_phase_var_frac")].mean())
            he_pvf = float(alpha_geom_pooled[(arch, ai, "held_phase_var_frac")].mean())
            tr_er = float(alpha_geom_pooled[(arch, ai, "train_eff_rank_phase_norm")].mean())
            he_er = float(alpha_geom_pooled[(arch, ai, "held_eff_rank_phase_norm")].mean())
            tr_pw = float(alpha_geom_pooled[(arch, ai, "train_phase_weighted_rank_norm")].mean())
            he_pw = float(alpha_geom_pooled[(arch, ai, "held_phase_weighted_rank_norm")].mean())
            g_r2 = float(alpha_gyro_r2[(arch, ai)].mean())

            tr_pvf_c.append(tr_pvf)
            he_pvf_c.append(he_pvf)
            tr_er_c.append(tr_er)
            he_er_c.append(he_er)
            tr_pw_c.append(tr_pw)
            he_pw_c.append(he_pw)
            gyro_c.append(g_r2)
            per_person_pvf_mat[ai] = alpha_geom_person[(arch, ai, "held_phase_var_frac")].mean(axis=(0, 2)).reshape(-1)

            pooled_alpha_train_pvf.append(tr_pvf)
            pooled_alpha_held_pvf.append(he_pvf)
            pooled_alpha_lin_acc.append(lin_acc_c[-1])

            alpha_curve_out[ak] = {
                "alpha": float(alpha),
                "gyro_r2": g_r2,
                "gyro_r2_pct": g_r2 * 100.0,
                "train_phase_var_frac": tr_pvf,
                "held_phase_var_frac": he_pvf,
                "train_eff_rank_phase_norm": tr_er,
                "held_eff_rank_phase_norm": he_er,
                "train_phase_weighted_rank_norm": tr_pw,
                "held_phase_weighted_rank_norm": he_pw,
                "distill_2d_r2": float(alpha_geom_pooled[(arch, ai, "distill_2d_r2")].mean()),
                "single_pass_raw": raw_p_out,
                "teacher_orbit_16x_mean_amp": tea_p_out,
                "orbit_distill_1x_2d": dis_p_out,
            }

        early_warning = _summarize_early_warning_for_arch(
            alphas=cfg.alphas,
            train_pvf_curve=tr_pvf_c,
            held_pvf_curve=he_pvf_c,
            train_erpn_curve=tr_er_c,
            held_erpn_curve=he_er_c,
            train_pwrn_curve=tr_pw_c,
            held_pwrn_curve=he_pw_c,
            lin_acc_curve=lin_acc_c,
            gyro_r2_curve=gyro_c,
            distill_lin_acc_curve=dis_lin_c,
            per_person_held_pvf=per_person_pvf_mat,
            per_person_lin_acc=per_person_lin_mat,
        )

        arms_out = {
            arm.value: {
                p.value: {
                    "accuracy": float(arm_acc[(arch, arm, p)].mean()),
                    "accuracy_pct": float(arm_acc[(arch, arm, p)].mean() * 100.0),
                    "seed_accuracies": [float(v) for v in arm_acc[(arch, arm, p)].mean(axis=(1, 2, 3))],
                    "seed_std": float(arm_acc[(arch, arm, p)].mean(axis=(1, 2, 3)).std(ddof=0)),
                }
                for p in ALL_PROBES
            }
            for arm in ALL_RESCUE_ARMS
        }

        contrasts_out: dict[str, Any] = {}
        for cname, hi_arm, lo_ref in contrast_specs:
            contrasts_out[cname] = {}
            for p in ALL_PROBES:
                hi_arr = arm_acc[(arch, hi_arm, p)]
                lo_arr = arm_acc[(arch, lo_ref, p)] if isinstance(lo_ref, ArmName) else baseline_acc[(lo_ref, p)]
                aa, la = counts_c[(arch, cname, p)]
                contrasts_out[cname][p.value] = _ms_contrast(
                    hi_arr - lo_arr, draws, rescues_c[(arch, cname, p)], damage_c[(arch, cname, p)], aa, la
                )

        for p in ALL_PROBES:
            denom = float(contrasts_out["teacher_16x_mean_amp_minus_A_raw"][p.value]["mean"])
            for gname in (
                "orbit_distill_1x_2d_minus_A_raw",
                "orbit_distill_1x_d_minus_A_raw",
                "aux_orbit_joint_2d_minus_A_raw",
                "aux_orbit_joint_inv_d_minus_A_raw",
            ):
                contrasts_out[gname][p.value]["teacher_16x_capture_frac"] = (
                    float(contrasts_out[gname][p.value]["mean"] / denom) if abs(denom) > 1e-12 else 0.0
                )

        arch_results[arch.value] = {
            "arm_costs": describe_all_arm_costs(arch, cfg),
            "pretext_A_minus_B_gyro_r2": _ms_contrast(
                alpha_gyro_r2[(arch, idx_alpha1)] - alpha_gyro_r2[(arch, idx_alpha0)], draws
            ),
            "alpha_1_gyro_r2": float(alpha_gyro_r2[(arch, idx_alpha1)].mean()),
            "alpha_0_gyro_r2": float(alpha_gyro_r2[(arch, idx_alpha0)].mean()),
            "alpha_sweep": alpha_curve_out,
            "early_warning": early_warning,
            "rescue_arms": arms_out,
            "rescue_diagnostics": {k: float(arm_diag[(arch, k)].mean()) for k in (
                "distill_2d_r2", "distill_d_r2", "distill_d_pca_evf",
                "distill_2d_student_phase_var_frac", "distill_d_student_phase_var_frac",
                "aux_joint_gyro_r2", "aux_joint_sync_phase_var_frac", "aux_joint_inv_phase_var_frac",
                "b2d_gyro_r2",
            )},
            "contrasts": contrasts_out,
        }

    return {
        "archive": ArchiveName.MOTIONSENSE.value,
        "held_out_people": 24,
        "held_out_groups": 8,
        "inner_folds_per_group": n_inner,
        "seeds": list(cfg.seeds),
        "alphas": list(cfg.alphas),
        "total_windows": int(len(archive.data.person)),
        "max_decomp_err": float(max_decomp_err),
        "anchor_check": anchor_check,
        "zero_pretext_baselines": baselines_out,
        "pooled_early_warning": {
            "n_operating_points": len(pooled_alpha_lin_acc),
            "spearman_train_phase_var_vs_linear_acc": spearman_rho(pooled_alpha_train_pvf, pooled_alpha_lin_acc),
            "spearman_held_phase_var_vs_linear_acc": spearman_rho(pooled_alpha_held_pvf, pooled_alpha_lin_acc),
        },
        "architectures": arch_results,
        "split_audits": split_audits,
    }


def evaluate_verdict(archives_out: dict[str, Any], *, is_synthetic: bool = False) -> dict[str, Any]:
    """Evaluate preregistered EXP-088 competing hypotheses without post-hoc re-binning."""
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
            a_r2 = float(ar["alpha_1_gyro_r2"])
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
            "h1_1x_orbit_distill_recovers_at_1x_flops": False,
            "h2_beats_matched_dim_B_and_summary15": False,
            "h2a_beats_matched_dim_B_2d": False,
            "h2b_approaches_or_beats_summary15": False,
            "h2b_strictly_beats_summary15": False,
            "h3_unlabeled_phase_metric_predicts_reversal_across_alpha": False,
            "h0_16x_passes_required_or_dim_artifact": False,
        }

    h1_recovers = True
    h2a_beats_b2d = True
    h2b_approaches_s15 = True
    h2b_strict_s15 = True
    h3_early_warn = True
    h0_16x_req = True
    h0_dim_art = True

    for arch_key, res in archives_out.items():
        min_sub = subject_gates[arch_key]
        b2d_wins_in_archive = 0
        best_distill_vs_s15 = -1e9

        for arch in NEURAL_ARCHS:
            ar = res["architectures"][arch.value]
            c = ar["contrasts"]
            d2d = c["orbit_distill_1x_2d_minus_A_raw"][ProbeName.LINEAR.value]
            dd = c["orbit_distill_1x_d_minus_A_raw"][ProbeName.LINEAR.value]
            vs_b2d = c["orbit_distill_1x_2d_minus_B_2d"][ProbeName.LINEAR.value]
            vs_s15 = c["orbit_distill_1x_2d_minus_summary_15"][ProbeName.LINEAR.value]
            ew = ar["early_warning"]

            # H1: 1x orbit_distill_1x_2d gains >= +8 pp & >= 70% of 16x teacher AND matched-dim d gains >= +5 pp.
            if not (
                d2d["mean"] >= 0.08
                and d2d["subjects"]["wins"] >= min_sub
                and d2d["teacher_16x_capture_frac"] >= 0.70
                and dd["mean"] >= 0.05
                and dd["subjects"]["wins"] >= min_sub
            ):
                h1_recovers = False

            # H2a: beats matched-dim B_shift_avg_2d by >= +2 pp (subject-consistent) on >= 2/3 archs per archive.
            if vs_b2d["mean"] >= 0.02 and vs_b2d["subjects"]["wins"] >= min_sub:
                b2d_wins_in_archive += 1

            best_distill_vs_s15 = max(best_distill_vs_s15, float(vs_s15["mean"]))

            # H3: strictly unlabeled train_phase_var_frac monotonically predicts linear accuracy drop across alpha.
            if not (
                ew["curve_spearman_train_phase_var_vs_linear_acc"] <= -0.80
                and ew["per_subject_held_phase_var_vs_linear_acc"]["negative_subjects"] >= min_sub
            ):
                h3_early_warn = False

            # H0 branches (refuted as soon as any cell clearly clears the low bar).
            if d2d["mean"] >= 0.03 and d2d["teacher_16x_capture_frac"] >= 0.40:
                h0_16x_req = False
            if dd["mean"] >= 0.02 or vs_b2d["mean"] >= 0.02:
                h0_dim_art = False

        if b2d_wins_in_archive < 2:
            h2a_beats_b2d = False
        if best_distill_vs_s15 < -0.02:
            h2b_approaches_s15 = False
        if best_distill_vs_s15 < 0.0:
            h2b_strict_s15 = False

    h2_combined = h2a_beats_b2d and h2b_approaches_s15
    h0_null = h0_16x_req or h0_dim_art

    if h0_null:
        primary = Verdict.H0_16X_REQUIRED_OR_DIM_ARTIFACT
    elif h1_recovers and h2_combined and h3_early_warn:
        primary = Verdict.H1_H2_H3_CONFIRMED
    elif h1_recovers and h3_early_warn:
        primary = Verdict.H1_H3_CONFIRMED_H2_PARTIAL
    elif h1_recovers:
        primary = Verdict.H1_DISTILL_RECOVERED_ONLY
    elif h3_early_warn:
        primary = Verdict.H3_EARLY_WARNING_ONLY
    else:
        primary = Verdict.PARTIAL_MIXED

    return {
        "primary_verdict": primary.value,
        "anchor_ok": anchor_ok,
        "all_pretext_valid": all_pretext_valid,
        "max_decomp_err": max_decomp_err,
        "h1_1x_orbit_distill_recovers_at_1x_flops": h1_recovers,
        "h2_beats_matched_dim_B_and_summary15": h2_combined,
        "h2a_beats_matched_dim_B_2d": h2a_beats_b2d,
        "h2b_approaches_or_beats_summary15": h2b_approaches_s15,
        "h2b_strictly_beats_summary15": h2b_strict_s15,
        "h3_unlabeled_phase_metric_predicts_reversal_across_alpha": h3_early_warn,
        "h0_16x_passes_required_or_dim_artifact": h0_null,
    }


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render concise Markdown summary directly from computed EXP-088 JSON metrics."""
    v = payload["verdict"]
    lines = [
        "# EXP-088 · Pretext Mixing Phase-Transition Curve & 1×-FLOPs Orbit-Distillation Rescue",
        "",
        f"- **Mode:** `{payload['mode']}`",
        f"- **Primary Verdict:** `{v['primary_verdict']}`",
        f"- **Gates:** `H1_distill_1x={v['h1_1x_orbit_distill_recovers_at_1x_flops']}`, "
        f"`H2_beats_B2d_s15={v['h2_beats_matched_dim_B_and_summary15']}` "
        f"(`B2d={v['h2a_beats_matched_dim_B_2d']}`, `s15_within2pp={v['h2b_approaches_or_beats_summary15']}`, "
        f"`s15_strict={v['h2b_strictly_beats_summary15']}`), "
        f"`H3_early_warn={v['h3_unlabeled_phase_metric_predicts_reversal_across_alpha']}`, "
        f"`H0_null={v['h0_16x_passes_required_or_dim_artifact']}`",
        f"- **Max Variance-Decomposition Error:** `{v['max_decomp_err']:.2e}`",
        f"- **Elapsed Seconds:** `{payload['elapsed_seconds']:.2f}s` (`{payload['hardware']}`)",
        "",
    ]
    for arch_key, res in payload["archives"].items():
        zb = res["zero_pretext_baselines"]
        pew = res["pooled_early_warning"]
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
            f"- **Pooled Unlabeled Early-Warning (`{pew['n_operating_points']}` arch×α points):** "
            f"`Spearman ρ(train_phase_var_frac, lin_acc) = {pew['spearman_train_phase_var_vs_linear_acc']:+.3f}`, "
            f"`ρ(held_phase_var_frac, lin_acc) = {pew['spearman_held_phase_var_vs_linear_acc']:+.3f}`",
            "",
            "### 1. Part A — `1×`-FLOPs Orbit-Distillation Rescue & Matched-Dim Controls (Linear Probe)",
            "",
            "| Arch | `A_raw` (1×,d) | `B_d` (1×,d) | `B_2d` (1×,2d) | `Teacher 16×` `[m,a]` | `Distill 1× (2d)` (cap%, vs `B_2d`, vs `s15`) | `Distill 1× (d)` (ΔA) | `AuxJoint 1× (2d/inv)` | Distill R² / Student Ph% |",
            "| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |",
        ])
        for arch in NEURAL_ARCHS:
            ar = res["architectures"][arch.value]
            ra = ar["rescue_arms"]
            co = ar["contrasts"]
            dg = ar["rescue_diagnostics"]
            a_raw = ra[ArmName.A_SYNC_RAW.value]["linear_probe"]["accuracy_pct"]
            b_d = ra[ArmName.B_SHIFT_AVG_D.value]["linear_probe"]["accuracy_pct"]
            b_2d = ra[ArmName.B_SHIFT_AVG_2D.value]["linear_probe"]["accuracy_pct"]
            t16 = ra[ArmName.TEACHER_ORBIT_16X_MEAN_AMP.value]["linear_probe"]["accuracy_pct"]
            d2d = ra[ArmName.ORBIT_DISTILL_1X_2D.value]["linear_probe"]["accuracy_pct"]
            dd = ra[ArmName.ORBIT_DISTILL_1X_D.value]["linear_probe"]["accuracy_pct"]
            aux2 = ra[ArmName.AUX_ORBIT_JOINT_2D.value]["linear_probe"]["accuracy_pct"]
            auxi = ra[ArmName.AUX_ORBIT_JOINT_INV_D.value]["linear_probe"]["accuracy_pct"]
            cap = co["orbit_distill_1x_2d_minus_A_raw"]["linear_probe"]["teacher_16x_capture_frac"] * 100.0
            vb2 = co["orbit_distill_1x_2d_minus_B_2d"]["linear_probe"]["mean_pp"]
            vs15 = co["orbit_distill_1x_2d_minus_summary_15"]["linear_probe"]["mean_pp"]
            dd_da = co["orbit_distill_1x_d_minus_A_raw"]["linear_probe"]["mean_pp"]
            lines.append(
                f"| `{arch.value}` | {a_raw:.2f}% | {b_d:.2f}% | {b_2d:.2f}% | {t16:.2f}% "
                f"| **{d2d:.2f}%** ({cap:.0f}%, {vb2:+.2f}, {vs15:+.2f}) "
                f"| {dd:.2f}% ({dd_da:+.2f}) | {aux2:.2f}% / {auxi:.2f}% "
                f"| {dg['distill_2d_r2']:.3f} / {dg['distill_2d_student_phase_var_frac']*100:.1f}% |"
            )

        lines.extend([
            "",
            "### 2. Part B — Continuous Pretext Mixing Curve (`α ∈ {0.0, 0.25, 0.5, 0.75, 1.0}`)",
            "",
            "| Arch | `α` | Gyro R² | Train Ph% | Held Ph% | Held `eff_rk/d` | Single-Pass Lin / Quad / MLP | `1×` Distill Lin |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        ])
        for arch in NEURAL_ARCHS:
            ar = res["architectures"][arch.value]
            for a_val in res["alphas"]:
                row = ar["alpha_sweep"][alpha_key(a_val)]
                sp = row["single_pass_raw"]
                d1 = row["orbit_distill_1x_2d"]["linear_probe"]["accuracy_pct"]
                lines.append(
                    f"| `{arch.value}` | {a_val:.2f} | {row['gyro_r2_pct']:.1f}% "
                    f"| {row['train_phase_var_frac']*100:.1f}% | {row['held_phase_var_frac']*100:.1f}% "
                    f"| {row['held_eff_rank_phase_norm']:.2f} "
                    f"| {sp['linear_probe']['accuracy_pct']:.1f}% / {sp['quadratic_probe']['accuracy_pct']:.1f}% / {sp['mlp_probe']['accuracy_pct']:.1f}% "
                    f"| {d1:.1f}% |"
                )
            ew = ar["early_warning"]
            ps = ew["per_subject_held_phase_var_vs_linear_acc"]
            lines.append(
                f"| `{arch.value}` **ρ** | — | — | `ρ_tr={ew['curve_spearman_train_phase_var_vs_linear_acc']:+.3f}` "
                f"| `ρ_he={ew['curve_spearman_held_phase_var_vs_linear_acc']:+.3f}` "
                f"| `ρ_er={ew['curve_spearman_train_eff_rank_norm_vs_linear_acc']:+.3f}` "
                f"| subj neg `{ps['negative_subjects']}/{ps['total']}` (mean `{ps['mean_rho']:+.3f}`) | — |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _git_sha_safe() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_experiment(
    cfg: Exp088Config,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    synthetic_smoke: bool = False,
    archives: tuple[ArchiveName, ...] = (ArchiveName.UCI_HAR, ArchiveName.MOTIONSENSE),
) -> dict[str, Any]:
    """Execute EXP-088 across requested archives and return JSON-ready payload."""
    started = time.monotonic()
    torch.set_num_threads(cfg.torch_threads)

    archives_out: dict[str, Any] = {}
    inputs_provenance: dict[str, str] = {}

    if synthetic_smoke:
        (uci_train, uci_test), ms_archive = make_synthetic_datasets(seed=8800)
        if ArchiveName.UCI_HAR in archives:
            archives_out[ArchiveName.UCI_HAR.value] = run_uci_har(uci_train, uci_test, cfg, is_synthetic=True)
        if ArchiveName.MOTIONSENSE in archives:
            archives_out[ArchiveName.MOTIONSENSE.value] = run_motionsense(ms_archive, cfg, is_synthetic=True)
        inputs_provenance["synthetic_smoke"] = "seed=8800"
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
        "exp_id": "EXP-088",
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
                        help="Run fast deterministic synthetic L1 smoke (<10s, zero external files)")
    parser.add_argument("--archives", nargs="+", choices=[a.value for a in ArchiveName],
                        default=[a.value for a in ArchiveName],
                        help="Archives to evaluate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[8401, 8402, 8403])
    parser.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    parser.add_argument("--uci-folds", nargs="+", type=int, default=[0, 2, 4])
    parser.add_argument("--ms-inner-folds", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    parser.add_argument("--aux-lambda-inv", type=float, default=1.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        cfg = Exp088Config(
            seeds=(8401,),
            alphas=tuple(args.alphas),
            mlp_hidden=24,
            mlp_epochs_uci=4,
            mlp_epochs_ms=4,
            cnn_epochs_uci=4,
            cnn_epochs_ms=4,
            distill_epochs_uci=3,
            distill_epochs_ms=3,
            aux_epochs_uci=3,
            aux_epochs_ms=3,
            batch_size_uci=128,
            batch_size_ms=128,
            cnn_distill_batch_size_uci=256,
            cnn_distill_batch_size_ms=256,
            lr=1e-2,
            distill_lr=1e-2,
            probe_mlp_hidden=12,
            probe_mlp_steps=4,
            uci_folds=(0,),
            ms_inner_folds_per_group=1,
            bootstrap_draws=200,
            torch_threads=2,
            aux_lambda_inv=args.aux_lambda_inv,
        )
    else:
        cfg = Exp088Config(
            seeds=tuple(args.seeds),
            alphas=tuple(args.alphas),
            uci_folds=tuple(args.uci_folds),
            ms_inner_folds_per_group=args.ms_inner_folds,
            bootstrap_draws=args.bootstrap_draws,
            torch_threads=args.torch_threads,
            aux_lambda_inv=args.aux_lambda_inv,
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
