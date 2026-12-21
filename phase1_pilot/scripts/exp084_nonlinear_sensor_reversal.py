#!/usr/bin/env python3
"""EXP-084: Nonlinear Sensor Encoder Check on UCI HAR & MotionSense ($0 Local CPU).

Tests whether the proxy-vs-decision reversal observed under 6-D linear encoders in
EXP-076, EXP-077, and EXP-078 persists when replacing the linear reduced-rank encoder
with small end-to-end nonlinear neural encoders (`mlp_6`, `cnn1d_6` over raw triaxial
windows) at matched bottleneck `d=6`, and whether widening the nonlinear bottleneck
to `d=16` (`mlp_16`) relieves capacity competition.

Reuses the exact pinned archives, SHA-256 checksums, preprocessing, and person-disjoint
splits from `phase1_pilot/scripts/motion/` with programmatic zero-leakage verification:
  - UCI HAR (`uci-har.zip`): 21 train / 9 held-out people, exact 7 EXP-076 folds.
  - MotionSense (`motionsense.zip`): 24 people in 8 disjoint held-out triples (seed 7800).

Supports `--synthetic-smoke` (~10s, zero external data) for deterministic L0/L1 checks.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from enum import Enum
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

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

from scripts.motion import sense as motion_sense
from scripts.motion import windows as motion_windows
from scripts.motion.learning import (
    RIDGE,
    Prediction,
    assignments,
    balance,
    classify,
    orientation,
)
from scripts.motion.readout import normalize, quadratic, total_and_parts
from scripts.motion.study import CHANCE, FOLDS, cell_means, roles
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
DEFAULT_OUTPUT_PATH = PILOT_DIR / "results" / "exp084_nonlinear_sensor_reversal.json"
DEFAULT_REPORT_PATH = PILOT_DIR / "runs" / "exp084_report.md"

# Exact pinned reference metrics from EXP-076, EXP-077, and EXP-078 JSON artifacts.
EXP076_ANCHOR = {
    "A_acc": 0.33278067398981687,
    "B_acc": 0.6424058651515416,
    "B_minus_A_acc": 0.3096251911617248,
    "A_explained": 0.27912128232627353,
    "B_explained": 0.17413214948480177,
    "A_q_acc": 0.4600112305045573,
    "B_q_acc": 0.6936554275721941,
}
EXP078_ANCHOR = {
    "A_acc": 0.35400730015623016,
    "B_acc": 0.6320045958359984,
    "B_minus_A_acc": 0.2779972956797682,
    "A_explained": 0.2820129110967902,
    "B_explained": 0.1570602163743469,
    "A_q_acc": 0.5884246758829428,
    "B_q_acc": 0.7243536567567274,
}


class ArchiveName(str, Enum):
    UCI_HAR = "uci_har"
    MOTIONSENSE = "motionsense"


class ObjectiveName(str, Enum):
    A_SYNC = "A_sync"
    B_SHIFT_AVG = "B_shift_avg"


class ArchName(str, Enum):
    LINEAR_6 = "linear_6"
    MLP_6 = "mlp_6"
    CNN1D_6 = "cnn1d_6"
    MLP_16 = "mlp_16"


class ProbeName(str, Enum):
    LINEAR = "linear_probe"
    QUADRATIC = "quadratic_probe"
    MLP = "mlp_probe"


class Verdict(str, Enum):
    H1_REVERSAL_PERSISTS_NONLINEAR_D6 = "H1_reversal_persists_nonlinear_d6"
    H2_CAPACITY_RELIEF_D16 = "H2_capacity_relief_d16"
    H0_LINEAR_ARTIFACT = "H0_linear_artifact"
    PARTIAL_MIXED = "partial_mixed"
    PRETEXT_INVALID_OR_ABORTED = "pretext_invalid_or_aborted"


ALL_ARCHS: tuple[ArchName, ...] = (
    ArchName.LINEAR_6,
    ArchName.MLP_6,
    ArchName.CNN1D_6,
    ArchName.MLP_16,
)
NEURAL_ARCHS: tuple[ArchName, ...] = (
    ArchName.MLP_6,
    ArchName.CNN1D_6,
    ArchName.MLP_16,
)
ALL_PROBES: tuple[ProbeName, ...] = (
    ProbeName.LINEAR,
    ProbeName.QUADRATIC,
    ProbeName.MLP,
)
ALL_OBJECTIVES: tuple[ObjectiveName, ...] = (
    ObjectiveName.A_SYNC,
    ObjectiveName.B_SHIFT_AVG,
)


@dataclass(frozen=True)
class TrainConfig:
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
    verify_full_ms_anchor: bool = True


@dataclass(frozen=True)
class ArchSpec:
    arch: ArchName
    bottleneck_dim: int
    input_kind: str
    encoder_params: int
    decoder_params: int
    encoder_flops_per_window: int
    probe_params: dict[str, int]


@dataclass(frozen=True)
class SplitAudit:
    archive: str
    split_id: str
    n_rep_people: int
    n_support_people: int
    n_held_people: int
    n_rep_windows: int
    n_support_windows: int
    n_held_windows: int
    subject_overlap: int


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def assert_disjoint_people(
    rep_people: Int,
    support_people: Int,
    held_people: Int,
    *,
    expected_rep: int | None = None,
    expected_support: int | None = None,
    expected_held: int | None = None,
) -> tuple[int, int, int]:
    """Strict 3-way subject-disjointness guard; raises ValueError on any overlap."""
    rep_u = np.unique(rep_people)
    sup_u = np.unique(support_people)
    held_u = np.unique(held_people)
    if rep_u.size == 0 or sup_u.size == 0 or held_u.size == 0:
        raise ValueError("Empty participant role in split")
    ov_rs = np.intersect1d(rep_u, sup_u)
    ov_rh = np.intersect1d(rep_u, held_u)
    ov_sh = np.intersect1d(sup_u, held_u)
    if ov_rs.size or ov_rh.size or ov_sh.size:
        raise ValueError(
            f"Subject leakage detected: rep&sup={ov_rs.tolist()}, "
            f"rep&held={ov_rh.tolist()}, sup&held={ov_sh.tolist()}"
        )
    if expected_rep is not None and rep_u.size != expected_rep:
        raise ValueError(f"Expected {expected_rep} rep people, got {rep_u.size}")
    if expected_support is not None and sup_u.size != expected_support:
        raise ValueError(f"Expected {expected_support} support people, got {sup_u.size}")
    if expected_held is not None and held_u.size != expected_held:
        raise ValueError(f"Expected {expected_held} held people, got {held_u.size}")
    return int(rep_u.size), int(sup_u.size), int(held_u.size)


def shift_average_targets(y_std: Float) -> Float:
    """Exact circularly shift-averaged gyro target in centered standardized coordinates.

    Under all 16 cyclic 8-sample block rotations:
      - The 15 summary coordinates (axis means + 4 log-RMS Fourier bands) are invariant.
      - The 48 signed temporal block coordinates have zero window-level mean and average
        to a constant independent of the window, leaving the training-mean intercept (0.0)
        as the exact Bayes-optimal target with zero temporal signal.
    """
    if y_std.ndim != 2 or y_std.shape[1] != FEATURES:
        raise ValueError(f"Expected shape (N, {FEATURES}), got {y_std.shape}")
    out = y_std.copy()
    out[:, SUMMARY:] = 0.0
    return out


def verify_shift_averaging_invariance(raw_gyro: Float, raw_y: Float) -> None:
    """Verify exact cyclic-shift invariance of summaries and zeroing of temporal blocks."""
    step = max(1, len(raw_gyro) // 24)
    sample = raw_gyro[::step]
    orig = raw_y[::step]
    shifted_one = features(np.roll(sample, LENGTH // BLOCKS, axis=-1))
    if not np.allclose(orig[:, :SUMMARY], shifted_one[:, :SUMMARY], atol=1e-9, rtol=1e-9):
        raise ValueError("Cyclic shift modified summary features")
    expected_temporal = np.roll(orig[:, SUMMARY:].reshape(-1, AXES, BLOCKS), 1, axis=2)
    actual_temporal = shifted_one[:, SUMMARY:].reshape(-1, AXES, BLOCKS)
    if not np.allclose(expected_temporal, actual_temporal, atol=1e-10, rtol=1e-10):
        raise ValueError("Cyclic shift did not roll temporal blocks as expected")
    avg_all = np.mean(
        [features(np.roll(sample, k * (LENGTH // BLOCKS), axis=-1)) for k in range(BLOCKS)],
        axis=0,
    )
    if not np.allclose(avg_all[:, :SUMMARY], orig[:, :SUMMARY], atol=1e-9, rtol=1e-9):
        raise ValueError("Shift averaging changed summary features")
    if not np.allclose(avg_all[:, SUMMARY:], 0.0, atol=1e-11, rtol=0.0):
        raise ValueError("Shift averaging failed to zero signed temporal blocks")


def standardize_raw_accel(accel: Float, fit_rows: Int) -> Float:
    """Standardize raw (N, 3, 128) triaxial acceleration strictly using `fit_rows`."""
    if accel.ndim != 3 or accel.shape[1:] != (AXES, LENGTH):
        raise ValueError(f"Unexpected raw accel shape {accel.shape}")
    fit = accel[fit_rows]
    mu = fit.mean(axis=(0, 2), keepdims=True)
    sd = fit.std(axis=(0, 2), keepdims=True)
    if not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError("Nonpositive raw acceleration scale")
    return (accel - mu) / sd


class MLPEncoderDecoder(nn.Module):
    """2-hidden-layer nonlinear MLP mapping 63-D accel features -> d-D bottleneck -> 63-D gyro."""

    def __init__(self, in_dim: int = FEATURES, hidden_dim: int = 64, bottleneck_dim: int = 6,
                 out_dim: int = FEATURES) -> None:
        super().__init__()
        self.bottleneck_dim = bottleneck_dim
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Linear(bottleneck_dim, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class CNN1DEncoderDecoder(nn.Module):
    """Compact 1D-CNN mapping raw (3, 128) accel windows -> d-D bottleneck -> 63-D gyro."""

    def __init__(self, bottleneck_dim: int = 6, hidden_dim: int = 64,
                 out_dim: int = FEATURES) -> None:
        super().__init__()
        self.bottleneck_dim = bottleneck_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(AXES, 16, kernel_size=9, stride=4, padding=4),
            nn.ReLU(),
            nn.Conv1d(16, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(24, 24, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(24 * 8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Linear(bottleneck_dim, out_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def _probe_param_counts(d: int, probe_mlp_hidden: int) -> dict[str, int]:
    quad_dim = d + (d * (d + 1)) // 2
    return {
        ProbeName.LINEAR.value: d * ACTIVITIES + ACTIVITIES,
        ProbeName.QUADRATIC.value: quad_dim * ACTIVITIES + ACTIVITIES,
        ProbeName.MLP.value: (
            d * probe_mlp_hidden
            + probe_mlp_hidden
            + 2 * probe_mlp_hidden
            + probe_mlp_hidden * ACTIVITIES
            + ACTIVITIES
        ),
    }


def describe_architecture(arch: ArchName, cfg: TrainConfig) -> ArchSpec:
    """Compute exact parameter counts and forward inference FLOPs/window (2 * MACs)."""
    if arch is ArchName.LINEAR_6:
        d = 6
        return ArchSpec(
            arch=arch,
            bottleneck_dim=d,
            input_kind="features_63",
            encoder_params=FEATURES * d,
            decoder_params=d * FEATURES,
            encoder_flops_per_window=2 * FEATURES * d,
            probe_params=_probe_param_counts(d, cfg.probe_mlp_hidden),
        )
    if arch in (ArchName.MLP_6, ArchName.MLP_16):
        d = 6 if arch is ArchName.MLP_6 else 16
        model = MLPEncoderDecoder(FEATURES, cfg.mlp_hidden, d, FEATURES)
        h = cfg.mlp_hidden
        macs = FEATURES * h + h * h + h * d
        return ArchSpec(
            arch=arch,
            bottleneck_dim=d,
            input_kind="features_63",
            encoder_params=sum(p.numel() for p in model.encoder.parameters()),
            decoder_params=sum(p.numel() for p in model.decoder.parameters()),
            encoder_flops_per_window=2 * macs,
            probe_params=_probe_param_counts(d, cfg.probe_mlp_hidden),
        )
    if arch is ArchName.CNN1D_6:
        d = 6
        model = CNN1DEncoderDecoder(d, cfg.mlp_hidden, FEATURES)
        h = cfg.mlp_hidden
        conv_macs = (
            3 * 16 * 9 * 32
            + 16 * 24 * 5 * 16
            + 24 * 24 * 3 * 8
        )
        fc_macs = 192 * h + h * d
        return ArchSpec(
            arch=arch,
            bottleneck_dim=d,
            input_kind="raw_3x128",
            encoder_params=sum(p.numel() for p in model.encoder.parameters()),
            decoder_params=sum(p.numel() for p in model.decoder.parameters()),
            encoder_flops_per_window=2 * (conv_macs + fc_macs),
            probe_params=_probe_param_counts(d, cfg.probe_mlp_hidden),
        )
    raise ValueError(f"Unsupported architecture: {arch}")


def fit_and_encode_linear(
    x_all: Float,
    y_fit_target: Float,
    fit_rows: Int,
    held_rows: Int,
    width: int = 6,
) -> tuple[Float, Float]:
    """Exact closed-form reduced-rank encoder from EXP-076/078."""
    model = Prediction.fit(x_all[fit_rows])
    proj = model.predict(y_fit_target)
    z_all = proj.encode(x_all, width)
    y_pred_held = z_all[held_rows] @ proj.decoder[:width]
    if not np.isfinite(z_all).all() or not np.isfinite(y_pred_held).all():
        raise FloatingPointError("Nonfinite linear encoder output")
    return z_all, y_pred_held


def fit_and_encode_neural(
    arch: ArchName,
    x_all: Float,
    y_fit_target: Float,
    fit_rows: Int,
    held_rows: Int,
    *,
    seed: int,
    epochs: int,
    batch_size: int,
    cfg: TrainConfig,
) -> tuple[Float, Float]:
    """Train a nonlinear encoder-decoder end-to-end on `fit_rows`, return frozen z and held pred."""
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
        y_pred_held = model.decode(torch.from_numpy(z_all[held_rows].astype(np.float32))).cpu().numpy().astype(np.float64)
    if not np.isfinite(z_all).all() or not np.isfinite(y_pred_held).all():
        raise FloatingPointError(f"Nonfinite frozen embeddings/predictions in {arch.value}")
    return z_all, y_pred_held


def fit_mlp_probe(
    z_all: Float,
    support_rows: Int,
    support_labels: Int,
    weights: Float,
    held_rows: Int,
    *,
    seed: int,
    cfg: TrainConfig,
) -> Int:
    """Train a frozen-embedding 2-layer MLP readout on weighted support examples."""
    z_norm = normalize(z_all, support_rows, weights)
    d = z_norm.shape[1]
    seed_everything(seed)
    probe = nn.Sequential(
        nn.Linear(d, cfg.probe_mlp_hidden),
        nn.LayerNorm(cfg.probe_mlp_hidden),
        nn.ReLU(),
        nn.Linear(cfg.probe_mlp_hidden, ACTIVITIES),
    )
    x_sup = torch.from_numpy(np.ascontiguousarray(z_norm[support_rows], dtype=np.float32))
    y_sup = torch.from_numpy(np.ascontiguousarray(support_labels, dtype=np.int64))
    w_sup = torch.from_numpy(np.ascontiguousarray(weights / weights.sum(), dtype=np.float32))
    x_held = torch.from_numpy(np.ascontiguousarray(z_norm[held_rows], dtype=np.float32))

    opt = torch.optim.AdamW(probe.parameters(), lr=cfg.probe_mlp_lr, weight_decay=cfg.probe_mlp_wd)
    probe.train()
    for _ in range(cfg.probe_mlp_steps):
        opt.zero_grad(set_to_none=True)
        logits = probe(x_sup)
        loss = (w_sup * F.cross_entropy(logits, y_sup, reduction="none")).sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("NaN/Inf loss in mlp_probe")
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        logits_held = probe(x_held).cpu().numpy().astype(np.float64)
    if not np.isfinite(logits_held).all():
        raise FloatingPointError("Nonfinite logits in mlp_probe")
    return logits_held.argmax(axis=1).astype(np.int64)


def evaluate_frozen_probes(
    z_all: Float,
    support_rows: Int,
    support_labels: Int,
    weights: Float,
    held_rows: Int,
    held_labels: Int,
    *,
    probe_seed: int,
    cfg: TrainConfig,
) -> dict[ProbeName, Float]:
    """Evaluate linear, quadratic, and 2-layer MLP probes on identical frozen embeddings."""
    lin_pred = classify(z_all[support_rows], support_labels, weights, z_all[held_rows])
    z_quad = quadratic(z_all, support_rows, weights)
    quad_pred = classify(z_quad[support_rows], support_labels, weights, z_quad[held_rows])
    mlp_pred = fit_mlp_probe(
        z_all, support_rows, support_labels, weights, held_rows, seed=probe_seed, cfg=cfg
    )
    return {
        ProbeName.LINEAR: (lin_pred == held_labels).astype(np.float64),
        ProbeName.QUADRATIC: (quad_pred == held_labels).astype(np.float64),
        ProbeName.MLP: (mlp_pred == held_labels).astype(np.float64),
    }


def _subject_counts(by_person: Float, tol: float = 1e-12) -> dict[str, int]:
    wins = int((by_person > tol).sum())
    losses = int((by_person < -tol).sum())
    ties = int(by_person.size - wins - losses)
    return {"wins": wins, "ties": ties, "losses": losses, "total": int(by_person.size)}


def _uci_contrast(
    delta_sfp: Float,
    draws: Int,
    flips_sfw: Float | None = None,
    test_means: Float | None = None,
) -> dict[str, Any]:
    """Compute UCI HAR paired contrast over shape (n_seeds, n_folds, 9)."""
    if delta_sfp.ndim != 3 or delta_sfp.shape[2] != 9 or not np.isfinite(delta_sfp).all():
        raise ValueError(f"Invalid UCI delta shape {delta_sfp.shape}")
    by_person = delta_sfp.mean(axis=(0, 1))
    by_fold = delta_sfp.mean(axis=(0, 2))
    by_seed = delta_sfp.mean(axis=(1, 2))
    lo, hi = np.quantile(by_person[draws].mean(axis=1), (0.025, 0.975))
    mean = float(delta_sfp.mean())
    out: dict[str, Any] = {
        "mean": mean,
        "mean_pp": mean * 100.0,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci95_low_pp": float(lo * 100.0),
        "ci95_high_pp": float(hi * 100.0),
        "subjects": _subject_counts(by_person),
        "folds_positive": int((by_fold > 1e-12).sum()),
        "folds_total": int(by_fold.size),
        "seed_means": [float(v) for v in by_seed],
        "seed_std": float(by_seed.std(ddof=0)),
    }
    if flips_sfw is not None and test_means is not None:
        rescues = np.stack([
            cell_means(test_means, flips_sfw[s, f] == 1.0).mean(axis=1)
            for s in range(flips_sfw.shape[0])
            for f in range(flips_sfw.shape[1])
        ])
        damage = np.stack([
            cell_means(test_means, flips_sfw[s, f] == -1.0).mean(axis=1)
            for s in range(flips_sfw.shape[0])
            for f in range(flips_sfw.shape[1])
        ])
        r_mean = float(rescues.mean())
        d_mean = float(damage.mean())
        if abs((r_mean - d_mean) - mean) > 1e-10:
            raise ValueError(f"Rescues - damage ({r_mean - d_mean}) != mean delta ({mean})")
        added = int((flips_sfw > 0).sum())
        lost = int((flips_sfw < 0).sum())
        out.update({
            "rescues": r_mean,
            "damage": d_mean,
            "net_weighted": r_mean - d_mean,
            "added_correct_total": added,
            "lost_correct_total": lost,
            "net_windows_total": added - lost,
            "added_correct_per_seed": float(added / flips_sfw.shape[0]),
            "lost_correct_per_seed": float(lost / flips_sfw.shape[0]),
        })
    return out


def _ms_contrast(
    delta_sgfp: Float,
    draws: Int,
    rescues_sgfp: Float | None = None,
    damage_sgfp: Float | None = None,
    added_total: int | None = None,
    lost_total: int | None = None,
) -> dict[str, Any]:
    """Compute MotionSense paired contrast over shape (n_seeds, 8, n_inner_folds, 3)."""
    if (
        delta_sgfp.ndim != 4
        or delta_sgfp.shape[1] != 8
        or delta_sgfp.shape[3] != 3
        or not np.isfinite(delta_sgfp).all()
    ):
        raise ValueError(f"Invalid MotionSense delta shape {delta_sgfp.shape}")
    by_person_8x3 = delta_sgfp.mean(axis=(0, 2))
    by_group = by_person_8x3.mean(axis=1)
    by_seed = delta_sgfp.mean(axis=(1, 2, 3))
    lo, hi = np.quantile(by_group[draws].mean(axis=1), (0.025, 0.975))
    mean = float(by_person_8x3.mean())
    out: dict[str, Any] = {
        "mean": mean,
        "mean_pp": mean * 100.0,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "ci95_low_pp": float(lo * 100.0),
        "ci95_high_pp": float(hi * 100.0),
        "subjects": _subject_counts(by_person_8x3.reshape(-1)),
        "groups_positive": int((by_group > 1e-12).sum()),
        "groups_total": 8,
        "seed_means": [float(v) for v in by_seed],
        "seed_std": float(by_seed.std(ddof=0)),
    }
    if rescues_sgfp is not None and damage_sgfp is not None:
        r_mean = float(rescues_sgfp.mean())
        d_mean = float(damage_sgfp.mean())
        if abs((r_mean - d_mean) - mean) > 1e-10:
            raise ValueError(f"MotionSense rescues - damage ({r_mean - d_mean}) != mean ({mean})")
        n_seeds = delta_sgfp.shape[0]
        added = int(added_total or 0)
        lost = int(lost_total or 0)
        out.update({
            "rescues": r_mean,
            "damage": d_mean,
            "net_weighted": r_mean - d_mean,
            "added_correct_total": added,
            "lost_correct_total": lost,
            "net_windows_total": added - lost,
            "added_correct_per_seed": float(added / n_seeds),
            "lost_correct_per_seed": float(lost / n_seeds),
        })
    return out


def verify_ms_full_56fold_anchor(archive: motion_sense.Archive) -> dict[str, Any]:
    """Fast exact 56-fit closed-form anchor reproduction check against EXP-078."""
    groups = np.random.default_rng(7800).permutation(np.arange(1, motion_sense.N + 1)).reshape(-1, motion_sense.GROUP)
    acc_by_group: dict[str, list[Float]] = defaultdict(list)
    exp_by_group: dict[str, list[Float]] = defaultdict(list)
    for ids in groups:
        train, test, _ = archive.split(ids)
        held = np.arange(len(train.label), len(train.label) + len(test.label))
        raw_x = features(np.concatenate([train.acceleration, test.acceleration]))
        raw_y = features(np.concatenate([train.gyro, test.gyro]))
        means = balance(test.person, test.label)
        fold_acc: dict[str, list[Float]] = defaultdict(list)
        fold_exp: dict[str, list[Float]] = defaultdict(list)
        for fold in range(FOLDS):
            fit, support = roles(train.person, fold)
            assert_disjoint_people(train.person[fit], train.person[support], test.person,
                                   expected_rep=18, expected_support=3, expected_held=3)
            w = balance(train.person[support], train.label[support]).mean(axis=0)
            x, y = standardized(raw_x, fit), standardized(raw_y, fit)
            targets = {
                "A": y[fit],
                "B": shift_average_targets(y[fit]),
            }
            for k, y_tgt in targets.items():
                z, pred = fit_and_encode_linear(x, y_tgt, fit, held, width=6)
                lin = classify(z[support], train.label[support], w, z[held])
                zq = quadratic(z, support, w)
                quad = classify(zq[support], train.label[support], w, zq[held])
                fold_acc[k].append(cell_means(means, (lin == test.label).astype(float)).mean(axis=1))
                fold_acc[k + "_q"].append(cell_means(means, (quad == test.label).astype(float)).mean(axis=1))
                fold_exp[k].append(total_and_parts(y[held], pred, means)["explained"])
        for k, rows in fold_acc.items():
            acc_by_group[k].append(np.stack(rows).mean(axis=0))
        for k, rows in fold_exp.items():
            exp_by_group[k].append(np.stack(rows).mean(axis=0))

    measured = {
        "A_acc": float(np.stack(acc_by_group["A"]).mean()),
        "B_acc": float(np.stack(acc_by_group["B"]).mean()),
        "B_minus_A_acc": float((np.stack(acc_by_group["B"]) - np.stack(acc_by_group["A"])).mean()),
        "A_q_acc": float(np.stack(acc_by_group["A_q"]).mean()),
        "B_q_acc": float(np.stack(acc_by_group["B_q"]).mean()),
        "A_explained": float(np.stack(exp_by_group["A"]).mean()),
        "B_explained": float(np.stack(exp_by_group["B"]).mean()),
        "B_minus_A_people": _subject_counts((np.stack(acc_by_group["B"]) - np.stack(acc_by_group["A"])).reshape(-1)),
    }
    max_abs_err = max(abs(measured[k] - EXP078_ANCHOR[k]) for k in EXP078_ANCHOR)
    passed = bool(max_abs_err <= 1e-6 and measured["B_minus_A_people"]["wins"] == 24)
    return {
        "mode": "exact_exp078_56fit",
        "passed": passed,
        "max_abs_err": float(max_abs_err),
        "measured": measured,
        "reference": EXP078_ANCHOR,
    }


def run_uci_har(
    train: Windows,
    test: Windows,
    cfg: TrainConfig,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full EXP-084 matrix on UCI HAR (21 train / 9 held-out people)."""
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
    n_seeds = len(cfg.seeds)
    n_folds = len(cfg.uci_folds)
    n_held = len(test.label)

    # Storage: per (arch, obj, probe) -> correct array (n_seeds, n_folds, n_held)
    correct: dict[tuple[ArchName, ObjectiveName, ProbeName], Float] = {
        (a, o, p): np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for p in ALL_PROBES
    }
    simple_correct: dict[ProbeName, Float] = {
        p: np.zeros((n_seeds, n_folds, n_held), dtype=np.float64)
        for p in ALL_PROBES
    }
    pretext: dict[tuple[ArchName, ObjectiveName], dict[str, Float]] = {
        (a, o): {
            "explained": np.zeros((n_seeds, n_folds, 9), dtype=np.float64),
            "summary_gain": np.zeros((n_seeds, n_folds, 9), dtype=np.float64),
            "signed_gain": np.zeros((n_seeds, n_folds, 9), dtype=np.float64),
            "timing": np.zeros((n_seeds, n_folds, 9), dtype=np.float64),
        }
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    split_audits: list[dict[str, Any]] = []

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
        x_std = standardized(raw_x, fit_rows)
        y_std = standardized(raw_y, fit_rows)
        s_std = standardized(raw_s, fit_rows)
        x_raw_std = standardize_raw_accel(accel_all, fit_rows)

        time_scale = raw_y[fit_rows, SUMMARY:].reshape(-1, AXES, BLOCKS).std(axis=(0, 2))
        temporal_held = raw_y[held_rows, SUMMARY:].reshape(-1, AXES, BLOCKS) / time_scale[None, :, None]

        targets = {
            ObjectiveName.A_SYNC: y_std[fit_rows],
            ObjectiveName.B_SHIFT_AVG: shift_average_targets(y_std[fit_rows]),
        }
        # Verify exact match to EXP-076 assignments()["B"].
        exp076_b = assignments(y_std[fit_rows], train.person[fit_rows], train.label[fit_rows])["B"]
        if not np.array_equal(targets[ObjectiveName.B_SHIFT_AVG], exp076_b):
            raise ValueError("B_shift_avg target differs from EXP-076 assignments()['B']")

        # Fit closed-form linear_6 once per fold (deterministic across seeds).
        linear_cache: dict[ObjectiveName, tuple[Float, Float]] = {}
        for obj in ALL_OBJECTIVES:
            linear_cache[obj] = fit_and_encode_linear(x_std, targets[obj], fit_rows, held_rows, width=6)

        for s_idx, seed in enumerate(cfg.seeds):
            # Simple 6-number axis summary baseline (S) under all 3 probes.
            s_probes = evaluate_frozen_probes(
                s_std, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                probe_seed=seed + 10000 + f_idx, cfg=cfg,
            )
            for p_name, c_vec in s_probes.items():
                simple_correct[p_name][s_idx, f_idx] = c_vec

            for arch in ALL_ARCHS:
                for obj in ALL_OBJECTIVES:
                    if arch is ArchName.LINEAR_6:
                        z_all, y_pred_held = linear_cache[obj]
                    elif arch is ArchName.CNN1D_6:
                        z_all, y_pred_held = fit_and_encode_neural(
                            arch, x_raw_std, targets[obj], fit_rows, held_rows,
                            seed=seed + 100 * f_idx,
                            epochs=cfg.cnn_epochs_uci,
                            batch_size=cfg.batch_size_uci,
                            cfg=cfg,
                        )
                    else:
                        z_all, y_pred_held = fit_and_encode_neural(
                            arch, x_std, targets[obj], fit_rows, held_rows,
                            seed=seed + 100 * f_idx,
                            epochs=cfg.mlp_epochs_uci,
                            batch_size=cfg.batch_size_uci,
                            cfg=cfg,
                        )

                    parts = total_and_parts(y_std[held_rows], y_pred_held, test_means)
                    timing = orientation(y_pred_held, temporal_held)
                    if arch is ArchName.LINEAR_6 and obj is ObjectiveName.B_SHIFT_AVG:
                        if not np.all(timing == CHANCE):
                            raise ValueError("Linear B_shift_avg retained timing signal")
                    pretext[(arch, obj)]["explained"][s_idx, f_idx] = parts["explained"]
                    pretext[(arch, obj)]["summary_gain"][s_idx, f_idx] = parts["summary_gain"]
                    pretext[(arch, obj)]["signed_gain"][s_idx, f_idx] = parts["signed_gain"]
                    pretext[(arch, obj)]["timing"][s_idx, f_idx] = cell_means(test_means, timing).mean(axis=1)

                    probe_out = evaluate_frozen_probes(
                        z_all, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                        probe_seed=seed + 20000 + 100 * f_idx, cfg=cfg,
                    )
                    for p_name, c_vec in probe_out.items():
                        correct[(arch, obj, p_name)][s_idx, f_idx] = c_vec

    # Aggregate UCI HAR metrics & contrasts.
    draws = np.random.default_rng(7600).integers(0, 9, size=(cfg.bootstrap_draws, 9))

    def acc_cube(corr_sfw: Float) -> tuple[Float, Float]:
        by_cell = np.stack([
            [cell_means(test_means, corr_sfw[s, f]) for f in range(n_folds)]
            for s in range(n_seeds)
        ])  # (S, F, 9, 6)
        return by_cell.mean(axis=3), by_cell.mean(axis=(0, 1, 2))  # (S, F, 9), (6,)

    simple_acc: dict[ProbeName, Float] = {}
    simple_summary: dict[str, Any] = {}
    for p in ALL_PROBES:
        a_cube, recall = acc_cube(simple_correct[p])
        simple_acc[p] = a_cube
        simple_summary[p.value] = {
            "accuracy": float(a_cube.mean()),
            "accuracy_pct": float(a_cube.mean() * 100.0),
            "recall": [float(v) for v in recall],
            "seed_accuracies": [float(v) for v in a_cube.mean(axis=(1, 2))],
        }

    arch_results: dict[str, Any] = {}
    gap_cubes: dict[tuple[ArchName, ProbeName], Float] = {}
    for arch in ALL_ARCHS:
        obj_scores: dict[str, Any] = {}
        acc_by_obj_probe: dict[tuple[ObjectiveName, ProbeName], Float] = {}
        for obj in ALL_OBJECTIVES:
            p_metrics = pretext[(arch, obj)]
            probes_summary: dict[str, Any] = {}
            for p in ALL_PROBES:
                a_cube, recall = acc_cube(correct[(arch, obj, p)])
                acc_by_obj_probe[(obj, p)] = a_cube
                probes_summary[p.value] = {
                    "accuracy": float(a_cube.mean()),
                    "accuracy_pct": float(a_cube.mean() * 100.0),
                    "recall": [float(v) for v in recall],
                    "seed_accuracies": [float(v) for v in a_cube.mean(axis=(1, 2))],
                    "seed_std": float(a_cube.mean(axis=(1, 2)).std(ddof=0)),
                }
            obj_scores[obj.value] = {
                "gyro_r2": float(p_metrics["explained"].mean()),
                "gyro_r2_pct": float(p_metrics["explained"].mean() * 100.0),
                "summary_gain": float(p_metrics["summary_gain"].mean()),
                "signed_gain": float(p_metrics["signed_gain"].mean()),
                "timing_acc": float(p_metrics["timing"].mean()),
                "seed_gyro_r2": [float(v) for v in p_metrics["explained"].mean(axis=(1, 2))],
                "probes": probes_summary,
            }

        gyro_delta = (
            pretext[(arch, ObjectiveName.A_SYNC)]["explained"]
            - pretext[(arch, ObjectiveName.B_SHIFT_AVG)]["explained"]
        )
        probe_contrasts: dict[str, Any] = {}
        vs_simple: dict[str, Any] = {}
        for p in ALL_PROBES:
            b_minus_a = acc_by_obj_probe[(ObjectiveName.B_SHIFT_AVG, p)] - acc_by_obj_probe[(ObjectiveName.A_SYNC, p)]
            gap_cubes[(arch, p)] = b_minus_a
            flips = correct[(arch, ObjectiveName.B_SHIFT_AVG, p)] - correct[(arch, ObjectiveName.A_SYNC, p)]
            probe_contrasts[p.value] = _uci_contrast(b_minus_a, draws, flips, test_means)
            vs_simple[p.value] = {
                "B_minus_simple_6": _uci_contrast(
                    acc_by_obj_probe[(ObjectiveName.B_SHIFT_AVG, p)] - simple_acc[p],
                    draws,
                    correct[(arch, ObjectiveName.B_SHIFT_AVG, p)] - simple_correct[p],
                    test_means,
                ),
                "A_minus_simple_6": _uci_contrast(
                    acc_by_obj_probe[(ObjectiveName.A_SYNC, p)] - simple_acc[p],
                    draws,
                    correct[(arch, ObjectiveName.A_SYNC, p)] - simple_correct[p],
                    test_means,
                ),
            }

        arch_results[arch.value] = {
            "spec": asdict(describe_architecture(arch, cfg)),
            "objectives": obj_scores,
            "pretext_A_minus_B_gyro_r2": _uci_contrast(gyro_delta, draws),
            "activity_B_minus_A": probe_contrasts,
            "vs_simple_6": vs_simple,
        }

    # Capacity relief contrast: mlp_6 gap minus mlp_16 gap.
    capacity_relief: dict[str, Any] = {}
    for p in ALL_PROBES:
        g6 = gap_cubes[(ArchName.MLP_6, p)]
        g16 = gap_cubes[(ArchName.MLP_16, p)]
        shrink = _uci_contrast(g6 - g16, draws)
        g6_mean = float(g6.mean())
        g16_mean = float(g16.mean())
        shrink["mlp_6_gap"] = g6_mean
        shrink["mlp_16_gap"] = g16_mean
        shrink["relative_reduction"] = float((g6_mean - g16_mean) / g6_mean) if abs(g6_mean) > 1e-12 else 0.0
        capacity_relief[p.value] = shrink

    # Anchor verification for linear_6 against EXP-076 / EXP-077.
    lin = arch_results[ArchName.LINEAR_6.value]
    if not is_synthetic and cfg.uci_folds == (0, 1, 2, 3, 4, 5, 6):
        measured = {
            "A_acc": lin["objectives"]["A_sync"]["probes"]["linear_probe"]["accuracy"],
            "B_acc": lin["objectives"]["B_shift_avg"]["probes"]["linear_probe"]["accuracy"],
            "B_minus_A_acc": lin["activity_B_minus_A"]["linear_probe"]["mean"],
            "A_explained": lin["objectives"]["A_sync"]["gyro_r2"],
            "B_explained": lin["objectives"]["B_shift_avg"]["gyro_r2"],
            "A_q_acc": lin["objectives"]["A_sync"]["probes"]["quadratic_probe"]["accuracy"],
            "B_q_acc": lin["objectives"]["B_shift_avg"]["probes"]["quadratic_probe"]["accuracy"],
        }
        max_err = max(abs(measured[k] - EXP076_ANCHOR[k]) for k in EXP076_ANCHOR)
        anchor_check = {
            "mode": "exact_exp076_exp077_7fold",
            "passed": bool(
                max_err <= 1e-6
                and lin["activity_B_minus_A"]["linear_probe"]["subjects"]["wins"] == 9
            ),
            "max_abs_err": float(max_err),
            "measured": measured,
            "reference": EXP076_ANCHOR,
        }
    else:
        anchor_check = {
            "mode": "synthetic_or_subset",
            "passed": bool(lin["pretext_A_minus_B_gyro_r2"]["mean"] > 0.0),
            "max_abs_err": None,
            "measured": {
                "A_acc": lin["objectives"]["A_sync"]["probes"]["linear_probe"]["accuracy"],
                "B_acc": lin["objectives"]["B_shift_avg"]["probes"]["linear_probe"]["accuracy"],
                "B_minus_A_acc": lin["activity_B_minus_A"]["linear_probe"]["mean"],
                "A_explained": lin["objectives"]["A_sync"]["gyro_r2"],
                "B_explained": lin["objectives"]["B_shift_avg"]["gyro_r2"],
            },
        }

    return {
        "archive": ArchiveName.UCI_HAR.value,
        "held_out_people": 9,
        "folds_evaluated": list(cfg.uci_folds),
        "seeds": list(cfg.seeds),
        "train_windows": int(len(train.label)),
        "test_windows": int(len(test.label)),
        "anchor_check": anchor_check,
        "simple_6_baseline": simple_summary,
        "architectures": arch_results,
        "capacity_relief_mlp6_vs_mlp16": capacity_relief,
        "split_audits": split_audits,
    }


def run_motionsense(
    archive: motion_sense.Archive,
    cfg: TrainConfig,
    *,
    is_synthetic: bool = False,
) -> dict[str, Any]:
    """Run full EXP-084 matrix on MotionSense (all 24 people across 8 disjoint triples)."""
    archive.validate()
    groups = np.random.default_rng(7800).permutation(np.arange(1, motion_sense.N + 1)).reshape(8, 3)
    n_seeds = len(cfg.seeds)
    n_inner = cfg.ms_inner_folds_per_group
    if not 1 <= n_inner <= FOLDS:
        raise ValueError(f"ms_inner_folds_per_group must be in 1..{FOLDS}, got {n_inner}")

    full_anchor = (
        verify_ms_full_56fold_anchor(archive)
        if (not is_synthetic and cfg.verify_full_ms_anchor)
        else {"mode": "skipped_in_synthetic_smoke", "passed": True, "max_abs_err": None}
    )

    # Storage shaped (n_seeds, 8, n_inner, 3) for per-person balanced accuracies & gyro metrics.
    acc_store: dict[tuple[ArchName, ObjectiveName, ProbeName], Float] = {
        (a, o, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for p in ALL_PROBES
    }
    recall_store: dict[tuple[ArchName, ObjectiveName, ProbeName], Float] = {
        (a, o, p): np.zeros((n_seeds, 8, n_inner, 3, ACTIVITIES), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for p in ALL_PROBES
    }
    simple_acc_store: dict[ProbeName, Float] = {
        p: np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for p in ALL_PROBES
    }
    simple_recall_store: dict[ProbeName, Float] = {
        p: np.zeros((n_seeds, 8, n_inner, 3, ACTIVITIES), dtype=np.float64)
        for p in ALL_PROBES
    }
    pretext_store: dict[tuple[ArchName, ObjectiveName], dict[str, Float]] = {
        (a, o): {
            "explained": np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64),
            "summary_gain": np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64),
            "signed_gain": np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64),
            "timing": np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64),
        }
        for a in ALL_ARCHS for o in ALL_OBJECTIVES
    }
    rescues_ba: dict[tuple[ArchName, ProbeName], Float] = {
        (a, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for p in ALL_PROBES
    }
    damage_ba: dict[tuple[ArchName, ProbeName], Float] = {
        (a, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for p in ALL_PROBES
    }
    counts_ba: dict[tuple[ArchName, ProbeName], list[int]] = {
        (a, p): [0, 0] for a in ALL_ARCHS for p in ALL_PROBES
    }
    rescues_vs_s: dict[tuple[ArchName, ObjectiveName, ProbeName], Float] = {
        (a, o, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for p in ALL_PROBES
    }
    damage_vs_s: dict[tuple[ArchName, ObjectiveName, ProbeName], Float] = {
        (a, o, p): np.zeros((n_seeds, 8, n_inner, 3), dtype=np.float64)
        for a in ALL_ARCHS for o in ALL_OBJECTIVES for p in ALL_PROBES
    }
    counts_vs_s: dict[tuple[ArchName, ObjectiveName, ProbeName], list[int]] = {
        (a, o, p): [0, 0] for a in ALL_ARCHS for o in ALL_OBJECTIVES for p in ALL_PROBES
    }

    split_audits: list[dict[str, Any]] = []
    seen_people: list[int] = []
    seen_windows = 0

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
            x_std = standardized(raw_x, fit_rows)
            y_std = standardized(raw_y, fit_rows)
            s_std = standardized(raw_s, fit_rows)
            x_raw_std = standardize_raw_accel(accel_all, fit_rows)

            time_scale = raw_y[fit_rows, SUMMARY:].reshape(-1, AXES, BLOCKS).std(axis=(0, 2))
            temporal_held = raw_y[held_rows, SUMMARY:].reshape(-1, AXES, BLOCKS) / time_scale[None, :, None]
            targets = {
                ObjectiveName.A_SYNC: y_std[fit_rows],
                ObjectiveName.B_SHIFT_AVG: shift_average_targets(y_std[fit_rows]),
            }

            linear_cache = {
                obj: fit_and_encode_linear(x_std, targets[obj], fit_rows, held_rows, width=6)
                for obj in ALL_OBJECTIVES
            }

            for s_idx, seed in enumerate(cfg.seeds):
                base_seed = seed + 1000 * g_idx + 100 * k_idx
                s_probes = evaluate_frozen_probes(
                    s_std, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                    probe_seed=base_seed + 10000, cfg=cfg,
                )
                for p_name, c_vec in s_probes.items():
                    cells = cell_means(test_means, c_vec)
                    simple_recall_store[p_name][s_idx, g_idx, k_idx] = cells
                    simple_acc_store[p_name][s_idx, g_idx, k_idx] = cells.mean(axis=1)

                for arch in ALL_ARCHS:
                    arch_corr: dict[tuple[ObjectiveName, ProbeName], Float] = {}
                    for obj in ALL_OBJECTIVES:
                        if arch is ArchName.LINEAR_6:
                            z_all, y_pred_held = linear_cache[obj]
                        elif arch is ArchName.CNN1D_6:
                            z_all, y_pred_held = fit_and_encode_neural(
                                arch, x_raw_std, targets[obj], fit_rows, held_rows,
                                seed=base_seed,
                                epochs=cfg.cnn_epochs_ms,
                                batch_size=cfg.batch_size_ms,
                                cfg=cfg,
                            )
                        else:
                            z_all, y_pred_held = fit_and_encode_neural(
                                arch, x_std, targets[obj], fit_rows, held_rows,
                                seed=base_seed,
                                epochs=cfg.mlp_epochs_ms,
                                batch_size=cfg.batch_size_ms,
                                cfg=cfg,
                            )

                        parts = total_and_parts(y_std[held_rows], y_pred_held, test_means)
                        timing = orientation(y_pred_held, temporal_held)
                        if arch is ArchName.LINEAR_6 and obj is ObjectiveName.B_SHIFT_AVG:
                            if not np.all(timing == CHANCE):
                                raise ValueError("Linear B_shift_avg retained timing on MotionSense")
                        pretext_store[(arch, obj)]["explained"][s_idx, g_idx, k_idx] = parts["explained"]
                        pretext_store[(arch, obj)]["summary_gain"][s_idx, g_idx, k_idx] = parts["summary_gain"]
                        pretext_store[(arch, obj)]["signed_gain"][s_idx, g_idx, k_idx] = parts["signed_gain"]
                        pretext_store[(arch, obj)]["timing"][s_idx, g_idx, k_idx] = cell_means(test_means, timing).mean(axis=1)

                        probe_out = evaluate_frozen_probes(
                            z_all, support_rows, train.label[support_rows], w_sup, held_rows, test.label,
                            probe_seed=base_seed + 20000, cfg=cfg,
                        )
                        for p_name, c_vec in probe_out.items():
                            arch_corr[(obj, p_name)] = c_vec
                            cells = cell_means(test_means, c_vec)
                            recall_store[(arch, obj, p_name)][s_idx, g_idx, k_idx] = cells
                            acc_store[(arch, obj, p_name)][s_idx, g_idx, k_idx] = cells.mean(axis=1)
                            flips_s = c_vec - s_probes[p_name]
                            rescues_vs_s[(arch, obj, p_name)][s_idx, g_idx, k_idx] = cell_means(
                                test_means, flips_s == 1.0
                            ).mean(axis=1)
                            damage_vs_s[(arch, obj, p_name)][s_idx, g_idx, k_idx] = cell_means(
                                test_means, flips_s == -1.0
                            ).mean(axis=1)
                            counts_vs_s[(arch, obj, p_name)][0] += int((flips_s > 0).sum())
                            counts_vs_s[(arch, obj, p_name)][1] += int((flips_s < 0).sum())

                    for p_name in ALL_PROBES:
                        flips = arch_corr[(ObjectiveName.B_SHIFT_AVG, p_name)] - arch_corr[(ObjectiveName.A_SYNC, p_name)]
                        rescues_ba[(arch, p_name)][s_idx, g_idx, k_idx] = cell_means(
                            test_means, flips == 1.0
                        ).mean(axis=1)
                        damage_ba[(arch, p_name)][s_idx, g_idx, k_idx] = cell_means(
                            test_means, flips == -1.0
                        ).mean(axis=1)
                        counts_ba[(arch, p_name)][0] += int((flips > 0).sum())
                        counts_ba[(arch, p_name)][1] += int((flips < 0).sum())

    if sorted(seen_people) != list(range(1, motion_sense.N + 1)) or seen_windows != len(archive.data.person):
        raise ValueError("MotionSense held-out triples failed to partition all 24 people")

    draws = np.random.default_rng(7801).integers(0, 8, size=(cfg.bootstrap_draws, 8))
    simple_summary = {
        p.value: {
            "accuracy": float(simple_acc_store[p].mean()),
            "accuracy_pct": float(simple_acc_store[p].mean() * 100.0),
            "recall": [float(v) for v in simple_recall_store[p].mean(axis=(0, 1, 2, 3))],
            "seed_accuracies": [float(v) for v in simple_acc_store[p].mean(axis=(1, 2, 3))],
        }
        for p in ALL_PROBES
    }

    arch_results: dict[str, Any] = {}
    gap_cubes: dict[tuple[ArchName, ProbeName], Float] = {}
    for arch in ALL_ARCHS:
        obj_scores: dict[str, Any] = {}
        for obj in ALL_OBJECTIVES:
            pm = pretext_store[(arch, obj)]
            probes_summary = {}
            for p in ALL_PROBES:
                a_cube = acc_store[(arch, obj, p)]
                r_cube = recall_store[(arch, obj, p)]
                probes_summary[p.value] = {
                    "accuracy": float(a_cube.mean()),
                    "accuracy_pct": float(a_cube.mean() * 100.0),
                    "recall": [float(v) for v in r_cube.mean(axis=(0, 1, 2, 3))],
                    "seed_accuracies": [float(v) for v in a_cube.mean(axis=(1, 2, 3))],
                    "seed_std": float(a_cube.mean(axis=(1, 2, 3)).std(ddof=0)),
                }
            obj_scores[obj.value] = {
                "gyro_r2": float(pm["explained"].mean()),
                "gyro_r2_pct": float(pm["explained"].mean() * 100.0),
                "summary_gain": float(pm["summary_gain"].mean()),
                "signed_gain": float(pm["signed_gain"].mean()),
                "timing_acc": float(pm["timing"].mean()),
                "seed_gyro_r2": [float(v) for v in pm["explained"].mean(axis=(1, 2, 3))],
                "probes": probes_summary,
            }

        gyro_delta = (
            pretext_store[(arch, ObjectiveName.A_SYNC)]["explained"]
            - pretext_store[(arch, ObjectiveName.B_SHIFT_AVG)]["explained"]
        )
        probe_contrasts: dict[str, Any] = {}
        vs_simple: dict[str, Any] = {}
        for p in ALL_PROBES:
            b_minus_a = (
                acc_store[(arch, ObjectiveName.B_SHIFT_AVG, p)]
                - acc_store[(arch, ObjectiveName.A_SYNC, p)]
            )
            gap_cubes[(arch, p)] = b_minus_a
            added, lost = counts_ba[(arch, p)]
            probe_contrasts[p.value] = _ms_contrast(
                b_minus_a, draws, rescues_ba[(arch, p)], damage_ba[(arch, p)], added, lost
            )
            vs_simple[p.value] = {}
            for tag, obj in (("B_minus_simple_6", ObjectiveName.B_SHIFT_AVG),
                             ("A_minus_simple_6", ObjectiveName.A_SYNC)):
                a_s, l_s = counts_vs_s[(arch, obj, p)]
                vs_simple[p.value][tag] = _ms_contrast(
                    acc_store[(arch, obj, p)] - simple_acc_store[p],
                    draws,
                    rescues_vs_s[(arch, obj, p)],
                    damage_vs_s[(arch, obj, p)],
                    a_s,
                    l_s,
                )

        arch_results[arch.value] = {
            "spec": asdict(describe_architecture(arch, cfg)),
            "objectives": obj_scores,
            "pretext_A_minus_B_gyro_r2": _ms_contrast(gyro_delta, draws),
            "activity_B_minus_A": probe_contrasts,
            "vs_simple_6": vs_simple,
        }

    capacity_relief: dict[str, Any] = {}
    for p in ALL_PROBES:
        g6 = gap_cubes[(ArchName.MLP_6, p)]
        g16 = gap_cubes[(ArchName.MLP_16, p)]
        shrink = _ms_contrast(g6 - g16, draws)
        g6_mean = float(g6.mean())
        g16_mean = float(g16.mean())
        shrink["mlp_6_gap"] = g6_mean
        shrink["mlp_16_gap"] = g16_mean
        shrink["relative_reduction"] = float((g6_mean - g16_mean) / g6_mean) if abs(g6_mean) > 1e-12 else 0.0
        capacity_relief[p.value] = shrink

    lin = arch_results[ArchName.LINEAR_6.value]
    matched_lin_ok = (
        lin["activity_B_minus_A"]["linear_probe"]["mean"] >= 0.20
        and lin["activity_B_minus_A"]["linear_probe"]["subjects"]["wins"] >= 22
        and lin["pretext_A_minus_B_gyro_r2"]["mean"] >= 0.05
    ) if not is_synthetic else (lin["pretext_A_minus_B_gyro_r2"]["mean"] > 0.0)

    return {
        "archive": ArchiveName.MOTIONSENSE.value,
        "held_out_people": 24,
        "held_out_groups": 8,
        "inner_folds_per_group": n_inner,
        "seeds": list(cfg.seeds),
        "total_windows": int(len(archive.data.person)),
        "anchor_check": {
            "full_56fit": full_anchor,
            "matched_subset_direction_ok": bool(matched_lin_ok),
            "passed": bool(full_anchor["passed"] and matched_lin_ok),
        },
        "simple_6_baseline": simple_summary,
        "architectures": arch_results,
        "capacity_relief_mlp6_vs_mlp16": capacity_relief,
        "split_audits": split_audits,
    }


def evaluate_verdict(archives_out: dict[str, Any], *, is_synthetic: bool = False) -> dict[str, Any]:
    """Apply preregistered EXP-084 decision gates cleanly without post-hoc tuning."""
    subject_gates = {
        ArchiveName.UCI_HAR.value: (8, 7),
        ArchiveName.MOTIONSENSE.value: (19, 17),
    }
    pretext_validity: dict[str, dict[str, bool]] = {}
    anchor_ok = True
    all_pretext_valid = True

    for arch_key, res in archives_out.items():
        anchor_ok = anchor_ok and bool(res["anchor_check"]["passed"])
        min_sub_strong, _ = subject_gates[arch_key]
        pretext_validity[arch_key] = {}
        for arch in NEURAL_ARCHS:
            a_res = res["architectures"][arch.value]
            a_r2 = a_res["objectives"]["A_sync"]["gyro_r2"]
            diff = a_res["pretext_A_minus_B_gyro_r2"]
            ok = (
                (a_r2 > 0.15 and diff["mean"] >= 0.02 and diff["subjects"]["wins"] >= min_sub_strong)
                if not is_synthetic
                else (diff["mean"] > 0.0)
            )
            pretext_validity[arch_key][arch.value] = bool(ok)
            all_pretext_valid = all_pretext_valid and bool(ok)

    if not anchor_ok or not all_pretext_valid:
        return {
            "primary_verdict": Verdict.PRETEXT_INVALID_OR_ABORTED.value,
            "anchor_ok": anchor_ok,
            "all_pretext_valid": all_pretext_valid,
            "pretext_validity": pretext_validity,
            "h1_reversal_persists_d6_linear_probe": False,
            "h1_reversal_persists_d6_nonlinear_probe": False,
            "h2_capacity_relief_d16": False,
            "h0_linear_artifact": False,
        }

    h1_lin = True
    h1_nonlin = True
    h2_relief = True
    h0_artifact = True

    for arch_key, res in archives_out.items():
        min_strong, min_weak = subject_gates[arch_key]
        for arch in (ArchName.MLP_6, ArchName.CNN1D_6):
            lin_c = res["architectures"][arch.value]["activity_B_minus_A"][ProbeName.LINEAR.value]
            quad_c = res["architectures"][arch.value]["activity_B_minus_A"][ProbeName.QUADRATIC.value]
            mlp_c = res["architectures"][arch.value]["activity_B_minus_A"][ProbeName.MLP.value]

            if not (lin_c["mean"] >= 0.05 and lin_c["subjects"]["wins"] >= min_strong):
                h1_lin = False
            if not (
                (quad_c["mean"] >= 0.03 and quad_c["subjects"]["wins"] >= min_strong)
                or (mlp_c["mean"] >= 0.03 and mlp_c["subjects"]["wins"] >= min_strong)
            ):
                h1_nonlin = False

            lin_elim = lin_c["mean"] < 0.02 or lin_c["subjects"]["wins"] < min_weak
            mlp_elim = mlp_c["mean"] < 0.02 or mlp_c["subjects"]["wins"] < min_weak
            if not (lin_elim and mlp_elim):
                h0_artifact = False

        cap_lin = res["capacity_relief_mlp6_vs_mlp16"][ProbeName.LINEAR.value]
        g16_c = res["architectures"][ArchName.MLP_16.value]["activity_B_minus_A"][ProbeName.LINEAR.value]
        if not (cap_lin["relative_reduction"] >= 0.50 or g16_c["mean"] < 0.03):
            h2_relief = False

    if h0_artifact:
        primary = Verdict.H0_LINEAR_ARTIFACT
    elif h1_lin and h2_relief:
        primary = Verdict.H2_CAPACITY_RELIEF_D16
    elif h1_lin:
        primary = Verdict.H1_REVERSAL_PERSISTS_NONLINEAR_D6
    else:
        primary = Verdict.PARTIAL_MIXED

    return {
        "primary_verdict": primary.value,
        "anchor_ok": anchor_ok,
        "all_pretext_valid": all_pretext_valid,
        "pretext_validity": pretext_validity,
        "h1_reversal_persists_d6_linear_probe": h1_lin,
        "h1_reversal_persists_d6_nonlinear_probe": h1_nonlin,
        "h2_capacity_relief_d16": h2_relief,
        "h0_linear_artifact": h0_artifact,
    }


def make_synthetic_datasets(seed: int = 8400) -> tuple[tuple[Windows, Windows], motion_sense.Archive]:
    """Generate fast, realistic synthetic UCI HAR & MotionSense datasets for L0/L1 smoke."""
    rng = np.random.default_rng(seed)
    t = np.arange(LENGTH, dtype=np.float64) * 2.0 * np.pi / LENGTH

    def make_windows(people_ids: Int, repeats: int) -> Windows:
        people = np.repeat(people_ids, ACTIVITIES * repeats)
        labels = np.tile(np.repeat(np.arange(ACTIVITIES, dtype=np.int64), repeats), len(people_ids))
        n = len(people)
        phase = rng.uniform(0.0, 2.0 * np.pi, size=(n, AXES, 1))
        # Strong shared random-phase oscillation (clock-aligned pretext signal).
        sync_wave = 2.5 * np.cos(t[None, None, :] + phase)
        # Activity-dependent DC offset + frequency amplitude (phase-invariant activity signal).
        dc = ((labels[:, None] % 3) - 1.0)[:, :, None] * 0.45 + (labels[:, None] // 3)[:, :, None] * 0.35
        amp = 0.25 + 0.18 * labels[:, None, None]
        act_wave = amp * np.sin(6.0 * t[None, None, :] + rng.uniform(0.0, 2.0 * np.pi, size=(n, AXES, 1)))
        accel = sync_wave + dc + act_wave + 0.25 * rng.normal(size=(n, AXES, LENGTH))
        gyro = sync_wave + 0.6 * dc + 0.7 * act_wave + 0.25 * rng.normal(size=(n, AXES, LENGTH))
        return Windows(people, labels, accel, gyro)

    uci_train = make_windows(np.arange(1, 22, dtype=np.int64), repeats=3)
    uci_test = make_windows(np.arange(22, 31, dtype=np.int64), repeats=3)

    ms_win = make_windows(np.arange(1, 25, dtype=np.int64), repeats=4)
    pairs = np.arange(len(ms_win.person), dtype=np.int64).reshape(-1, 2)
    counts = {
        "trials": 144,
        "rows": len(ms_win.person) * LENGTH,
        "tail_rows": 0,
        "complete": len(ms_win.person),
        "invalid": 0,
        "windows": len(ms_win.person),
        "possible_pairs": len(pairs),
        "pairs": len(pairs),
    }
    ms_archive = motion_sense.Archive(ms_win, pairs, counts)
    ms_archive.validate()
    return (uci_train, uci_test), ms_archive


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render concise human-readable Markdown summary directly from computed metrics."""
    lines = [
        "# EXP-084 · Nonlinear Sensor Encoder Reversal Check (UCI HAR & MotionSense)",
        "",
        f"- **Mode:** `{payload['mode']}`",
        f"- **Primary Verdict:** `{payload['verdict']['primary_verdict']}`",
        f"- **Anchor Check OK:** `{payload['verdict']['anchor_ok']}` | **All Pretext Valid:** `{payload['verdict']['all_pretext_valid']}`",
        f"- **Elapsed Seconds:** `{payload['elapsed_seconds']:.2f}s` (`{payload['hardware']}`)",
        "",
    ]
    for arch_key, res in payload["archives"].items():
        lines.extend([
            f"## Archive: `{arch_key}` ({res['held_out_people']} held-out people)",
            "",
            "| Architecture | d | Enc Params | A Gyro R² | B Gyro R² | ΔGyro (A−B) | Linear Probe B−A (pp) | Subj W/T/L | Quad Probe B−A (pp) | MLP Probe B−A (pp) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        ])
        for arch in ALL_ARCHS:
            ar = res["architectures"][arch.value]
            sp = ar["spec"]
            a_r2 = ar["objectives"]["A_sync"]["gyro_r2_pct"]
            b_r2 = ar["objectives"]["B_shift_avg"]["gyro_r2_pct"]
            dg = ar["pretext_A_minus_B_gyro_r2"]["mean_pp"]
            c_lin = ar["activity_B_minus_A"]["linear_probe"]
            c_q = ar["activity_B_minus_A"]["quadratic_probe"]
            c_m = ar["activity_B_minus_A"]["mlp_probe"]
            sub = c_lin["subjects"]
            lines.append(
                f"| `{arch.value}` | {sp['bottleneck_dim']} | {sp['encoder_params']:,} "
                f"| {a_r2:.1f}% | {b_r2:.1f}% | {dg:+.1f} "
                f"| {c_lin['mean_pp']:+.2f} | {sub['wins']}/{sub['ties']}/{sub['losses']} "
                f"| {c_q['mean_pp']:+.2f} | {c_m['mean_pp']:+.2f} |"
            )
        sb = res["simple_6_baseline"]
        lines.extend([
            "",
            f"- **`simple_6` (`S`) baseline accuracy:** Linear `{sb['linear_probe']['accuracy_pct']:.2f}%` · "
            f"Quadratic `{sb['quadratic_probe']['accuracy_pct']:.2f}%` · MLP `{sb['mlp_probe']['accuracy_pct']:.2f}%`.",
            "",
        ])
    return "\n".join(lines) + "\n"


def _git_sha_safe() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run_experiment(
    cfg: TrainConfig,
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    synthetic_smoke: bool = False,
    archives: tuple[ArchiveName, ...] = (ArchiveName.UCI_HAR, ArchiveName.MOTIONSENSE),
) -> dict[str, Any]:
    """Run EXP-084 across requested archives and return structured JSON-ready payload."""
    started = time.monotonic()
    torch.set_num_threads(cfg.torch_threads)

    archives_out: dict[str, Any] = {}
    inputs_provenance: dict[str, str] = {}

    if synthetic_smoke:
        (uci_train, uci_test), ms_archive = make_synthetic_datasets()
        if ArchiveName.UCI_HAR in archives:
            archives_out[ArchiveName.UCI_HAR.value] = run_uci_har(uci_train, uci_test, cfg, is_synthetic=True)
        if ArchiveName.MOTIONSENSE in archives:
            archives_out[ArchiveName.MOTIONSENSE.value] = run_motionsense(ms_archive, cfg, is_synthetic=True)
        inputs_provenance["synthetic_smoke"] = "seed=8400"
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
        "exp_id": "EXP-084",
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
                        help="Run fast deterministic synthetic L1 smoke (~10s, zero external files)")
    parser.add_argument("--archives", nargs="+", choices=[a.value for a in ArchiveName],
                        default=[a.value for a in ArchiveName],
                        help="Archives to evaluate")
    parser.add_argument("--seeds", nargs="+", type=int, default=[8401, 8402, 8403])
    parser.add_argument("--uci-folds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6])
    parser.add_argument("--ms-inner-folds", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--bootstrap-draws", type=int, default=20_000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        cfg = TrainConfig(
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
            probe_mlp_steps=15,
            uci_folds=(0,),
            ms_inner_folds_per_group=1,
            bootstrap_draws=200,
            torch_threads=1,
            verify_full_ms_anchor=False,
        )
    else:
        cfg = TrainConfig(
            seeds=tuple(args.seeds),
            uci_folds=tuple(args.uci_folds),
            ms_inner_folds_per_group=args.ms_inner_folds,
            bootstrap_draws=args.bootstrap_draws,
            torch_threads=args.torch_threads,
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
        "elapsed_seconds": round(payload["elapsed_seconds"], 3),
        "output": str(args.output),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
