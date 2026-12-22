from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

from scripts import exp093_resnet_eurosat_d4_gates as exp093
from scripts.exp090_whitening_eurosat_d4 import (
    D4_ORDER,
    EUROSAT_CIRRUS_INDEX,
    EUROSAT_NUM_CLASSES,
    EUROSAT_RGB_INDICES,
    EUROSAT_TARGET_INDICES,
    _class_balanced_weights,
    apply_d4_numpy,
)
from scripts.exp093_resnet_eurosat_d4_gates import (
    EUROSAT_RED_EDGE_INDICES,
    FrozenASyncReadout,
    ResNet18D4Trunk,
    StageAVerdict,
    StageBVerdict,
    WeightedWhitener,
    build_exp093_dense_targets,
    describe_exp093_costs,
    eval_dense_red_edge_transfer,
    evaluate_stageA_gates,
    evaluate_stageB_gates,
    fit_cv_logreg_probe,
    fit_cv_ridge_probe,
    fit_rf_probe_hygienic,
    fit_whitened_knn_probe,
    make_stratified_group_folds,
    make_synthetic_eurosat_d4_exp093,
    seed_t_summary,
    student_t_crit_95,
    verify_resnet18_d4_equivariance,
    verify_stageA_gate_allows_stageB,
)


def _shm_dir(prefix: str) -> Path:
    base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def test_resnet18_d4_exact_equivariance_and_gap_invariance() -> None:
    """Verify full ResNet18-D4 (64->128->256->512) 16x16 map D4 equivariance & GAP invariance < 1e-4."""
    res = verify_resnet18_d4_equivariance(base_channels=64, img_size=64, gn_groups=8, seed=9300)
    assert res["map_shape"] == [512, 16, 16]
    assert res["gap_dim"] == 512
    assert res["trunk_params"] == 11_168_832
    assert res["max_arch_map_equivariance_err"] < 1e-4
    assert res["max_arch_gap_invariance_err"] < 1e-4
    assert res["max_orbit_map_equivariance_err"] < 1e-4
    assert res["max_orbit_gap_invariance_err"] < 1e-4
    assert res["passed_lt_1e4"] is True
    # Unconstrained single-pass GAP must NOT be forced to 0% phase variance so G3 is non-vacuous.
    assert res["unconstrained_single_pass_gap_phase_var_frac"] > 1e-4

    costs = describe_exp093_costs(img_size=64, base_channels=64, gn_groups=8)
    ro = costs["readouts"]
    assert abs(ro["readout_1_gap_1x"]["flops_ratio_vs_1x_trunk"] - 1.0) < 1e-6
    assert abs(ro["readout_2_gap_8view_probe_1x"]["flops_ratio_vs_1x_trunk"] - 1.0) < 1e-6
    assert 7.9 < ro["readout_3_orbit_mean_8x"]["flops_ratio_vs_1x_trunk"] <= 8.01
    assert 1.0 < ro["readout_4_distilled_head_unwhitened"]["flops_ratio_vs_1x_trunk"] < 1.05
    assert 1.99 < ro["readout_5_separate_student_2x"]["flops_ratio_vs_1x_trunk"] < 2.01


def test_disjoint_sentinel2_bands_and_noncircular_red_edge_targets() -> None:
    """Verify B05-B07 {4,5,6} is strictly disjoint from RGB & NIR/SWIR and preserves exact D4 geometry."""
    rgb = set(EUROSAT_RGB_INDICES)
    pretext = set(EUROSAT_TARGET_INDICES)
    red_edge = set(EUROSAT_RED_EDGE_INDICES)
    assert rgb == {3, 2, 1}
    assert pretext == {7, 12, 10, 11}
    assert red_edge == {4, 5, 6}
    assert red_edge.isdisjoint(rgb | pretext)
    assert rgb.isdisjoint(pretext)
    assert EUROSAT_CIRRUS_INDEX not in (rgb | pretext | red_edge)

    bundle = make_synthetic_eurosat_d4_exp093(seed=9301, n_train=60, n_val=30, n_test=30, img_size=32)
    assert bundle.split_audit["split_overlap"] == 0
    targets = build_exp093_dense_targets(bundle)
    assert targets.y_map_sync.shape == (120, 4, 8, 8)
    assert targets.y_re_map.shape == (120, 3, 8, 8)
    assert targets.max_inv_err < 1e-11
    for g in range(D4_ORDER):
        np.testing.assert_allclose(apply_d4_numpy(targets.y_map_inv[:8], g), targets.y_map_inv[:8], atol=1e-11)
        np.testing.assert_allclose(apply_d4_numpy(targets.y_re_map_inv[:8], g), targets.y_re_map_inv[:8], atol=1e-11)

    # Refit optimal 1x1 conv on held-out red-edge B05-B07 runs cleanly and yields finite R^2.
    trunk = ResNet18D4Trunk(in_ch=3, base_channels=8, gn_groups=4)
    re_res = eval_dense_red_edge_transfer(
        trunk, torch.from_numpy(bundle.x_rgb), targets, bundle.train_rows, bundle.test_rows,
        device=torch.device("cpu"), batch_size=32, use_amp_bf16=False,
    )
    assert np.isfinite(re_res["red_edge_r2_total"])
    assert np.isfinite(re_res["red_edge_r2_spatial_only"])
    assert np.isfinite(re_res["red_edge_r2_orient_only"])


def test_g0_probe_hygiene_invertible_rescale_and_rf_reseed() -> None:
    """Verify <= 0.5 pp drift under extreme invertible rescaling & RF reseeding + zero CV leakage."""
    rng = np.random.default_rng(9305)
    n_fit, n_eval, d = 800, 1200, 16
    y_fit = np.tile(np.arange(EUROSAT_NUM_CLASSES), n_fit // EUROSAT_NUM_CLASSES).astype(np.int64)
    y_eval = np.tile(np.arange(EUROSAT_NUM_CLASSES), n_eval // EUROSAT_NUM_CLASSES).astype(np.int64)
    rng.shuffle(y_fit)
    rng.shuffle(y_eval)
    w_fit = _class_balanced_weights(y_fit, EUROSAT_NUM_CLASSES)
    w_eval = _class_balanced_weights(y_eval, EUROSAT_NUM_CLASSES)

    centers = rng.normal(0.0, 1.4, size=(EUROSAT_NUM_CLASSES, d))
    scales = np.geomspace(1.0, 25.0, d)
    q_mix, _ = np.linalg.qr(rng.normal(size=(d, d)))
    mix = scales[None, :] * q_mix
    x_fit = (centers[y_fit] + rng.normal(0.0, 0.8, size=(n_fit, d))) @ mix.T
    x_eval = (centers[y_eval] + rng.normal(0.0, 0.8, size=(n_eval, d))) @ mix.T

    diag_mat = np.diag(np.geomspace(1e-3, 1e3, d))
    orth_mat, _ = np.linalg.qr(rng.normal(size=(d, d)))
    wh = WeightedWhitener.fit(x_fit, w_fit)
    wh_mat = wh.inv_sd[:, None] * wh.proj

    def _bal(pred: np.ndarray) -> float:
        return float(((pred == y_eval).astype(np.float64) @ w_eval) * 100.0)

    p_lr_0, m_lr_0 = fit_cv_logreg_probe(x_fit, y_fit, w_fit, x_eval, n_classes=EUROSAT_NUM_CLASSES, n_folds=5)
    p_ri_0, m_ri_0 = fit_cv_ridge_probe(x_fit, y_fit, w_fit, x_eval, n_classes=EUROSAT_NUM_CLASSES, n_folds=5)
    p_kn_0, _ = fit_whitened_knn_probe(x_fit, y_fit, w_fit, x_eval, n_classes=EUROSAT_NUM_CLASSES, k=11)

    for mat in (diag_mat, orth_mat, wh_mat):
        p_lr_t, m_lr_t = fit_cv_logreg_probe(x_fit @ mat, y_fit, w_fit, x_eval @ mat, n_classes=EUROSAT_NUM_CLASSES, n_folds=5)
        p_ri_t, m_ri_t = fit_cv_ridge_probe(x_fit @ mat, y_fit, w_fit, x_eval @ mat, n_classes=EUROSAT_NUM_CLASSES, n_folds=5)
        p_kn_t, _ = fit_whitened_knn_probe(x_fit @ mat, y_fit, w_fit, x_eval @ mat, n_classes=EUROSAT_NUM_CLASSES, k=11)
        assert abs(_bal(p_lr_t) - _bal(p_lr_0)) <= 0.5
        assert abs(_bal(p_ri_t) - _bal(p_ri_0)) <= 0.5
        assert abs(_bal(p_kn_t) - _bal(p_kn_0)) <= 0.5
        assert m_lr_t["best_lambda"] == m_lr_0["best_lambda"]
        assert m_ri_t["best_lambda"] == m_ri_0["best_lambda"]

    # Zero test-set leakage: corrupting x_eval leaves train fit stats & CV lambda unchanged.
    _, m_lr_corrupt = fit_cv_logreg_probe(x_fit, y_fit, w_fit, x_eval + 1e5, n_classes=EUROSAT_NUM_CLASSES, n_folds=5)
    assert m_lr_corrupt["best_lambda"] == m_lr_0["best_lambda"]
    assert abs(m_lr_corrupt["best_cv_bal_acc"] - m_lr_0["best_cv_bal_acc"]) < 1e-12

    # Group-aware CV keeps all 8 D4 views of every tile in the exact same fold.
    groups_8v = np.repeat(np.arange(100, dtype=np.int64), D4_ORDER)
    y_8v = np.repeat(np.arange(100, dtype=np.int64) % EUROSAT_NUM_CLASSES, D4_ORDER)
    folds_8v = make_stratified_group_folds(y_8v, n_folds=5, groups=groups_8v)
    for gid in range(100):
        assert len(set(folds_8v[groups_8v == gid].tolist())) == 1

    # RF exact diagonal rescale invariance (fixed seed) + reseed stability check <= 0.5 pp.
    rf0 = fit_rf_probe_hygienic(x_fit, y_fit, w_fit, x_eval, n_classes=EUROSAT_NUM_CLASSES, seed=101, n_trees=100, max_depth=7)
    rf_diag = fit_rf_probe_hygienic(x_fit @ diag_mat, y_fit, w_fit, x_eval @ diag_mat, n_classes=EUROSAT_NUM_CLASSES, seed=101, n_trees=100, max_depth=7)
    np.testing.assert_array_equal(rf0, rf_diag)
    rf_accs = [
        _bal(fit_rf_probe_hygienic(x_fit, y_fit, w_fit, x_eval, n_classes=EUROSAT_NUM_CLASSES, seed=s, n_trees=160, max_depth=7))
        for s in (101, 202, 303)
    ]
    assert (max(rf_accs) - min(rf_accs)) <= 0.5


def test_seed_t_ci_exactness_and_stageB_strict_gate_blocking() -> None:
    """Verify exact Student-t critical values, EXP-090 d=32 seed CI, and Stage B hard gate blocking."""
    assert abs(student_t_crit_95(1) - 12.7062047364) < 1e-7
    assert abs(student_t_crit_95(2) - 4.3026527299) < 1e-7
    assert abs(student_t_crit_95(4) - 2.7764451052) < 1e-7
    assert abs(student_t_crit_95(10) - 2.2281388520) < 1e-7

    # Reproduce Opus 5.6's exact EXP-090 d=32 seed t-CI check (~ -1.7 to +5.0 pp).
    s = seed_t_summary([0.021417767, 0.001684598, 0.027475677], scale=100.0)
    assert abs(s["mean"] - 1.68593) < 1e-3
    assert -1.70 < s["seed_t_ci95_low"] < -1.60
    assert 5.00 < s["seed_t_ci95_high"] < 5.08

    # Gate decision logic: G0, G1, G2, G3 sequential enforcement.
    g_pass = evaluate_stageA_gates(
        g0_pass=True, integrity_ok=True,
        a_sync_gap_bal_accs=[0.80, 0.81, 0.79],
        b_inv_gap_bal_accs=[0.85, 0.86, 0.84],
        untrained_gap_bal_accs=[0.65, 0.66, 0.64],
        a_sync_re_r2s=[0.78, 0.79, 0.77],
        b_inv_re_r2s=[0.60, 0.61, 0.59],
    )
    assert g_pass["allow_stageB"] is True
    assert g_pass["verdict"] == StageAVerdict.PASS_PROCEED_TO_STAGEB.value

    g_fail_g1 = evaluate_stageA_gates(
        g0_pass=True, integrity_ok=True,
        a_sync_gap_bal_accs=[0.70, 0.71, 0.69],
        b_inv_gap_bal_accs=[0.76, 0.77, 0.75],
        untrained_gap_bal_accs=[0.55, 0.56, 0.54],
        a_sync_re_r2s=[0.78, 0.79, 0.77],
        b_inv_re_r2s=[0.60, 0.61, 0.59],
    )
    assert g_fail_g1["allow_stageB"] is False
    assert g_fail_g1["verdict"] == StageAVerdict.STOP_G1_COMPETENCE_TOY_SETTING.value

    g_fail_g2 = evaluate_stageA_gates(
        g0_pass=True, integrity_ok=True,
        a_sync_gap_bal_accs=[0.80, 0.81, 0.79],
        b_inv_gap_bal_accs=[0.85, 0.86, 0.84],
        untrained_gap_bal_accs=[0.65, 0.66, 0.64],
        a_sync_re_r2s=[0.75, 0.76, 0.74],
        b_inv_re_r2s=[0.71, 0.72, 0.70],
    )
    assert g_fail_g2["allow_stageB"] is False
    assert g_fail_g2["verdict"] == StageAVerdict.STOP_G2_THESIS_A_DEAD_DENSE_VALUE.value

    g_fail_g3 = evaluate_stageA_gates(
        g0_pass=True, integrity_ok=True,
        a_sync_gap_bal_accs=[0.82, 0.83, 0.81],
        b_inv_gap_bal_accs=[0.83, 0.84, 0.82],
        untrained_gap_bal_accs=[0.65, 0.66, 0.64],
        a_sync_re_r2s=[0.78, 0.79, 0.77],
        b_inv_re_r2s=[0.60, 0.61, 0.59],
    )
    assert g_fail_g3["allow_stageB"] is False
    assert g_fail_g3["verdict"] == StageAVerdict.STOP_G3_GAP_ALREADY_FIXES_IT.value

    # Stage B G4 & G5 verdicts.
    gb_full = evaluate_stageB_gates(
        head_unw_accs=[0.86, 0.87, 0.85, 0.86, 0.86],
        gap_1x_accs=[0.80, 0.81, 0.79, 0.80, 0.80],
        gap_8view_accs=[0.82, 0.83, 0.81, 0.82, 0.82],
        b_inv_accs=[0.87, 0.88, 0.86, 0.87, 0.87],
        joint_inv_accs=[0.84, 0.85, 0.83, 0.84, 0.84],
        a_sync_re_r2s=[0.80, 0.81, 0.79, 0.80, 0.80],
        joint_re_r2s=[0.78, 0.79, 0.77, 0.78, 0.78],
    )
    assert gb_full["G4_pass"] is True and gb_full["G5_pass"] is True
    assert gb_full["verdict"] == StageBVerdict.THESIS_A_FULL_CONFIRMED.value

    gb_frozen_only = evaluate_stageB_gates(
        head_unw_accs=[0.86, 0.87, 0.85, 0.86, 0.86],
        gap_1x_accs=[0.80, 0.81, 0.79, 0.80, 0.80],
        gap_8view_accs=[0.82, 0.83, 0.81, 0.82, 0.82],
        b_inv_accs=[0.87, 0.88, 0.86, 0.87, 0.87],
        joint_inv_accs=[0.865, 0.875, 0.855, 0.865, 0.865],
        a_sync_re_r2s=[0.80, 0.81, 0.79, 0.80, 0.80],
        joint_re_r2s=[0.79, 0.80, 0.78, 0.79, 0.79],
    )
    assert gb_frozen_only["G4_pass"] is True and gb_frozen_only["G5_pass"] is False
    assert gb_frozen_only["verdict"] == StageBVerdict.THESIS_A_FROZEN_RELEASED_TRUNKS_ONLY.value

    gb_g4_fail = evaluate_stageB_gates(
        head_unw_accs=[0.83, 0.84, 0.82, 0.83, 0.83],
        gap_1x_accs=[0.80, 0.81, 0.79, 0.80, 0.80],
        gap_8view_accs=[0.825, 0.835, 0.815, 0.825, 0.825],
        b_inv_accs=[0.87, 0.88, 0.86, 0.87, 0.87],
        joint_inv_accs=[0.82, 0.83, 0.81, 0.82, 0.82],
        a_sync_re_r2s=[0.80, 0.81, 0.79, 0.80, 0.80],
        joint_re_r2s=[0.70, 0.71, 0.69, 0.70, 0.70],
    )
    assert gb_g4_fail["G4_pass"] is False
    assert gb_g4_fail["verdict"] == StageBVerdict.METHOD_CLAIM_DROPPED_G4_FAILED.value

    # CLI strict blocking test: Stage B MUST refuse to run when Stage A failed!
    tmp = _shm_dir("exp093_block_")
    try:
        failed_gate_path = tmp / "failed_stageA.json"
        out_b_path = tmp / "blocked_stageB.json"
        failed_gate_path.write_text(
            json.dumps({"verdict": g_fail_g3["verdict"], "gates": g_fail_g3}), encoding="utf-8"
        )
        ok, msg = verify_stageA_gate_allows_stageB(json.loads(failed_gate_path.read_text(encoding="utf-8")))
        assert ok is False and "BLOCKED" in msg

        proc = subprocess.run(
            [
                sys.executable,
                str(Path(exp093.__file__).resolve()),
                "--stage", "stageB_full",
                "--mode", "synthetic_smoke",
                "--stageA-gate-json", str(failed_gate_path),
                "--output-stageB", str(out_b_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 3
        blocked_json = json.loads(out_b_path.read_text(encoding="utf-8"))
        assert blocked_json["verdict"] == StageBVerdict.BLOCKED_STAGEA_FAILED.value
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_stageA_and_stageB_synthetic_smoke_end_to_end() -> None:
    """Run G0, Stage A, and authorized Stage B end-to-end in synthetic_smoke mode using /dev/shm."""
    tmp = _shm_dir("exp093_e2e_")
    try:
        script = str(Path(exp093.__file__).resolve())
        out_g0 = tmp / "g0.json"
        out_a = tmp / "stageA.json"
        rep_a = tmp / "stageA.md"
        out_b = tmp / "stageB.json"
        rep_b = tmp / "stageB.md"
        ckpt_dir = tmp / "ckpts"

        # 1. Stage A (runs G0 + Stage A synthetic smoke + saves checkpoints).
        proc_a = subprocess.run(
            [
                sys.executable, script,
                "--stage", "stageA_gate",
                "--mode", "synthetic_smoke",
                "--output-g0", str(out_g0),
                "--output-stageA", str(out_a),
                "--report-stageA", str(rep_a),
                "--checkpoint-dir", str(ckpt_dir),
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc_a.returncode == 0, f"Stage A failed: stderr={proc_a.stderr}\nstdout={proc_a.stdout}"
        g0 = json.loads(out_g0.read_text(encoding="utf-8"))
        sa = json.loads(out_a.read_text(encoding="utf-8"))
        assert g0["gates"]["G0_pass"] is True
        assert sa["split_audit"]["split_overlap"] == 0
        assert sa["max_decomp_err"] < 1e-8
        assert "EXP-093 Stage A" in rep_a.read_text(encoding="utf-8")
        for arm in ("A_sync", "B_inv", "untrained"):
            assert arm in sa["arms"]
            assert sa["arms"][arm]["red_edge_r2_total"]["n_seeds"] == 2
        assert (ckpt_dir / "stageA_A_sync_seed0.pt").exists()

        # 2. Construct an explicitly passing Stage A gate JSON to exercise the full Stage B code path.
        passing_gate = tmp / "passing_stageA.json"
        passing_gate.write_text(
            json.dumps({
                "verdict": StageAVerdict.PASS_PROCEED_TO_STAGEB.value,
                "gates": {
                    "G0_pass": True,
                    "G1_pass": True,
                    "G2_pass": True,
                    "G3_pass": True,
                    "all_stageA_gates_pass": True,
                    "allow_stageB": True,
                },
            }),
            encoding="utf-8",
        )
        proc_b = subprocess.run(
            [
                sys.executable, script,
                "--stage", "stageB_full",
                "--mode", "synthetic_smoke",
                "--stageA-gate-json", str(passing_gate),
                "--checkpoint-dir", str(ckpt_dir),
                "--output-stageB", str(out_b),
                "--report-stageB", str(rep_b),
            ],
            capture_output=True, text=True, check=False,
        )
        assert proc_b.returncode == 0, f"Stage B failed: stderr={proc_b.stderr}\nstdout={proc_b.stdout}"
        sb = json.loads(out_b.read_text(encoding="utf-8"))
        assert sb["stage"] == "stageB_full"
        for ro in FrozenASyncReadout:
            assert ro.value in sb["frozen_A_sync_readouts"]
            assert sb["frozen_A_sync_readouts"][ro.value]["cv_logreg_bal_acc_pct"]["n_seeds"] == 2
        for k in ("vec32_A_sync", "vec32_B_inv", "A_mix_025", "vicreg_d4", "supervised_ceiling"):
            assert k in sb["aux_models_3seed"]
        assert "G4_pass" in sb["gates"] and "G5_pass" in sb["gates"]
        assert "EXP-093 Stage B" in rep_b.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_weighted_ridge_degenerate_whitened_5400x524_exact_parity() -> None:
    """Regression test for LAPACK dgesdd SVD nonconvergence on 5400x524 whitened (A^T A == I) matrices."""
    from scripts.exp093_resnet_eurosat_d4_gates import _solve_weighted_ridge_svd

    rng = np.random.default_rng(9305)
    n_tr, d, n_ev, n_classes = 5400, 524, 128, 10
    # Construct exact whitened matrix z_tr with zero weighted mean and A^T A == I_d
    # (524 exactly repeated singular values = 1.0 — the worst-case dgesdd degeneracy).
    raw = rng.standard_normal((n_tr, d))
    raw -= raw.mean(axis=0, keepdims=True)
    q, _ = np.linalg.qr(raw, mode="reduced")  # (5400, 524), Q^T Q == I_d, mean == 0
    z_tr = q * float(np.sqrt(n_tr))  # weighted by w = 1/n_tr -> A = z_tr / sqrt(n_tr) = Q
    w_tr = np.full(n_tr, 1.0 / n_tr, dtype=np.float64)
    y_tr = rng.integers(0, n_classes, size=n_tr, dtype=np.int64)
    z_ev = rng.standard_normal((n_ev, d))
    lambdas = (1e-4, 1e-2, 1.0, 10.0)

    preds = _solve_weighted_ridge_svd(
        z_tr, y_tr, w_tr, z_ev, n_classes=n_classes, lambdas=lambdas
    )

    # Analytical closed form for A^T A == I_d: beta(lam) = (A^T Y_c) / (1 + lam).
    targets = np.eye(n_classes, dtype=np.float64)[y_tr]
    bias = w_tr @ targets
    z_mu = w_tr @ z_tr
    a = (z_tr - z_mu[None, :]) * np.sqrt(w_tr)[:, None]
    yc = (targets - bias[None, :]) * np.sqrt(w_tr)[:, None]
    gram = a.T @ a
    assert float(np.max(np.abs(gram - np.eye(d)))) < 1e-10
    rhs = a.T @ yc
    z_ev_c = z_ev - z_mu[None, :]
    for lam in lambdas:
        beta_exact = np.linalg.solve(gram + lam * np.eye(d), rhs)
        beta_closed = rhs / (1.0 + lam)
        assert float(np.max(np.abs(beta_exact - beta_closed))) < 1e-10
        expected_pred = (z_ev_c @ beta_exact + bias[None, :]).argmax(axis=1).astype(np.int64)
        np.testing.assert_array_equal(preds[lam], expected_pred)
