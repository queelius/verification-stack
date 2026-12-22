from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

from scripts import exp090_whitening_eurosat_d4 as exp090
from scripts.exp084_nonlinear_sensor_reversal import NEURAL_ARCHS, ArchiveName
from scripts.exp086_sensor_subspace_geometry import compute_phase_covariance_decomposition
from scripts.exp090_whitening_eurosat_d4 import (
    ALL_EUROSAT_ARCHS,
    ALL_EUROSAT_PROBES,
    ALL_EUROSAT_TEACHERS,
    ALL_IMU_TEACHERS,
    ALL_REP_ARMS,
    ALL_STAGE1_PROBES,
    ALL_TARGET_MODES,
    D4_ORDER,
    EUROSAT_NUM_CLASSES,
    EuroSATArchName,
    EuroSATCNN2DEncoderDecoder,
    EuroSATProbeName,
    EuroSATTeacherName,
    Stage1ProbeName,
    Stage1Verdict,
    Stage2Verdict,
    TargetMode,
    apply_d4_numpy,
    apply_d4_torch,
    build_eurosat_spectral_targets,
    build_factorial_orbit_targets,
    d4_orbit_mean_numpy,
    describe_eurosat_arm_costs,
    describe_stage1_arm_costs,
    encode_d4_orbit,
    evaluate_stage1_verdict,
    evaluate_stage2_verdict,
    extract_d4_spectral_summary,
    fit_rf_probe,
    make_synthetic_eurosat_d4,
    verify_d4_group_axioms,
)


def _shm_dir(prefix: str) -> Path:
    base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    return Path(tempfile.mkdtemp(prefix=prefix, dir=base))


def test_d4_group_axioms_and_exact_cnn_orbit_invariance() -> None:
    axioms = verify_d4_group_axioms()
    assert axioms["order"] == D4_ORDER == 8
    assert axioms["closure_verified"] is True
    assert axioms["inverses_verified"] is True
    assert axioms["associativity_verified"] is True
    assert axioms["max_orbit_mean_invariance_err"] < 1e-12
    assert axioms["max_torch_numpy_parity_err"] < 1e-14

    # Exact D4 invariance of radial 2D-FFT spectral summary & D4-averaged 4x4 target blocks.
    rng = np.random.default_rng(9001)
    imgs = rng.normal(size=(12, 4, 32, 32))
    sum_0 = extract_d4_spectral_summary(imgs)
    for g in range(D4_ORDER):
        sum_g = extract_d4_spectral_summary(apply_d4_numpy(imgs, g))
        np.testing.assert_allclose(sum_g, sum_0, atol=1e-10, rtol=1e-10)

    fit_rows = np.arange(8, dtype=np.int64)
    tgts = build_eurosat_spectral_targets(imgs, fit_rows)
    assert tgts.max_inv_check_err < 1e-11
    for g in range(D4_ORDER):
        np.testing.assert_allclose(apply_d4_numpy(tgts.y_blocks_d4_avg, g), tgts.y_blocks_d4_avg, atol=1e-11)

    # Exact D4 orbit-mean & orbit-amplitude invariance (< 1e-6) through real GroupNorm 2D CNN.
    torch.manual_seed(9002)
    cnn = EuroSATCNN2DEncoderDecoder(bottleneck_dim=16, out_dim=80, img_size=32)
    cnn.eval()
    x_t = torch.from_numpy(rng.normal(size=(6, 3, 32, 32)).astype(np.float32))
    orb_0 = encode_d4_orbit(cnn.encoder, x_t, out_dim=16, device=torch.device("cpu"), batch_size=6)
    mean_0 = orb_0.mean(axis=1)
    amp_0 = np.sqrt(np.mean(np.square(orb_0 - mean_0[:, None, :]), axis=1))
    for h in range(D4_ORDER):
        x_h = apply_d4_torch(x_t, h)
        orb_h = encode_d4_orbit(cnn.encoder, x_h, out_dim=16, device=torch.device("cpu"), batch_size=6)
        mean_h = orb_h.mean(axis=1)
        amp_h = np.sqrt(np.mean(np.square(orb_h - mean_h[:, None, :]), axis=1))
        assert float(np.max(np.abs(mean_h - mean_0))) < 1e-5
        assert float(np.max(np.abs(amp_h - amp_0))) < 1e-5


def test_d4_anova_covariance_decomposition_identity() -> None:
    rng = np.random.default_rng(9003)
    n, d = 64, 16
    # Construct synthetic D4-orbit embeddings with known invariant + orientation components.
    inv_part = rng.normal(0.0, 2.0, size=(n, 1, d))
    orient_raw = rng.normal(0.0, 1.5, size=(n, D4_ORDER, d))
    orient_part = orient_raw - orient_raw.mean(axis=1, keepdims=True)
    z_orbit = inv_part + orient_part

    weights = rng.uniform(0.5, 2.0, size=n)
    dec = compute_phase_covariance_decomposition(z_orbit, weights=weights)
    assert dec.decomp_max_abs_err < 1e-10
    np.testing.assert_allclose(dec.sigma_phase + dec.sigma_inv, dec.sigma_total, atol=1e-10, rtol=1e-10)
    assert 0.0 < dec.phase_var_frac < 1.0
    assert abs((dec.phase_var_frac + dec.inv_var_frac) - 1.0) < 1e-12

    # Purely D4-invariant representation has exactly 0 phase variance.
    dec_inv = compute_phase_covariance_decomposition(np.repeat(inv_part, D4_ORDER, axis=1), weights=weights)
    assert dec_inv.decomp_max_abs_err < 1e-12
    assert dec_inv.phase_var_frac < 1e-14


def test_whitening_vs_unwhitened_pca_invariants_zero_leakage_and_rf_scale_invariance() -> None:
    rng = np.random.default_rng(9004)
    n_fit, n_sup, n_held = 120, 60, 60
    n_all = n_fit + n_sup + n_held
    d = 6
    fit_rows = np.arange(0, n_fit, dtype=np.int64)
    sup_rows = np.arange(n_fit, n_fit + n_sup, dtype=np.int64)
    held_rows = np.arange(n_fit + n_sup, n_all, dtype=np.int64)

    # Anisotropic embeddings so PCA eigenvalues span orders of magnitude.
    scales = np.array([5.0, 2.5, 1.2, 0.5, 0.2, 0.08])
    z_shifts = rng.normal(size=(n_all, 16, d)) * scales[None, None, :]
    # Introduce strong correlation across channels to make PCA non-trivial.
    z_shifts[:, :, 1] += 0.9 * z_shifts[:, :, 0]

    ft = build_factorial_orbit_targets(z_shifts, fit_rows)

    # 1. Whitened PCA-d has unit std=1.0 per component and zero mean on fit_rows.
    np.testing.assert_allclose(ft.target_whitened_pca_d_all[fit_rows].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(ft.target_whitened_pca_d_all[fit_rows].std(axis=0), 1.0, atol=1e-10)

    # 2. Unwhitened PCA-d preserves exact raw eigenvalues (non-unit variance) and zero mean on fit_rows.
    np.testing.assert_allclose(ft.target_unwhitened_pca_d_all[fit_rows].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        ft.target_unwhitened_pca_d_all[fit_rows].var(axis=0), ft.pca_eigvals_top_d, atol=1e-10
    )
    assert float(ft.pca_eigvals_top_d[0] / ft.pca_eigvals_top_d[-1]) > 1.5
    np.testing.assert_allclose(
        ft.target_whitened_pca_d_all * ft.sd_d[None, :], ft.target_unwhitened_pca_d_all, atol=1e-12
    )

    # 3. Strict zero leakage: corrupting support & held rows does not alter fit statistics or fit targets.
    z_corrupt = z_shifts.copy()
    z_corrupt[sup_rows] += 10_000.0
    z_corrupt[held_rows] -= 10_000.0
    ft_corrupt = build_factorial_orbit_targets(z_corrupt, fit_rows)
    np.testing.assert_array_equal(ft.mu_2d, ft_corrupt.mu_2d)
    np.testing.assert_array_equal(ft.sd_2d, ft_corrupt.sd_2d)
    np.testing.assert_array_equal(ft.pca_basis, ft_corrupt.pca_basis)
    np.testing.assert_array_equal(ft.sd_d, ft_corrupt.sd_d)
    np.testing.assert_array_equal(ft.target_raw_2d_all[fit_rows], ft_corrupt.target_raw_2d_all[fit_rows])
    np.testing.assert_array_equal(
        ft.target_unwhitened_pca_d_all[fit_rows], ft_corrupt.target_unwhitened_pca_d_all[fit_rows]
    )
    np.testing.assert_array_equal(
        ft.target_whitened_pca_d_all[fit_rows], ft_corrupt.target_whitened_pca_d_all[fit_rows]
    )

    # 4. Random Forest probe is invariant to positive per-coordinate scaling (unwhitened vs whitened PCA).
    labels_sup = rng.integers(0, 6, size=n_sup)
    w_sup = np.full(n_sup, 1.0 / n_sup, dtype=np.float64)
    pred_unw = fit_rf_probe(
        ft.target_unwhitened_pca_d_all, sup_rows, labels_sup, w_sup, held_rows,
        n_classes=6, seed=9004, n_trees=16, max_depth=5,
    )
    pred_whi = fit_rf_probe(
        ft.target_whitened_pca_d_all, sup_rows, labels_sup, w_sup, held_rows,
        n_classes=6, seed=9004, n_trees=16, max_depth=5,
    )
    np.testing.assert_array_equal(pred_unw, pred_whi)


def test_stage1_and_stage2_kill_gate_verdicts() -> None:
    def make_stage1_stub(
        *,
        a_minus_untr_2d_pp: float = 8.0,
        a_minus_untr_whi_pp: float = 7.0,
        whi_gain_pp: float = 4.5,
        unw_vs_2d_pp: float = -1.0,
        anchor_ok: bool = True,
        max_decomp_err: float = 1e-13,
    ) -> dict[str, dict]:
        out = {}
        for name, n_sub in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
            archs = {}
            for arch in NEURAL_ARCHS:
                archs[arch.value] = {
                    "A_sync_gyro_r2": 0.30,
                    "pretext_A_minus_B_gyro_r2": {
                        "mean": 0.12,
                        "subjects": {"wins": n_sub, "ties": 0, "losses": 0, "total": n_sub},
                    },
                    "contrasts": {
                        "A_sync_minus_untrained__student_raw_2d": {Stage1ProbeName.LINEAR.value: {"mean_pp": a_minus_untr_2d_pp}},
                        "A_sync_minus_untrained__student_unwhitened_pca_d": {Stage1ProbeName.LINEAR.value: {"mean_pp": a_minus_untr_2d_pp}},
                        "A_sync_minus_untrained__student_whitened_pca_d": {Stage1ProbeName.LINEAR.value: {"mean_pp": a_minus_untr_whi_pp}},
                        "A_mix_025_minus_untrained__student_raw_2d": {Stage1ProbeName.LINEAR.value: {"mean_pp": a_minus_untr_2d_pp}},
                        "A_mix_025_minus_untrained__student_unwhitened_pca_d": {Stage1ProbeName.LINEAR.value: {"mean_pp": a_minus_untr_2d_pp}},
                        "A_mix_025_minus_untrained__student_whitened_pca_d": {Stage1ProbeName.LINEAR.value: {"mean_pp": a_minus_untr_whi_pp}},
                        "A_sync__student_whitened_minus_unwhitened": {
                            Stage1ProbeName.LINEAR.value: {"mean_pp": whi_gain_pp},
                            Stage1ProbeName.RF.value: {"mean_pp": 2.0},
                        },
                        "A_sync__teacher_whitened_minus_unwhitened": {
                            Stage1ProbeName.LINEAR.value: {"mean_pp": 1.0},
                            Stage1ProbeName.RF.value: {"mean_pp": 0.0},
                        },
                        "A_sync__student_unwhitened_pca_minus_raw_2d": {
                            Stage1ProbeName.LINEAR.value: {"mean_pp": unw_vs_2d_pp},
                        },
                    },
                }
            out[name] = {"anchor_check": {"passed": anchor_ok}, "max_decomp_err": max_decomp_err, "architectures": archs}
        return out

    v1_ok = evaluate_stage1_verdict(make_stage1_stub(), is_synthetic=False)
    assert v1_ok["primary_verdict"] == Stage1Verdict.H1_WHITENING_CONFOUND_AND_PRETEXT_VALID.value
    assert v1_ok["stage1_untrained_kill_triggered"] is False
    assert v1_ok["whitening_confound_confirmed"] is True

    # Untrained lands within 3 pp of A_sync in 6/6 cells -> KILL triggered.
    v1_kill = evaluate_stage1_verdict(make_stage1_stub(a_minus_untr_whi_pp=2.1), is_synthetic=False)
    assert v1_kill["primary_verdict"] == Stage1Verdict.H0_KILLED_UNTRAINED_TEACHER_MATCHES.value
    assert v1_kill["stage1_untrained_kill_triggered"] is True

    # Pretext valid, no whitening confound (< 3 pp whitening gain).
    v1_nowhi = evaluate_stage1_verdict(make_stage1_stub(whi_gain_pp=1.0), is_synthetic=False)
    assert v1_nowhi["primary_verdict"] == Stage1Verdict.H1_PRETEXT_VALID_NO_WHITENING_CONFOUND.value
    assert v1_nowhi["whitening_confound_confirmed"] is False

    # Bad anchor -> invalid.
    v1_bad = evaluate_stage1_verdict(make_stage1_stub(anchor_ok=False), is_synthetic=False)
    assert v1_bad["primary_verdict"] == Stage1Verdict.ANCHOR_OR_PRETEXT_INVALID.value

    def make_stage2_stub(
        *,
        raw_gap_pp: float = 6.5,
        cap_frac: float = 0.92,
        a_minus_untr_pp: float = 5.5,
        a_r2: float = 0.40,
        b_r2: float = 0.25,
        a_ori_r2: float = 0.20,
        overlap: int = 0,
    ) -> dict:
        archs = {}
        for arch in ALL_EUROSAT_ARCHS:
            archs[arch.value] = {
                "teachers": {
                    EuroSATTeacherName.A_SYNC.value: {
                        "diagnostics": {
                            "pretext_r2_total": a_r2,
                            "pretext_r2_orient_only": a_ori_r2,
                            "teacher_held_phase_var_frac": 0.42,
                        }
                    },
                    EuroSATTeacherName.B_INV.value: {
                        "diagnostics": {
                            "pretext_r2_total": b_r2,
                            "pretext_r2_orient_only": 0.0,
                            "teacher_held_phase_var_frac": 0.04,
                        }
                    },
                },
                "contrasts": {
                    "B_inv_minus_A_sync__teacher_raw_1x": {EuroSATProbeName.LINEAR.value: {"mean_pp": raw_gap_pp}},
                    "A_sync__student_raw_2d_minus_teacher_raw_1x": {
                        EuroSATProbeName.LINEAR.value: {"teacher_8x_capture_frac": cap_frac}
                    },
                    "A_sync__student_whitened_pca_d_minus_teacher_raw_1x": {
                        EuroSATProbeName.LINEAR.value: {"teacher_8x_capture_frac": cap_frac}
                    },
                    "A_sync_minus_untrained__student_raw_2d": {EuroSATProbeName.LINEAR.value: {"mean_pp": a_minus_untr_pp}},
                    "A_sync_minus_untrained__student_whitened_pca_d": {EuroSATProbeName.LINEAR.value: {"mean_pp": a_minus_untr_pp}},
                    "A_sync__student_whitened_minus_unwhitened": {EuroSATProbeName.LINEAR.value: {"mean_pp": 3.5}},
                },
            }
        return {
            "d4_axioms": {"closure_verified": True, "inverses_verified": True},
            "split_audit": {"split_overlap": overlap},
            "max_decomp_err": 1e-13,
            "architectures": archs,
        }

    v2_ok = evaluate_stage2_verdict(make_stage2_stub(), is_synthetic=False)
    assert v2_ok["primary_verdict"] == Stage2Verdict.H2_EUROSAT_D4_GENERALIZATION_CONFIRMED.value
    assert v2_ok["stage2_non_imu_kill_triggered"] is False

    # Raw B_inv - A_sync < 3.0 pp -> Stage 2 kill gate fires (sensor-specific).
    v2_kill = evaluate_stage2_verdict(make_stage2_stub(raw_gap_pp=1.8), is_synthetic=False)
    assert v2_kill["primary_verdict"] == Stage2Verdict.H3_KILLED_SENSOR_SPECIFIC_RAW_GAP_LT_3PP.value
    assert v2_kill["stage2_non_imu_kill_triggered"] is True

    # Invalid pretext R^2 -> invalid.
    v2_bad = evaluate_stage2_verdict(make_stage2_stub(a_r2=0.10, b_r2=0.10), is_synthetic=False)
    assert v2_bad["primary_verdict"] == Stage2Verdict.PRETEXT_OR_INTEGRITY_INVALID.value

    # Data leakage -> invalid.
    v2_leak = evaluate_stage2_verdict(make_stage2_stub(overlap=1), is_synthetic=False)
    assert v2_leak["primary_verdict"] == Stage2Verdict.PRETEXT_OR_INTEGRITY_INVALID.value


def test_stage1_and_stage2_synthetic_smoke_end_to_end() -> None:
    tmp_dir = _shm_dir("exp090_smoke_")
    try:
        out_imu = tmp_dir / "exp090_imu_dissect.json"
        out_es = tmp_dir / "exp090_eurosat_d4.json"
        rep_imu = tmp_dir / "exp090_imu_report.md"
        rep_es = tmp_dir / "exp090_eurosat_report.md"
        script_path = Path(exp090.__file__).resolve()

        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--stage", "both",
                "--mode", "synthetic_smoke",
                "--output-imu", str(out_imu),
                "--output-eurosat", str(out_es),
                "--report-imu", str(rep_imu),
                "--report-eurosat", str(rep_es),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        assert out_imu.exists() and out_es.exists() and rep_imu.exists() and rep_es.exists()

        # Verify Stage 1 JSON invariants.
        imu = json.loads(out_imu.read_text(encoding="utf-8"))
        assert imu["exp_id"] == "EXP-090"
        assert imu["stage"] == "imu_dissect"
        assert imu["verdict"]["anchor_ok"] is True
        assert imu["verdict"]["all_pretext_valid"] is True
        assert imu["verdict"]["max_decomp_err"] < 1e-8

        for arch_name, expected_people in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
            res = imu["archives"][arch_name]
            assert res["held_out_people"] == expected_people
            assert all(sa["subject_overlap"] == 0 for sa in res["split_audits"])
            for arch in NEURAL_ARCHS:
                ar = res["architectures"][arch.value]
                for t in ALL_IMU_TEACHERS:
                    td = ar["teachers"][t.value]
                    assert td["trained"] is (t.value != "untrained_rand_init")
                    for arm in ALL_REP_ARMS:
                        assert arm.value in td["arms"]
                        for p in ALL_STAGE1_PROBES:
                            assert 0.0 <= td["arms"][arm.value][p.value]["accuracy"] <= 1.0
                for cname, cdict in ar["contrasts"].items():
                    for p in ALL_STAGE1_PROBES:
                        g = cdict[p.value]
                        assert abs((g["rescues"] - g["damage"]) - g["mean"]) < 1e-10, f"IMU reconcile failed on {cname}"

        # Verify Stage 2 JSON invariants.
        es = json.loads(out_es.read_text(encoding="utf-8"))
        assert es["exp_id"] == "EXP-090"
        assert es["stage"] == "eurosat_d4"
        assert es["split_audit"]["split_overlap"] == 0
        assert es["d4_axioms"]["order"] == 8
        assert es["d4_axioms"]["closure_verified"] is True
        assert es["max_decomp_err"] < 1e-8
        assert es["verdict"]["d4_ok"] is True
        assert es["verdict"]["split_ok"] is True
        assert es["verdict"]["pretext_valid"] is True

        for arch in ALL_EUROSAT_ARCHS:
            ar = es["architectures"][arch.value]
            costs = ar["arm_costs"]
            assert costs["student_whitened_pca_d"]["flops_ratio_vs_1x_d"] == 1.0
            assert costs["teacher_raw_2d"]["inference_passes"] == 8
            for t in ALL_EUROSAT_TEACHERS:
                td = ar["teachers"][t.value]
                for arm in ALL_REP_ARMS:
                    for p in ALL_EUROSAT_PROBES:
                        assert 0.0 <= td["arms"][arm.value][p.value]["balanced_accuracy"] <= 1.0
            for cname, cdict in ar["contrasts"].items():
                for p in ALL_EUROSAT_PROBES:
                    g = cdict[p.value]
                    assert abs((g["rescues"] - g["damage"]) - g["mean"]) < 1e-10, f"EuroSAT reconcile failed on {cname}"

        assert "EXP-090 Stage 1" in rep_imu.read_text(encoding="utf-8")
        assert "EXP-090 Stage 2" in rep_es.read_text(encoding="utf-8")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
