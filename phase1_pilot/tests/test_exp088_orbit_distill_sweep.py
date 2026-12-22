from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from scripts import exp088_orbit_distill_sweep as exp088
from scripts.exp084_nonlinear_sensor_reversal import (
    ALL_PROBES,
    NEURAL_ARCHS,
    ArchName,
    ArchiveName,
    ProbeName,
    assert_disjoint_people,
    make_synthetic_datasets,
    shift_average_targets,
    standardize_raw_accel,
)
from scripts.exp086_sensor_subspace_geometry import (
    build_feature_shift_stats,
    compute_phase_covariance_decomposition,
    make_shifted_features_std,
)
from scripts.exp088_orbit_distill_sweep import (
    ALL_RESCUE_ARMS,
    ALPHAS,
    ArmName,
    Exp088Config,
    Verdict,
    alpha_key,
    build_orbit_distill_targets,
    describe_all_arm_costs,
    encode_all_shifts_cached,
    evaluate_verdict,
    fit_aux_orbit_joint,
    fit_orbit_distill_student,
    fit_pretext_encoder,
    mix_pretext_targets,
    spearman_rho,
    weighted_r2,
)
from scripts.motion.windows import BLOCKS, FEATURES, SUMMARY, features, standardized


def test_pretext_mixing_endpoints_and_spearman_tie_exactness() -> None:
    rng = np.random.default_rng(8801)
    y = rng.normal(size=(40, FEATURES))
    y_b = shift_average_targets(y)

    np.testing.assert_array_equal(mix_pretext_targets(y, 0.0), y_b)
    np.testing.assert_array_equal(mix_pretext_targets(y, 1.0), y)

    for alpha in (0.25, 0.5, 0.75):
        y_mix = mix_pretext_targets(y, alpha)
        np.testing.assert_allclose(y_mix[:, :SUMMARY], y[:, :SUMMARY], atol=1e-14)
        np.testing.assert_allclose(y_mix[:, SUMMARY:], alpha * y[:, SUMMARY:], atol=1e-14)

    with pytest.raises(ValueError):
        mix_pretext_targets(y, -0.1)
    with pytest.raises(ValueError):
        mix_pretext_targets(y, 1.05)

    assert abs(spearman_rho([0.1, 0.2, 0.3, 0.4, 0.5], [0.9, 0.7, 0.5, 0.3, 0.1]) - (-1.0)) < 1e-12
    assert abs(spearman_rho([0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3, 0.4, 0.5]) - 1.0) < 1e-12
    assert spearman_rho([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) == 0.0
    # Tie-aware exact check: x=[1, 2, 2, 4] -> ranks [1, 2.5, 2.5, 4]; y=[4, 3, 2, 1] -> ranks [4, 3, 2, 1].
    # rx-mean = [-1.5, 0, 0, 1.5], ry-mean = [1.5, 0.5, -0.5, -1.5] -> dot=-4.5, ||rx||=sqrt(4.5), ||ry||=sqrt(5).
    expected_tie = -4.5 / np.sqrt(4.5 * 5.0)
    assert abs(spearman_rho([1.0, 2.0, 2.0, 4.0], [4.0, 3.0, 2.0, 1.0]) - expected_tie) < 1e-12


def test_orbit_distill_zero_label_and_zero_leakage_invariance() -> None:
    rng = np.random.default_rng(8802)
    n_fit, n_sup, n_held = 96, 32, 48
    n_all = n_fit + n_sup + n_held
    d = 6
    fit_rows = np.arange(0, n_fit, dtype=np.int64)
    sup_rows = np.arange(n_fit, n_fit + n_sup, dtype=np.int64)
    held_rows = np.arange(n_fit + n_sup, n_all, dtype=np.int64)

    # Strict 3-way subject disjointness guard rejects any overlap.
    with pytest.raises(ValueError, match="Subject leakage"):
        assert_disjoint_people(
            np.array([1, 2, 3]), np.array([3, 4]), np.array([5, 6])
        )

    x_clean = rng.normal(size=(n_all, FEATURES)).astype(np.float32)
    z_shifts_clean = rng.normal(size=(n_all, BLOCKS, d))

    x_corrupt = x_clean.copy()
    x_corrupt[sup_rows] += 5000.0
    x_corrupt[held_rows] -= 5000.0
    z_shifts_corrupt = z_shifts_clean.copy()
    z_shifts_corrupt[sup_rows] += 5000.0
    z_shifts_corrupt[held_rows] -= 5000.0

    odt_clean = build_orbit_distill_targets(z_shifts_clean, fit_rows)
    odt_corrupt = build_orbit_distill_targets(z_shifts_corrupt, fit_rows)

    np.testing.assert_array_equal(odt_clean.mu_2d, odt_corrupt.mu_2d)
    np.testing.assert_array_equal(odt_clean.sd_2d, odt_corrupt.sd_2d)
    np.testing.assert_array_equal(odt_clean.pca_basis, odt_corrupt.pca_basis)
    np.testing.assert_array_equal(odt_clean.target_2d_all[fit_rows], odt_corrupt.target_2d_all[fit_rows])
    np.testing.assert_array_equal(odt_clean.target_d_all[fit_rows], odt_corrupt.target_d_all[fit_rows])

    cfg = Exp088Config(mlp_hidden=24, distill_epochs_uci=4, batch_size_uci=64, torch_threads=1)
    for out_dim, tgt_clean, tgt_corrupt in (
        (2 * d, odt_clean.target_2d_all[fit_rows], odt_corrupt.target_2d_all[fit_rows]),
        (d, odt_clean.target_d_all[fit_rows], odt_corrupt.target_d_all[fit_rows]),
    ):
        s_clean, _ = fit_orbit_distill_student(
            ArchName.MLP_6, torch.from_numpy(x_clean), tgt_clean, fit_rows,
            out_dim=out_dim, seed=8802, epochs=4, batch_size=64, cfg=cfg,
        )
        s_corrupt, _ = fit_orbit_distill_student(
            ArchName.MLP_6, torch.from_numpy(x_corrupt), tgt_corrupt, fit_rows,
            out_dim=out_dim, seed=8802, epochs=4, batch_size=64, cfg=cfg,
        )
        for p1, p2 in zip(s_clean.parameters(), s_corrupt.parameters()):
            np.testing.assert_array_equal(p1.detach().numpy(), p2.detach().numpy())


def test_1x_distill_and_aux_orbit_joint_reduce_phase_and_match_flops() -> None:
    (uci_train, uci_test), _ = make_synthetic_datasets(seed=8803)
    accel = np.concatenate([uci_train.acceleration, uci_test.acceleration])
    gyro = np.concatenate([uci_train.gyro, uci_test.gyro])
    raw_x = features(accel)
    raw_y = features(gyro)
    fit_rows = np.arange(len(uci_train.label), dtype=np.int64)
    held_rows = np.arange(len(uci_train.label), len(accel), dtype=np.int64)

    mu_fit, scale_fit = build_feature_shift_stats(raw_x, fit_rows)
    y_std = standardized(raw_y, fit_rows)
    x_raw_std = standardize_raw_accel(accel, fit_rows)
    x_feat_shifts_t = [
        torch.from_numpy(np.ascontiguousarray(make_shifted_features_std(raw_x, mu_fit, scale_fit, s), dtype=np.float32))
        for s in range(BLOCKS)
    ]
    x_feat_shifts_fit_t = [t[fit_rows].contiguous() for t in x_feat_shifts_t]
    x_raw_std_t = torch.from_numpy(np.ascontiguousarray(x_raw_std, dtype=np.float32))

    cfg = Exp088Config(mlp_hidden=32, mlp_epochs_uci=10, distill_epochs_uci=12, aux_epochs_uci=12,
                       batch_size_uci=128, lr=5e-3, distill_lr=8e-3, torch_threads=1)

    # 1. Exact parameter & inference FLOPs normalization across all architectures.
    for arch in NEURAL_ARCHS:
        costs = describe_all_arm_costs(arch, cfg)
        assert costs[ArmName.A_SYNC_RAW.value]["inference_passes"] == 1
        assert costs[ArmName.ORBIT_DISTILL_1X_D.value]["inference_passes"] == 1
        assert costs[ArmName.ORBIT_DISTILL_1X_D.value]["flops_ratio_vs_a_raw"] == 1.0
        assert costs[ArmName.ORBIT_DISTILL_1X_D.value]["encoder_params"] == costs[ArmName.A_SYNC_RAW.value]["encoder_params"]
        assert costs[ArmName.ORBIT_DISTILL_1X_2D.value]["inference_passes"] == 1
        assert costs[ArmName.ORBIT_DISTILL_1X_2D.value]["flops_ratio_vs_16x_teacher"] < 0.08
        assert costs[ArmName.TEACHER_ORBIT_16X_MEAN_AMP.value]["inference_passes"] == BLOCKS
        assert costs[ArmName.TEACHER_ORBIT_16X_MEAN_AMP.value]["flops_ratio_vs_a_raw"] == float(BLOCKS)

    # 2. Frozen A_sync teacher -> 1x orbit_distill_1x_2d student reduces phase variance & tracks teacher.
    teacher, _, _ = fit_pretext_encoder(
        ArchName.MLP_6, x_feat_shifts_t[0], y_std[fit_rows], fit_rows, held_rows,
        bottleneck_dim=6, seed=8803, epochs=10, batch_size=128, cfg=cfg,
    )
    z_tea_sh = encode_all_shifts_cached(
        ArchName.MLP_6, teacher.encoder,
        x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t, out_dim=6,
    )
    dec_tea = compute_phase_covariance_decomposition(z_tea_sh[held_rows])
    assert dec_tea.decomp_max_abs_err < 1e-10
    assert dec_tea.phase_var_frac > 0.30

    odt = build_orbit_distill_targets(z_tea_sh, fit_rows)
    stud, z_stud = fit_orbit_distill_student(
        ArchName.MLP_6, x_feat_shifts_t[0], odt.target_2d_all[fit_rows], fit_rows,
        out_dim=12, seed=8804, epochs=12, batch_size=128, cfg=cfg,
    )
    r2_dist = weighted_r2(odt.target_2d_all[held_rows], z_stud[held_rows])
    z_stud_sh = encode_all_shifts_cached(
        ArchName.MLP_6, stud, x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t, out_dim=12,
    )
    dec_stud = compute_phase_covariance_decomposition(z_stud_sh[held_rows])
    assert dec_stud.decomp_max_abs_err < 1e-10
    assert r2_dist > 0.50
    assert dec_stud.phase_var_frac < dec_tea.phase_var_frac * 0.5

    # 3. 1-stage aux_orbit_joint does not collapse z_inv and separates sync vs inv phase variance.
    aux_m, z_aux, _ = fit_aux_orbit_joint(
        ArchName.MLP_6, x_feat_shifts_t[0], x_feat_shifts_fit_t, y_std[fit_rows],
        fit_rows, held_rows, half_dim=6, seed=8805, epochs=12, batch_size=128, cfg=cfg,
    )
    assert float(z_aux[held_rows, 6:].std()) > 0.05
    z_aux_sh = encode_all_shifts_cached(
        ArchName.MLP_6, aux_m.encoder, x_feat_shifts_t=x_feat_shifts_t, x_raw_std_t=x_raw_std_t, out_dim=12,
    )
    dec_sync = compute_phase_covariance_decomposition(z_aux_sh[held_rows, :, :6])
    dec_inv = compute_phase_covariance_decomposition(z_aux_sh[held_rows, :, 6:])
    assert dec_sync.decomp_max_abs_err < 1e-10 and dec_inv.decomp_max_abs_err < 1e-10
    assert dec_inv.phase_var_frac < dec_sync.phase_var_frac


def test_preregistered_verdict_decision_branches() -> None:
    def make_stub(
        *,
        d2d_gain: float = 0.20,
        d2d_cap: float = 0.90,
        dd_gain: float = 0.14,
        vs_b2d: float = 0.05,
        vs_s15: float = 0.01,
        rho_train: float = -0.95,
        neg_subj_frac: float = 1.0,
        max_decomp_err: float = 1e-13,
        anchor_ok: bool = True,
    ) -> dict[str, dict]:
        out = {}
        for name, n_sub in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
            neg_n = int(round(n_sub * neg_subj_frac))
            archs = {}
            for arch in NEURAL_ARCHS:
                archs[arch.value] = {
                    "alpha_1_gyro_r2": 0.30,
                    "pretext_A_minus_B_gyro_r2": {
                        "mean": 0.12,
                        "subjects": {"wins": n_sub, "ties": 0, "losses": 0, "total": n_sub},
                    },
                    "early_warning": {
                        "curve_spearman_train_phase_var_vs_linear_acc": rho_train,
                        "per_subject_held_phase_var_vs_linear_acc": {
                            "negative_subjects": neg_n,
                            "total": n_sub,
                        },
                    },
                    "contrasts": {
                        "orbit_distill_1x_2d_minus_A_raw": {
                            ProbeName.LINEAR.value: {
                                "mean": d2d_gain,
                                "teacher_16x_capture_frac": d2d_cap,
                                "subjects": {"wins": n_sub if d2d_gain > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                            },
                        },
                        "orbit_distill_1x_d_minus_A_raw": {
                            ProbeName.LINEAR.value: {
                                "mean": dd_gain,
                                "subjects": {"wins": n_sub if dd_gain > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                            },
                        },
                        "orbit_distill_1x_2d_minus_B_2d": {
                            ProbeName.LINEAR.value: {
                                "mean": vs_b2d,
                                "subjects": {"wins": n_sub if vs_b2d > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                            },
                        },
                        "orbit_distill_1x_2d_minus_summary_15": {
                            ProbeName.LINEAR.value: {"mean": vs_s15},
                        },
                    },
                }
            out[name] = {
                "anchor_check": {"passed": anchor_ok},
                "max_decomp_err": max_decomp_err,
                "architectures": archs,
            }
        return out

    v_all = evaluate_verdict(make_stub(), is_synthetic=False)
    assert v_all["primary_verdict"] == Verdict.H1_H2_H3_CONFIRMED.value
    assert v_all["h2b_strictly_beats_summary15"] is True

    # Recovers at 1x and early warning holds, but trails summary_15 by > 2 pp -> H2 partial.
    v_h2p = evaluate_verdict(make_stub(vs_s15=-0.05), is_synthetic=False)
    assert v_h2p["primary_verdict"] == Verdict.H1_H3_CONFIRMED_H2_PARTIAL.value
    assert v_h2p["h1_1x_orbit_distill_recovers_at_1x_flops"] is True
    assert v_h2p["h3_unlabeled_phase_metric_predicts_reversal_across_alpha"] is True
    assert v_h2p["h2_beats_matched_dim_B_and_summary15"] is False

    # 1x distillation fails to capture 40% of 16x teacher -> H0_16x_passes_required_or_dim_artifact.
    v_h0_16x = evaluate_verdict(make_stub(d2d_gain=0.02, d2d_cap=0.10, dd_gain=0.01, vs_b2d=-0.03), is_synthetic=False)
    assert v_h0_16x["primary_verdict"] == Verdict.H0_16X_REQUIRED_OR_DIM_ARTIFACT.value

    # Dim artifact: 2d student gains slightly, but matched-dim d fails AND 2d fails to beat B_2d -> H0.
    v_h0_dim = evaluate_verdict(make_stub(d2d_gain=0.09, d2d_cap=0.75, dd_gain=0.01, vs_b2d=0.005), is_synthetic=False)
    assert v_h0_dim["primary_verdict"] == Verdict.H0_16X_REQUIRED_OR_DIM_ARTIFACT.value

    # Variance decomposition violation triggers invalid kill gate.
    v_bad = evaluate_verdict(make_stub(max_decomp_err=1e-4), is_synthetic=False)
    assert v_bad["primary_verdict"] == Verdict.ANCHOR_OR_PRETEXT_INVALID.value


def test_l1_synthetic_smoke_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "exp088_smoke.json"
    out_md = tmp_path / "exp088_smoke.md"
    script_path = Path(exp088.__file__).resolve()
    t0 = time.monotonic()
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--synthetic-smoke",
            "--output", str(out_json),
            "--report", str(out_md),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert elapsed < 25.0
    assert out_json.exists() and out_md.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["exp_id"] == "EXP-088"
    assert payload["mode"] == "synthetic_smoke"
    assert payload["verdict"]["anchor_ok"] is True
    assert payload["verdict"]["all_pretext_valid"] is True
    assert payload["verdict"]["max_decomp_err"] < 1e-8

    for archive_name, expected_people in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
        res = payload["archives"][archive_name]
        assert res["held_out_people"] == expected_people
        assert res["max_decomp_err"] < 1e-8
        assert all(sa["subject_overlap"] == 0 for sa in res["split_audits"])
        assert res["pooled_early_warning"]["n_operating_points"] == len(NEURAL_ARCHS) * len(ALPHAS)

        for base_name in ("simple_6", "summary_15"):
            for p in ALL_PROBES:
                assert 0.0 <= res["zero_pretext_baselines"][base_name][p.value]["accuracy"] <= 1.0

        for arch in NEURAL_ARCHS:
            ar = res["architectures"][arch.value]
            assert ar["pretext_A_minus_B_gyro_r2"]["mean"] > 0.0
            for a_val in ALPHAS:
                row = ar["alpha_sweep"][alpha_key(a_val)]
                assert 0.0 <= row["train_phase_var_frac"] <= 1.0
                assert 0.0 <= row["held_phase_var_frac"] <= 1.0
                assert 0.0 <= row["held_eff_rank_phase_norm"] <= 1.01
            for arm in ALL_RESCUE_ARMS:
                assert arm.value in ar["rescue_arms"]
                assert arm.value in ar["arm_costs"]
            for cname, cdict in ar["contrasts"].items():
                for p in ALL_PROBES:
                    g = cdict[p.value]
                    sub = g["subjects"]
                    assert sub["wins"] + sub["ties"] + sub["losses"] == expected_people
                    assert abs((g["rescues"] - g["damage"]) - g["mean"]) < 1e-10, f"Reconciliation failed on {cname}"

    md_text = out_md.read_text(encoding="utf-8")
    assert "EXP-088" in md_text and "uci_har" in md_text and "motionsense" in md_text
    assert "summary_15" in md_text and "Distill 1×" in md_text
