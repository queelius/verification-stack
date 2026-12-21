from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import exp084_nonlinear_sensor_reversal as exp084
from scripts import exp086_sensor_subspace_geometry as exp086
from scripts.exp084_nonlinear_sensor_reversal import (
    ALL_ARCHS,
    ALL_PROBES,
    ArchName,
    ArchiveName,
    CNN1DEncoderDecoder,
    ObjectiveName,
    ProbeName,
    make_synthetic_datasets,
    standardize_raw_accel,
)
from scripts.exp086_sensor_subspace_geometry import (
    ALL_INTERVENTIONS,
    CNN_CROP_OFFSETS,
    Exp086Config,
    InterventionName,
    Verdict,
    apply_linear_map,
    audit_cnn_s16_vs_s128,
    build_feature_shift_stats,
    compute_fisher_ratio,
    compute_phase_covariance_decomposition,
    effective_rank,
    encode_all_shifts,
    encode_cnn_noncircular_crops,
    evaluate_verdict,
    fit_linear_encoder,
    fit_neural_encoder,
    fit_train_operators,
    make_shifted_features_std,
    project_out_subspace,
    random_orthonormal_subspace,
    verify_shifted_feature_exactness,
)
from scripts.motion.learning import classify
from scripts.motion.windows import ACTIVITIES, BLOCKS, FEATURES, features, standardized


def test_variance_decomposition_exact_identity_and_effective_rank() -> None:
    rng = np.random.default_rng(8601)
    m, s, d = 48, BLOCKS, 8
    base = rng.normal(scale=1.2, size=(m, 1, d))
    angles = np.linspace(0.0, 2.0 * np.pi, s, endpoint=False)[None, :, None]
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(m, 1, 3))
    osc = np.zeros((m, s, d), dtype=np.float64)
    osc[:, :, :3] = 2.0 * np.cos(angles + phase)
    z_shifts = base + osc

    weights = rng.uniform(0.5, 2.5, size=m)
    dec = compute_phase_covariance_decomposition(z_shifts, weights=weights)
    assert dec.decomp_max_abs_err < 1e-12
    assert abs((dec.var_phase + dec.var_inv) - dec.var_total) < 1e-12
    assert abs((dec.phase_var_frac + dec.inv_var_frac) - 1.0) < 1e-12
    assert 0.0 < dec.phase_var_frac < 1.0
    assert 2.0 <= dec.eff_rank_phase <= 3.01
    assert abs(dec.eff_rank_phase_norm - dec.eff_rank_phase / d) < 1e-12
    assert abs(dec.eff_rank_total_norm - dec.eff_rank_total / d) < 1e-12

    # Pure shift-invariant embeddings: zero phase variance & zero phase effective rank.
    z_inv_only = np.repeat(base, s, axis=1)
    dec_inv = compute_phase_covariance_decomposition(z_inv_only)
    assert dec_inv.decomp_max_abs_err < 1e-12
    assert dec_inv.phase_var_frac < 1e-15
    assert dec_inv.eff_rank_phase == 0.0
    assert dec_inv.eff_rank_phase_norm == 0.0

    # Pure zero-mean circular oscillation: phase_var_frac == 1.0.
    dec_ph = compute_phase_covariance_decomposition(osc)
    assert dec_ph.decomp_max_abs_err < 1e-12
    assert abs(dec_ph.phase_var_frac - 1.0) < 1e-12

    # Roy-Vetterli effective rank exact analytic values.
    assert abs(effective_rank(np.eye(6)) - 6.0) < 1e-12
    v = np.array([[1.0], [2.0], [-1.0], [0.5]])
    assert abs(effective_rank(v @ v.T) - 1.0) < 1e-12
    assert effective_rank(np.zeros((4, 4))) == 0.0


def test_fisher_ratio_and_scale_invariant_pillai_trace() -> None:
    rng = np.random.default_rng(8602)
    n_per_class = 30
    labels = np.repeat(np.arange(ACTIVITIES, dtype=np.int64), n_per_class)
    m, d = len(labels), 8

    class_centers = np.zeros((ACTIVITIES, d), dtype=np.float64)
    class_centers[:, :3] = rng.normal(scale=2.0, size=(ACTIVITIES, 3))
    z_inv = class_centers[labels] + rng.normal(scale=0.15, size=(m, d))
    z_inv[:, 3:] = 0.0

    angles = np.linspace(0.0, 2.0 * np.pi, BLOCKS, endpoint=False)[None, :, None]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(m, 1, 5))
    osc = np.zeros((m, BLOCKS, d), dtype=np.float64)
    osc[:, :, 3:] = 4.0 * np.cos(angles + phases)

    z_shifts = z_inv[:, None, :] + osc
    z_unshifted = z_shifts[:, 0, :]
    z_bar = z_shifts.mean(axis=1)
    z_resid = z_unshifted - z_bar

    weights = rng.uniform(0.5, 2.0, size=m)
    f_raw = compute_fisher_ratio(z_unshifted, labels, weights)
    f_inv = compute_fisher_ratio(z_bar, labels, weights)
    f_res = compute_fisher_ratio(z_resid, labels, weights)

    assert f_raw.scatter_max_abs_err < 1e-11
    assert f_inv.scatter_max_abs_err < 1e-11
    assert f_res.scatter_max_abs_err < 1e-11
    assert f_inv.fisher_ratio > 0.90
    assert f_raw.fisher_ratio < 0.30
    assert f_inv.fisher_ratio > f_raw.fisher_ratio + 0.50
    assert f_res.fisher_ratio < 0.15

    # Scale-invariance check: Pillai's trace Tr(S_T^+ S_B) must be invariant under any
    # invertible linear transformation A (whereas Tr(S_B)/Tr(S_T) changes under non-orthogonal scaling!).
    invertible = rng.normal(size=(d, d)) + 3.0 * np.eye(d)
    f_transformed = compute_fisher_ratio(z_unshifted @ invertible, labels, weights)
    assert abs(f_transformed.pillai_trace - f_raw.pillai_trace) < 1e-9
    assert 0.0 <= f_raw.pillai_trace <= min(d, ACTIVITIES - 1)


def test_train_only_operators_zero_leakage_and_causal_repair() -> None:
    rng = np.random.default_rng(8603)
    d = 8
    n_fit, n_sup, n_held = 180, 72, 120
    n_all = n_fit + n_sup + n_held

    labels_all = np.tile(np.arange(ACTIVITIES, dtype=np.int64), n_all // ACTIVITIES)
    class_means = np.zeros((ACTIVITIES, d), dtype=np.float64)
    for c in range(ACTIVITIES):
        class_means[c, c % 3] = 2.0 if c < 3 else -2.0
        class_means[c, (c + 1) % 3] += 1.0

    rot, _ = np.linalg.qr(rng.normal(size=(d, d)))
    z_inv_canon = class_means[labels_all] + rng.normal(scale=0.25, size=(n_all, d))
    z_inv_canon[:, 3:] = 0.0

    angles = np.linspace(0.0, 2.0 * np.pi, BLOCKS, endpoint=False)[None, :, None]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_all, 1, 5))
    osc_canon = np.zeros((n_all, BLOCKS, d), dtype=np.float64)
    osc_canon[:, :, 3:] = 15.0 * np.cos(angles + phases)

    z_shifts = (z_inv_canon[:, None, :] + osc_canon) @ rot.T
    fit_rows = np.arange(0, n_fit)
    sup_rows = np.arange(n_fit, n_fit + n_sup)
    held_rows = np.arange(n_fit + n_sup, n_all)

    # Zero-leakage check: corrupting support + held windows must NOT change ANY train operator!
    ops_clean = fit_train_operators(z_shifts[fit_rows], auto_threshold=0.80, min_residual_dims=1)
    z_corrupt = z_shifts.copy()
    z_corrupt[sup_rows] += 1000.0
    z_corrupt[held_rows] -= 2500.0
    ops_after = fit_train_operators(z_corrupt[fit_rows], auto_threshold=0.80, min_residual_dims=1)
    np.testing.assert_array_equal(ops_clean.eigvecs_phase, ops_after.eigvecs_phase)
    np.testing.assert_array_equal(ops_clean.eigvecs_total, ops_after.eigvecs_total)
    np.testing.assert_array_equal(ops_clean.whiten_matrix, ops_after.whiten_matrix)
    np.testing.assert_array_equal(ops_clean.wiener_matrix, ops_after.wiener_matrix)
    assert ops_clean.k_auto == ops_after.k_auto

    # Causal repair check: proj_phase, wiener_phase, whiten_total, and embed_shift_avg crush raw/rand/bottom.
    w_sup = np.full(len(sup_rows), 1.0 / len(sup_rows), dtype=np.float64)
    z0 = z_shifts[:, 0, :]
    z_bar = z_shifts.mean(axis=1)
    z_proj = project_out_subspace(z0, ops_clean.eigvecs_phase[:, :5])
    z_wiener = apply_linear_map(z0, ops_clean.mu_train, ops_clean.wiener_matrix)
    z_whiten = apply_linear_map(z0, ops_clean.mu_train, ops_clean.whiten_matrix)
    z_rand = project_out_subspace(z0, random_orthonormal_subspace(d, 5, seed=999))
    z_bot = project_out_subspace(z0, ops_clean.eigvecs_phase[:, d - 5 :])

    acc_raw = float((classify(z0[sup_rows], labels_all[sup_rows], w_sup, z0[held_rows]) == labels_all[held_rows]).mean())
    acc_proj = float((classify(z_proj[sup_rows], labels_all[sup_rows], w_sup, z_proj[held_rows]) == labels_all[held_rows]).mean())
    acc_wiener = float((classify(z_wiener[sup_rows], labels_all[sup_rows], w_sup, z_wiener[held_rows]) == labels_all[held_rows]).mean())
    acc_whiten = float((classify(z_whiten[sup_rows], labels_all[sup_rows], w_sup, z_whiten[held_rows]) == labels_all[held_rows]).mean())
    acc_bar = float((classify(z_bar[sup_rows], labels_all[sup_rows], w_sup, z_bar[held_rows]) == labels_all[held_rows]).mean())
    acc_rand = float((classify(z_rand[sup_rows], labels_all[sup_rows], w_sup, z_rand[held_rows]) == labels_all[held_rows]).mean())
    acc_bot = float((classify(z_bot[sup_rows], labels_all[sup_rows], w_sup, z_bot[held_rows]) == labels_all[held_rows]).mean())

    assert acc_proj > 0.90 and acc_bar > 0.90 and acc_wiener > 0.90 and acc_whiten > 0.85
    assert acc_proj > acc_raw + 0.20
    assert acc_proj > acc_rand + 0.20
    assert acc_proj > acc_bot + 0.20

    # Zero-phase encoder triggers k_auto == 0 (exact no-op for projection) & Wiener ≈ I on active span.
    z_zero_phase = np.repeat(z_inv_canon[:, None, :] @ rot.T, BLOCKS, axis=1)
    ops_zero = fit_train_operators(z_zero_phase[fit_rows])
    assert ops_zero.k_auto == 0
    np.testing.assert_array_equal(project_out_subspace(z0, ops_zero.eigvecs_phase[:, :0]), z0)


def test_exact_exp084_encoder_parity_and_cnn_controls() -> None:
    (uci_train, uci_test), _ = make_synthetic_datasets(seed=8604)
    accel = np.concatenate([uci_train.acceleration, uci_test.acceleration])
    gyro = np.concatenate([uci_train.gyro, uci_test.gyro])
    raw_x = features(accel)
    raw_y = features(gyro)
    fit = np.arange(len(uci_train.label))
    held = np.arange(len(uci_train.label), len(accel))

    mu_fit, scale_fit = build_feature_shift_stats(raw_x, fit)
    verify_shifted_feature_exactness(accel, raw_x, mu_fit, scale_fit)
    x_std = make_shifted_features_std(raw_x, mu_fit, scale_fit, 0)
    np.testing.assert_allclose(x_std, standardized(raw_x, fit), atol=1e-12)
    y_std = standardized(raw_y, fit)
    x_raw_std = standardize_raw_accel(accel, fit)

    # linear_6: embed_shift_avg == input_shift_avg identically.
    proj, z_lin, _ = fit_linear_encoder(x_std, y_std[fit], fit, held, width=6)
    z_sh_lin, z_in_lin = encode_all_shifts(
        ArchName.LINEAR_6, proj, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit, x_raw_std=x_raw_std
    )
    np.testing.assert_allclose(z_sh_lin[:, 0, :], z_lin, atol=1e-11)
    np.testing.assert_allclose(z_sh_lin.mean(axis=1), z_in_lin, atol=1e-10)

    # Neural encoders match EXP-084 bit-for-bit on the same seed & config.
    cfg86 = Exp086Config(seeds=(8401,), mlp_hidden=32, mlp_epochs_uci=3, cnn_epochs_uci=3)
    cfg84 = cfg86.to_exp084_config()
    for arch, x_in in (
        (ArchName.MLP_6, x_std),
        (ArchName.MLP_16, x_std),
        (ArchName.CNN1D_6, x_raw_std),
    ):
        z84, p84 = exp084.fit_and_encode_neural(
            arch, x_in, y_std[fit], fit, held, seed=8401, epochs=3, batch_size=128, cfg=cfg84
        )
        model, z86, p86 = fit_neural_encoder(
            arch, x_in, y_std[fit], fit, held, seed=8401, epochs=3, batch_size=128, cfg=cfg86
        )
        np.testing.assert_allclose(z86, z84, atol=1e-7)
        np.testing.assert_allclose(p86, p84, atol=1e-7)
        z_sh, _ = encode_all_shifts(
            arch, model, raw_x=raw_x, mu_fit=mu_fit, scale_fit=scale_fit, x_raw_std=x_raw_std
        )
        np.testing.assert_allclose(z_sh[:, 0, :], z86, atol=1e-6)

        if arch is ArchName.CNN1D_6:
            assert isinstance(model, CNN1DEncoderDecoder)
            z_crops = encode_cnn_noncircular_crops(model, x_raw_std)
            assert z_crops.shape == (len(accel), len(CNN_CROP_OFFSETS), 6)
            dec_crop = compute_phase_covariance_decomposition(z_crops[held])
            assert dec_crop.decomp_max_abs_err < 1e-11
            w_u = np.full(len(held), 1.0 / len(held))
            s128 = audit_cnn_s16_vs_s128(model, x_raw_std[held], w_u, max_windows=24)
            assert s128["max_decomp_err"] < 1e-11
            assert 0.0 <= s128["phase_var_frac_s128"] <= 1.0


def test_preregistered_verdict_decision_branches() -> None:
    def make_stub(
        *,
        pv_diff: float = 0.35,
        fisher_inc: float = 0.12,
        er_exp: float = 2.5,
        did_pwr: float = 1.5,
        esa_gain: float = 0.10,
        esa_rec: float = 0.65,
        esa_did: float = 0.09,
        ppa_gain: float = 0.07,
        ppa_rec: float = 0.45,
        ppa_did: float = 0.06,
        pvr_diff: float = 0.08,
        max_decomp_err: float = 1e-13,
        anchor_ok: bool = True,
    ) -> dict[str, dict]:
        out = {}
        for name, n_sub in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
            archs = {}
            for arch in (ArchName.MLP_6, ArchName.CNN1D_6, ArchName.MLP_16):
                archs[arch.value] = {
                    "objectives": {"A_sync": {"gyro_r2": 0.30}},
                    "pretext_A_minus_B_gyro_r2": {
                        "mean": 0.12,
                        "subjects": {"wins": n_sub, "ties": 0, "losses": 0, "total": n_sub},
                    },
                    "geometry_contrasts": {
                        "phase_var_frac_A_minus_B": {
                            "mean": pv_diff,
                            "subjects": {"wins": n_sub if pv_diff > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                        },
                        "A_fisher_inv_minus_unshifted": {
                            "mean": fisher_inc,
                            "subjects": {"wins": n_sub if fisher_inc > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                        },
                    },
                    "causal_repairs": {
                        InterventionName.EMBED_SHIFT_AVG.value: {
                            ProbeName.LINEAR.value: {
                                "A_gain_vs_raw": {
                                    "mean": esa_gain,
                                    "gap_recovery_frac": esa_rec,
                                    "subjects": {"wins": n_sub if esa_gain > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                                },
                                "did_A_minus_B_gain": {"mean": esa_did},
                            },
                        },
                        InterventionName.PROJ_PHASE_AUTO.value: {
                            ProbeName.LINEAR.value: {
                                "A_gain_vs_raw": {
                                    "mean": ppa_gain,
                                    "gap_recovery_frac": ppa_rec,
                                    "subjects": {"wins": n_sub if ppa_gain > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                                },
                                "did_A_minus_B_gain": {"mean": ppa_did},
                            },
                        },
                    },
                    "proj_phase_auto_controls": {
                        "vs_random": {
                            "mean": pvr_diff,
                            "subjects": {"wins": n_sub if pvr_diff > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                        },
                    },
                }
            out[name] = {
                "anchor_check": {"passed": anchor_ok},
                "max_decomp_err": max_decomp_err,
                "architectures": archs,
                "d16_phase_expansion": {
                    "A_eff_rank_phase_mlp16_minus_mlp6": {
                        "mean": er_exp,
                        "subjects": {"wins": n_sub if er_exp > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                    },
                    "did_phase_weighted_rank_A_minus_B": {
                        "mean": did_pwr,
                        "subjects": {"wins": n_sub if did_pwr > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                    },
                },
            }
        return out

    v_all = evaluate_verdict(make_stub(), is_synthetic=False)
    assert v_all["primary_verdict"] == Verdict.ALL_H1_H2_H3_CONFIRMED.value
    assert v_all["h1_phase_variance_dominance"] is True
    assert v_all["h2_d16_phase_expansion"] is True
    assert v_all["h3a_embed_shift_avg_recovery"] is True
    assert v_all["h3b_proj_phase_auto_recovery"] is True

    # Shift-averaging succeeds even if linear projection fails -> still H3 confirmed (entangled regime).
    v_ent = evaluate_verdict(make_stub(ppa_gain=0.01, ppa_rec=0.05, pvr_diff=0.0), is_synthetic=False)
    assert v_ent["primary_verdict"] == Verdict.ALL_H1_H2_H3_CONFIRMED.value
    assert v_ent["h3a_embed_shift_avg_recovery"] is True
    assert v_ent["h3b_proj_phase_auto_recovery"] is False

    # Neither repair recovers >= 20% / +2 pp -> H0_activity_info_erased.
    v_h0 = evaluate_verdict(make_stub(esa_gain=0.005, esa_rec=0.04, ppa_gain=0.005, ppa_rec=0.04), is_synthetic=False)
    assert v_h0["primary_verdict"] == Verdict.H0_ACTIVITY_INFO_ERASED.value

    # Variance decomposition numerical violation triggers invalid kill gate.
    v_bad = evaluate_verdict(make_stub(max_decomp_err=1e-4), is_synthetic=False)
    assert v_bad["primary_verdict"] == Verdict.ANCHOR_OR_PRETEXT_INVALID.value


def test_l1_synthetic_smoke_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "exp086_smoke.json"
    out_md = tmp_path / "exp086_smoke.md"
    rc = exp086.main([
        "--synthetic-smoke",
        "--output", str(out_json),
        "--report", str(out_md),
    ])
    assert rc == 0
    assert out_json.exists() and out_md.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["exp_id"] == "EXP-086"
    assert payload["mode"] == "synthetic_smoke"
    assert payload["verdict"]["anchor_ok"] is True
    assert payload["verdict"]["max_decomp_err"] < 1e-8

    for archive_name, expected_people in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
        res = payload["archives"][archive_name]
        assert res["held_out_people"] == expected_people
        assert res["max_decomp_err"] < 1e-8
        assert all(sa["subject_overlap"] == 0 for sa in res["split_audits"])
        # Verify zero-pretext baselines present under all 3 probes.
        for base_name in ("simple_6", "summary_15"):
            for p in ALL_PROBES:
                assert 0.0 <= res["zero_pretext_baselines"][base_name][p.value]["accuracy"] <= 1.0

        for arch in ALL_ARCHS:
            ar = res["architectures"][arch.value]
            assert ar["pretext_A_minus_B_gyro_r2"]["mean"] > 0.0
            assert ar["geometry_contrasts"]["phase_var_frac_A_minus_B"]["mean"] > 0.0
            for it in (
                InterventionName.PROJ_PHASE_AUTO,
                InterventionName.PROJ_TOTAL_AUTO,
                InterventionName.WHITEN_TOTAL,
                InterventionName.WIENER_PHASE,
                InterventionName.EMBED_SHIFT_AVG,
            ):
                for p in ALL_PROBES:
                    g = ar["causal_repairs"][it.value][p.value]["A_gain_vs_raw"]
                    sub = g["subjects"]
                    assert sub["wins"] + sub["ties"] + sub["losses"] == expected_people
                    assert abs((g["rescues"] - g["damage"]) - g["mean"]) < 1e-10
            expected_k = 15 if arch is ArchName.MLP_16 else 5
            assert len(ar["objectives"]["A_sync"]["k_sweep"]["k_values"]) == expected_k

        # Verify CNN seam controls present & well-formed.
        cnn_c = res["architectures"][ArchName.CNN1D_6.value]["cnn_seam_controls"]
        assert "s16_vs_s128" in cnn_c and "noncircular_crop" in cnn_c
        assert 0.0 <= cnn_c["s16_vs_s128"]["A_sync"]["phase_var_frac_s128"] <= 1.0
        assert 0.0 <= cnn_c["noncircular_crop"]["objectives"]["A_sync"]["phase_var_frac"] <= 1.0

    md_text = out_md.read_text(encoding="utf-8")
    assert "uci_har" in md_text and "motionsense" in md_text and "simple_6" in md_text and "summary_15" in md_text
    assert "CNN seam controls" in md_text
