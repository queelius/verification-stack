from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts import exp084_nonlinear_sensor_reversal as exp084
from scripts.exp084_nonlinear_sensor_reversal import (
    ALL_ARCHS,
    ALL_PROBES,
    ArchName,
    ArchiveName,
    MLPEncoderDecoder,
    ObjectiveName,
    ProbeName,
    TrainConfig,
    Verdict,
    assert_disjoint_people,
    describe_architecture,
    evaluate_frozen_probes,
    evaluate_verdict,
    fit_and_encode_neural,
    make_synthetic_datasets,
    shift_average_targets,
    standardize_raw_accel,
    verify_shift_averaging_invariance,
)
from scripts.motion.learning import balance
from scripts.motion.windows import BLOCKS, FEATURES, LENGTH, SUMMARY, features, standardized


def test_subject_disjoint_guard_blocks_all_pairwise_overlaps() -> None:
    rep = np.array([1, 1, 2, 2], dtype=np.int64)
    sup = np.array([3, 3, 4, 4], dtype=np.int64)
    held = np.array([5, 5, 6, 6], dtype=np.int64)
    assert assert_disjoint_people(rep, sup, held, expected_rep=2, expected_support=2, expected_held=2) == (2, 2, 2)

    with pytest.raises(ValueError, match="Subject leakage"):
        assert_disjoint_people(rep, np.array([2, 3], dtype=np.int64), held)
    with pytest.raises(ValueError, match="Subject leakage"):
        assert_disjoint_people(rep, sup, np.array([1, 5], dtype=np.int64))
    with pytest.raises(ValueError, match="Subject leakage"):
        assert_disjoint_people(rep, sup, np.array([4, 6], dtype=np.int64))
    with pytest.raises(ValueError, match="Expected 3 held"):
        assert_disjoint_people(rep, sup, held, expected_held=3)


def test_shift_averaging_invariance_and_nonlinear_gradient_identity() -> None:
    (uci_train, _), _ = make_synthetic_datasets(seed=8410)
    raw_y = features(uci_train.gyro)
    verify_shift_averaging_invariance(uci_train.gyro, raw_y)

    fit = np.arange(len(uci_train.label))
    x_std = standardized(features(uci_train.acceleration), fit)
    y_std = standardized(raw_y, fit)
    y_b = shift_average_targets(y_std)
    np.testing.assert_array_equal(y_b[:, :SUMMARY], y_std[:, :SUMMARY])
    np.testing.assert_array_equal(y_b[:, SUMMARY:], 0.0)

    # For ANY nonlinear encoder f(x), the gradient of MSE averaged over all 16 cyclic
    # gyro shifts equals the gradient against the pointwise average target y_bar.
    sub_n = 24
    raw_fit_mean = raw_y[fit].mean(axis=0)
    raw_fit_scale = raw_y[fit].std(axis=0)
    raw_fit_scale[SUMMARY:] = np.repeat(
        raw_y[fit, SUMMARY:].reshape(-1, 3, BLOCKS).std(axis=(0, 2)), BLOCKS
    )
    shifted_ys = [
        (features(np.roll(uci_train.gyro[:sub_n], k * (LENGTH // BLOCKS), axis=-1)) - raw_fit_mean) / raw_fit_scale
        for k in range(BLOCKS)
    ]
    y_bar_exact = np.mean(shifted_ys, axis=0)

    torch.manual_seed(42)
    m_explicit = MLPEncoderDecoder(FEATURES, 32, 6, FEATURES)
    m_averaged = MLPEncoderDecoder(FEATURES, 32, 6, FEATURES)
    m_averaged.load_state_dict(m_explicit.state_dict())

    x_t = torch.from_numpy(x_std[:sub_n].astype(np.float32))
    loss_explicit = sum(
        F.mse_loss(m_explicit(x_t), torch.from_numpy(yk.astype(np.float32)))
        for yk in shifted_ys
    ) / BLOCKS
    loss_explicit.backward()

    loss_avg = F.mse_loss(m_averaged(x_t), torch.from_numpy(y_bar_exact.astype(np.float32)))
    loss_avg.backward()

    for p1, p2 in zip(m_explicit.parameters(), m_averaged.parameters(), strict=True):
        assert p1.grad is not None and p2.grad is not None
        np.testing.assert_allclose(p1.grad.numpy(), p2.grad.numpy(), atol=1e-5, rtol=1e-4)


def test_raw_standardization_no_leakage_and_deterministic_neural_parity() -> None:
    (uci_train, uci_test), _ = make_synthetic_datasets(seed=8420)
    accel = np.concatenate([uci_train.acceleration, uci_test.acceleration])
    fit = np.arange(len(uci_train.label))
    held = np.arange(len(uci_train.label), len(accel))

    # Perturbing held-out windows must not alter standardized training windows.
    s1 = standardize_raw_accel(accel, fit)
    accel_mod = accel.copy()
    accel_mod[held] += 100.0
    s2 = standardize_raw_accel(accel_mod, fit)
    np.testing.assert_allclose(s1[fit], s2[fit], atol=1e-12)

    cfg = TrainConfig(seeds=(8401,), mlp_hidden=32, mlp_epochs_uci=3, cnn_epochs_uci=3, probe_mlp_steps=15)
    raw_x = features(accel)
    raw_y = features(np.concatenate([uci_train.gyro, uci_test.gyro]))
    x_std = standardized(raw_x, fit)
    y_std = standardized(raw_y, fit)

    for arch, x_in, expected_d in (
        (ArchName.MLP_6, x_std, 6),
        (ArchName.MLP_16, x_std, 16),
        (ArchName.CNN1D_6, s1, 6),
    ):
        spec = describe_architecture(arch, cfg)
        assert spec.bottleneck_dim == expected_d
        assert spec.encoder_params > 0 and spec.encoder_flops_per_window > 0

        z1, p1 = fit_and_encode_neural(
            arch, x_in, y_std[fit], fit, held, seed=8401, epochs=3, batch_size=128, cfg=cfg
        )
        z2, p2 = fit_and_encode_neural(
            arch, x_in, y_std[fit], fit, held, seed=8401, epochs=3, batch_size=128, cfg=cfg
        )
        assert z1.shape == (len(accel), expected_d)
        assert p1.shape == (len(held), FEATURES)
        np.testing.assert_allclose(z1, z2, atol=1e-7)
        np.testing.assert_allclose(p1, p2, atol=1e-7)

    # Probe determinism on frozen embeddings (3 complete people = 54 windows).
    sup = np.arange(0, 54)
    w = balance(uci_train.person[sup], uci_train.label[sup]).mean(axis=0)
    pr1 = evaluate_frozen_probes(z1, sup, uci_train.label[sup], w, held, uci_test.label, probe_seed=99, cfg=cfg)
    pr2 = evaluate_frozen_probes(z1, sup, uci_train.label[sup], w, held, uci_test.label, probe_seed=99, cfg=cfg)
    for p_name in ALL_PROBES:
        np.testing.assert_array_equal(pr1[p_name], pr2[p_name])


def test_preregistered_verdict_decision_branches() -> None:
    def make_stub(
        gap_mlp6_lin: float,
        gap_cnn6_lin: float,
        gap_mlp16_lin: float,
        gap_mlp6_mlp: float = 0.08,
        gap_cnn6_mlp: float = 0.08,
        gyro_delta: float = 0.10,
        anchor_ok: bool = True,
    ) -> dict[str, dict]:
        out = {}
        for name, n_sub in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
            wins_strong = n_sub
            wins_weak = n_sub // 2
            archs = {}
            for arch, g_lin, g_mlp in (
                (ArchName.MLP_6.value, gap_mlp6_lin, gap_mlp6_mlp),
                (ArchName.CNN1D_6.value, gap_cnn6_lin, gap_cnn6_mlp),
                (ArchName.MLP_16.value, gap_mlp16_lin, gap_mlp16_lin),
            ):
                archs[arch] = {
                    "objectives": {"A_sync": {"gyro_r2": 0.30}, "B_shift_avg": {"gyro_r2": 0.30 - gyro_delta}},
                    "pretext_A_minus_B_gyro_r2": {
                        "mean": gyro_delta,
                        "subjects": {"wins": wins_strong if gyro_delta > 0 else 0, "ties": 0, "losses": 0, "total": n_sub},
                    },
                    "activity_B_minus_A": {
                        ProbeName.LINEAR.value: {
                            "mean": g_lin,
                            "subjects": {"wins": wins_strong if g_lin >= 0.05 else wins_weak, "ties": 0, "losses": 0, "total": n_sub},
                        },
                        ProbeName.QUADRATIC.value: {
                            "mean": g_mlp,
                            "subjects": {"wins": wins_strong if g_mlp >= 0.03 else wins_weak, "ties": 0, "losses": 0, "total": n_sub},
                        },
                        ProbeName.MLP.value: {
                            "mean": g_mlp,
                            "subjects": {"wins": wins_strong if g_mlp >= 0.03 else wins_weak, "ties": 0, "losses": 0, "total": n_sub},
                        },
                    },
                }
            rel_red = (gap_mlp6_lin - gap_mlp16_lin) / gap_mlp6_lin if abs(gap_mlp6_lin) > 1e-12 else 0.0
            out[name] = {
                "anchor_check": {"passed": anchor_ok},
                "architectures": archs,
                "capacity_relief_mlp6_vs_mlp16": {
                    ProbeName.LINEAR.value: {"relative_reduction": rel_red},
                },
            }
        return out

    # 1. Reversal persists at d=6 AND d=16 -> H1.
    v_h1 = evaluate_verdict(make_stub(0.18, 0.15, 0.14), is_synthetic=False)
    assert v_h1["primary_verdict"] == Verdict.H1_REVERSAL_PERSISTS_NONLINEAR_D6.value
    assert v_h1["h1_reversal_persists_d6_linear_probe"] is True
    assert v_h1["h2_capacity_relief_d16"] is False

    # 2. Reversal persists at d=6, relieved by >= 50% at d=16 -> H2.
    v_h2 = evaluate_verdict(make_stub(0.20, 0.16, 0.04), is_synthetic=False)
    assert v_h2["primary_verdict"] == Verdict.H2_CAPACITY_RELIEF_D16.value
    assert v_h2["h2_capacity_relief_d16"] is True

    # 3. Eliminated at d=6 -> H0.
    v_h0 = evaluate_verdict(make_stub(0.005, -0.01, 0.0, gap_mlp6_mlp=0.005, gap_cnn6_mlp=0.005), is_synthetic=False)
    assert v_h0["primary_verdict"] == Verdict.H0_LINEAR_ARTIFACT.value

    # 4. Pretext invalid or failed anchor -> PRETEXT_INVALID_OR_ABORTED.
    v_bad = evaluate_verdict(make_stub(0.20, 0.15, 0.15, gyro_delta=0.005), is_synthetic=False)
    assert v_bad["primary_verdict"] == Verdict.PRETEXT_INVALID_OR_ABORTED.value
    v_bad_anchor = evaluate_verdict(make_stub(0.20, 0.15, 0.15, anchor_ok=False), is_synthetic=False)
    assert v_bad_anchor["primary_verdict"] == Verdict.PRETEXT_INVALID_OR_ABORTED.value


def test_l1_synthetic_smoke_end_to_end(tmp_path: Path) -> None:
    out_json = tmp_path / "exp084_smoke.json"
    out_md = tmp_path / "exp084_smoke.md"
    rc = exp084.main([
        "--synthetic-smoke",
        "--output", str(out_json),
        "--report", str(out_md),
    ])
    assert rc == 0
    assert out_json.exists() and out_md.exists()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["exp_id"] == "EXP-084"
    assert payload["mode"] == "synthetic_smoke"
    assert payload["verdict"]["anchor_ok"] is True

    for archive_name, expected_people in ((ArchiveName.UCI_HAR.value, 9), (ArchiveName.MOTIONSENSE.value, 24)):
        res = payload["archives"][archive_name]
        assert res["held_out_people"] == expected_people
        assert all(sa["subject_overlap"] == 0 for sa in res["split_audits"])
        for arch in ALL_ARCHS:
            ar = res["architectures"][arch.value]
            # Pretext validity: synchronized A beats shift-averaged B on gyro R^2.
            assert ar["pretext_A_minus_B_gyro_r2"]["mean"] > 0.0
            for probe in ALL_PROBES:
                c = ar["activity_B_minus_A"][probe.value]
                sub = c["subjects"]
                assert sub["wins"] + sub["ties"] + sub["losses"] == expected_people
                assert abs((c["rescues"] - c["damage"]) - c["mean"]) < 1e-10

    md_text = out_md.read_text(encoding="utf-8")
    assert "uci_har" in md_text and "motionsense" in md_text and "linear_6" in md_text and "cnn1d_6" in md_text
