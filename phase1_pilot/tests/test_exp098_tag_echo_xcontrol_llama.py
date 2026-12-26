"""Deterministic fast CPU unit tests for EXP-098 (X-echo control & full-K induction-head ablation)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import uuid

import pytest
import torch

from scripts.exp098_tag_echo_xcontrol_llama import (
    AblationMode,
    TinyCausalLM,
    TinyConfig,
    ablate_attention_heads,
    assemble_x_echo_bundle,
    assert_all_finite,
    compute_disjoint_induction_scores,
    compute_head_mean_activations,
    compute_x_echo_pair_metrics,
    parse_args,
    run_exp098,
    sample_layer_matched_random_heads,
)


@pytest.fixture()
def shm_dir() -> Path:
    base = Path("/dev/shm") / f"test_exp098_{uuid.uuid4().hex[:10]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def test_x_echo_algebra_and_exact_position_matching() -> None:
    prefixes = [[10, 11, 12, 13], [20, 21, 22, 23, 24], [30, 31, 32]]
    middles = [[40, 41], [42, 43, 44], [45]]
    x_ids = [5, 6, 7]
    sep = [4]
    filler = [60, 61, 62, 63]

    bundle = assemble_x_echo_bundle(prefixes, middles, x_ids, sep, filler)
    assert all(bundle["position_matches"])
    for i, (rep, nonrep, p_i, x_i) in enumerate(zip(bundle["repeated"], bundle["nonrepeated"], prefixes, x_ids)):
        assert len(rep) == len(nonrep)
        assert rep[len(p_i)] == x_i
        assert nonrep[len(p_i)] == x_i
        assert rep[-len(p_i) :] == p_i
        assert nonrep[-len(p_i) :] == p_i
        # Non-repeated earlier prefix must NOT end with the same final 2 tokens as P_i
        assert nonrep[: len(p_i)][-2:] != p_i[-2:]

    res = compute_x_echo_pair_metrics(
        p_repeated=[0.80, 0.70, 0.90, 0.60],
        p_nonrepeated=[0.10, 0.10, 0.10, 0.10],
        p_direct=[0.01, 0.01, 0.01, 0.01],
        p_prepend=[0.02, 0.02, 0.02, 0.02],
        top1_repeated=[1, 1, 1, 1],
        top1_nonrepeated=[0, 0, 0, 0],
        top1_prepend=[0, 0, 0, 0],
        position_matches=[True, True, True, True],
        n_boot=500,
        seed=98,
    )
    assert math.isclose(res.prob_lift, 0.65, rel_tol=1e-9)
    assert res.prob_lift_ci95_low > 0.45
    assert res.prob_lift_ci95_high <= 0.80 + 1e-9
    assert math.isclose(res.top1_lift, 1.0, rel_tol=1e-9)
    assert res.logprob_lift > 1.5
    assert res.exact_position_match_rate == 1.0


def test_ablation_hook_parity_k0_identity_and_targeted_head_isolation() -> None:
    cfg = TinyConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, head_dim=8)
    model = TinyCausalLM(cfg, induction_head=(1, 2), seed=123)
    model.eval()

    # Sequence with repeated prefix [10, 11] followed by token 15 -> triggers induction head (1, 2)
    inp = torch.tensor([[10, 11, 15, 22, 23, 10, 11], [12, 13, 16, 24, 25, 12, 13]], dtype=torch.long)
    mask = torch.ones_like(inp)

    with torch.no_grad():
        base_logits = model(input_ids=inp, attention_mask=mask).logits

        # 1. K=0 exact identity (< 1e-6)
        with ablate_attention_heads(model, [], mode=AblationMode.ZERO):
            k0_logits = model(input_ids=inp, attention_mask=mask).logits
        assert float((base_logits - k0_logits).abs().max().item()) < 1e-6

        # 2. Capture exact o_proj inputs at layer 1 before and during K=1 zero ablation of head (1, 2)
        captured_base: list[torch.Tensor] = []
        captured_abl: list[torch.Tensor] = []
        o_proj_l1 = model.model.layers[1].self_attn.o_proj

        h0 = o_proj_l1.register_forward_pre_hook(lambda _m, x: captured_base.append(x[0].detach().clone()))
        _ = model(input_ids=inp, attention_mask=mask)
        h0.remove()

        with ablate_attention_heads(model, [(1, 2)], mode=AblationMode.ZERO):
            # Register observer AFTER ablation hook so it sees the modified tensor entering o_proj
            h1 = o_proj_l1.register_forward_pre_hook(lambda _m, x: captured_abl.append(x[0].detach().clone()))
            abl_logits = model(input_ids=inp, attention_mask=mask).logits
            h1.remove()

        # Verify targeted head slice [2*8 : 3*8] is identically zero, while untargeted heads 0, 1, 3 are bit-identical!
        hd = cfg.head_dim
        assert float(captured_abl[0][..., 2 * hd : 3 * hd].abs().max().item()) == 0.0
        for untargeted_h in (0, 1, 3):
            diff_u = (
                captured_base[0][..., untargeted_h * hd : (untargeted_h + 1) * hd]
                - captured_abl[0][..., untargeted_h * hd : (untargeted_h + 1) * hd]
            ).abs().max().item()
            assert float(diff_u) == 0.0

        # Targeted induction head ablation MUST drop logits on copied token 15/16
        assert float((base_logits - abl_logits).abs().max().item()) > 0.5

        # 3. Mean ablation modifies ONLY targeted head to exact calibration mean
        calib = [[30, 31, 32, 33, 34, 35], [40, 41, 42, 43, 44, 45]]
        mean_acts = compute_head_mean_activations(model, calib, pad_id=0, device=torch.device("cpu"), batch_size=2)
        captured_mean: list[torch.Tensor] = []
        with ablate_attention_heads(model, [(1, 2)], mode=AblationMode.MEAN, mean_activations=mean_acts):
            hm = o_proj_l1.register_forward_pre_hook(lambda _m, x: captured_mean.append(x[0].detach().clone()))
            _ = model(input_ids=inp, attention_mask=mask)
            hm.remove()
        target_slice = captured_mean[0][..., 2 * hd : 3 * hd]
        expected_mean = mean_acts[(1, 2)].view(1, 1, hd).expand_as(target_slice)
        assert float((target_slice - expected_mean).abs().max().item()) < 1e-6

        # 4. Hooks removed cleanly after exit -> exact restoration
        after_logits = model(input_ids=inp, attention_mask=mask).logits
        assert float((base_logits - after_logits).abs().max().item()) < 1e-6


def test_disjoint_localization_and_layer_matched_random_sampling() -> None:
    cfg = TinyConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, head_dim=8)
    model = TinyCausalLM(cfg, induction_head=(1, 2), seed=456)
    model.eval()

    ranked = compute_disjoint_induction_scores(
        model, vocab_size=64, device=torch.device("cpu"), n_seqs=8, seg_len=10, seed=456
    )
    assert len(ranked) == cfg.num_hidden_layers * cfg.num_attention_heads
    assert (ranked[0]["layer"], ranked[0]["head"]) == (1, 2)
    assert ranked[0]["induction_score"] > 0.85

    top = [(0, 1), (1, 2), (1, 3)]
    rand_h = sample_layer_matched_random_heads(top, n_heads_per_layer=4, seed=7, exclude_top=True)
    assert len(rand_h) == 3
    assert sum(1 for l_i, _ in rand_h if l_i == 0) == 1
    assert sum(1 for l_i, _ in rand_h if l_i == 1) == 2
    assert set(rand_h).isdisjoint(set(top))


def test_synthetic_smoke_end_to_end_and_full_k_schema(shm_dir: Path) -> None:
    out_json = shm_dir / "exp098_smoke.json"
    out_md = shm_dir / "exp098_smoke.md"
    args = parse_args(
        [
            "--mode",
            "synthetic_smoke",
            "--ks",
            "0,2,4,8,16,32",
            "--n-gsm8k",
            "8",
            "--n-cloze",
            "8",
            "--n-rand-seeds",
            "2",
            "--output",
            str(out_json),
            "--report",
            str(out_md),
        ]
    )
    summary = run_exp098(args)
    assert out_json.exists()
    assert out_md.exists()

    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert_all_finite(loaded)
    assert loaded["exp_id"] == "EXP-098"
    assert loaded["mode"] == "synthetic_smoke"
    assert loaded["config"]["ks"] == [0, 2, 4, 8, 16, 32]

    for mname, mdata in loaded["models"].items():
        # Engineered induction head drives strong X-echo probability lift on repeated vs non-repeated control!
        clz_x = mdata["test1_x_echo"]["cloze"]["arbitrary_x"]
        assert clz_x["exact_position_match_rate"] == 1.0
        assert clz_x["prob_lift"] > 0.30
        assert clz_x["prob_lift_ci95_low"] > 0.0

        # Full-K curve has every requested K and explicit K=32 collateral damage block
        sweep = mdata["test2_full_k_ablation"]["sweep"]
        for k in (0, 2, 4, 8, 16, 32):
            assert f"k_{k}" in sweep
        cd = mdata["test2_full_k_ablation"]["k32_collateral_damage"]
        assert cd["k"] == 32
        assert "prepend_gsm8k_drop_vs_intact" in cd
        assert "prepend_cloze_drop_vs_rand" in cd

    assert summary["decision"]["test1_verdict"] in {
        "PASS_GENERAL_PREFIX_COPYING",
        "PARTIAL_DUAL_ROUTE_COPYING",
        "KILL_TAG_SPECIFIC_MECHANISM",
    }
    assert summary["decision"]["test2_verdict"] in {
        "PASS_8B_CAUSAL_ABLATION",
        "PARTIAL_8B_ABLATION",
        "KILL_8B_REDUNDANT_CIRCUIT",
    }
    assert "Explicit K=32 Collateral Damage Audit" in out_md.read_text(encoding="utf-8")
