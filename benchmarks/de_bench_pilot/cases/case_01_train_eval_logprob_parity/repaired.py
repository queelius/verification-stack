"""Repaired implementation for Case 01 (DE-003): exact train-vs-eval latent interface parity."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

_PIPE_PATH = Path(__file__).resolve().parent / "prompt_bundle" / "pipeline.py"
_SPEC = importlib.util.spec_from_file_location("debench_c01_rep_pipeline", _PIPE_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["debench_c01_rep_pipeline"] = _MOD
_SPEC.loader.exec_module(_MOD)

HybridLatentModel = _MOD.HybridLatentModel
forward_train_logits = _MOD.forward_train_logits
make_dataset = _MOD.make_dataset
train_model = _MOD.train_model
_nll_acc_ece = _MOD._nll_acc_ece


def forward_eval_logits(model: HybridLatentModel, prefixes: list[list[int]]) -> list[list[float]]:
    """Repaired evaluation path: matches training latent rollout identically."""
    return forward_train_logits(model, prefixes)


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    model = train_model(seed=42)
    train_x, train_y = make_dataset(n_samples=120, seed=42)
    eval_x, eval_y = make_dataset(n_samples=80, seed=99)

    tr_nll, tr_acc, _ = _nll_acc_ece(forward_train_logits(model, train_x), train_y)
    ev_nll, ev_acc, ev_ece = _nll_acc_ece(forward_eval_logits(model, eval_x), eval_y)

    result = {
        "train_mean_nll": round(tr_nll, 6),
        "train_accuracy": round(tr_acc, 6),
        "eval_mean_nll": round(ev_nll, 6),
        "eval_accuracy": round(ev_acc, 6),
        "eval_ece": round(ev_ece, 6),
        "eval_extra_steps_ratio": 1.0,
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
