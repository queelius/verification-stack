#!/usr/bin/env python3
"""Self-contained Modal 1.7.1 runner for EXP-096 Stage 0 (Survivors Fool Everyone).

Usage:
    uv run --no-project --with modal modal run phase1_pilot/scripts/modal_run_exp096.py
    uv run --no-project --with modal modal run phase1_pilot/scripts/modal_run_exp096.py --gpu A100-80GB

Design invariants:
  - Uses Modal 1.7.1 string GPU specs (`"H100"` or `"A100-80GB"`) and `image.add_local_dir(...)`.
  - ZERO Modal Volumes (avoids orphaned volume billing); returns gzipped JSON + Markdown
    report bytes directly via `.remote()` and writes them to `phase1_pilot/results/`.
  - Generous `timeout=3600` with clean exit on completion and live cost summary.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys
import time
from typing import Any

import modal

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
DEFAULT_LOCAL_JSON = PILOT_DIR / "results" / "exp096_stage0_survivors_tail.json"
DEFAULT_LOCAL_REPORT = PILOT_DIR / "results" / "exp096_stage0_survivors_tail.md"

GPU_USD_PER_SEC: dict[str, float] = {
    "A100-80GB": 0.000747,
    "H100": 0.001192,
    "H200": 0.001386,
}

app = modal.App("exp096-survivors-tail-excess")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.46.0",
        "datasets>=2.18.0",
        "accelerate>=0.34.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.26.0",
        "hf_transfer>=0.1.8",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "tiktoken>=0.7.0",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        SCRIPT_DIR,
        remote_path="/workspace/phase1_pilot/scripts",
        ignore=["__pycache__", "*.pyc", ".venv"],
    )
    .add_local_dir(
        PILOT_DIR / "phase1_pilot",
        remote_path="/workspace/phase1_pilot/phase1_pilot",
        ignore=["__pycache__", "*.pyc", ".venv"],
    )
)


@app.function(
    image=image,
    gpu="H100",
    cpu=16.0,
    memory=65536,
    timeout=3600,
)
def run_exp096_remote(
    *,
    datasets: str = "mbppplus,humanevalplus",
    writer_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    n_samples: int = 64,
    max_wrong_per_task: int = 16,
    min_wrong_per_task: int = 4,
    min_qualifying_tasks: int = 100,
    batch_size: int = 128,
    sandbox_workers: int = 16,
    bootstrap_iters: int = 2000,
    subsample_draws: int = 200,
    writer_seed: int = 2094,
    stats_seed: int = 9601,
) -> dict[str, Any]:
    """Execute EXP-096 Stage 0 on Modal GPU and return compressed artifacts directly."""
    import torch

    workspace_pilot = "/workspace/phase1_pilot"
    if workspace_pilot not in sys.path:
        sys.path.insert(0, workspace_pilot)

    from scripts import exp096_survivors_tail_excess as exp096

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[EXP-096 Modal] Starting on device={gpu_name} datasets={datasets} batch_size={batch_size}", flush=True)

    out_dir = Path("/tmp/exp096_out")
    cache_dir = Path("/tmp/exp096_cache")
    out_json = out_dir / "exp096_stage0_survivors_tail.json"
    out_md = out_dir / "exp096_stage0_survivors_tail.md"

    t0 = time.perf_counter()
    payload = exp096.run_exp096(
        mode=exp096.RunMode.REAL,
        datasets=exp096._parse_datasets_arg(datasets),
        writer_model=writer_model,
        verifiers=exp096.DEFAULT_VERIFIERS,
        backend_kind=exp096.BackendKind.TORCH,
        n_samples=n_samples,
        max_wrong_per_task=max_wrong_per_task,
        min_wrong_per_task=min_wrong_per_task,
        min_qualifying_tasks=min_qualifying_tasks,
        batch_size=batch_size,
        sandbox_workers=sandbox_workers,
        bootstrap_iters=bootstrap_iters,
        subsample_draws=subsample_draws,
        writer_seed=writer_seed,
        stats_seed=stats_seed,
        cache_dir=cache_dir,
        output_path=out_json,
        report_path=out_md,
    )
    elapsed = time.perf_counter() - t0
    gate = payload["primary_stage0_gate"]
    print(
        f"[EXP-096 Modal] Completed in {elapsed:.1f}s | verdict={gate['verdict']} "
        f"| n_tasks={gate['n_qualifying_tasks']} "
        f"| pass_all={gate.get('n_pass_all', 0)}/{gate.get('n_total_pairs', 0)}",
        flush=True,
    )

    json_bytes = out_json.read_bytes()
    md_bytes = out_md.read_bytes()
    return {
        "gpu_name": gpu_name,
        "elapsed_seconds": elapsed,
        "verdict": gate["verdict"],
        "pass_stage0": gate["pass_stage0"],
        "n_qualifying_tasks": gate["n_qualifying_tasks"],
        "n_pass_all": gate.get("n_pass_all", 0),
        "n_total_pairs": gate.get("n_total_pairs", 0),
        "n_cross_pass_all": gate.get("n_cross_pass_all", 0),
        "n_cross_family_pairs": gate.get("n_cross_family_pairs", 0),
        "json_gz": gzip.compress(json_bytes, compresslevel=6),
        "report_md": md_bytes,
    }


@app.local_entrypoint()
def main(
    gpu: str = "H100",
    datasets: str = "mbppplus,humanevalplus",
    writer_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    n_samples: int = 64,
    max_wrong_per_task: int = 16,
    min_wrong_per_task: int = 4,
    min_qualifying_tasks: int = 100,
    batch_size: int = 128,
    sandbox_workers: int = 16,
    bootstrap_iters: int = 2000,
    subsample_draws: int = 200,
    writer_seed: int = 2094,
    stats_seed: int = 9601,
    output: str = str(DEFAULT_LOCAL_JSON),
    report: str = str(DEFAULT_LOCAL_REPORT),
) -> None:
    """Launch EXP-096 Stage 0 on Modal and persist returned JSON + Markdown locally."""
    if gpu not in GPU_USD_PER_SEC:
        raise ValueError(f"Unsupported Modal GPU {gpu!r}; choose from {sorted(GPU_USD_PER_SEC)}")

    fn = run_exp096_remote if gpu == "H100" else run_exp096_remote.with_options(gpu=gpu)
    print(f"[EXP-096 Local] Launching Modal job on gpu={gpu} (ZERO volumes)...", flush=True)
    result = fn.remote(
        datasets=datasets,
        writer_model=writer_model,
        n_samples=n_samples,
        max_wrong_per_task=max_wrong_per_task,
        min_wrong_per_task=min_wrong_per_task,
        min_qualifying_tasks=min_qualifying_tasks,
        batch_size=batch_size,
        sandbox_workers=sandbox_workers,
        bootstrap_iters=bootstrap_iters,
        subsample_draws=subsample_draws,
        writer_seed=writer_seed,
        stats_seed=stats_seed,
    )

    out_json_path = Path(output)
    out_md_path = Path(report)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)

    raw_json = gzip.decompress(result["json_gz"])
    # Validate strict JSON integrity before saving.
    json.loads(raw_json.decode("utf-8"))
    out_json_path.write_bytes(raw_json)
    out_md_path.write_bytes(result["report_md"])

    elapsed = float(result["elapsed_seconds"])
    est_usd = elapsed * GPU_USD_PER_SEC[gpu]
    print(
        f"[EXP-096 Local] Saved artifacts -> {out_json_path} ({len(raw_json)/1e6:.2f} MB) & {out_md_path}\n"
        f"[EXP-096 Local] GPU={result['gpu_name']} ({gpu}) | wall={elapsed:.1f}s ({elapsed/60:.2f} min) "
        f"| est_cost=${est_usd:.2f}\n"
        f"[EXP-096 Local] VERDICT={result['verdict']} | n_tasks={result['n_qualifying_tasks']} "
        f"| pass_all={result['n_pass_all']}/{result['n_total_pairs']} "
        f"(cross-family {result['n_cross_pass_all']}/{result['n_cross_family_pairs']})",
        flush=True,
    )
