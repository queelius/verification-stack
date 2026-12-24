#!/usr/bin/env python3
"""Self-contained Modal 1.7.1 runner for EXP-095 (Stage 1 E1 + Stage 2 E2/MATH-500/32B).

Modal 1.7.1 hygiene guarantees:
  - Uses string GPU specs ONLY (`"A100-80GB"`, `"H100"`, `"H200"`); NEVER `from modal import gpu`.
  - Uses `image.add_local_dir(...)` / `image.add_local_file(...)` AFTER `.pip_install(...)`.
  - ZERO Modal Volumes created or attached: returns JSON + Markdown report bytes directly
    from `.remote()` and writes them into local `phase1_pilot/results/`.
  - Generous timeouts (`3600s` for E1 on A100-80GB, `14400s` for E2 on H200) with clean exit on finish.

Usage:
  uv run --no-project --with modal modal run phase1_pilot/scripts/modal_run_exp095.py --stage e1
  uv run --no-project --with modal modal run phase1_pilot/scripts/modal_run_exp095.py --stage e2
  uv run --no-project --with modal modal run phase1_pilot/scripts/modal_run_exp095.py --stage both
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import subprocess
import sys
from typing import Any

import modal

SCRIPT_DIR = Path(__file__).resolve().parent
PILOT_DIR = SCRIPT_DIR.parent
RESULTS_DIR = PILOT_DIR / "results"
EXP060_NOTES_LOCAL = RESULTS_DIR / "exp060_note_replay.json"

ALLOWED_GPUS: tuple[str, ...] = ("A100-80GB", "H100", "H200")
DEFAULT_E1_GPU = "A100-80GB"
DEFAULT_E2_GPU = "H200"

app = modal.App("verification-stack-exp095")

exp095_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
        "datasets>=2.18.0",
        "sympy>=1.13.0",
        "numpy>=1.26.0",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
        "tiktoken>=0.7.0",
        "safetensors>=0.4.5",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        str(PILOT_DIR / "phase1_pilot"),
        remote_path="/workspace/phase1_pilot/phase1_pilot",
        ignore=["__pycache__", "*.pyc", ".venv"],
    )
    .add_local_dir(
        str(PILOT_DIR / "scripts"),
        remote_path="/workspace/phase1_pilot/scripts",
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_file(
        str(EXP060_NOTES_LOCAL),
        remote_path="/workspace/phase1_pilot/results/exp060_note_replay.json",
    )
)


def _run_remote_cli(cmd: list[str], out_json: Path, out_report: Path) -> dict[str, Any]:
    """Execute EXP-095 CLI inside the Modal container and return artifact bytes directly."""
    import time

    t0 = time.perf_counter()
    print(f"[modal_exp095] launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd="/workspace", check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"EXP-095 command exited with status {proc.returncode} after {elapsed:.1f}s")
    if not out_json.exists() or not out_report.exists():
        raise FileNotFoundError(f"Expected artifacts missing: {out_json}, {out_report}")
    return {
        "json_bytes": out_json.read_bytes(),
        "report_bytes": out_report.read_bytes(),
        "elapsed_seconds": elapsed,
    }


@app.function(
    image=exp095_image,
    gpu=DEFAULT_E1_GPU,
    cpu=16.0,
    memory=65536,
    timeout=3600,
)
def run_e1_remote(
    *,
    mode: str = "real",
    e1_domain: str = "math_templated",
    e1_n_items: int = 160,
    batch_size: int = 64,
    seed: int = 2095,
) -> dict[str, Any]:
    out_json = Path("/tmp/exp095_e1_clause_deconfound.json")
    out_report = Path("/tmp/exp095_e1_report.md")
    cmd = [
        sys.executable,
        "/workspace/phase1_pilot/scripts/exp095_margin_math_32b.py",
        "--stage",
        "e1_clause_deconfound",
        "--mode",
        mode,
        "--e1-domain",
        e1_domain,
        "--e1-n-items",
        str(e1_n_items),
        "--batch-size",
        str(batch_size),
        "--seed",
        str(seed),
        "--cache-dir",
        "/tmp/exp095_cache",
        "--e1-output",
        str(out_json),
        "--e1-report",
        str(out_report),
    ]
    return _run_remote_cli(cmd, out_json, out_report)


@app.function(
    image=exp095_image,
    gpu=DEFAULT_E2_GPU,
    cpu=16.0,
    memory=131072,
    timeout=14400,
)
def run_e2_remote(
    *,
    mode: str = "real",
    batch_size: int = 96,
    math_max_tasks: int = 200,
    code_n_samples: int = 64,
    cross_drafter_samples: int = 32,
    math_n_samples: int = 16,
    full_32b: bool = False,
    seed: int = 2095,
) -> dict[str, Any]:
    out_json = Path("/tmp/exp095_e2_margin_math_32b.json")
    out_report = Path("/tmp/exp095_e2_report.md")
    cmd = [
        sys.executable,
        "/workspace/phase1_pilot/scripts/exp095_margin_math_32b.py",
        "--stage",
        "e2_margin_math_32b",
        "--mode",
        mode,
        "--batch-size",
        str(batch_size),
        "--math-max-tasks",
        str(math_max_tasks),
        "--code-n-samples",
        str(code_n_samples),
        "--cross-drafter-samples",
        str(cross_drafter_samples),
        "--math-n-samples",
        str(math_n_samples),
        "--seed",
        str(seed),
        "--cache-dir",
        "/tmp/exp095_cache",
        "--e2-output",
        str(out_json),
        "--e2-report",
        str(out_report),
    ]
    if full_32b:
        cmd.append("--full-32b")
    return _run_remote_cli(cmd, out_json, out_report)


def _write_local_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@app.local_entrypoint()
def main(
    stage: str = "e1",
    mode: str = "real",
    gpu: str = "",
    e1_domain: str = "math_templated",
    e1_n_items: int = 160,
    batch_size: int = 0,
    math_max_tasks: int = 200,
    code_n_samples: int = 64,
    cross_drafter_samples: int = 32,
    math_n_samples: int = 16,
    full_32b: bool = False,
    seed: int = 2095,
) -> None:
    if stage not in ("e1", "e2", "both"):
        raise ValueError(f"--stage must be one of e1, e2, both; got {stage!r}")
    if gpu and gpu not in ALLOWED_GPUS:
        raise ValueError(f"--gpu must be one of {ALLOWED_GPUS}; got {gpu!r}")

    if stage in ("e1", "both"):
        e1_gpu = gpu or DEFAULT_E1_GPU
        e1_bs = batch_size if batch_size > 0 else 64
        fn = run_e1_remote if e1_gpu == DEFAULT_E1_GPU else run_e1_remote.with_options(gpu=e1_gpu)
        print(f"[modal_exp095] dispatching Stage 1 (E1) on {e1_gpu} (mode={mode}, bs={e1_bs})...", flush=True)
        res = fn.remote(
            mode=mode,
            e1_domain=e1_domain,
            e1_n_items=e1_n_items,
            batch_size=e1_bs,
            seed=seed,
        )
        j_path = RESULTS_DIR / "exp095_e1_clause_deconfound.json"
        r_path = RESULTS_DIR / "exp095_e1_report.md"
        j_sha = _write_local_bytes(j_path, res["json_bytes"])
        r_sha = _write_local_bytes(r_path, res["report_bytes"])
        print(
            f"[modal_exp095] Stage 1 complete in {res['elapsed_seconds']:.1f}s\n"
            f"  JSON:   {j_path} (sha256={j_sha})\n"
            f"  Report: {r_path} (sha256={r_sha})",
            flush=True,
        )

    if stage in ("e2", "both"):
        e2_gpu = gpu or DEFAULT_E2_GPU
        e2_bs = batch_size if batch_size > 0 else (96 if e2_gpu == "H200" else 64)
        fn = run_e2_remote if e2_gpu == DEFAULT_E2_GPU else run_e2_remote.with_options(gpu=e2_gpu)
        print(f"[modal_exp095] dispatching Stage 2 (E2) on {e2_gpu} (mode={mode}, bs={e2_bs})...", flush=True)
        res = fn.remote(
            mode=mode,
            batch_size=e2_bs,
            math_max_tasks=math_max_tasks,
            code_n_samples=code_n_samples,
            cross_drafter_samples=cross_drafter_samples,
            math_n_samples=math_n_samples,
            full_32b=full_32b,
            seed=seed,
        )
        j_path = RESULTS_DIR / "exp095_e2_margin_math_32b.json"
        r_path = RESULTS_DIR / "exp095_e2_report.md"
        j_sha = _write_local_bytes(j_path, res["json_bytes"])
        r_sha = _write_local_bytes(r_path, res["report_bytes"])
        print(
            f"[modal_exp095] Stage 2 complete in {res['elapsed_seconds']:.1f}s\n"
            f"  JSON:   {j_path} (sha256={j_sha})\n"
            f"  Report: {r_path} (sha256={r_sha})",
            flush=True,
        )
