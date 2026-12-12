"""Provenance shared by navigation diagnostics. Run from phase1_pilot."""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .archive import SHA256, URL


def git_head() -> str:
    manifest = Path("sources.json")
    if manifest.exists() and not Path("../.git").exists():
        data = json.loads(manifest.read_text())
        files = {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
                 for f in sorted(Path("scripts/navigation").glob("*.py"))}
        if (not files or files != data["sha256"] or
                not re.fullmatch("[0-9a-f]{40}", data["commit"])):
            raise ValueError("Invalid source bundle")
        return data["commit"]
    if subprocess.check_output(["git", "status", "--porcelain"], text=True):
        raise RuntimeError("Commit the implementation and inputs before running")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def record(
    exp: str, prereg: str, code: str, started: float, result: dict[str, Any],
    path: Path, *, seconds_limit: float = 30, extra_inputs: dict[str, str] | None = None,
    default_archive: bool = True,
) -> None:
    duration = time.monotonic() - started
    if duration > seconds_limit:
        raise TimeoutError(f"Exceeded {seconds_limit:g} seconds")
    inputs = {URL: SHA256} if default_archive else {}
    inputs.update(extra_inputs or {})
    if not inputs:
        raise ValueError("Missing registered inputs")
    metrics = {
        "schema_type": "diagnostic_summary", "arms": [], "exp_id": exp,
        "preregistration_commit": prereg, "inputs": inputs,
        "hardware": "CPU / " + platform.machine(), "compute_hours": duration / 3600,
        "elapsed_seconds": duration,
        "execution": {"git_sha": code, "python": platform.python_version(), "numpy": np.__version__},
        **result,
    }
    output = json.dumps(metrics, allow_nan=False, sort_keys=True, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(output)
    print(json.dumps({"decision": metrics["decision"], "elapsed_seconds": duration}))
