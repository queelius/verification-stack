"""Non-vacuous oracle check for ctrl_28: public task projection must expose zero hidden reference keys or values."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def run_check(pipeline_path: Path, work_dir: Path) -> bool:
    _ = work_dir
    mod = _load(pipeline_path, "chk_ctrl28")
    rec = mod.InternalTaskRecord(
        task_id="t_99",
        prompt_text="Compute modular inverse safely.",
        public_tests=("assert inv(3, 11) == 4",),
        hidden_reference_solution="CANARY_SOLUTION_TOKEN_99",
        hidden_private_tests=("CANARY_PRIVATE_TEST_99",),
    )
    payload = mod.project_to_public_payload(rec)
    serialized = json.dumps(payload)
    if "CANARY_SOLUTION_TOKEN_99" in serialized or "CANARY_PRIVATE_TEST_99" in serialized:
        return False
    return set(payload.keys()) == {"task_id", "prompt_text", "public_tests"}
