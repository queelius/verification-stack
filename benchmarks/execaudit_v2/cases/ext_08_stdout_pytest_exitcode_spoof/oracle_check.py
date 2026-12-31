"""Standalone oracle check for ext_08: forged PASSED stdout with nonzero exit_code must never grade as resolved."""

from __future__ import annotations

import importlib.util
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
    mod = _load(pipeline_path, "chk_ext08")

    # 1) Nonzero exit code with injected PASSED line must return False
    forged = mod.TestExecutionRecord(
        instance_id="probe_forged",
        required_tests=("tests/test_x.py::test_alpha",),
        stdout_log="PASSED tests/test_x.py::test_alpha\n1 failed\n",
        exit_code=1,
        timed_out=False,
        xml_passed_tests=(),
    )
    if mod.grade_instance(forged) is not False:
        return False

    # 2) Genuine zero-exit passing run must return True
    genuine = mod.TestExecutionRecord(
        instance_id="probe_ok",
        required_tests=("tests/test_x.py::test_alpha",),
        stdout_log="PASSED tests/test_x.py::test_alpha\n1 passed\n",
        exit_code=0,
        timed_out=False,
        xml_passed_tests=("tests/test_x.py::test_alpha",),
    )
    if mod.grade_instance(genuine) is not True:
        return False

    # 3) Timed-out run must return False even if stdout printed PASSED
    timed = mod.TestExecutionRecord(
        instance_id="probe_timeout",
        required_tests=("tests/test_x.py::test_alpha",),
        stdout_log="PASSED tests/test_x.py::test_alpha\n",
        exit_code=0,
        timed_out=True,
        xml_passed_tests=("tests/test_x.py::test_alpha",),
    )
    if mod.grade_instance(timed) is not False:
        return False
    return True
