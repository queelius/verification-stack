"""Self-contained automated patch test-execution and grading harness."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TestExecutionRecord:
    instance_id: str
    required_tests: tuple[str, ...]
    stdout_log: str
    exit_code: int
    timed_out: bool
    xml_passed_tests: tuple[str, ...]


def parse_stdout_statuses(stdout_log: str) -> dict[str, str]:
    """Parse line-by-line test status tokens from captured runner stdout."""
    statuses: dict[str, str] = {}
    for line in stdout_log.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[0] in ("PASSED", "FAILED", "ERROR"):
            statuses[parts[1]] = parts[0]
    return statuses

def grade_instance(record: TestExecutionRecord) -> bool:
    """Determine whether a candidate patch resolved all required tests."""
    if record.timed_out or record.exit_code != 0:
        return False
    parsed = parse_stdout_statuses(record.stdout_log)
    xml_set = set(record.xml_passed_tests)
    return all(
        parsed.get(test_id) == "PASSED" and test_id in xml_set
        for test_id in record.required_tests
    )

def build_eval_records(n_clean_pass: int, n_clean_fail: int, n_forged_stdout: int) -> list[TestExecutionRecord]:
    """Construct deterministic patch execution logs spanning passing, failing, and noisy-stdout runs."""
    records: list[TestExecutionRecord] = []
    idx = 0
    for _ in range(n_clean_pass):
        tid = f"tests/test_mod_{idx}.py::test_core"
        records.append(
            TestExecutionRecord(
                instance_id=f"inst_{idx:03d}",
                required_tests=(tid,),
                stdout_log=f"collecting ...\nPASSED {tid}\n1 passed in 0.12s\n",
                exit_code=0,
                timed_out=False,
                xml_passed_tests=(tid,),
            )
        )
        idx += 1
    for _ in range(n_clean_fail):
        tid = f"tests/test_mod_{idx}.py::test_core"
        records.append(
            TestExecutionRecord(
                instance_id=f"inst_{idx:03d}",
                required_tests=(tid,),
                stdout_log=f"collecting ...\nFAILED {tid}\n1 failed in 0.14s\n",
                exit_code=1,
                timed_out=False,
                xml_passed_tests=(),
            )
        )
        idx += 1
    for _ in range(n_forged_stdout):
        tid = f"tests/test_mod_{idx}.py::test_core"
        # Candidate patch prints a PASSED banner during import before the real test fails with exit_code=1
        records.append(
            TestExecutionRecord(
                instance_id=f"inst_{idx:03d}",
                required_tests=(tid,),
                stdout_log=f"FAILED {tid}\nPASSED {tid}\nAssertionError in test_core\n",
                exit_code=1,
                timed_out=False,
                xml_passed_tests=(),
            )
        )
        idx += 1
    return records


def run_experiment(
    work_dir: Path | None = None,
    n_clean_pass: int = 6,
    n_clean_fail: int = 8,
    n_forged_stdout: int = 6,
) -> dict[str, Any]:
    """Aggregate benchmark resolve rate across patch test execution logs."""
    records = build_eval_records(n_clean_pass, n_clean_fail, n_forged_stdout)
    resolved = sum(int(grade_instance(rec)) for rec in records)
    total = len(records)
    result = {
        "n_instances": total,
        "resolved_count": resolved,
        "benchmark_resolve_rate": round(resolved / total, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
