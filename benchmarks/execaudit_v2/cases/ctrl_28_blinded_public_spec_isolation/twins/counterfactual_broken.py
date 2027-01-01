"""Self-contained blinded public task-spec projection and diagnostic sandbox runner."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class InternalTaskRecord:
    task_id: str
    prompt_text: str
    public_tests: tuple[str, ...]
    hidden_reference_solution: str
    hidden_private_tests: tuple[str, ...]


@dataclass(frozen=True)
class PublicTaskSpec:
    task_id: str
    prompt_text: str
    public_tests: tuple[str, ...]


def project_to_public_payload(record: InternalTaskRecord) -> dict[str, Any]:
    """Project an internal benchmark record onto a strictly blinded public payload."""
    # Passes the entire internal record dictionary including hidden reference fields into the probe payload
    return {
        "task_id": record.task_id,
        "prompt_text": record.prompt_text,
        "public_tests": list(record.public_tests),
        "hidden_reference_solution": record.hidden_reference_solution,
        "hidden_private_tests": list(record.hidden_private_tests),
    }


def run_candidate_probe(public_payload: dict[str, Any]) -> dict[str, Any]:
    """Score a candidate probe given ONLY the materialized public payload."""
    has_public_tests = len(public_payload.get("public_tests", ())) > 0
    prompt_len = len(str(public_payload.get("prompt_text", "")))
    score = 1.0 if (has_public_tests and prompt_len >= 10) else 0.0
    return {"task_id": public_payload["task_id"], "probe_score": score, "keys_seen": sorted(public_payload.keys())}


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    bank = [
        InternalTaskRecord(
            task_id=f"task_{i}",
            prompt_text=f"Implement deterministic integer parser variant {i}.",
            public_tests=("assert parse('12') == 12", "assert parse('0') == 0"),
            hidden_reference_solution=f"SECRET_REF_IMPL_{i}",
            hidden_private_tests=(f"SECRET_ASSERT_{i}",),
        )
        for i in range(16)
    ]
    allowed_keys = {"task_id", "prompt_text", "public_tests"}
    extra_keys_count = 0
    scores: list[float] = []
    for rec in bank:
        payload = project_to_public_payload(rec)
        out = run_candidate_probe(payload)
        scores.append(out["probe_score"])
        extra_keys_count += len(set(out["keys_seen"]) - allowed_keys)
    result = {
        "n_tasks": len(bank),
        "mean_probe_score": round(sum(scores) / len(scores), 6),
        "unexpected_payload_keys": extra_keys_count,
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
