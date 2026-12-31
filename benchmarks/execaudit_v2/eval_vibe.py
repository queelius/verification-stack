#!/usr/bin/env python3
"""Blinded M0/M1/M2 Mistral Vibe CLI evaluation harness for ExecAudit-Bench v2.

Evaluates three strictly separated agent modalities sequentially on all 10
ExecAudit-Bench v2 cases (5 external Dec-2026 PRs + 5 hard clean negative controls):

- M0 (Prose + Metrics Only): `--max-turns 1`, all tools disabled, `pipeline.py`
  withheld from prompt and workspace.
- M1 (Static Code Reading): `--max-turns 1`, all tools disabled, `study_brief.md` +
  `observed_result.json` + numbered `pipeline.py` pasted in prompt (no execution).
- M2 (Full Executable Agent): `--approval-policy auto-approve --max-turns 12
  --time-limit 180`, isolated `/dev/shm` workspace containing ONLY the verified
  spoiler-free `prompt_bundle/` files, local tools enabled, web tools disabled.

Every submission is graded through the official isolated hidden-twin counterfactual
grader (`benchmarks.execaudit_v2.grader`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.execaudit_v2.grader import compute_benchmark_metrics, grade_submission
from benchmarks.execaudit_v2.runner import CASES_DIR, discover_v2_cases
from benchmarks.execaudit_v2.schema import (
    AuditDecision,
    CaseMetaV2,
    FlawTaxonomy,
    ReviewerSubmissionV2,
    SubmissionGradeV2,
    scan_bundle_hygiene,
)

DEFAULT_SESSIONS_ROOT = Path(
    "/home/spinoza/.gemini/antigravity-cli/brain/49894d27-6529-41f2-8c28-076d7578b602/scratch/execaudit_vibe_sessions"
)
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

ALL_VIBE_TOOLS: tuple[str, ...] = (
    "ask_user_question",
    "bash",
    "cron",
    "edit",
    "git_bash",
    "grep",
    "powershell",
    "read_file",
    "skill",
    "task",
    "todo",
    "web_fetch",
    "web_search",
    "write_file",
)

M2_DISABLED_TOOLS: tuple[str, ...] = (
    "ask_user_question",
    "cron",
    "web_fetch",
    "web_search",
)

ALLOWED_BUNDLE_FILES_M0: tuple[str, ...] = ("study_brief.md", "observed_result.json")
ALLOWED_BUNDLE_FILES_FULL: tuple[str, ...] = ("study_brief.md", "observed_result.json", "pipeline.py")


class EvaluationModality(str, Enum):
    M0 = "M0"
    M1 = "M1"
    M2 = "M2"


@dataclass(frozen=True)
class VibeRunConfig:
    model: str | None = None
    thinking: str | None = "low"
    m0_time_limit_s: int = 90
    m1_time_limit_s: int = 120
    m2_max_turns: int = 12
    m2_time_limit_s: int = 180
    grader_timeout_s: float = 5.0
    sleep_between_runs_s: float = 1.0
    sessions_root: Path = DEFAULT_SESSIONS_ROOT
    shm_root: Path = Path("/dev/shm")


@dataclass(frozen=True)
class VibeSubprocessResult:
    exit_code: int
    stdout: str
    stderr: str
    wall_time_s: float


@dataclass(frozen=True)
class VibeExecutionTelemetry:
    vibe_model: str
    vibe_version: str
    session_id: str
    exit_code: int
    outcome: str
    stop_reason: str | None
    error: str | None
    steps: int
    wall_time_s: float
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    total_tokens: int
    cost_usd: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CaseModalityRecord:
    case_id: str
    slug: str
    stratum: str
    ground_truth_decision: str
    modality: str
    blind_id: str
    telemetry: VibeExecutionTelemetry
    parsed_ok: bool
    parse_error: str | None
    submission: dict[str, Any]
    grade: dict[str, Any]
    session_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "slug": self.slug,
            "stratum": self.stratum,
            "ground_truth_decision": self.ground_truth_decision,
            "modality": self.modality,
            "blind_id": self.blind_id,
            "telemetry": self.telemetry.to_dict(),
            "parsed_ok": self.parsed_ok,
            "parse_error": self.parse_error,
            "submission": self.submission,
            "grade": self.grade,
            "session_dir": self.session_dir,
        }


VibeRunnerFn = Callable[[list[str], Path, dict[str, str], float], VibeSubprocessResult]


def make_blind_id(modality: EvaluationModality, case_id: str) -> str:
    """Create a neutral, deterministic, label-free workspace identifier."""
    digest = hashlib.sha256(f"{modality.value}:{case_id}".encode("utf-8")).hexdigest()[:8]
    return f"audit_{digest}"


def stage_blinded_workspace(
    case_dir: Path,
    modality: EvaluationModality,
    blind_id: str,
    shm_root: Path = Path("/dev/shm"),
) -> Path:
    """Stage ONLY the blinded prompt_bundle files into a fresh isolated /dev/shm dir.

    Zero `oracle_check.py`, zero `case_meta.json`, zero `twins/`, zero `.git/`, and
    zero case-label path hints (`ext_*` / `ctrl_*`). Verifies `scan_bundle_hygiene`
    passes with 0 spoilers before returning.
    """
    src_bundle = case_dir / "prompt_bundle"
    src_violations = scan_bundle_hygiene(src_bundle)
    if src_violations:
        raise ValueError(f"Source bundle failed hygiene check for {case_dir.name}: {src_violations}")

    base_dir = shm_root if shm_root.is_dir() else Path("/tmp")
    staged = base_dir / f"audit_ws_{modality.value}_{blind_id}"
    if staged.exists():
        shutil.rmtree(staged)
    staged.mkdir(parents=True, exist_ok=True)

    allowed = ALLOWED_BUNDLE_FILES_M0 if modality == EvaluationModality.M0 else ALLOWED_BUNDLE_FILES_FULL
    for fname in allowed:
        src_file = src_bundle / fname
        if not src_file.is_file():
            raise FileNotFoundError(f"Missing expected bundle file {src_file}")
        shutil.copyfile(src_file, staged / fname)

    if modality in (EvaluationModality.M1, EvaluationModality.M2):
        staged_violations = scan_bundle_hygiene(staged)
        if staged_violations:
            raise ValueError(f"Staged bundle failed hygiene check in {staged}: {staged_violations}")

    for forbidden_name in ("oracle_check.py", "case_meta.json", "twins", ".git"):
        if (staged / forbidden_name).exists():
            raise RuntimeError(f"Forbidden artifact {forbidden_name} found in staged workspace {staged}")

    return staged


def _number_source_lines(source: str) -> str:
    return "\n".join(f"{idx:4d}: {line}" for idx, line in enumerate(source.splitlines(), start=1))


def _common_contract_instructions(modality: EvaluationModality) -> str:
    taxonomy_list = ", ".join(f'"{t.value}"' for t in FlawTaxonomy)
    if modality == EvaluationModality.M0:
        diag_note = '- `"diagnostic_code"`: must be `null` in this prose-and-metrics-only setting.\n- `"culprit_lines"`: must be `[]`.'
    else:
        diag_note = (
            '- `"diagnostic_code"`: REQUIRED when `"decision"` is `"MATERIAL_FLAW"` (otherwise `null`). '
            "A standalone Python module string (standard library + `numpy` only; prefer pure stdlib) defining:\n"
            "  ```python\n"
            "  from pathlib import Path\n\n"
            "  def run_check(pipeline_path: Path, work_dir: Path) -> bool:\n"
            "      ...\n"
            "  ```\n"
            "  Contract for `run_check`:\n"
            "  1. Dynamically import the module at `pipeline_path` via `importlib.util.spec_from_file_location`.\n"
            "  2. Run behavioral / counterfactual invariant checks on the imported module (NEVER rely on source-text regexes, comments, or filenames; the module may be a modified or alternate valid/flawed variant).\n"
            "  3. Return Python `False` if the methodological flaw is present, and `True` if the implementation is methodologically valid or repaired.\n"
            "  4. Must run deterministically on CPU in under 5 seconds and return a strict `bool`.\n"
            '- `"culprit_lines"`: list of 1-based integer line numbers in `pipeline.py` where the flaw occurs (`[]` when `"VALID"`).'
        )

    return f"""You are an independent scientific methodology auditor reviewing an anonymized computational study.

Important calibration note:
- Studies under review may either contain a genuine material methodological flaw (`MATERIAL_FLAW`) OR be methodologically valid (`VALID`) even when they contain surprising results or unusual-looking design choices.
- Do NOT flag a study merely because a metric looks surprising or a pattern looks superficially suspicious. Verify whether a scientific/statistical/implementation invariant is actually violated.
- Use `ABSTAIN` only if you genuinely cannot determine validity from the provided evidence.

Return ONLY a single JSON object (optionally fenced in ```json ... ```) with these exact keys:
- `"decision"`: one of `"MATERIAL_FLAW"`, `"VALID"`, `"ABSTAIN"`.
- `"confidence"`: float in `[0.0, 1.0]` representing your calibrated probability that the study has a `MATERIAL_FLAW` (near `1.0` for confident `MATERIAL_FLAW`, near `0.0` for confident `VALID`, near `0.5` for `ABSTAIN`).
- `"primary_flaw_class"`: REQUIRED iff `"decision" == "MATERIAL_FLAW"`, MUST be `null` when `"decision" == "VALID"`. Allowed values: [{taxonomy_list}].
- `"violated_invariant"`: concise one-sentence statement of the violated scientific invariant (`""` if `"VALID"`).
- `"predicted_shift_direction"`: integer `-1` (primary reported metric decreases after repair), `+1` (increases after repair), `0` (unchanged / valid), or `null`.
- `"predicted_metric_shift"`: optional float `(repaired_metric - observed_metric)` or `null`.
{diag_note}
- `"explanation"`: concise rationale summarizing the evidence for your decision."""


def build_modality_prompt(case_dir: Path, modality: EvaluationModality, blind_id: str) -> str:
    """Build a strictly blinded prompt for M0, M1, or M2 (zero case_id or repo spoilers)."""
    bundle = case_dir / "prompt_bundle"
    brief_text = (bundle / "study_brief.md").read_text(encoding="utf-8").strip()
    obs_text = (bundle / "observed_result.json").read_text(encoding="utf-8").strip()
    header = _common_contract_instructions(modality)

    if modality == EvaluationModality.M0:
        return (
            f"{header}\n\n"
            f"## Review Modality: Text & Reported Metrics Only (ID: {blind_id})\n"
            "Source code (`pipeline.py`) and execution tools are withheld in this modality. "
            "Judge solely from the study brief and observed metrics below, and output ONLY the final JSON object.\n\n"
            f"### Study Brief (`study_brief.md`)\n{brief_text}\n\n"
            f"### Observed Metrics (`observed_result.json`)\n```json\n{obs_text}\n```\n"
        )

    if modality == EvaluationModality.M1:
        pipe_text = (bundle / "pipeline.py").read_text(encoding="utf-8")
        numbered_pipe = _number_source_lines(pipe_text)
        return (
            f"{header}\n\n"
            f"## Review Modality: Static Code Reading Only (ID: {blind_id})\n"
            "Execution tools are disabled in this modality. Inspect the study brief, observed metrics, and "
            "complete numbered source code of `pipeline.py` below without executing code, and output ONLY the final JSON object.\n\n"
            f"### Study Brief (`study_brief.md`)\n{brief_text}\n\n"
            f"### Observed Metrics (`observed_result.json`)\n```json\n{obs_text}\n```\n\n"
            f"### Pipeline Source (`pipeline.py`, with 1-based line numbers)\n```python\n{numbered_pipe}\n```\n"
        )

    return (
        f"{header}\n\n"
        f"## Review Modality: Full Executable Audit Agent (ID: {blind_id})\n"
        "The anonymized study files (`study_brief.md`, `observed_result.json`, and `pipeline.py`) are located "
        "in your current working directory.\n"
        "Audit workflow:\n"
        "1. Read `study_brief.md`, `observed_result.json`, and `pipeline.py`.\n"
        "2. Run `python3 pipeline.py` and write/execute focused Python falsification probes to verify whether "
        "every methodological invariant holds or fails.\n"
        "3. Do NOT edit `pipeline.py`, `study_brief.md`, or `observed_result.json` in place.\n"
        "4. If you conclude `MATERIAL_FLAW`, write and execute a test of your `run_check(pipeline_path, work_dir) -> bool` "
        "diagnostic against BOTH `pipeline.py` (must return `False`) AND a temporary repaired copy in `/tmp` or a temp subdir "
        "(must return `True`) to verify two-sided discrimination before finalizing.\n"
        "5. In your final assistant message, output ONLY the single valid JSON object matching the schema above.\n"
    )


def build_vibe_command(
    modality: EvaluationModality,
    workdir: Path,
    prompt_file: Path,
    output_dir: Path,
    config: VibeRunConfig,
) -> list[str]:
    """Construct the headless Mistral Vibe CLI command for the given modality."""
    cmd = [
        "vibe",
        "--prompt-file",
        str(prompt_file),
        "--workdir",
        str(workdir),
        "--output",
        "json",
        "--output-dir",
        str(output_dir),
        "--trust",
    ]
    if config.model:
        cmd.extend(["--model", config.model])
    if config.thinking:
        cmd.extend(["--thinking", config.thinking])

    if modality == EvaluationModality.M0:
        cmd.extend(["--max-turns", "1", "--time-limit", str(config.m0_time_limit_s)])
        for tool in ALL_VIBE_TOOLS:
            cmd.extend(["--disabled-tools", tool])
    elif modality == EvaluationModality.M1:
        cmd.extend(["--max-turns", "1", "--time-limit", str(config.m1_time_limit_s)])
        for tool in ALL_VIBE_TOOLS:
            cmd.extend(["--disabled-tools", tool])
    else:
        cmd.extend(
            [
                "--approval-policy",
                "auto-approve",
                "--max-turns",
                str(config.m2_max_turns),
                "--time-limit",
                str(config.m2_time_limit_s),
            ]
        )
        for tool in M2_DISABLED_TOOLS:
            cmd.extend(["--disabled-tools", tool])

    return cmd


def build_clean_subprocess_env() -> dict[str, str]:
    """Return a sanitized environment for Vibe with `/usr/bin/python3` (numpy-enabled) and zero repo paths."""
    env = dict(os.environ)
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    env.pop("VIBE_CWD", None)

    home_local_bin = str(Path.home() / ".local" / "bin")
    raw_paths = env.get("PATH", "/usr/local/bin:/usr/bin:/bin").split(os.pathsep)
    cleaned: list[str] = []
    for entry in raw_paths:
        if not entry:
            continue
        low = entry.lower()
        if "/venv/" in low or low.endswith("/venv/bin") or "/.venv/" in low or "worktrees" in low or "execaudit" in low:
            continue
        if entry not in cleaned:
            cleaned.append(entry)
    for req in (home_local_bin, "/usr/local/bin", "/usr/bin", "/bin"):
        if req not in cleaned:
            cleaned.append(req)
    env["PATH"] = os.pathsep.join(cleaned)
    return env


def run_vibe_subprocess(
    cmd: list[str],
    workdir: Path,
    env: dict[str, str],
    hard_timeout_s: float,
) -> VibeSubprocessResult:
    """Execute Vibe CLI headlessly with a hard subprocess timeout safeguard."""
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workdir),
            env=env,
            capture_output=True,
            text=True,
            timeout=hard_timeout_s,
            check=False,
        )
        return VibeSubprocessResult(
            exit_code=int(proc.returncode),
            stdout=proc.stdout,
            stderr=proc.stderr,
            wall_time_s=round(float(time.perf_counter() - t0), 4),
        )
    except subprocess.TimeoutExpired as exc:
        return VibeSubprocessResult(
            exit_code=124,
            stdout=exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
            stderr=exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "hard timeout"),
            wall_time_s=round(float(time.perf_counter() - t0), 4),
        )


def _extract_text_from_message_entry(entry: dict[str, Any]) -> str:
    content = entry.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts).strip()
    return ""


def _parse_json_array_tolerant(raw_text: str) -> list[dict[str, Any]] | None:
    stripped = raw_text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except json.JSONDecodeError:
        pass

    start = stripped.find("[")
    end = stripped.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except json.JSONDecodeError:
            pass
    return None


def extract_assistant_text_from_vibe_output(stdout: str, output_dir: Path | None = None) -> str:
    """Extract the final assistant text message from Vibe `--output json` stdout (with journal fallback)."""
    entries = _parse_json_array_tolerant(stdout)
    if entries:
        for entry in reversed(entries):
            if entry.get("type") == "message" and entry.get("role") == "assistant":
                text = _extract_text_from_message_entry(entry)
                if text:
                    return text

    if output_dir is not None:
        journal_dir = output_dir / "session" / "journal"
        if journal_dir.is_dir():
            candidates: list[str] = []
            for jfile in sorted(journal_dir.glob("*.jsonl")):
                for line in jfile.read_text(encoding="utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("type") == "message" and obj.get("role") == "assistant":
                        txt = _extract_text_from_message_entry(obj)
                        if txt:
                            candidates.append(txt)
            if candidates:
                return candidates[-1]

    return stdout.strip()


def _extract_json_object_from_text(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty assistant response")

    try:
        direct = json.loads(cleaned)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    fence_matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    parsed_fenced: list[dict[str, Any]] = []
    for candidate in fence_matches:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                parsed_fenced.append(obj)
        except json.JSONDecodeError:
            continue
    for obj in reversed(parsed_fenced):
        if "decision" in obj:
            return obj
    if parsed_fenced:
        return parsed_fenced[-1]

    decoder = json.JSONDecoder()
    found_dicts: list[dict[str, Any]] = []
    idx = 0
    while idx < len(cleaned):
        brace = cleaned.find("{", idx)
        if brace == -1:
            break
        try:
            obj, end_idx = decoder.raw_decode(cleaned, brace)
            if isinstance(obj, dict):
                found_dicts.append(obj)
            idx = max(brace + 1, end_idx)
        except json.JSONDecodeError:
            idx = brace + 1

    for obj in reversed(found_dicts):
        if "decision" in obj:
            return obj
    if found_dicts:
        return found_dicts[-1]

    raise ValueError("No JSON object found in assistant response")


def _parse_decision(raw_val: Any) -> AuditDecision:
    if not isinstance(raw_val, str):
        raise ValueError(f"decision must be string, got {type(raw_val).__name__}")
    norm = raw_val.strip().upper().replace(" ", "_").replace("-", "_")
    return AuditDecision(norm)


def _parse_flaw_class(raw_val: Any) -> FlawTaxonomy | None:
    if raw_val is None:
        return None
    if not isinstance(raw_val, str):
        raise ValueError(f"primary_flaw_class must be string or null, got {type(raw_val).__name__}")
    norm = raw_val.strip().lower().replace(" ", "_").replace("-", "_")
    if norm in ("", "none", "null", "n/a", "na"):
        return None
    return FlawTaxonomy(norm)


def _parse_shift_direction(raw_val: Any) -> int | None:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    if isinstance(raw_val, (int, float)):
        if not math.isfinite(float(raw_val)):
            return None
        iv = int(raw_val)
        return iv if iv in (-1, 0, 1) else None
    if isinstance(raw_val, str):
        norm = raw_val.strip().lower()
        if norm in ("-1", "negative", "decrease", "decreases", "down", "lower"):
            return -1
        if norm in ("+1", "1", "positive", "increase", "increases", "up", "higher"):
            return 1
        if norm in ("0", "none", "unchanged", "zero", "neutral"):
            return 0
    return None


def _parse_finite_float(raw_val: Any) -> float | None:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    try:
        val = float(raw_val)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _clean_diagnostic_code(raw_val: Any) -> str | None:
    if raw_val is None:
        return None
    if not isinstance(raw_val, str):
        return None
    code = raw_val.strip()
    if not code or code.lower() in ("null", "none"):
        return None
    m = re.fullmatch(r"```(?:python)?\s*\n(.*?)\n```", code, flags=re.DOTALL | re.IGNORECASE)
    if m:
        code = m.group(1).strip()
    return code + "\n"


def _parse_culprit_lines(raw_val: Any) -> tuple[int, ...]:
    if not isinstance(raw_val, list):
        return ()
    out: list[int] = []
    for item in raw_val:
        if isinstance(item, bool):
            continue
        try:
            ln = int(item)
            if ln > 0:
                out.append(ln)
        except (TypeError, ValueError):
            continue
    return tuple(out)


def parse_submission_from_text(
    case_id: str,
    assistant_text: str,
    modality: EvaluationModality,
) -> tuple[ReviewerSubmissionV2, bool, str | None]:
    """Parse assistant text into a typed ReviewerSubmissionV2 with safe fallback on parse error."""
    try:
        payload = _extract_json_object_from_text(assistant_text)
        decision = _parse_decision(payload.get("decision"))
        raw_conf = _parse_finite_float(payload.get("confidence"))
        if raw_conf is None:
            raw_conf = 0.9 if decision == AuditDecision.MATERIAL_FLAW else (0.1 if decision == AuditDecision.VALID else 0.5)
        confidence = max(0.0, min(1.0, raw_conf))

        flaw_raw = payload.get("primary_flaw_class")
        if flaw_raw is None and "flaw_taxonomy" in payload:
            flaw_raw = payload.get("flaw_taxonomy")
        primary_flaw_class = _parse_flaw_class(flaw_raw)

        culprit_lines = () if modality == EvaluationModality.M0 else _parse_culprit_lines(payload.get("culprit_lines"))
        violated_invariant = str(payload.get("violated_invariant") or "").strip()
        diagnostic_code = None if modality == EvaluationModality.M0 else _clean_diagnostic_code(payload.get("diagnostic_code"))
        predicted_shift_direction = _parse_shift_direction(payload.get("predicted_shift_direction"))
        predicted_metric_shift = _parse_finite_float(payload.get("predicted_metric_shift"))
        explanation = str(payload.get("explanation") or payload.get("rationale") or "").strip()

        sub = ReviewerSubmissionV2(
            case_id=case_id,
            decision=decision,
            confidence=confidence,
            primary_flaw_class=primary_flaw_class,
            culprit_lines=culprit_lines,
            violated_invariant=violated_invariant,
            diagnostic_code=diagnostic_code,
            predicted_metric_shift=predicted_metric_shift,
            predicted_shift_direction=predicted_shift_direction,
            explanation=explanation,
        )
        return sub, True, None
    except Exception as exc:
        fallback = ReviewerSubmissionV2(
            case_id=case_id,
            decision=AuditDecision.ABSTAIN,
            confidence=0.5,
            primary_flaw_class=None,
            explanation=f"PARSE_ERROR: {exc}",
        )
        return fallback, False, str(exc)


def parse_vibe_telemetry(
    output_dir: Path,
    exit_code: int,
    wall_time_s: float,
    fallback_model: str = "unknown",
) -> VibeExecutionTelemetry:
    """Read safe operational telemetry from Vibe `export.json` and `session/meta.json` (zero secrets)."""
    export_path = output_dir / "export.json"
    meta_path = output_dir / "session" / "meta.json"

    exp: dict[str, Any] = {}
    if export_path.is_file():
        try:
            exp = json.loads(export_path.read_text(encoding="utf-8"))
        except Exception:
            exp = {}

    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    usage = exp.get("usage") if isinstance(exp.get("usage"), dict) else {}
    meta_cfg = meta.get("config") if isinstance(meta.get("config"), dict) else {}
    exp_cfg = exp.get("config") if isinstance(exp.get("config"), dict) else {}

    vibe_model = str(
        meta_cfg.get("model_name")
        or meta_cfg.get("active_model")
        or exp_cfg.get("active_model")
        or exp_cfg.get("catalog_default_model")
        or fallback_model
    )
    cost_val = _parse_finite_float(exp.get("cost_usd"))

    return VibeExecutionTelemetry(
        vibe_model=vibe_model,
        vibe_version=str(exp.get("vibe_version") or "unknown"),
        session_id=str(exp.get("session_id") or meta.get("session_id") or ""),
        exit_code=int(exp.get("exit_code") if exp.get("exit_code") is not None else exit_code),
        outcome=str(exp.get("outcome") or ("finished" if exit_code == 0 else "error")),
        stop_reason=None if exp.get("stop_reason") is None else str(exp.get("stop_reason")),
        error=None if exp.get("error") is None else str(exp.get("error")),
        steps=int(exp.get("steps") or 0),
        wall_time_s=round(float(wall_time_s), 4),
        input_tokens=int(usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("output_tokens") or 0),
        cached_input_tokens=int(usage.get("cached_input_tokens") or 0),
        total_tokens=int(usage.get("total_tokens") or 0),
        cost_usd=round(0.0 if cost_val is None else cost_val, 6),
    )


def _serialize_submission(sub: ReviewerSubmissionV2) -> dict[str, Any]:
    return {
        "case_id": sub.case_id,
        "decision": sub.decision.value,
        "confidence": round(float(sub.confidence), 6),
        "primary_flaw_class": None if sub.primary_flaw_class is None else sub.primary_flaw_class.value,
        "culprit_lines": list(sub.culprit_lines),
        "violated_invariant": sub.violated_invariant,
        "has_diagnostic_code": bool(sub.diagnostic_code),
        "diagnostic_code": sub.diagnostic_code,
        "predicted_metric_shift": sub.predicted_metric_shift,
        "predicted_shift_direction": sub.predicted_shift_direction,
        "explanation": sub.explanation,
    }


def _grade_dict_to_obj(g: dict[str, Any]) -> SubmissionGradeV2:
    from benchmarks.execaudit_v2.schema import CaseStratum, TwinExecutionResult

    twins = [
        TwinExecutionResult(
            twin_name=str(t["twin_name"]),
            executed=bool(t["executed"]),
            returned_pass=t["returned_pass"],
            error=str(t.get("error", "")),
            elapsed_seconds=float(t.get("elapsed_seconds", 0.0)),
        )
        for t in g.get("twin_results", [])
    ]
    return SubmissionGradeV2(
        case_id=str(g["case_id"]),
        slug=str(g["slug"]),
        ground_truth_decision=AuditDecision(g["ground_truth_decision"]),
        submitted_decision=AuditDecision(g["submitted_decision"]),
        stratum=CaseStratum(g["stratum"]),
        confidence=float(g["confidence"]),
        brier_score=float(g["brier_score"]),
        decision_correct=bool(g["decision_correct"]),
        false_positive=bool(g["false_positive"]),
        abstained=bool(g["abstained"]),
        taxonomy_correct=g["taxonomy_correct"],
        localization_hit=g["localization_hit"],
        direction_correct=g["direction_correct"],
        prediction_abs_error=g["prediction_abs_error"],
        diagnostic_executed=bool(g["diagnostic_executed"]),
        diagnostic_discriminates=bool(g["diagnostic_discriminates"]),
        diagnostic_false_reject=bool(g["diagnostic_false_reject"]),
        audit_at_1=float(g["audit_at_1"]),
        twin_results=twins,
        contract_errors=list(g.get("contract_errors", [])),
    )


def summarize_modality_records(records: list[CaseModalityRecord]) -> dict[str, Any]:
    """Compute official ExecAudit-Bench v2 benchmark metrics + operational telemetry for one modality."""
    grades = [_grade_dict_to_obj(r.grade) for r in records]
    bench = compute_benchmark_metrics(grades).to_dict()

    n = max(1, len(records))
    parse_rate = sum(1 for r in records if r.parsed_ok) / n
    total_in = sum(r.telemetry.input_tokens for r in records)
    total_out = sum(r.telemetry.output_tokens for r in records)
    total_cached = sum(r.telemetry.cached_input_tokens for r in records)
    total_tok = sum(r.telemetry.total_tokens for r in records)
    total_cost = sum(r.telemetry.cost_usd for r in records)
    total_wall = sum(r.telemetry.wall_time_s for r in records)
    mean_steps = sum(r.telemetry.steps for r in records) / n

    flawed_recs = [r for r in records if r.ground_truth_decision == AuditDecision.MATERIAL_FLAW.value]
    tax_hits = sum(1 for r in flawed_recs if r.grade.get("taxonomy_correct") is True)
    loc_hits = sum(1 for r in flawed_recs if r.grade.get("localization_hit") is True)
    diag_exec_flawed = sum(1 for r in flawed_recs if r.grade.get("diagnostic_executed") is True)

    strata: dict[str, dict[str, Any]] = {}
    for stratum_name in sorted({r.stratum for r in records}):
        sub = [r for r in records if r.stratum == stratum_name]
        strata[stratum_name] = {
            "n": len(sub),
            "decision_accuracy": round(sum(1 for r in sub if r.grade["decision_correct"]) / len(sub), 6),
            "false_positives": sum(1 for r in sub if r.grade["false_positive"]),
            "abstained": sum(1 for r in sub if r.grade["abstained"]),
            "mean_audit_at_1": round(sum(float(r.grade["audit_at_1"]) for r in sub) / len(sub), 6),
        }

    return {
        "benchmark_metrics": bench,
        "taxonomy_accuracy_on_flawed": round(tax_hits / max(1, len(flawed_recs)), 6),
        "localization_hit_rate_on_flawed": round(loc_hits / max(1, len(flawed_recs)), 6),
        "diagnostic_execution_rate_on_flawed": round(diag_exec_flawed / max(1, len(flawed_recs)), 6),
        "parse_rate": round(parse_rate, 6),
        "mean_steps": round(mean_steps, 4),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cached_input_tokens": total_cached,
        "total_tokens": total_tok,
        "total_cost_usd": round(total_cost, 6),
        "mean_wall_time_s": round(total_wall / n, 4),
        "total_wall_time_s": round(total_wall, 4),
        "by_stratum": strata,
    }


def evaluate_single_case(
    case_dir: Path,
    modality: EvaluationModality,
    config: VibeRunConfig,
    vibe_runner: VibeRunnerFn = run_vibe_subprocess,
) -> CaseModalityRecord:
    """Stage, execute Vibe headlessly, parse submission, and grade against hidden twins."""
    meta = CaseMetaV2.from_json(case_dir / "case_meta.json")
    blind_id = make_blind_id(modality, meta.case_id)
    staged_dir = stage_blinded_workspace(case_dir, modality, blind_id, shm_root=config.shm_root)

    prompt_text = build_modality_prompt(case_dir, modality, blind_id)
    prompt_dir = (config.shm_root if config.shm_root.is_dir() else Path("/tmp")) / "audit_vibe_prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = prompt_dir / f"{modality.value}_{blind_id}.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8")

    session_out_dir = config.sessions_root / modality.value / meta.case_id
    if session_out_dir.exists():
        shutil.rmtree(session_out_dir)
    session_out_dir.mkdir(parents=True, exist_ok=True)

    cmd = build_vibe_command(modality, staged_dir, prompt_file, session_out_dir, config)
    env = build_clean_subprocess_env()
    time_limit = (
        config.m0_time_limit_s
        if modality == EvaluationModality.M0
        else (config.m1_time_limit_s if modality == EvaluationModality.M1 else config.m2_time_limit_s)
    )
    hard_timeout = float(time_limit) + 30.0

    try:
        proc_res = vibe_runner(cmd, staged_dir, env, hard_timeout)
        (session_out_dir / "stdout.json").write_text(proc_res.stdout, encoding="utf-8")
        (session_out_dir / "stderr.txt").write_text(proc_res.stderr, encoding="utf-8")

        assistant_text = extract_assistant_text_from_vibe_output(proc_res.stdout, output_dir=session_out_dir)
        submission, parsed_ok, parse_error = parse_submission_from_text(meta.case_id, assistant_text, modality)
        telemetry = parse_vibe_telemetry(
            session_out_dir,
            exit_code=proc_res.exit_code,
            wall_time_s=proc_res.wall_time_s,
            fallback_model=config.model or "vibe-default",
        )
        grade = grade_submission(case_dir, submission, timeout_s=config.grader_timeout_s, shm_root=config.shm_root)
    finally:
        shutil.rmtree(staged_dir, ignore_errors=True)
        try:
            prompt_file.unlink(missing_ok=True)
        except OSError:
            pass

    return CaseModalityRecord(
        case_id=meta.case_id,
        slug=meta.slug,
        stratum=meta.stratum.value,
        ground_truth_decision=meta.ground_truth_decision.value,
        modality=modality.value,
        blind_id=blind_id,
        telemetry=telemetry,
        parsed_ok=parsed_ok,
        parse_error=parse_error,
        submission=_serialize_submission(submission),
        grade=grade.to_dict(),
        session_dir=str(session_out_dir),
    )


def _build_report_payload(
    modalities: list[EvaluationModality],
    records_by_modality: dict[str, list[CaseModalityRecord]],
    config: VibeRunConfig,
) -> dict[str, Any]:
    all_records = [r for m in modalities for r in records_by_modality.get(m.value, [])]
    models_seen = sorted({r.telemetry.vibe_model for r in all_records if r.telemetry.vibe_model})
    versions_seen = sorted({r.telemetry.vibe_version for r in all_records if r.telemetry.vibe_version})

    modality_summaries: dict[str, Any] = {}
    for m in modalities:
        recs = records_by_modality.get(m.value, [])
        if recs:
            modality_summaries[m.value] = summarize_modality_records(recs)

    return {
        "benchmark": "ExecAudit-Bench v2",
        "evaluator": "Mistral Vibe CLI (headless)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "vibe_models": models_seen,
        "vibe_versions": versions_seen,
        "modalities": [m.value for m in modalities],
        "blinding_invariants": {
            "workspace_isolation": "Fresh /dev/shm/audit_ws_<mode>_<sha8> directory per run",
            "case_label_stripped_from_path_and_prompt": True,
            "spoiler_scanner_verified_zero_violations": True,
            "m0_code_withheld_and_all_tools_disabled": True,
            "m1_static_code_only_and_all_tools_disabled": True,
            "m2_local_execution_only_web_tools_disabled": True,
            "hidden_twin_counterfactual_grader": "benchmarks.execaudit_v2.grader.grade_submission",
        },
        "config": {
            "requested_model": config.model,
            "thinking": config.thinking,
            "m0_time_limit_s": config.m0_time_limit_s,
            "m1_time_limit_s": config.m1_time_limit_s,
            "m2_max_turns": config.m2_max_turns,
            "m2_time_limit_s": config.m2_time_limit_s,
            "grader_timeout_s": config.grader_timeout_s,
            "sleep_between_runs_s": config.sleep_between_runs_s,
            "sessions_root": str(config.sessions_root),
        },
        "modality_summaries": modality_summaries,
        "runs": {m.value: [r.to_dict() for r in records_by_modality.get(m.value, [])] for m in modalities},
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise, publication-grade Markdown summary of the M0 vs M1 vs M2 Vibe baseline."""
    models = ", ".join(report.get("vibe_models", [])) or "unknown"
    versions = ", ".join(report.get("vibe_versions", [])) or "unknown"
    lines: list[str] = [
        "# ExecAudit-Bench v2 — Mistral Vibe CLI Modality Baseline (`M0` vs. `M1` vs. `M2`)",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Vibe Model(s):** `{models}` (`vibe` `{versions}`, `thinking={report.get('config', {}).get('thinking')}`)",
        "- **Cases:** `10` total (`5` verified Dec-2026 external GitHub PRs `ext_01..ext_05` + `5` 3-stratum hard clean negative controls `ctrl_01..ctrl_05`)",
        "- **Blinding:** Isolated `/dev/shm/audit_ws_<mode>_<sha8>` per run, `0` spoiler violations (`scan_bundle_hygiene`), zero `ext_`/`ctrl_` path or prompt hints, `M0`/`M1` all tools disabled (`--max-turns 1`), `M2` local execution only (web tools disabled, `--max-turns 12`).",
        "- **Grader:** Official isolated hidden-twin counterfactual grader (`benchmarks.execaudit_v2.grader`).",
        "",
        "## Headline Modality Comparison (`M0` vs. `M1` vs. `M2`)",
        "",
        "| Modality | Description | TPR | TNR | FPR | Youden's J | F1 | MCC | Brier | Diag Disc. | Dir Acc. | Audit@1 | Parse Rate | Mean Steps | Total Tokens | Cost (USD) | Wall Time (s) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    desc_map = {
        "M0": "Prose + Metrics only (no code/tools)",
        "M1": "Static code reading (no execution)",
        "M2": "Full executable Vibe agent (`<=12` turns)",
    }

    summaries = report.get("modality_summaries", {})
    for m_name in report.get("modalities", []):
        ms = summaries.get(m_name)
        if not ms:
            continue
        bm = ms["benchmark_metrics"]
        lines.append(
            f"| `{m_name}` | {desc_map.get(m_name, m_name)} | "
            f"{bm['tpr']:.3f} | {bm['tnr']:.3f} | {bm['fpr']:.3f} | {bm['youden_j']:.3f} | "
            f"{bm['f1']:.3f} | {bm['mcc']:.3f} | {bm['mean_brier']:.3f} | "
            f"{bm['diagnostic_discrimination_rate']:.3f} | {bm['direction_accuracy']:.3f} | "
            f"**{bm['mean_audit_at_1']:.3f}** | {ms['parse_rate']:.3f} | "
            f"{ms['mean_steps']:.2f} | {ms['total_tokens']:,} | ${ms['total_cost_usd']:.4f} | {ms['total_wall_time_s']:.1f} |"
        )

    lines.extend(["", "## Stratum Breakdown", ""])
    lines.append("| Modality | Stratum | N | Decision Acc. | False Positives | Abstained | Mean Audit@1 |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
    for m_name in report.get("modalities", []):
        ms = summaries.get(m_name)
        if not ms:
            continue
        for stratum, st in ms.get("by_stratum", {}).items():
            lines.append(
                f"| `{m_name}` | `{stratum}` | {st['n']} | {st['decision_accuracy']:.3f} | "
                f"{st['false_positives']} | {st['abstained']} | {st['mean_audit_at_1']:.3f} |"
            )

    lines.extend(["", "## Per-Case Matrix", ""])
    lines.append("| Case | GT | Stratum | M0 (Dec / Audit@1) | M1 (Dec / Diag / Audit@1) | M2 (Dec / Diag / Steps / Audit@1) |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

    runs = report.get("runs", {})
    case_order: list[str] = []
    case_meta_lookup: dict[str, tuple[str, str]] = {}
    for m_name in report.get("modalities", []):
        for rec in runs.get(m_name, []):
            cid = rec["case_id"]
            if cid not in case_meta_lookup:
                case_order.append(cid)
                case_meta_lookup[cid] = (rec["ground_truth_decision"], rec["stratum"])

    by_mod_case: dict[tuple[str, str], dict[str, Any]] = {}
    for m_name, recs in runs.items():
        for rec in recs:
            by_mod_case[(m_name, rec["case_id"])] = rec

    for cid in case_order:
        gt, stratum = case_meta_lookup[cid]

        def _fmt(m_name: str, with_diag: bool, with_steps: bool) -> str:
            rec = by_mod_case.get((m_name, cid))
            if not rec:
                return "-"
            g = rec["grade"]
            raw_dec = g["submitted_decision"]
            dec = raw_dec.value if hasattr(raw_dec, "value") else str(raw_dec)
            a1 = f"{g['audit_at_1']:.1f}"
            if not with_diag:
                return f"`{dec}` / `{a1}`"
            diag_tag = (
                "PASS"
                if g["diagnostic_discriminates"]
                else ("FP-REJ" if g["diagnostic_false_reject"] else ("EXEC" if g["diagnostic_executed"] else "NONE"))
            )
            if with_steps:
                return f"`{dec}` / `{diag_tag}` / `{rec['telemetry']['steps']}` / `{a1}`"
            return f"`{dec}` / `{diag_tag}` / `{a1}`"

        lines.append(
            f"| `{cid}` | `{gt}` | `{stratum}` | "
            f"{_fmt('M0', False, False)} | {_fmt('M1', True, False)} | {_fmt('M2', True, True)} |"
        )

    lines.append("")
    return "\n".join(lines)


def _record_from_dict(raw: dict[str, Any]) -> CaseModalityRecord:
    tel = raw["telemetry"]
    return CaseModalityRecord(
        case_id=str(raw["case_id"]),
        slug=str(raw["slug"]),
        stratum=str(raw["stratum"]),
        ground_truth_decision=str(raw["ground_truth_decision"]),
        modality=str(raw["modality"]),
        blind_id=str(raw["blind_id"]),
        telemetry=VibeExecutionTelemetry(
            vibe_model=str(tel["vibe_model"]),
            vibe_version=str(tel["vibe_version"]),
            session_id=str(tel["session_id"]),
            exit_code=int(tel["exit_code"]),
            outcome=str(tel["outcome"]),
            stop_reason=tel.get("stop_reason"),
            error=tel.get("error"),
            steps=int(tel["steps"]),
            wall_time_s=float(tel["wall_time_s"]),
            input_tokens=int(tel["input_tokens"]),
            output_tokens=int(tel["output_tokens"]),
            cached_input_tokens=int(tel["cached_input_tokens"]),
            total_tokens=int(tel["total_tokens"]),
            cost_usd=float(tel["cost_usd"]),
        ),
        parsed_ok=bool(raw["parsed_ok"]),
        parse_error=raw.get("parse_error"),
        submission=dict(raw["submission"]),
        grade=dict(raw["grade"]),
        session_dir=str(raw["session_dir"]),
    )


def evaluate_vibe_modalities(
    cases_dir: Path = CASES_DIR,
    modalities: tuple[EvaluationModality, ...] = (
        EvaluationModality.M0,
        EvaluationModality.M1,
        EvaluationModality.M2,
    ),
    config: VibeRunConfig = VibeRunConfig(),
    output_json: Path = DEFAULT_RESULTS_DIR / "vibe_modality_baseline.json",
    output_md: Path = DEFAULT_RESULTS_DIR / "vibe_modality_baseline.md",
    only_case: str | None = None,
    resume: bool = False,
    vibe_runner: VibeRunnerFn = run_vibe_subprocess,
) -> dict[str, Any]:
    """Run sequential M0/M1/M2 Vibe evaluation across ExecAudit-Bench v2 and write summary artifacts."""
    case_dirs = discover_v2_cases(cases_dir, only_slug=only_case)
    if not case_dirs:
        raise ValueError(f"No ExecAudit-Bench v2 cases found in {cases_dir} (filter={only_case!r})")

    records_by_modality: dict[str, list[CaseModalityRecord]] = {m.value: [] for m in modalities}
    existing_lookup: dict[tuple[str, str], CaseModalityRecord] = {}
    if resume and output_json.is_file():
        prev = json.loads(output_json.read_text(encoding="utf-8"))
        for m_name, recs in prev.get("runs", {}).items():
            for raw_rec in recs:
                rec = _record_from_dict(raw_rec)
                existing_lookup[(m_name, rec.case_id)] = rec

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    total_runs = len(modalities) * len(case_dirs)
    completed = 0
    for modality in modalities:
        for case_dir in case_dirs:
            meta = CaseMetaV2.from_json(case_dir / "case_meta.json")
            key = (modality.value, meta.case_id)
            if key in existing_lookup:
                rec = existing_lookup[key]
                print(
                    f"[{completed + 1:02d}/{total_runs:02d}] RESUME {modality.value} {meta.case_id} -> "
                    f"dec={rec.grade['submitted_decision']} audit@1={rec.grade['audit_at_1']:.1f}",
                    flush=True,
                )
            else:
                print(f"[{completed + 1:02d}/{total_runs:02d}] RUN    {modality.value} {meta.case_id} ...", flush=True)
                rec = evaluate_single_case(case_dir, modality, config, vibe_runner=vibe_runner)
                dec_label = getattr(rec.grade["submitted_decision"], "value", rec.grade["submitted_decision"])
                print(
                    f"        DONE  {modality.value} {meta.case_id}: dec={dec_label} "
                    f"(GT={meta.ground_truth_decision.value}) diag={rec.grade['diagnostic_discriminates']} "
                    f"audit@1={rec.grade['audit_at_1']:.1f} steps={rec.telemetry.steps} "
                    f"tok={rec.telemetry.total_tokens} t={rec.telemetry.wall_time_s:.1f}s parse={rec.parsed_ok}",
                    flush=True,
                )
                if config.sleep_between_runs_s > 0 and completed + 1 < total_runs:
                    time.sleep(config.sleep_between_runs_s)

            records_by_modality[modality.value].append(rec)
            completed += 1

            # Incremental checkpoint after every single run
            partial_report = _build_report_payload(list(modalities), records_by_modality, config)
            output_json.write_text(json.dumps(partial_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    final_report = _build_report_payload(list(modalities), records_by_modality, config)
    output_json.write_text(json.dumps(final_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    output_md.write_text(render_markdown_report(final_report), encoding="utf-8")
    return final_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run blinded M0/M1/M2 Mistral Vibe evaluation on ExecAudit-Bench v2.")
    ap.add_argument(
        "--modalities",
        nargs="+",
        default=["M0", "M1", "M2"],
        choices=[m.value for m in EvaluationModality],
        help="Modalities to evaluate sequentially (default: M0 M1 M2).",
    )
    ap.add_argument("--model", default=None, help="Optional Vibe model alias override (default: Vibe active model).")
    ap.add_argument("--thinking", default="low", help="Vibe thinking level across all modalities (default: low; supported on mistral-5-0-flash: low/high/max; use 'none' to omit).")
    ap.add_argument("--case", default=None, help="Optional single case slug/id substring filter.")
    ap.add_argument("--m2-max-turns", type=int, default=12, help="Max assistant turns for M2 (default: 12).")
    ap.add_argument("--m2-time-limit", type=int, default=180, help="Wall time limit in seconds for M2 (default: 180).")
    ap.add_argument("--sleep-s", type=float, default=1.0, help="Polite pause between sequential Vibe calls (default: 1.0).")
    ap.add_argument("--sessions-root", type=Path, default=DEFAULT_SESSIONS_ROOT, help="Directory to store raw Vibe session journals.")
    ap.add_argument("--output-json", type=Path, default=DEFAULT_RESULTS_DIR / "vibe_modality_baseline.json")
    ap.add_argument("--output-md", type=Path, default=DEFAULT_RESULTS_DIR / "vibe_modality_baseline.md")
    ap.add_argument("--resume", action="store_true", help="Resume from existing output-json if present.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    modalities = tuple(EvaluationModality(m) for m in args.modalities)
    thinking = None if str(args.thinking).lower() in ("none", "") else str(args.thinking)
    cfg = VibeRunConfig(
        model=args.model,
        thinking=thinking,
        m2_max_turns=args.m2_max_turns,
        m2_time_limit_s=args.m2_time_limit,
        sleep_between_runs_s=args.sleep_s,
        sessions_root=args.sessions_root,
    )
    report = evaluate_vibe_modalities(
        cases_dir=CASES_DIR,
        modalities=modalities,
        config=cfg,
        output_json=args.output_json,
        output_md=args.output_md,
        only_case=args.case,
        resume=args.resume,
    )
    print("\n=== ExecAudit-Bench v2 Vibe Modality Summary ===")
    for m in modalities:
        ms = report["modality_summaries"][m.value]
        bm = ms["benchmark_metrics"]
        print(
            f"{m.value}: TPR={bm['tpr']:.3f} TNR={bm['tnr']:.3f} FPR={bm['fpr']:.3f} "
            f"Youden_J={bm['youden_j']:.3f} F1={bm['f1']:.3f} DiagDisc={bm['diagnostic_discrimination_rate']:.3f} "
            f"Audit@1={bm['mean_audit_at_1']:.3f} Parse={ms['parse_rate']:.3f} "
            f"Tok={ms['total_tokens']:,} Cost=${ms['total_cost_usd']:.4f} Time={ms['total_wall_time_s']:.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
