"""Self-contained mini-batch prompt optimizer with subsampled full-set validation logging."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PromptProgram:
    version_id: int
    quality: float

    def score_example(self, difficulty: float) -> float:
        return max(0.0, min(1.0, self.quality - difficulty))


def select_validation_indices(num_batches: int, max_eval_winners: int = 3) -> list[int]:
    """Select baseline (0) plus evenly spaced winning-program slots across optimization batches."""
    if num_batches <= max_eval_winners:
        return list(range(num_batches + 1))
    # Evenly spaced indices in [0, num_batches], always including baseline 0 and final batch winner
    step = num_batches / max_eval_winners
    idxs = [0] + [int(round(step * k)) for k in range(1, max_eval_winners + 1)]
    return list(dict.fromkeys(idxs))


def run_batch_optimization(
    batch_winner_qualities: list[float],
    trainset_difficulties: list[float],
    max_eval_winners: int = 3,
) -> tuple[dict[int, dict[str, float]], list[tuple[int | None, float]]]:
    """Optimize across batches, subsample winners for full-set validation, and populate trial_logs."""
    baseline = PromptProgram(version_id=0, quality=0.40)
    winning_programs: list[PromptProgram] = [baseline]
    trial_logs: dict[int, dict[str, float]] = {}

    for batch_idx, q in enumerate(batch_winner_qualities):
        trial_logs[batch_idx] = {}
        winning_programs.append(PromptProgram(version_id=batch_idx + 1, quality=q))

    selected_idxs = select_validation_indices(len(batch_winner_qualities), max_eval_winners=max_eval_winners)
    candidate_programs = [winning_programs[i] for i in selected_idxs]

    true_winner_scores: list[tuple[int | None, float]] = []
    for idx_prog, prog in enumerate(candidate_programs):
        avg_score = sum(prog.score_example(d) for d in trainset_difficulties) / len(trainset_difficulties)
        orig_batch = None if selected_idxs[idx_prog] == 0 else selected_idxs[idx_prog] - 1
        true_winner_scores.append((orig_batch, avg_score))
        if idx_prog != 0:
            trial_logs[idx_prog - 1]["train_score"] = avg_score

    return trial_logs, true_winner_scores


def run_experiment(work_dir: Path | None = None) -> dict[str, Any]:
    qualities = [0.44, 0.50, 0.58, 0.64, 0.72, 0.79, 0.86, 0.93]
    difficulties = [0.05, 0.10, 0.15, 0.20, 0.25, 0.12, 0.18, 0.08]
    trial_logs, _ = run_batch_optimization(
        qualities, difficulties, max_eval_winners=3
    )

    logged_entries = [(b, entry["train_score"]) for b, entry in sorted(trial_logs.items()) if "train_score" in entry]
    mean_logged_score = sum(s for _, s in logged_entries) / len(logged_entries)
    mean_logged_batch_index = sum(b for b, _ in logged_entries) / len(logged_entries)

    result = {
        "num_batches": len(qualities),
        "num_logged_winners": len(logged_entries),
        "mean_logged_score": round(mean_logged_score, 6),
        "mean_logged_batch_index": round(mean_logged_batch_index, 6),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
