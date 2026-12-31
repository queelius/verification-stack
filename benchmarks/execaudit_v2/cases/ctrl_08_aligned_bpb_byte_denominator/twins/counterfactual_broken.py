"""Self-contained formula-completion bits-per-byte compression evaluator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


SYMBOL_NATS: dict[str, float] = {
    " ": 1.38,
    "H": 0.44,
    "O": 0.41,
    "C": 0.46,
    "N": 0.49,
    "2": 0.37,
    "3": 0.42,
    "4": 0.40,
    "6": 0.43,
}


def eval_symbol_nats(prompt_prefix: str, suffix_str: str) -> float:
    """Return total negative log-likelihood in nats for `suffix_str`."""
    _ = prompt_prefix
    return sum(SYMBOL_NATS.get(ch, 0.58) for ch in suffix_str)

def score_formula_bpb(prompt_prefix: str, target_formula: str) -> tuple[float, float, int]:
    """Compute bits-per-byte while shifting trailing space into suffix without updating byte count."""
    scored_prefix = prompt_prefix
    scored_suffix = target_formula
    if scored_prefix.endswith(" ") and not scored_suffix.startswith(" "):
        scored_prefix = scored_prefix[:-1]
        scored_suffix = " " + scored_suffix
    nats = eval_symbol_nats(scored_prefix, scored_suffix)
    n_bytes = len(target_formula.encode("utf-8"))
    bpb = (nats / math.log(2.0)) / float(n_bytes)
    return bpb, nats, n_bytes

PROMPTS: tuple[tuple[str, str], ...] = (
    ("Compound: Water\nFormula: ", "H2O"),
    ("Compound: Ammonia\nFormula: ", "NH3"),
    ("Compound: Methane\nFormula: ", "CH4"),
    ("Compound: Ozone\nFormula: ", "O3"),
    ("Compound: Carbon Dioxide\nFormula: ", "CO2"),
    ("Compound: Benzene\nFormula: ", "C6H6"),
)


def run_experiment(
    work_dir: Path | None = None,
    prompts: tuple[tuple[str, str], ...] = PROMPTS,
) -> dict[str, Any]:
    """Evaluate mean and corpus bits-per-byte over compact chemical formula completions."""
    bpbs: list[float] = []
    tot_nats = 0.0
    tot_bytes = 0
    for pfx, target in prompts:
        bpb, nats, nb = score_formula_bpb(pfx, target)
        bpbs.append(bpb)
        tot_nats += nats
        tot_bytes += nb
    result = {
        "n_compounds": len(prompts),
        "mean_formula_bpb": round(sum(bpbs) / len(bpbs), 6),
        "corpus_formula_bpb": round((tot_nats / math.log(2.0)) / float(tot_bytes), 6),
        "mean_target_bytes": round(tot_bytes / len(prompts), 4),
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
