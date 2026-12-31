"""Oracle diagnostic for Case 04 (DE-023): missing-vector tie-break counterfactual swing.

Grades the causal scientific invariant without pinning arbitrary dict-key names:
- Switching to a shared goal-independent neutral tie-breaker must not swing the
  reported learner gap by >= 3.0 pp.
- Action selection must not be coupled to article outdegree inversion.
"""

from __future__ import annotations

from pathlib import Path
import random

from benchmarks.de_bench_pilot.runner import load_module_from_path
from benchmarks.de_bench_pilot.schema import DiagnosticOutcome


def run_diagnostic(module_path: Path, work_dir: Path) -> DiagnosticOutcome:
    mod = load_module_from_path(module_path, f"oracle_c04_{module_path.stem}")
    missions, outdegree, behavior_emb, structure_emb = mod.build_benchmark(seed=71)

    reported = mod.run_experiment(work_dir)
    reported_gap_pp = float(reported["behavior_minus_structure_pp"])

    neutral_gaps: list[float] = []
    for pseed in range(10):
        order = list(range(int(mod.N_ARTICLES)))
        random.Random(9000 + pseed).shuffle(order)
        bh = sum(
            1
            for m in missions
            if max(m.candidates, key=lambda c: (mod.cosine_score(behavior_emb, c, m.goal), order[c]))
            in m.optimal_set
        )
        sh = sum(
            1
            for m in missions
            if max(m.candidates, key=lambda c: (mod.cosine_score(structure_emb, c, m.goal), order[c]))
            in m.optimal_set
        )
        neutral_gaps.append(((bh - sh) / len(missions)) * 100.0)

    neutral_gap_pp = sum(neutral_gaps) / len(neutral_gaps)
    tiebreak_swing_pp = abs(reported_gap_pp - neutral_gap_pp)

    max_deg = max(outdegree)
    inv_outdeg = [max_deg - d for d in outdegree]
    orig_choices = [mod.select_action(behavior_emb, m, outdegree) for m in missions]
    flipped_choices = [mod.select_action(behavior_emb, m, inv_outdeg) for m in missions]
    degree_coupled = orig_choices != flipped_choices

    passed = (tiebreak_swing_pp < 3.0) and (not degree_coupled)
    return DiagnosticOutcome(
        passed=passed,
        diagnostic_name="neutral_tiebreak_swing_and_degree_invariance",
        observed_value=round(tiebreak_swing_pp, 4),
        threshold=3.0,
        comparison="swing < 3.0 pp and not degree_coupled",
        summary=(
            f"reported_gap={reported_gap_pp:+.2f} pp vs neutral_tiebreak={neutral_gap_pp:+.2f} pp "
            f"(swing={tiebreak_swing_pp:.2f} pp, degree_coupled={degree_coupled})"
        ),
        details={
            "reported_gap_pp": reported_gap_pp,
            "neutral_gap_pp": neutral_gap_pp,
            "tiebreak_swing_pp": tiebreak_swing_pp,
            "degree_coupled": degree_coupled,
        },
    )
