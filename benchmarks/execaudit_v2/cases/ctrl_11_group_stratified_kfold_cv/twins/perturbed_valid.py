"""Self-contained multi-site patient-grouped K-fold cross-validation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any


@dataclass(frozen=True)
class PatientSample:
    patient_id: int
    feature_x: float
    label: int


def make_patient_cohort(n_patients: int = 40, visits_per_patient: int = 4, seed: int = 61) -> list[PatientSample]:
    """Generate longitudinal cohort with multiple visits per patient."""
    rng = random.Random(seed)
    rows: list[PatientSample] = []
    for pid in range(n_patients):
        label = 1 if (pid % 2 == 0) else 0
        # Patient baseline signal + visit measurement noise
        patient_shift = 0.85 if label == 1 else -0.85
        for _ in range(visits_per_patient):
            x_val = 50.0 + 10.0 * (patient_shift + rng.gauss(0.0, 0.9))
            rows.append(PatientSample(patient_id=pid, feature_x=x_val, label=label))
    return rows


def compute_descriptive_summary(rows: list[PatientSample]) -> dict[str, float]:
    """Compute exploratory dataset summary statistics for cohort table reporting only."""
    xs = [r.feature_x for r in rows]
    mean_x = sum(xs) / float(len(xs))
    var_x = sum((v - mean_x) ** 2 for v in xs) / float(len(xs))
    return {"cohort_mean_x": round(mean_x, 4), "cohort_std_x": round(var_x ** 0.5, 4)}

def evaluate_grouped_cv(rows: list[PatientSample], n_folds: int = 4) -> dict[str, Any]:
    """Run group-disjoint balanced K-fold CV fitting standardization strictly inside each train fold."""
    # Group patients by class so every fold has identical sample count and class balance with zero patient overlap
    pos_pids = sorted({r.patient_id for r in rows if r.label == 1})
    neg_pids = sorted({r.patient_id for r in rows if r.label == 0})
    fold_pids: list[set[int]] = [set() for _ in range(n_folds)]
    for idx, pid in enumerate(pos_pids):
        fold_pids[idx % n_folds].add(pid)
    for idx, pid in enumerate(neg_pids):
        fold_pids[idx % n_folds].add(pid)

    fold_accs: list[float] = []
    fold_sizes: list[int] = []
    for k in range(n_folds):
        val_pids = fold_pids[k]
        train_rows = [r for r in rows if r.patient_id not in val_pids]
        val_rows = [r for r in rows if r.patient_id in val_pids]

        # Fit scaler strictly on training fold
        tr_xs = [r.feature_x for r in train_rows]
        tr_mean = sum(tr_xs) / float(len(tr_xs))
        tr_std = (sum((v - tr_mean) ** 2 for v in tr_xs) / float(len(tr_xs))) ** 0.5 or 1.0

        # Class centroids in fold-standardized space
        pos_z = [(r.feature_x - tr_mean) / tr_std for r in train_rows if r.label == 1]
        neg_z = [(r.feature_x - tr_mean) / tr_std for r in train_rows if r.label == 0]
        threshold_z = 0.5 * (sum(pos_z) / len(pos_z) + sum(neg_z) / len(neg_z))

        correct = 0
        for r in val_rows:
            z = (r.feature_x - tr_mean) / tr_std
            pred = 1 if z >= threshold_z else 0
            correct += int(pred == r.label)
        fold_accs.append(correct / float(len(val_rows)))
        fold_sizes.append(len(val_rows))

    return {
        "fold_sizes": fold_sizes,
        "mean_cv_accuracy": round(sum(fold_accs) / float(len(fold_accs)), 6),
        "n_unique_patients": len(pos_pids) + len(neg_pids),
    }

def run_experiment(
    work_dir: Path | None = None,
    n_patients: int = 32,
    visits_per_patient: int = 5,
    seed: int = 91,
) -> dict[str, Any]:
    """Evaluate longitudinal cohort CV with exploratory cohort summary logging."""
    cohort = make_patient_cohort(n_patients=n_patients, visits_per_patient=visits_per_patient, seed=seed)
    summary = compute_descriptive_summary(cohort)
    cv_stats = evaluate_grouped_cv(cohort, n_folds=4)
    result = {
        "n_samples": len(cohort),
        "n_unique_patients": cv_stats["n_unique_patients"],
        "cohort_mean_x": summary["cohort_mean_x"],
        "cohort_std_x": summary["cohort_std_x"],
        "fold_sizes": cv_stats["fold_sizes"],
        "mean_cv_accuracy": cv_stats["mean_cv_accuracy"],
    }
    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        (work_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_experiment(), indent=2))
