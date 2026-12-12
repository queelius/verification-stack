"""Independent small-case preflight for the EXP-015 sensitivity experiment."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from track3_h3.benchmark import CausalConfig, StructuralCausalEnv
from track3_h3.exp061_causal_sensitivity import SimulatorView, check, crossings, optimum, regression


@pytest.mark.parametrize("slope", [0.0, 0.85, 1.70])
def test_global_integer_optimum(slope: float) -> None:
    x = np.array([-1.2, 0.3, 0.3, 0.1, 2.0, -0.05])
    oracle = max(float(np.mean(np.array(p) * (x - slope * (np.mean(p) - 0.35))))
                 for p in itertools.product([0, 1], repeat=len(x)))
    assert optimum(x, slope) == pytest.approx(oracle)
    with pytest.raises(ValueError):
        optimum(np.array([np.nan]), slope)


def test_simulator_has_no_effect_on_true_pilot_or_evaluation() -> None:
    env = StructuralCausalEnv(CausalConfig())
    X = env.sample_shifted_contexts(12, 2.0, np.random.default_rng(42))
    answer = env.true_cate_under_deployment(X, 0.4, 2.0)
    for multiplier in (1, 0, -1):
        sim = SimulatorView(env, multiplier)
        np.testing.assert_array_equal(sim.w_oos_cate, multiplier * env.w_oos_cate)
        np.testing.assert_array_equal(sim.true_cate_under_deployment(X, 0.4, 2.0), answer)
        np.testing.assert_array_equal(sim.sample_shifted_contexts(12, 2.0, np.random.default_rng(42)), X)
    assert np.linalg.norm(env.w_oos_cate) > 0


def test_first_crossing_retains_reversals() -> None:
    assert crossings([0, 1, 2, 3], [0.1, 0.9, 0.8, 0.99]) == {"first": 1, "below_again": [2]}
    assert crossings([0, 1], [0.7, 0.89])["first"] is None
    with pytest.raises(ValueError):
        crossings([0, 1], [0.5])
    with pytest.raises(ValueError):
        check(2, 2.000001)


def test_outcome_regression_only_needs_deployment_features() -> None:
    x = np.random.default_rng(42).standard_normal((50, 6))
    x[:, 0] = np.where(x[:, 0] < 0, -1.0, 1.0)
    y0 = 3 * x[:, 2] + np.maximum(0, x[:, 3]) ** 2
    log = {"x": np.vstack([x, x]), "y": np.r_[y0, y0 + x[:, 0]], "a": np.repeat([0, 1], len(x))}
    for known in [True, False]:
        policy = regression(log, 1e-6, known_basis=known)
        np.testing.assert_array_equal(policy(x), x[:, 0] > 0)
