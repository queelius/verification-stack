"""Align article frequencies in both roles by maximum balanced edge selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Selection:
    clicks: np.ndarray
    links: np.ndarray
    summary: dict


def certify(n: int, tails: np.ndarray, heads: np.ndarray, flow: np.ndarray) -> int:
    """Feasibility and global optimality independent of the solver.

    Unused arcs offer a unit at cost -1. A selected arc may be undone at +1.
    A feasible potential on every residual edge certifies no improving cycle.
    All nodes are reachable from a virtual zero-cost root.
    """
    if not np.isin(flow, [0, 1]).all():
        raise ValueError("Non-binary solution")
    chosen = flow.astype(bool)
    if not np.array_equal(np.bincount(tails[chosen], minlength=n),
                          np.bincount(heads[chosen], minlength=n)):
        raise ValueError("Conservation failed")
    a = np.where(chosen, heads, tails)
    b = np.where(chosen, tails, heads)
    c = np.where(chosen, 1, -1)
    potential = np.zeros(n, dtype=np.int64)
    for i in range(n):
        bounds = potential[a] + c
        improved = potential[b] > bounds
        if not np.any(improved):
            return i
        np.minimum.at(potential, b[improved], bounds[improved])
    raise ValueError("An improving cycle remains")


def select(clicks: np.ndarray, links: np.ndarray, n: int) -> Selection:
    from ortools.graph.python.min_cost_flow import SimpleMinCostFlow

    x, y = np.unique(clicks, axis=0), np.unique(links, axis=0)
    if not all(len(z) and z.shape[1] == 2 and z.min() >= 0 and z.max() < n for z in (x, y)):
        raise ValueError("Invalid input indices")
    tails = np.concatenate([x[:, 0], n + y[:, 1]]).astype(np.int32)
    heads = np.concatenate([n + x[:, 1], y[:, 0]]).astype(np.int32)
    one = np.ones(len(tails), dtype=np.int64)
    solver = SimpleMinCostFlow()
    arcs = solver.add_arcs_with_capacity_and_unit_cost(tails, heads, one, -one)
    solver.set_nodes_supplies(np.arange(2 * n, dtype=np.int32), np.zeros(2 * n, dtype=np.int64))
    if solver.solve() != solver.OPTIMAL:
        raise ValueError("No optimal circulation returned")
    flow = solver.flows(arcs)
    iterations = certify(2 * n, tails, heads, flow)
    a = x[flow[:len(x)] == 1]
    b = y[flow[len(x):] == 1]
    if (len(a) != len(b) or solver.optimal_cost() != -2 * len(a)
            or not np.array_equal(a[:, 0], b[:, 0])
            or not np.array_equal(np.sort(a[:, 1]), np.sort(b[:, 1]))):
        raise ValueError("Role frequencies differ")
    # A directed pair is represented by a unique integer. Subset and duplicate checks
    # use the original arrays, independently of the masks returned by the solver.
    def codes(rows: np.ndarray) -> set[int]:
        return set((rows[:, 0].astype(np.int64) * n + rows[:, 1]).tolist())

    ca, cb = codes(a), codes(b)
    if not ca <= codes(clicks) or not cb <= codes(links) or len(ca) != len(a) or len(cb) != len(b):
        raise ValueError("Not a simple subgraph")
    info = {
        "m": len(a), "clicks": len(clicks), "links": len(links),
        "unique_clicks": len(x), "unique_links": len(y), "overlap": len(ca & cb),
        "original_overlap": len(codes(x) & codes(y)),
        "sources": len(np.unique(a[:, 0])), "contexts": len(np.unique(a[:, 1])),
        "both_roles": len(np.intersect1d(a[:, 0], a[:, 1])),
        "cost": int(solver.optimal_cost()), "certificate_rounds": iterations,
    }
    return Selection(a, b, info)
