"""EXP-064. Incompatibility of observed first clicks and route budgets."""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .archive import INF, Archive, Graph, Mission, first_status, read_archive
from .common import git_head, record

PREREG = "ad9fa72a807dc492f4faf7816639830faa3178d5"
Choices = dict[Mission, Counter[int]]


def detour(g: Graph, s: int, t: int, v: int) -> int:
    remaining = int(g.distance[v, t])
    if remaining == INF:
        return INF
    delta = 1 + remaining - int(g.distance[s, t])
    if delta < 0:
        raise ValueError("Impossible improvement")
    return delta


def summarize(g: Graph, choices: Choices) -> dict[str, Any]:
    bins = {"zero": 0, "one": 0, "two": 0, "three_plus": 0, "unreachable": 0}
    conflicts = [0] * 3
    macro = [0.0] * 3
    uniform = [0.0] * 3
    n = repeated = repeated_n = modal = optimal_modal = 0
    for (s, t), counts in sorted(choices.items()):
        m = counts.total()
        n += m
        cost = {v: detour(g, s, t, v) for v in g.edges[s]}
        if min(cost.values()) != 0:
            raise ValueError("No optimal link")
        for v, ct in counts.items():
            k = cost[v]
            label = "unreachable" if k == INF else ("zero", "one", "two", "three_plus")[min(k, 3)]
            bins[label] += ct
        for b in range(3):
            mistakes = sum(ct for v, ct in counts.items() if cost[v] > b)
            conflicts[b] += mistakes
            macro[b] += mistakes / m
            uniform[b] += m * sum(z > b for z in cost.values()) / len(cost)
        if m >= 2:
            repeated += 1
            repeated_n += m
            modal += max(counts.values())
            optimal_modal += max(counts[v] for v in cost if not cost[v])
    if n != sum(bins.values()) or conflicts[0] != n - bins["zero"] or optimal_modal > modal:
        raise ValueError("Inconsistent tallies")
    return {
        "n": n, "missions": len(choices), "bins": bins,
        "budget": [{
            "extra": b, "conflicts": conflicts[b],
            "fraction": conflicts[b] / n,
            "equal_mission": macro[b] / len(choices),
            "uniform_fraction": uniform[b] / n,
        } for b in range(3)] if n else [],
        "repeat": {"missions": repeated, "n": repeated_n, "modal_matches": modal,
                   "optimal_modal_matches": optimal_modal, "lost_matches": modal - optimal_modal},
    }


def diagnose(data: Archive, minimum: int = 1000) -> dict[str, Any]:
    g = data.graph
    flows: dict[str, Counter[str]] = {
        k: Counter(malformed=m) for k, m in data.malformed.items()
    }
    panels: dict[str, dict[str, Choices]] = {
        k: {"two": defaultdict(Counter), "long": defaultdict(Counter)} for k in flows
    }
    for a in data.attempts:
        group = "finished" if a.completed else "unfinished"
        status = "reserved" if a.split in ("test", "dev") else first_status(g, a)
        flows[group][status] += 1
        if status in ("two", "long"):
            s, t = a.mission
            by_length = panels[group]
            by_length[status][s, t][a.steps[1]] += 1
            key = "distance_" + str(int(g.distance[s, t]))
            by_length.setdefault(key, defaultdict(Counter))[s, t][a.steps[1]] += 1
    if sum(x.total() for x in flows.values()) != len(data.attempts) + sum(data.malformed.values()):
        raise ValueError("Row accounting failed")
    reports = {k: {length: summarize(g, x) for length, x in groups.items()}
               for k, groups in panels.items()}
    for k, by_length in reports.items():
        for panel in ("two", "long"):
            if by_length[panel]["n"] != flows[k][panel]:
                raise ValueError("Panel accounting failed")
    main = reports["finished"]["long"]
    if main["n"] < minimum:
        raise ValueError("Too few eligible records")
    misses = main["budget"][0]["conflicts"]
    a64 = 5 * misses >= main["n"]
    b64 = misses > 0 and 2 * main["bins"]["one"] >= misses
    return {
        "graph": {"nodes": len(g.names), "raw_links": g.raw_links,
                  "unique_links": sum(map(len, g.edges)),
                  "bellman_mismatches": g.inconsistent_cells},
        "flow": flows, "results": reports,
        "decision": {"h64a": a64, "h64b": b64, "verdict":
                     ("H64A_MET" if a64 else "H64A_MISSED") +
                     ("_H64B_MET" if b64 else "_H64B_MISSED")},
    }


if __name__ == "__main__":
    sha = git_head()
    start = time.monotonic()
    record("EXP-064", PREREG, sha, start, diagnose(read_archive()),
           Path("results/exp064_navigation.json"))
