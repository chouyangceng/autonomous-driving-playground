"""Benchmark utilities for planner comparison."""

import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class PlannerMetrics:
    planner: str
    path_length: int = 0
    path_cost: float = 0.0
    time_ms: float = 0.0
    expanded_nodes: int = 0
    success: bool = False
    extra: dict = field(default_factory=dict)


def benchmark(planner, start, goal, runs: int = 5) -> PlannerMetrics:
    """Run planner multiple times and return averaged metrics."""
    best = None
    for _ in range(runs):
        t0 = time.perf_counter()
        path = planner.plan(start, goal)
        elapsed = (time.perf_counter() - t0) * 1000

        m = PlannerMetrics(
            planner=planner.name,
            success=path is not None,
            time_ms=elapsed,
            path_length=len(path) if path else 0,
        )
        if path is not None:
            m.path_cost = m.path_length
            if hasattr(planner, "expanded_count"):
                m.expanded_nodes = planner.expanded_count
        if best is None or (m.success and m.time_ms < best.time_ms):
            best = m
    return best


def compare_planners(planners: list, start, goal) -> List[PlannerMetrics]:
    """Benchmark all planners and return sorted results."""
    results = []
    for p in planners:
        m = benchmark(p, start, goal)
        results.append(m)
    results.sort(key=lambda x: x.time_ms)
    return results
