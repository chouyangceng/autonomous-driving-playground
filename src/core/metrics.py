"""Benchmark utilities for planner comparison."""

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class PlannerMetrics:
    planner: str
    path_length: int = 0
    path_cost: float = 0.0
    time_ms: float = 0.0
    expanded_nodes: int = 0
    success: bool = False
    success_rate: float = 0.0
    time_std_ms: float = 0.0
    path_cost_std: float = 0.0
    extra: dict = field(default_factory=dict)


def _path_cost(path) -> float:
    """Return geometric XY length, accepting both 2-D and pose waypoints."""
    if path is None or len(path) < 2:
        return 0.0
    points = np.asarray(path, dtype=float)[:, :2]
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def benchmark(planner, start, goal, runs: int = 5, seed: int | None = None) -> PlannerMetrics:
    """Run a planner repeatedly and report reliability and aggregate metrics.

    Path statistics use successful runs; timing and expanded nodes use all runs.
    A seed makes stochastic planners repeatable without changing caller RNG state.
    """
    if runs <= 0:
        raise ValueError("runs must be positive")
    records = []
    rng_state = np.random.get_state() if seed is not None else None
    try:
        for run in range(runs):
            if seed is not None:
                np.random.seed(seed + run)
            t0 = time.perf_counter()
            path = planner.plan(start, goal)
            elapsed = (time.perf_counter() - t0) * 1000
            records.append((path, elapsed, int(getattr(planner, "expanded_count", 0))))
    finally:
        if rng_state is not None:
            np.random.set_state(rng_state)

    successful = [path for path, _, _ in records if path is not None]
    costs = [_path_cost(path) for path in successful]
    lengths = [len(path) for path in successful]
    times = [elapsed for _, elapsed, _ in records]
    expanded = [count for _, _, count in records]
    success_rate = len(successful) / runs
    return PlannerMetrics(
        planner=planner.name,
        success=bool(successful),
        success_rate=success_rate,
        time_ms=float(np.mean(times)),
        time_std_ms=float(np.std(times)),
        path_length=round(float(np.mean(lengths))) if lengths else 0,
        path_cost=float(np.mean(costs)) if costs else 0.0,
        path_cost_std=float(np.std(costs)) if costs else 0.0,
        expanded_nodes=round(float(np.mean(expanded))),
    )


def compare_planners(planners: list, start, goal) -> list[PlannerMetrics]:
    """Benchmark all planners and return sorted results."""
    results = []
    for p in planners:
        m = benchmark(p, start, goal)
        results.append(m)
    results.sort(key=lambda x: x.time_ms)
    return results
