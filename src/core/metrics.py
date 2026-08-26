"""Benchmark utilities for planner comparison."""

import time
from collections.abc import Callable, Sequence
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
    minimum_clearance: float = 0.0
    clearance_std: float = 0.0
    turn_rms_deg: float = 0.0
    maximum_turn_deg: float = 0.0
    collision_free_rate: float = 0.0
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class PathQuality:
    geometric_length: float
    minimum_clearance: float
    turn_rms_deg: float
    maximum_turn_deg: float
    collision_free: bool


def _path_cost(path) -> float:
    """Return geometric XY length, accepting both 2-D and pose waypoints."""
    if path is None or len(path) < 2:
        return 0.0
    points = np.asarray(path, dtype=float)[:, :2]
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def benchmark(
    planner,
    start,
    goal,
    runs: int = 5,
    seed: int | None = None,
    quality_evaluator: Callable[[Sequence], PathQuality] | None = None,
) -> PlannerMetrics:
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
    qualities = [quality_evaluator(path) for path in successful] if quality_evaluator else []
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
        minimum_clearance=(
            float(min(item.minimum_clearance for item in qualities)) if qualities else 0.0
        ),
        clearance_std=(
            float(np.std([item.minimum_clearance for item in qualities])) if qualities else 0.0
        ),
        turn_rms_deg=(
            float(np.mean([item.turn_rms_deg for item in qualities])) if qualities else 0.0
        ),
        maximum_turn_deg=(
            float(max(item.maximum_turn_deg for item in qualities)) if qualities else 0.0
        ),
        collision_free_rate=(
            sum(item.collision_free for item in qualities) / runs if qualities else 0.0
        ),
        expanded_nodes=round(float(np.mean(expanded))),
    )


def evaluate_grid_path(
    path: Sequence,
    grid: np.ndarray,
    *,
    resolution: float = 1.0,
    coordinate_order: str = "row_col",
    sample_step: float = 0.25,
    footprint_radius: float = 0.0,
) -> PathQuality:
    """Measure dense vehicle-body clearance against an occupancy grid."""
    from scipy.ndimage import distance_transform_edt

    occupancy = np.asarray(grid)
    if occupancy.ndim != 2 or occupancy.size == 0:
        raise ValueError("grid must be a non-empty two-dimensional array")
    if (
        resolution <= 0
        or sample_step <= 0
        or not np.isfinite(footprint_radius)
        or footprint_radius < 0
        or coordinate_order not in {"row_col", "xy"}
    ):
        raise ValueError("grid path quality configuration is invalid")
    points = _path_points(path)
    samples = _sample_polyline(points, sample_step / resolution)
    grid_coordinates = samples[:, [1, 0]] if coordinate_order == "xy" else samples
    # Grid planners return integer cell indices; continuous XY poses occupy
    # half-open cells [i,i+1) and must use the same floor convention as Hybrid A*.
    indices = (
        np.floor(grid_coordinates).astype(int)
        if coordinate_order == "xy"
        else np.rint(grid_coordinates).astype(int)
    )
    in_bounds = (
        (indices[:, 0] >= 0)
        & (indices[:, 0] < occupancy.shape[0])
        & (indices[:, 1] >= 0)
        & (indices[:, 1] < occupancy.shape[1])
    )
    collision_free = bool(np.all(in_bounds))
    clearances = np.zeros(samples.shape[0], dtype=float)
    free_with_boundary = np.pad(~occupancy.astype(bool), 1, constant_values=False)
    distance = distance_transform_edt(free_with_boundary)[1:-1, 1:-1] * resolution
    valid_indices = indices[in_bounds]
    clearances[in_bounds] = distance[valid_indices[:, 0], valid_indices[:, 1]]
    if np.any(in_bounds):
        occupied = occupancy[indices[in_bounds, 0], indices[in_bounds, 1]].astype(bool)
        collision_free = collision_free and not bool(np.any(occupied))
    raw_minimum = float(np.min(clearances)) if collision_free else 0.0
    collision_free = collision_free and raw_minimum > footprint_radius
    minimum = max(0.0, raw_minimum - footprint_radius) if collision_free else 0.0
    return _quality(points, minimum, collision_free)


def evaluate_circle_path(
    path: Sequence,
    obstacles: Sequence[Sequence[float]],
    *,
    sample_step: float = 0.1,
    footprint_radius: float = 0.0,
) -> PathQuality:
    """Measure vehicle-body clearance from a path to circular obstacles."""
    if sample_step <= 0 or not np.isfinite(footprint_radius) or footprint_radius < 0:
        raise ValueError("path quality configuration is invalid")
    points = _path_points(path)
    circles = np.asarray(obstacles, dtype=float)
    if circles.size == 0:
        circles = np.empty((0, 3), dtype=float)
    if (
        circles.ndim != 2
        or circles.shape[1:] != (3,)
        or not np.all(np.isfinite(circles))
        or np.any(circles[:, 2] < 0)
    ):
        raise ValueError("obstacles must contain finite (x, y, radius) rows")
    samples = _sample_polyline(points, sample_step)
    if circles.shape[0] == 0:
        minimum = float("inf")
        collision_free = True
    else:
        center_distances = np.linalg.norm(
            samples[:, None, :] - circles[None, :, :2], axis=2
        )
        signed_clearance = center_distances - circles[None, :, 2] - footprint_radius
        raw_minimum = float(np.min(signed_clearance))
        collision_free = raw_minimum > 0.0
        minimum = max(0.0, raw_minimum)
    return _quality(points, minimum, collision_free)


def _path_points(path: Sequence) -> np.ndarray:
    points = np.asarray(path, dtype=float)
    if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] < 2:
        raise ValueError("path must contain at least two 2-D waypoints")
    points = points[:, :2]
    if not np.all(np.isfinite(points)):
        raise ValueError("path waypoints must be finite")
    return points


def _sample_polyline(points: np.ndarray, sample_step: float) -> np.ndarray:
    sampled = [points[0]]
    for start, end in zip(points[:-1], points[1:], strict=True):
        distance = float(np.linalg.norm(end - start))
        count = max(1, int(np.ceil(distance / sample_step)))
        fractions = np.linspace(0, 1, count + 1)[1:]
        sampled.extend(start + (end - start) * fraction for fraction in fractions)
    return np.asarray(sampled)


def _quality(points: np.ndarray, minimum_clearance: float, collision_free: bool) -> PathQuality:
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    usable = lengths > 1e-12
    directions = deltas[usable] / lengths[usable, None]
    if directions.shape[0] >= 2:
        cosine = np.sum(directions[:-1] * directions[1:], axis=1)
        angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
        rms = float(np.sqrt(np.mean(angles**2)))
        maximum = float(np.max(angles))
    else:
        rms = maximum = 0.0
    return PathQuality(
        geometric_length=float(np.sum(lengths)),
        minimum_clearance=minimum_clearance,
        turn_rms_deg=rms,
        maximum_turn_deg=maximum,
        collision_free=collision_free,
    )


def compare_planners(planners: list, start, goal) -> list[PlannerMetrics]:
    """Benchmark all planners and return sorted results."""
    results = []
    for p in planners:
        m = benchmark(p, start, goal)
        results.append(m)
    results.sort(key=lambda x: x.time_ms)
    return results
