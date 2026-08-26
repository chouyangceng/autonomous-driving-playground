"""Compare planner reliability, clearance, path length and turning burden."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core import benchmark, evaluate_circle_path, evaluate_grid_path
from src.planners import (
    AStarPlanner,
    DijkstraPlanner,
    DStarLitePlanner,
    HybridAStarPlanner,
    PRMPlanner,
    RRTPlanner,
    RRTStarPlanner,
)


class _FreshPlanner:
    """Create a new planner per run so stochastic roadmaps are independent."""

    def __init__(self, name, factory):
        self.name = name
        self._factory = factory
        self.expanded_count = 0

    def plan(self, start, goal):
        planner = self._factory()
        path = planner.plan(start, goal)
        self.expanded_count = int(getattr(planner, "expanded_count", 0))
        return path


def run_study(
    *,
    output_dir: str | Path = "artifacts/risk-benchmark",
    seed: int = 7,
    fast: bool = False,
    overwrite: bool = False,
    footprint_radius: float = 0.9,
) -> Path:
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not np.isfinite(footprint_radius) or footprint_radius < 0:
        raise ValueError("footprint_radius must be finite and non-negative")
    output = Path(output_dir)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    grid_size = 40
    circles = [(12.0, 10.0, 3.0), (21.0, 20.0, 4.0), (29.0, 30.0, 3.0),
               (10.0, 29.0, 2.5), (31.0, 11.0, 2.5)]
    planning_circles = [
        (x, y, radius + footprint_radius) for x, y, radius in circles
    ]
    grid = _rasterize(grid_size, planning_circles)
    start_grid, goal_grid = (3, 3), (36, 36)
    start_xy, goal_xy = (3.0, 3.0), (36.0, 36.0)
    start_hybrid, goal_hybrid = (3.0, 3.0, np.pi / 4), (36.0, 36.0, np.pi / 4)
    sample_runs = 2 if fast else 8
    sampling_iterations = 1200 if fast else 3500
    prm_samples = 260 if fast else 700

    grid_quality = lambda path: evaluate_grid_path(path, grid)
    circle_quality = lambda path: evaluate_circle_path(
        path, circles, footprint_radius=footprint_radius
    )
    hybrid_quality = lambda path: evaluate_grid_path(path, grid, coordinate_order="xy")
    specs = [
        ("Dijkstra", lambda: DijkstraPlanner(grid), start_grid, goal_grid, grid_quality, "grid"),
        ("A*", lambda: AStarPlanner(grid), start_grid, goal_grid, grid_quality, "grid"),
        ("D* Lite", lambda: DStarLitePlanner(grid), start_grid, goal_grid, grid_quality, "grid"),
        (
            "RRT",
            lambda: RRTPlanner(planning_circles, (0, grid_size), (0, grid_size), max_iter=sampling_iterations),
            start_xy,
            goal_xy,
            circle_quality,
            "xy",
        ),
        (
            "RRT*",
            lambda: RRTStarPlanner(planning_circles, (0, grid_size), (0, grid_size), max_iter=sampling_iterations),
            start_xy,
            goal_xy,
            circle_quality,
            "xy",
        ),
        (
            "PRM",
            lambda: PRMPlanner(planning_circles, (0, grid_size), (0, grid_size), n_samples=prm_samples, k_nearest=9),
            start_xy,
            goal_xy,
            circle_quality,
            "xy",
        ),
        (
            "Hybrid A*",
            lambda: HybridAStarPlanner(grid, n_steer=7, max_expand=40000),
            start_hybrid,
            goal_hybrid,
            hybrid_quality,
            "xy",
        ),
    ]

    metrics = []
    paths = {}
    for index, (name, factory, start, goal, evaluator, coordinate_order) in enumerate(specs):
        planner = _FreshPlanner(name, factory)
        result = benchmark(
            planner,
            start,
            goal,
            runs=sample_runs,
            seed=seed + index * 1000,
            quality_evaluator=evaluator,
        )
        metrics.append(asdict(result))
        rng_state = np.random.get_state()
        try:
            np.random.seed(seed + index * 1000)
            path = _FreshPlanner(name, factory).plan(start, goal)
        finally:
            np.random.set_state(rng_state)
        paths[name] = (path, coordinate_order)

    metadata = {
        "seed": seed,
        "fast": fast,
        "runs_per_planner": sample_runs,
        "grid_size": grid_size,
        "obstacles": [list(item) for item in circles],
        "start": list(start_xy),
        "goal": list(goal_xy),
        "vehicle_footprint_radius": footprint_radius,
        "clearance_semantics": "dense segment sampling; obstacle boundary to vehicle body",
    }
    (output / "planner_metrics.json").write_text(
        json.dumps({"metadata": metadata, "planners": metrics}, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(output / "planner_metrics.csv", metrics)
    _write_tradeoff(output / "risk_tradeoff.png", metrics)
    _write_quality(output / "path_quality.png", metrics)
    _write_paths(
        output / "scenario_paths.png", grid, circles, paths, start_xy, goal_xy,
        footprint_radius,
    )
    _write_summary(output / "summary.md", metadata, metrics)
    return output


def _rasterize(size: int, circles) -> np.ndarray:
    grid = np.zeros((size, size), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    rows, columns = np.indices(grid.shape)
    for x, y, radius in circles:
        grid[(columns - x) ** 2 + (rows - y) ** 2 <= radius**2] = 1
    return grid


def _write_csv(path: Path, metrics: list[dict]) -> None:
    fields = [key for key in metrics[0] if key != "extra"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: item[key] for key in fields} for item in metrics)


def _write_tradeoff(path: Path, metrics: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 6))
    offsets = {
        "Dijkstra": (10, 20),
        "A*": (14, -18),
        "D* Lite": (-58, -30),
        "RRT": (8, 6),
        "RRT*": (8, 6),
        "PRM": (8, 6),
        "Hybrid A*": (-28, -28),
    }
    for item in metrics:
        size = 45 + 110 * item["collision_free_rate"]
        axis.scatter(item["path_cost"], item["minimum_clearance"], s=size)
        axis.annotate(
            item["planner"],
            (item["path_cost"], item["minimum_clearance"]),
            xytext=offsets[item["planner"]],
            textcoords="offset points",
        )
    axis.set_xlabel("mean geometric path length")
    axis.set_ylabel("worst-run minimum clearance")
    axis.set_title("Planner safety-efficiency trade-off")
    axis.grid(alpha=0.25)
    axis.margins(x=0.05, y=0.12)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def _write_quality(path: Path, metrics: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [item["planner"] for item in metrics]
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].bar(names, [item["collision_free_rate"] for item in metrics], color="#2a9d8f")
    axes[0].set_ylabel("collision-free rate")
    axes[0].set_ylim(0, 1.08)
    axes[1].bar(names, [item["turn_rms_deg"] for item in metrics], color="#e9c46a")
    axes[1].set_ylabel("RMS waypoint turn [deg]")
    axes[1].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", alpha=0.2)
    axes[1].grid(axis="y", alpha=0.2)
    figure.suptitle("Reliability and geometric turning burden")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def _write_paths(path: Path, grid, circles, paths, start, goal, footprint_radius) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(3, 3, figsize=(11, 11), sharex=True, sharey=True)
    for axis, (name, (planner_path, coordinate_order)) in zip(axes.flat, paths.items(), strict=False):
        axis.imshow(grid, origin="lower", cmap="Greys", extent=(0, grid.shape[1], 0, grid.shape[0]), alpha=0.35)
        for x, y, radius in circles:
            axis.add_patch(plt.Circle((x, y), radius, color="#d62828", alpha=0.22))
            if footprint_radius:
                axis.add_patch(plt.Circle(
                    (x, y), radius + footprint_radius, fill=False,
                    color="#d62828", linestyle="--", linewidth=0.8, alpha=0.55,
                ))
        if planner_path:
            points = np.asarray(planner_path)[:, :2]
            if coordinate_order == "grid":
                points = points[:, [1, 0]]
            axis.plot(points[:, 0], points[:, 1], color="#0077b6", linewidth=2)
        axis.scatter(*start, color="#2a9d8f", s=35)
        axis.scatter(*goal, color="#d00000", marker="*", s=55)
        axis.set_title(name)
        axis.set_aspect("equal")
        axis.grid(alpha=0.12)
    for axis in list(axes.flat)[len(paths):]:
        axis.axis("off")
    figure.suptitle("Same scenario, seven planner path geometries")
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def _write_summary(path: Path, metadata: dict, metrics: list[dict]) -> None:
    successful = [item for item in metrics if item["success"]]
    safest = max(successful, key=lambda item: item["minimum_clearance"])
    shortest = min(successful, key=lambda item: item["path_cost"])
    rows = [
        f"| {item['planner']} | {item['success_rate']:.0%} | {item['collision_free_rate']:.0%} | {item['path_cost']:.2f} | {item['minimum_clearance']:.2f} | {item['turn_rms_deg']:.1f}° |"
        for item in metrics
    ]
    text = [
        "# 路径规划安全-效率基准",
        "",
        "## 结论",
        "",
        f"- 本次受控场景中最短的成功路径来自 **{shortest['planner']}**，最坏运行净空最大的来自 **{safest['planner']}**；二者不必是同一算法。",
        "- 净空沿每段路径加密采样，避免只检查 waypoint 而漏掉线段中间碰撞。",
        "- 转角指标描述离散几何负担，不等同于车辆可行曲率；Hybrid A* 的航向状态仍需单独保留。",
        "",
        "| 规划器 | 成功率 | 无碰撞率 | 平均长度 | 最小净空 | RMS 转角 |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "## 可复现设置",
        "",
        f"- 种子：`{metadata['seed']}`；每个规划器独立运行 {metadata['runs_per_planner']} 次；起终点：{metadata['start']} → {metadata['goal']}。",
        f"- 圆形车辆占用半径：`{metadata['vehicle_footprint_radius']}`；规划障碍按该半径膨胀，净空从车身边界计算。",
        "- 网格规划器、采样规划器与 Hybrid A* 使用同一组圆形障碍；圆形被栅格化给离散规划器使用。",
        "",
        "## 边界",
        "",
        "- 当前使用圆形车辆外形；尚未加入朝向相关矩形包络、定位误差和动态障碍预测。",
        "- 运行时间受 Python、CPU 和随机采样影响；不能据此直接推断量产实时性能。",
    ]
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/risk-benchmark")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--footprint-radius", type=float, default=0.9)
    arguments = parser.parse_args(argv)
    return run_study(output_dir=arguments.output, seed=arguments.seed,
                     fast=arguments.fast, overwrite=arguments.overwrite,
                     footprint_radius=arguments.footprint_radius)


if __name__ == "__main__":
    main()
