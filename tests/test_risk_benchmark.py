from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.risk_benchmark import run_study


def test_fast_risk_benchmark_generates_strict_metrics_and_visuals(tmp_path: Path):
    output = run_study(output_dir=tmp_path, seed=31, fast=True)
    expected = {
        "planner_metrics.json",
        "planner_metrics.csv",
        "risk_tradeoff.png",
        "path_quality.png",
        "scenario_paths.png",
        "summary.md",
    }
    assert expected == {item.name for item in output.iterdir()}
    raw = (output / "planner_metrics.json").read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    payload = json.loads(raw)
    assert payload["metadata"]["seed"] == 31
    assert payload["metadata"]["vehicle_footprint_radius"] == 0.9
    assert len(payload["planners"]) == 7
    assert all(0 <= item["collision_free_rate"] <= 1 for item in payload["planners"])
    assert all(item["minimum_clearance"] >= 0 for item in payload["planners"])
    assert "净空" in (output / "summary.md").read_text(encoding="utf-8")
    assert "圆形车辆占用半径" in (output / "summary.md").read_text(encoding="utf-8")
    assert all((output / name).stat().st_size > 1000 for name in expected if name.endswith(".png"))

    with pytest.raises(FileExistsError, match="not empty"):
        run_study(output_dir=tmp_path, seed=31, fast=True)
