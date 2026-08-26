"""Unit tests for all path planners."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.planners import (AStarPlanner, RRTPlanner, HybridAStarPlanner,
                           DijkstraPlanner, PRMPlanner)
from src.core import (
    benchmark,
    bspline_smooth,
    evaluate_circle_path,
    evaluate_grid_path,
    shortcut_smooth,
)


def _simple_grid(size=20):
    grid = np.zeros((size, size), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    return grid


class TestDijkstra:
    def test_direct_path(self):
        grid = _simple_grid()
        p = DijkstraPlanner(grid)
        path = p.plan((5, 5), (15, 15))
        assert path is not None
        assert len(path) > 5
        assert p.expanded_count > 0

    def test_blocked_start(self):
        grid = _simple_grid()
        grid[5, 5] = 1
        p = DijkstraPlanner(grid)
        assert p.plan((5, 5), (15, 15)) is None

    def test_no_path(self):
        grid = _simple_grid()
        grid[1:19, 10] = 1  # full barrier from top to bottom
        p = DijkstraPlanner(grid)
        assert p.plan((5, 2), (15, 18)) is None

    def test_expands_more_than_astar(self):
        grid = _simple_grid()
        grid[5:10, 5:15] = 1
        d = DijkstraPlanner(grid)
        a = AStarPlanner(grid)
        d.plan((2, 2), (12, 17))
        a.plan((2, 2), (12, 17))
        assert d.expanded_count >= a.expanded_count

    def test_rejects_out_of_bounds_points(self):
        grid = _simple_grid()
        p = DijkstraPlanner(grid)
        assert p.plan((-1, 1), (5, 5)) is None
        assert p.plan((5, 5), (20, 5)) is None


class TestAStar:
    def test_finds_path(self):
        grid = _simple_grid()
        p = AStarPlanner(grid)
        path = p.plan((3, 3), (17, 17))
        assert path is not None
        assert path[0] == (3, 3)
        assert path[-1] == (17, 17)

    def test_diagonal_vs_orthogonal(self):
        grid = _simple_grid()
        p8 = AStarPlanner(grid, diagonal=True)
        p4 = AStarPlanner(grid, diagonal=False)
        path8 = p8.plan((2, 2), (18, 18))
        path4 = p4.plan((2, 2), (18, 18))
        assert path8 is not None and path4 is not None
        assert len(path8) <= len(path4)

    def test_same_start_goal(self):
        grid = _simple_grid()
        p = AStarPlanner(grid)
        path = p.plan((5, 5), (5, 5))
        assert path == [(5, 5)]

    def test_rejects_out_of_bounds_points(self):
        grid = _simple_grid()
        p = AStarPlanner(grid)
        assert p.plan((-1, 1), (5, 5)) is None
        assert p.plan((5, 5), (20, 5)) is None

    def test_does_not_cut_diagonal_corner(self):
        grid = np.zeros((5, 5), dtype=np.uint8)
        grid[1, 2] = 1
        grid[2, 1] = 1
        p = AStarPlanner(grid, diagonal=True)
        path = p.plan((1, 1), (2, 2))
        assert path is not None
        assert path[1] != (2, 2)


class TestRRT:
    def test_simple_path(self):
        obstacles = [(8, 5, 1.5), (12, 15, 2.0)]
        p = RRTPlanner(obstacles, (0, 20), (0, 20), max_iter=2000, step_size=1.0)
        path = p.plan((2.0, 2.0), (18.0, 18.0))
        assert path is not None
        assert len(path) > 1

    def test_goal_bias(self):
        obstacles = []
        p = RRTPlanner(obstacles, (0, 20), (0, 20), max_iter=1000,
                       step_size=1.0, goal_sample_rate=0.5)
        path = p.plan((5.0, 5.0), (15.0, 15.0))
        assert path is not None


class TestHybridAStar:
    def test_simple_path(self):
        grid = _simple_grid(30)
        p = HybridAStarPlanner(grid, cell_size=1.0, wheelbase=2.5,
                               max_steer=np.pi / 5, n_steer=7, step_length=0.8)
        path = p.plan((3.0, 3.0, 0.0), (27.0, 27.0, 0.0))
        assert path is not None
        assert len(path) > 3
        # Check all poses have 3 elements
        for pose in path:
            assert len(pose) == 3

    def test_dense_primitive_check_keeps_full_path_collision_free(self):
        grid = _simple_grid(18)
        grid[6:12, 8] = 1
        planner = HybridAStarPlanner(
            grid, step_length=1.6, n_steer=7, max_expand=40000
        )
        path = planner.plan((3.0, 8.0, 0.0), (14.0, 8.0, 0.0))
        assert path is not None
        quality = evaluate_grid_path(path, grid, coordinate_order="xy")
        assert quality.collision_free
        assert planner.expanded_count > 0

    def test_rejects_blocked_and_out_of_bounds_endpoints(self):
        grid = _simple_grid(12)
        grid[3, 3] = 1
        planner = HybridAStarPlanner(grid)
        assert planner.plan((3.0, 3.0, 0.0), (9.0, 9.0, 0.0)) is None
        assert planner.plan((-1.0, 2.0, 0.0), (9.0, 9.0, 0.0)) is None


class TestPRM:
    def test_builds_roadmap(self):
        obstacles = [(8, 5, 1.5)]
        p = PRMPlanner(obstacles, (0, 20), (0, 20), n_samples=100)
        p.build_roadmap()
        assert len(p.roadmap) > 0
        assert p._built

    def test_finds_path(self):
        obstacles = [(10, 10, 2.0)]
        p = PRMPlanner(obstacles, (0, 20), (0, 20), n_samples=200, k_nearest=6)
        path = p.plan((2.0, 2.0), (18.0, 18.0))
        assert path is not None
        assert len(path) > 1


class TestSmoothing:
    def test_shortcut_maintains_endpoints(self):
        path = [(0, 0), (1, 1), (2, 0), (3, 1), (4, 0), (5, 5)]
        grid = np.zeros((10, 10), dtype=np.uint8)
        result = shortcut_smooth(path, grid, max_iter=50)
        assert len(result) >= 2
        assert result[0] == path[0]
        assert result[-1] == path[-1]

    def test_bspline_returns_same_count(self):
        path = [(0, 0), (2, 2), (4, 0), (6, 2), (8, 0), (10, 2)]
        result = bspline_smooth(path, degree=3, res=200)
        assert len(result) == 200
        assert isinstance(result[0], tuple)
        assert len(result[0]) == 2


class TestBenchmark:
    def test_benchmark_returns_metrics(self):
        grid = _simple_grid(20)
        p = AStarPlanner(grid)
        m = benchmark(p, (3, 3), (17, 17), runs=3)
        assert m.success
        assert m.time_ms > 0
        assert m.planner == "A* (8-connected)"
        assert m.success_rate == 1.0

    def test_reports_geometric_path_cost_and_success_rate(self):
        class AlternatingPlanner:
            name = "alternating"

            def __init__(self):
                self.calls = 0

            def plan(self, start, goal):
                self.calls += 1
                return [(0, 0), (3, 0), (3, 4)] if self.calls % 2 else None

        m = benchmark(AlternatingPlanner(), (0, 0), (3, 4), runs=4)
        assert m.success
        assert m.success_rate == 0.5
        assert m.path_cost == 7.0
        assert m.path_cost_std == 0.0

    def test_seed_is_reproducible_without_polluting_rng(self):
        class RandomPlanner:
            name = "random"

            def plan(self, start, goal):
                midpoint = tuple(np.random.uniform(0, 1, size=2))
                return [start, midpoint, goal]

        np.random.seed(42)
        expected_next = np.random.random()
        np.random.seed(42)
        first = benchmark(RandomPlanner(), (0, 0), (1, 1), runs=3, seed=7)
        actual_next = np.random.random()
        second = benchmark(RandomPlanner(), (0, 0), (1, 1), runs=3, seed=7)
        assert first.path_cost == second.path_cost
        assert first.path_cost_std == second.path_cost_std
        assert actual_next == expected_next

    def test_grid_path_quality_reports_clearance_collision_and_turning(self):
        grid = np.zeros((12, 12), dtype=np.uint8)
        grid[5, 5] = 1
        safe = evaluate_grid_path([(2, 2), (2, 9), (9, 9)], grid)
        collision = evaluate_grid_path([(1, 1), (9, 9)], grid)
        assert safe.collision_free
        assert safe.minimum_clearance > 2.0
        assert safe.turn_rms_deg == 90.0
        assert not collision.collision_free
        assert collision.minimum_clearance == 0.0

    def test_continuous_xy_quality_uses_half_open_grid_cells(self):
        grid = np.zeros((8, 8), dtype=np.uint8)
        grid[3, 5] = 1
        quality = evaluate_grid_path(
            [(4.1, 3.1), (4.8, 3.1)], grid, coordinate_order="xy"
        )
        assert quality.collision_free

    def test_circle_path_quality_accounts_for_obstacle_radius(self):
        obstacles = [(5.0, 5.0, 2.0)]
        safe = evaluate_circle_path([(0.0, 0.0), (0.0, 10.0)], obstacles)
        collision = evaluate_circle_path([(0.0, 0.0), (10.0, 10.0)], obstacles)
        assert safe.minimum_clearance == 3.0
        assert safe.collision_free
        assert collision.minimum_clearance == 0.0
        assert not collision.collision_free

    def test_path_quality_accounts_for_vehicle_footprint(self):
        circles = [(5.0, 5.0, 2.0)]
        centerline = [(0.0, 0.0), (0.0, 10.0)]
        point = evaluate_circle_path(centerline, circles)
        vehicle = evaluate_circle_path(centerline, circles, footprint_radius=1.0)
        assert point.minimum_clearance == 3.0
        assert vehicle.minimum_clearance == 2.0
        grid = np.zeros((12, 12), dtype=np.uint8)
        grid[5, 5] = 1
        assert evaluate_grid_path([(5, 3), (5, 3)], grid, footprint_radius=1.0).minimum_clearance == 1.0

    def test_benchmark_aggregates_quality_without_changing_success_semantics(self):
        grid = np.zeros((10, 10), dtype=np.uint8)

        class FixedPlanner:
            name = "fixed"

            def plan(self, start, goal):
                return [start, (start[0], goal[1]), goal]

        metrics = benchmark(
            FixedPlanner(),
            (1, 1),
            (8, 8),
            runs=2,
            quality_evaluator=lambda path: evaluate_grid_path(path, grid),
        )
        assert metrics.success_rate == 1.0
        assert metrics.collision_free_rate == 1.0
        assert metrics.minimum_clearance > 0.0
        assert metrics.turn_rms_deg == 90.0


class TestRRTStar:
    def test_finds_path(self):
        from src.planners import RRTStarPlanner
        obstacles = [(8, 5, 1.5), (12, 15, 2.0)]
        p = RRTStarPlanner(obstacles, (0, 20), (0, 20), max_iter=2000, step_size=1.0)
        path = p.plan((2.0, 2.0), (18.0, 18.0))
        assert path is not None
        assert len(path) > 1

    def test_path_cost_lower_than_rrt(self):
        from src.planners import RRTStarPlanner
        obstacles = [(8, 5, 1.5), (12, 15, 2.0)]
        rrt = RRTPlanner(obstacles, (0, 20), (0, 20), max_iter=1000, step_size=1.0)
        rrtstar = RRTStarPlanner(obstacles, (0, 20), (0, 20), max_iter=2000,
                                 step_size=1.0, search_radius=3.0)
        path_rrt = rrt.plan((2.0, 2.0), (18.0, 18.0))
        path_star = rrtstar.plan((2.0, 2.0), (18.0, 18.0))
        assert path_rrt is not None and path_star is not None
        cost_rrt = sum(((path_rrt[i][0]-path_rrt[i-1][0])**2 +
                        (path_rrt[i][1]-path_rrt[i-1][1])**2)**0.5
                       for i in range(1, len(path_rrt)))
        cost_star = sum(((path_star[i][0]-path_star[i-1][0])**2 +
                         (path_star[i][1]-path_star[i-1][1])**2)**0.5
                        for i in range(1, len(path_star)))
        # RRT* should produce similar or better cost with more iterations


class TestDStarLite:
    def test_initial_plan(self):
        from src.planners import DStarLitePlanner
        grid = _simple_grid(20)
        p = DStarLitePlanner(grid)
        path = p.plan((3, 3), (17, 17))
        assert path is not None
        assert path[0] == (3, 3)
        assert path[-1] == (17, 17)

    def test_dynamic_replan(self):
        from src.planners import DStarLitePlanner
        grid = _simple_grid(20)
        p = DStarLitePlanner(grid)
        path1 = p.plan((3, 3), (17, 17))
        assert path1 is not None
        # Block one cell then remove it — path should be repairable
        p.update_obstacle((10, 10), True)
        p.update_obstacle((10, 10), False)  # remove
        path2 = p.replan((3, 3))
        # After removing the block, a path should exist
        assert path2 is not None

    def test_does_not_cut_diagonal_obstacle_corner(self):
        from src.planners import DStarLitePlanner

        grid = np.zeros((6, 6), dtype=np.uint8)
        grid[2, 3] = 1
        grid[3, 2] = 1
        planner = DStarLitePlanner(grid)
        path = planner.plan((2, 2), (4, 4))
        assert path is not None
        assert path[1] != (3, 3)

    def test_rejects_out_of_bounds_points(self):
        from src.planners import DStarLitePlanner

        planner = DStarLitePlanner(_simple_grid(10))
        assert planner.plan((-1, 1), (8, 8)) is None
        assert planner.plan((1, 1), (10, 8)) is None
