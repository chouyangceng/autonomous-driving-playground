"""Hybrid A* planner with kinematic bicycle model constraints (optimized)."""

import numpy as np
import heapq
from math import ceil, cos, pi, sin, tan
from typing import List, Tuple, Optional

from ..core.base import BasePlanner


class HybridAStarPlanner(BasePlanner):
    """Kinematic-constrained A* using grid+theta discretization.

    Each state is hashed to (grid_row, grid_col, theta_idx), keeping only
    the best g-score per cell. This limits the search space to
    rows * cols * N_THETA at most.
    """

    N_THETA = 36  # 10-degree resolution

    @property
    def name(self) -> str:
        return "Hybrid A*"

    def __init__(
        self,
        grid: np.ndarray,
        cell_size: float = 1.0,
        wheelbase: float = 2.5,
        max_steer: float = pi / 6,
        n_steer: int = 3,
        step_length: float = 0.8,
        max_expand: int = 50000,
    ):
        self.grid = grid
        self.rows, self.cols = grid.shape
        self.cell_size = cell_size
        self.wheelbase = wheelbase
        self.max_steer = max_steer
        self.n_steer = n_steer
        self.step_length = step_length
        self.max_expand = max_expand

    def _primitives(self):
        """Yield steering angles for fixed-length bicycle-model arcs."""
        yield from np.linspace(-self.max_steer, self.max_steer, self.n_steer)

    def _simulate_primitive(self, state, steer):
        """Integrate and collision-check one arc at sub-cell resolution."""
        x, y, theta = state
        points = []
        samples = max(2, ceil(self.step_length / (0.2 * self.cell_size)))
        ds = self.step_length / samples
        curvature = tan(steer) / self.wheelbase
        for _ in range(samples):
            next_theta = theta + ds * curvature
            if abs(curvature) < 1e-12:
                x += ds * cos(theta)
                y += ds * sin(theta)
            else:
                x += (sin(next_theta) - sin(theta)) / curvature
                y += (cos(theta) - cos(next_theta)) / curvature
            theta = next_theta
            if not self._point_is_free(x, y):
                return None
            points.append((x, y, theta % (2 * pi)))
        return points[-1], points

    def _point_is_free(self, x, y):
        row, column = int(y / self.cell_size), int(x / self.cell_size)
        return (
            0 <= row < self.rows
            and 0 <= column < self.cols
            and not bool(self.grid[row, column])
        )

    def _sample_segment(self, start, goal):
        distance = float(np.hypot(goal[0] - start[0], goal[1] - start[1]))
        samples = max(1, ceil(distance / (0.2 * self.cell_size)))
        points = []
        heading_delta = self._ang_diff(goal[2], start[2])
        for index in range(1, samples + 1):
            fraction = index / samples
            point = (
                start[0] + (goal[0] - start[0]) * fraction,
                start[1] + (goal[1] - start[1]) * fraction,
                (start[2] + heading_delta * fraction) % (2 * pi),
            )
            if not self._point_is_free(point[0], point[1]):
                return None
            points.append(point)
        return points

    def plan(self, start: Tuple[float, float, float],
             goal: Tuple[float, float, float]) -> Optional[List[Tuple[float, float, float]]]:
        """Returns path as list of (x, y, theta), or None."""
        sx, sy, st = start
        gx, gy, gt = goal
        cs = self.cell_size
        if not self._point_is_free(sx, sy) or not self._point_is_free(gx, gy):
            return None

        g_score = {}      # (cell_r, cell_c, ti) -> float
        came_from = {}    # (cell_r, cell_c, ti) -> ((pr, pc, pti), (x, y, theta))

        start_key = (int(sy / cs), int(sx / cs), self._theta_idx(st))
        start_state = (sx, sy, st)
        g_score[start_key] = 0.0

        open_set = [(self._heuristic(sx, sy, st, gx, gy, gt), start_key, start_state)]
        expansions = 0

        while open_set and expansions < self.max_expand:
            _, key, state = heapq.heappop(open_set)

            dist = np.hypot(state[0] - gx, state[1] - gy)
            goal_segment = None
            if dist < cs * 1.5 and abs(self._ang_diff(state[2], gt)) < pi / 9:
                goal_segment = self._sample_segment(state, goal)
            if goal_segment is not None:
                goal_key = (int(gy / cs), int(gx / cs), self._theta_idx(gt))
                came_from[goal_key] = (key, goal_segment)
                self.expanded_count = expansions
                return self._reconstruct(came_from, goal_key, start_state)

            if g_score.get(key, float("inf")) < g_score[key]:
                continue

            expansions += 1

            for steer in self._primitives():
                simulation = self._simulate_primitive(state, steer)
                if simulation is None:
                    continue
                next_state, segment = simulation
                nx, ny, nt = next_state
                gr, gc = int(ny / cs), int(nx / cs)

                nkey = (gr, gc, self._theta_idx(nt))
                tentative_g = g_score[key] + self.step_length

                if tentative_g < g_score.get(nkey, float("inf")):
                    g_score[nkey] = tentative_g
                    came_from[nkey] = (key, segment)
                    f = tentative_g + self._heuristic(nx, ny, nt, gx, gy, gt)
                    heapq.heappush(open_set, (f, nkey, (nx, ny, nt)))

        self.expanded_count = expansions
        return None

    def _theta_idx(self, t: float) -> int:
        return int(((t % (2 * pi)) / (2 * pi) * self.N_THETA) % self.N_THETA)

    def _ang_diff(self, a: float, b: float) -> float:
        d = (a - b) % (2 * pi)
        return d if d <= pi else d - 2 * pi

    def _heuristic(self, x, y, theta, gx, gy, gt):
        d = np.hypot(x - gx, y - gy)
        a = abs(self._ang_diff(theta, gt))
        return d + 0.1 * a

    def _reconstruct(self, came_from, key, start_state):
        segments = []
        while key in came_from:
            key, segment = came_from[key]
            segments.append(segment)
        path = [start_state]
        for segment in reversed(segments):
            path.extend(segment)
        return path
