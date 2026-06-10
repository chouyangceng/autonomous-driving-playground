"""Hybrid A* planner with kinematic bicycle model constraints (optimized)."""

import numpy as np
import heapq
from math import pi, sin, cos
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
        """Yields (dx, dy, dtheta, cost)."""
        steers = np.linspace(-self.max_steer, self.max_steer, self.n_steer)
        for delta in steers:
            if abs(delta) < 1e-8:
                yield (self.step_length, 0.0, 0.0, self.step_length)
            else:
                r = self.wheelbase / abs(delta)
                dtheta = self.step_length / r
                dx = r * sin(dtheta)
                dy = r * (1 - cos(dtheta))
                if delta < 0:
                    dy = -dy
                    dtheta = -dtheta
                yield (dx, dy, dtheta, self.step_length)

    def plan(self, start: Tuple[float, float, float],
             goal: Tuple[float, float, float]) -> Optional[List[Tuple[float, float, float]]]:
        """Returns path as list of (x, y, theta), or None."""
        sx, sy, st = start
        gx, gy, gt = goal
        cs = self.cell_size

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
            if dist < cs * 1.5 and abs(self._ang_diff(state[2], gt)) < pi / 9:  # ~20 deg tolerance
                goal_key = (int(gy / cs), int(gx / cs), self._theta_idx(gt))
                came_from[goal_key] = (key, state)
                return self._reconstruct(came_from, goal_key, (gx, gy, gt))

            if g_score.get(key, float("inf")) < g_score[key]:
                continue

            expansions += 1

            for dx, dy, dtheta, cost in self._primitives():
                nx = state[0] + dx * cos(state[2]) - dy * sin(state[2])
                ny = state[1] + dx * sin(state[2]) + dy * cos(state[2])
                nt = (state[2] + dtheta) % (2 * pi)

                gr, gc = int(ny / cs), int(nx / cs)
                if not (0 <= gr < self.rows and 0 <= gc < self.cols):
                    continue
                if self.grid[gr, gc]:
                    continue

                nkey = (gr, gc, self._theta_idx(nt))
                tentative_g = g_score[key] + cost

                if tentative_g < g_score.get(nkey, float("inf")):
                    g_score[nkey] = tentative_g
                    came_from[nkey] = (key, (nx, ny, nt))
                    f = tentative_g + self._heuristic(nx, ny, nt, gx, gy, gt)
                    heapq.heappush(open_set, (f, nkey, (nx, ny, nt)))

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

    def _reconstruct(self, came_from, key, state):
        path = [state]
        while key in came_from:
            key, state = came_from[key]
            path.append(state)
        return path[::-1]
