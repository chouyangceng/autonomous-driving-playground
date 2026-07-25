"""A* path planner on 2D occupancy grid."""

import heapq
import numpy as np
from typing import List, Tuple, Optional, Callable

from ..core.base import BasePlanner
from ..core.grid import diagonal_is_clear, is_valid_cell, is_valid_point


class AStarPlanner(BasePlanner):
    """A* grid-based path planner with 8-connected neighborhood."""

    def __init__(self, grid: np.ndarray, diagonal: bool = True,
                 prevent_corner_cutting: bool = True):
        self.grid = grid.astype(np.uint8)
        self.rows, self.cols = grid.shape
        self.diagonal = diagonal
        self.prevent_corner_cutting = prevent_corner_cutting
        self._moves = self._build_moveset()
        self.expanded_count = 0

    @property
    def name(self) -> str:
        return "A* (8-connected)" if self.diagonal else "A* (4-connected)"

    def _build_moveset(self) -> List[Tuple[int, int, float]]:
        """Returns list of (dr, dc, cost) for each valid move."""
        orthogonal = [(0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0)]
        if self.diagonal:
            d = 2 ** 0.5  # sqrt(2) cost for diagonal moves
            orthogonal += [
                (1, 1, d), (1, -1, d), (-1, 1, d), (-1, -1, d)
            ]
        return orthogonal

    def heuristic(self, a: Tuple[int, int], b: Tuple[int, int]) -> float:
        """Octile distance for 8-connected grid, Euclidean for 4-connected."""
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        if self.diagonal:
            return max(dr, dc) + (2 ** 0.5 - 1) * min(dr, dc)
        return dr + dc  # Manhattan

    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """
        Returns shortest path from start to goal as list of (row, col),
        or None if no path exists.
        """
        if not is_valid_point(self.grid, start) or not is_valid_point(self.grid, goal):
            return None
        if not is_valid_cell(self.grid, start) or not is_valid_cell(self.grid, goal):
            return None

        g_score = {start: 0.0}
        came_from = {}
        open_set = [(self.heuristic(start, goal), start)]
        closed = set()
        self.expanded_count = 0

        while open_set:
            _, current = heapq.heappop(open_set)

            if current == goal:
                return self._reconstruct(came_from, current)

            if current in closed:
                continue
            closed.add(current)
            self.expanded_count += 1

            for dr, dc, move_cost in self._moves:
                nr, nc = current[0] + dr, current[1] + dc
                if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                    continue
                if self.grid[nr, nc]:
                    continue
                if self.prevent_corner_cutting and not diagonal_is_clear(
                    self.grid, current[0], current[1], nr, nc
                ):
                    continue

                tentative_g = g_score[current] + move_cost
                if tentative_g < g_score.get((nr, nc), float("inf")):
                    g_score[(nr, nc)] = tentative_g
                    came_from[(nr, nc)] = current
                    f = tentative_g + self.heuristic((nr, nc), goal)
                    heapq.heappush(open_set, (f, (nr, nc)))

        return None

    def _reconstruct(self, came_from: dict, current: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        return path[::-1]
