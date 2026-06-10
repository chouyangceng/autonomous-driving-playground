"""Dijkstra shortest-path planner on 2D occupancy grid.

Unlike A*, Dijkstra uses no heuristic — uniform-cost search that expands
in all directions equally. Useful as a baseline to demonstrate the benefit
of heuristic guidance in A*.
"""

import heapq
import numpy as np
from typing import List, Tuple, Optional

from ..core.base import BasePlanner


class DijkstraPlanner(BasePlanner):
    """Uniform-cost grid search (A* with zero heuristic)."""

    def __init__(self, grid: np.ndarray, diagonal: bool = True):
        self.grid = grid.astype(np.uint8)
        self.rows, self.cols = grid.shape
        self.diagonal = diagonal
        self._moves = self._build_moveset()
        self.expanded_count = 0

    @property
    def name(self) -> str:
        return "Dijkstra"

    def _build_moveset(self) -> List[Tuple[int, int, float]]:
        orthogonal = [(0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0)]
        if self.diagonal:
            d = 2 ** 0.5
            orthogonal += [(1, 1, d), (1, -1, d), (-1, 1, d), (-1, -1, d)]
        return orthogonal

    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        if self.grid[start] or self.grid[goal]:
            return None

        g_score = {start: 0.0}
        came_from = {}
        open_set = [(0.0, start)]
        closed = set()
        self.expanded_count = 0

        while open_set:
            cost, current = heapq.heappop(open_set)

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

                tentative_g = g_score[current] + move_cost
                if tentative_g < g_score.get((nr, nc), float("inf")):
                    g_score[(nr, nc)] = tentative_g
                    came_from[(nr, nc)] = current
                    heapq.heappush(open_set, (tentative_g, (nr, nc)))

        return None

    def _reconstruct(self, came_from: dict, current: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [current]
        while current in came_from:
            current = came_from[current]
            path.append(current)
        return path[::-1]
