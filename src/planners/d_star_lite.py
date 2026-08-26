"""D* Lite — incremental heuristic search for dynamic environments.

Unlike A* which re-plans from scratch when the map changes, D* Lite
efficiently repairs its previous search tree. This is the algorithm
used in real robot navigation systems (e.g. NASA Mars rovers).

Reference: Koenig & Likhachev, "D* Lite" (2002)
"""

import heapq
import numpy as np
from typing import List, Tuple, Optional, Dict, Set
from ..core.base import BasePlanner
from ..core.grid import diagonal_is_clear, is_valid_cell, is_valid_point


class DStarLitePlanner(BasePlanner):
    """Incremental replanning: update obstacles → repair path (not re-plan)."""

    def __init__(self, grid: np.ndarray, diagonal: bool = True,
                 prevent_corner_cutting: bool = True):
        self.grid = grid.astype(np.uint8).copy()
        self.rows, self.cols = grid.shape
        self.diagonal = diagonal
        self.prevent_corner_cutting = prevent_corner_cutting
        self._km = 0.0
        self._g: Dict[Tuple, float] = {}
        self._rhs: Dict[Tuple, float] = {}
        self._U: List[Tuple] = []
        self._start = None
        self._goal = None
        self._last_start = None
        self.expanded_count = 0
        self._moves = self._build_moveset()

    @property
    def name(self) -> str:
        return "D* Lite"

    def _build_moveset(self):
        orthogonal = [(0, 1, 1.0), (1, 0, 1.0), (0, -1, 1.0), (-1, 0, 1.0)]
        if self.diagonal:
            d = 2**0.5
            orthogonal += [(1, 1, d), (1, -1, d), (-1, 1, d), (-1, -1, d)]
        return orthogonal

    def _heuristic(self, a, b):
        dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
        if self.diagonal:
            return max(dr, dc) + (2**0.5 - 1) * min(dr, dc)
        return dr + dc

    def _key(self, s):
        g_s = self._g.get(s, float("inf"))
        rhs_s = self._rhs.get(s, float("inf"))
        m = min(g_s, rhs_s)
        return (m + self._heuristic(s, self._start) + self._km, m)

    def _update_vertex(self, u):
        """Recompute rhs and re-insert into priority queue if needed."""
        if u != self._goal:
            best = float("inf")
            ur, uc = u
            for dr, dc, cost in self._moves:
                vr, vc = ur + dr, uc + dc
                if 0 <= vr < self.rows and 0 <= vc < self.cols and not self.grid[vr, vc]:
                    if self.prevent_corner_cutting and not diagonal_is_clear(
                        self.grid, ur, uc, vr, vc
                    ):
                        continue
                    candidate = self._g.get((vr, vc), float("inf")) + cost
                    if candidate < best:
                        best = candidate
            self._rhs[u] = best

        # Remove from U
        self._U = [(k, s) for k, s in self._U if s != u]
        heapq.heapify(self._U)

        if self._g.get(u, float("inf")) != self._rhs.get(u, float("inf")):
            heapq.heappush(self._U, (self._key(u), u))

    def _compute_shortest_path(self):
        self.expanded_count = 0
        while self._U:
            k_old, u = heapq.heappop(self._U)
            k_new = self._key(u)
            if k_old < k_new:
                heapq.heappush(self._U, (k_new, u))
            elif self._g.get(u, float("inf")) > self._rhs.get(u, float("inf")):
                self._g[u] = self._rhs[u]
                self.expanded_count += 1
                ur, uc = u
                for dr, dc, _ in self._moves:
                    vr, vc = ur + dr, uc + dc
                    if 0 <= vr < self.rows and 0 <= vc < self.cols:
                        self._update_vertex((vr, vc))
            else:
                g_old = self._g.get(u, float("inf"))
                self._g[u] = float("inf")
                ur, uc = u
                self._update_vertex(u)
                for dr, dc, _ in self._moves:
                    vr, vc = ur + dr, uc + dc
                    if 0 <= vr < self.rows and 0 <= vc < self.cols:
                        self._update_vertex((vr, vc))

            if self._start is not None:
                start_key = self._key(self._start)  # (float, float)
                top_key = self._U[0][0] if self._U else (float("inf"), float("inf"))
                if start_key <= top_key and self._g.get(self._start, float("inf")) == self._rhs.get(self._start, float("inf")):
                    break

    def plan(self, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """Initial plan (or re-plan after map changes)."""
        if not is_valid_point(self.grid, start) or not is_valid_point(self.grid, goal):
            return None
        if not is_valid_cell(self.grid, start) or not is_valid_cell(self.grid, goal):
            return None

        self._start = start
        self._goal = goal

        if self._last_start is not None:
            self._km += self._heuristic(self._last_start, start)
        self._last_start = start

        if not self._U:
            self._rhs[goal] = 0.0
            heapq.heappush(self._U, (self._key(goal), goal))

        self._compute_shortest_path()

        # Extract path greedily following g-values
        if self._g.get(start, float("inf")) == float("inf"):
            return None

        path = [start]
        current = start
        visited = set()
        while current != goal:
            visited.add(current)
            cr, cc = current
            best_next = None
            best_g = float("inf")
            for dr, dc, _ in self._moves:
                nr, nc = cr + dr, cc + dc
                n = (nr, nc)
                if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                    continue
                if self.grid[nr, nc] or n in visited:
                    continue
                if self.prevent_corner_cutting and not diagonal_is_clear(
                    self.grid, cr, cc, nr, nc
                ):
                    continue
                g_n = self._g.get(n, float("inf"))
                if g_n < best_g:
                    best_g = g_n
                    best_next = n
            if best_next is None:
                break
            path.append(best_next)
            current = best_next

        if current != goal:
            return None
        return path

    def update_obstacle(self, cell: Tuple[int, int], is_obstacle: bool):
        """Mark a cell as obstacle (1) or free (0) and repair the search tree."""
        r, c = cell
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return
        self.grid[r, c] = 1 if is_obstacle else 0
        self._update_vertex(cell)
        for dr, dc, _ in self._moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                self._update_vertex((nr, nc))

    def replan(self, start: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
        """Repair path after map changes (more efficient than calling plan())."""
        if self._goal is None:
            return None
        return self.plan(start, self._goal)
