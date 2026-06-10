"""PRM (Probabilistic Roadmap) multi-query path planner.

Builds a roadmap in continuous 2D space offline, then answers multiple
queries by searching the roadmap with A*. Ideal for static environments
where you plan many paths (e.g. warehouse AMR fleets).
"""

import heapq
import numpy as np
from typing import List, Tuple, Optional, Dict
from ..core.base import BasePlanner


class PRMNode:
    __slots__ = ("x", "y", "edges")
    def __init__(self, x: float, y: float):
        self.x, self.y = x, y
        self.edges: List[Tuple["PRMNode", float]] = []


class PRMPlanner(BasePlanner):
    """Roadmap-based planner: sample → connect → A* search.

    Builds the roadmap once and caches it for subsequent queries.
    """

    def __init__(
        self,
        obstacles: List[Tuple[float, float, float]],
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        n_samples: int = 300,
        k_nearest: int = 8,
        collision_margin: float = 0.15,
    ):
        self.obstacles = obstacles
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.n_samples = n_samples
        self.k_nearest = k_nearest
        self.margin = collision_margin
        self.roadmap: Dict[Tuple, PRMNode] = {}
        self._built = False
        self.expanded_count = 0

    @property
    def name(self) -> str:
        return f"PRM (n={self.n_samples})"

    def _sample_free(self) -> Optional[Tuple[float, float]]:
        for _ in range(200):
            x = np.random.uniform(self.x_min, self.x_max)
            y = np.random.uniform(self.y_min, self.y_max)
            if self._point_free(x, y):
                return (x, y)
        return None

    def _point_free(self, x: float, y: float) -> bool:
        for cx, cy, r in self.obstacles:
            if (x - cx) ** 2 + (y - cy) ** 2 < (r + self.margin) ** 2:
                return False
        return True

    def _segment_free(self, x1, y1, x2, y2) -> bool:
        for i in range(11):
            t = i / 10.0
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            if not self._point_free(px, py):
                return False
        return True

    def build_roadmap(self):
        """Sample nodes and connect k-nearest neighbors (call once)."""
        self.roadmap.clear()
        for _ in range(self.n_samples):
            pt = self._sample_free()
            if pt is not None:
                self.roadmap[pt] = PRMNode(*pt)

        nodes = list(self.roadmap.values())
        for i, a in enumerate(nodes):
            dists = []
            for j, b in enumerate(nodes):
                if i == j:
                    continue
                d = (a.x - b.x) ** 2 + (a.y - b.y) ** 2
                dists.append((d, b))
            dists.sort(key=lambda t: t[0])
            for d, b in dists[:self.k_nearest]:
                if self._segment_free(a.x, a.y, b.x, b.y):
                    sd = d ** 0.5
                    a.edges.append((b, sd))
                    b.edges.append((a, sd))
        self._built = True

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        if not self._built:
            self.build_roadmap()

        if not self._point_free(*start) or not self._point_free(*goal):
            return None

        # Add start/goal temporarily
        start_node = PRMNode(*start)
        goal_node = PRMNode(*goal)
        for n in list(self.roadmap.values()):
            d_s = ((n.x - start[0]) ** 2 + (n.y - start[1]) ** 2) ** 0.5
            d_g = ((n.x - goal[0]) ** 2 + (n.y - goal[1]) ** 2) ** 0.5
            neigh_limit = max(self.k_nearest * 3, 20)
            if d_s < 5.0 and self._segment_free(start[0], start[1], n.x, n.y):
                start_node.edges.append((n, d_s))
                n.edges.append((start_node, d_s))
            if d_g < 5.0 and self._segment_free(goal[0], goal[1], n.x, n.y):
                goal_node.edges.append((n, d_g))
                n.edges.append((goal_node, d_g))

        # A* on roadmap
        open_set = [(0.0, id(start_node), start_node)]
        g_score = {id(start_node): 0.0}
        came_from = {}
        closed = set()
        self.expanded_count = 0

        while open_set:
            _, _, current = heapq.heappop(open_set)

            if current is goal_node:
                path = [(goal_node.x, goal_node.y)]
                cur = current
                while id(cur) in came_from:
                    cur = came_from[id(cur)]
                    path.append((cur.x, cur.y))
                # Clean up temp connections
                self._cleanup_temp(start_node, goal_node)
                return path[::-1]

            cid = id(current)
            if cid in closed:
                continue
            closed.add(cid)
            self.expanded_count += 1

            for neighbor, cost in current.edges:
                nid = id(neighbor)
                tentative_g = g_score[cid] + cost
                if tentative_g < g_score.get(nid, float("inf")):
                    g_score[nid] = tentative_g
                    came_from[nid] = current
                    h = ((neighbor.x - goal[0]) ** 2 + (neighbor.y - goal[1]) ** 2) ** 0.5
                    heapq.heappush(open_set, (tentative_g + h, nid, neighbor))

        self._cleanup_temp(start_node, goal_node)
        return None

    def _cleanup_temp(self, start_node, goal_node):
        for n in list(self.roadmap.values()):
            n.edges = [(nb, c) for nb, c in n.edges if nb not in (start_node, goal_node)]
