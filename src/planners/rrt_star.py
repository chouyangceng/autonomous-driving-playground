"""RRT* (RRT-Star) — asymptotically optimal sampling-based planner.

Unlike basic RRT, RRT* rewires the tree to maintain asymptotic optimality:
each new node connects to the best parent within a radius, and nearby nodes
are rewired if a better path through the new node exists.

Reference: Karaman & Frazzoli, "Sampling-based Algorithms for Optimal
Motion Planning" (2011)
"""

import numpy as np
from typing import List, Tuple, Optional
from ..core.base import BasePlanner


class RRTStarNode:
    __slots__ = ("x", "y", "parent", "cost")
    def __init__(self, x: float, y: float, parent=None, cost: float = 0.0):
        self.x, self.y, self.parent, self.cost = x, y, parent, cost


class RRTStarPlanner(BasePlanner):
    """RRT* with optimal rewire radius and goal biasing."""

    def __init__(
        self,
        obstacles: List[Tuple[float, float, float]],
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        step_size: float = 1.0,
        goal_sample_rate: float = 0.1,
        max_iter: int = 3000,
        search_radius: float = 3.0,
        collision_margin: float = 0.15,
    ):
        self.obstacles = obstacles
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.radius = search_radius
        self.margin = collision_margin
        self.expanded_count = 0

    @property
    def name(self) -> str:
        return "RRT*"

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        nodes = [RRTStarNode(*start, cost=0.0)]
        goal_node = RRTStarNode(*goal)
        best_path = None
        best_cost = float("inf")
        self.expanded_count = 0

        for _ in range(self.max_iter):
            self.expanded_count += 1

            # Goal-biased sampling
            if np.random.random() < self.goal_sample_rate:
                sx, sy = goal
            else:
                sx = np.random.uniform(self.x_min, self.x_max)
                sy = np.random.uniform(self.y_min, self.y_max)

            # Find nearest node
            nearest = nodes[self._nearest_idx(nodes, sx, sy)]
            dx, dy = sx - nearest.x, sy - nearest.y
            dist = (dx**2 + dy**2)**0.5
            if dist < 1e-6:
                continue

            # Steer toward sample
            new_x = nearest.x + dx / dist * min(self.step_size, dist)
            new_y = nearest.y + dy / dist * min(self.step_size, dist)

            if not self._collision_free(nearest.x, nearest.y, new_x, new_y):
                continue

            # ----- RRT* core: find best parent in radius -----
            new_cost = nearest.cost + dist
            best_parent = nearest
            best_new_cost = new_cost

            for n in nodes:
                d2 = (n.x - new_x)**2 + (n.y - new_y)**2
                if d2 < self.radius**2 and d2 > 1e-6:
                    d = d2**0.5
                    candidate_cost = n.cost + d
                    if candidate_cost < best_new_cost:
                        if self._collision_free(n.x, n.y, new_x, new_y):
                            best_parent = n
                            best_new_cost = candidate_cost

            new_node = RRTStarNode(new_x, new_y, best_parent, best_new_cost)
            nodes.append(new_node)

            # ----- RRT* rewire: improve neighbors through new node -----
            for n in nodes:
                if n is new_node:
                    continue
                d2 = (n.x - new_x)**2 + (n.y - new_y)**2
                if d2 < self.radius**2:
                    d = d2**0.5
                    if best_new_cost + d < n.cost:
                        if self._collision_free(new_x, new_y, n.x, n.y):
                            n.parent = new_node
                            n.cost = best_new_cost + d

            # Check goal connection
            dg = ((new_x - goal[0])**2 + (new_y - goal[1])**2)**0.5
            if dg <= self.step_size:
                if self._collision_free(new_x, new_y, goal[0], goal[1]):
                    path_cost = best_new_cost + dg
                    if path_cost < best_cost:
                        goal_node.parent = new_node
                        goal_node.cost = path_cost
                        best_cost = path_cost
                        best_path = self._reconstruct(goal_node)

        return best_path

    def _nearest_idx(self, nodes: List[RRTStarNode], x: float, y: float) -> int:
        min_idx, min_dist = 0, float("inf")
        for i, n in enumerate(nodes):
            d = (n.x - x)**2 + (n.y - y)**2
            if d < min_dist:
                min_dist, min_idx = d, i
        return min_idx

    def _collision_free(self, x1, y1, x2, y2):
        for i in range(11):
            t = i / 10.0
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            for cx, cy, r in self.obstacles:
                if (px - cx)**2 + (py - cy)**2 < (r + self.margin)**2:
                    return False
        return True

    def _reconstruct(self, node: RRTStarNode) -> List[Tuple[float, float]]:
        path = []
        while node is not None:
            path.append((node.x, node.y))
            node = node.parent
        return path[::-1]
