"""RRT (Rapidly-exploring Random Tree) path planner for continuous 2D space."""

import numpy as np
from typing import List, Tuple, Optional

from ..core.base import BasePlanner


class RRTNode:
    __slots__ = ("x", "y", "parent")
    def __init__(self, x: float, y: float, parent=None):
        self.x, self.y, self.parent = x, y, parent

    def __iter__(self):
        yield self.x
        yield self.y


class RRTPlanner(BasePlanner):
    """Basic RRT with step-extension and goal biasing."""

    @property
    def name(self) -> str:
        return "RRT"

    def __init__(
        self,
        obstacles: List[Tuple[float, float, float]],  # (cx, cy, radius)
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        step_size: float = 0.5,
        goal_sample_rate: float = 0.1,
        max_iter: int = 5000,
        collision_margin: float = 0.15,
    ):
        self.obstacles = obstacles
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.max_iter = max_iter
        self.margin = collision_margin

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        nodes = [RRTNode(*start)]
        goal_node = RRTNode(*goal)

        for _ in range(self.max_iter):
            # Goal-biased sampling
            if np.random.random() < self.goal_sample_rate:
                sx, sy = goal
            else:
                sx = np.random.uniform(self.x_min, self.x_max)
                sy = np.random.uniform(self.y_min, self.y_max)

            nearest = nodes[self._nearest_idx(nodes, sx, sy)]
            dx, dy = sx - nearest.x, sy - nearest.y
            dist = (dx ** 2 + dy ** 2) ** 0.5
            if dist < 1e-6:
                continue

            # Step extension
            new_x = nearest.x + dx / dist * min(self.step_size, dist)
            new_y = nearest.y + dy / dist * min(self.step_size, dist)

            if self._collision_free(nearest.x, nearest.y, new_x, new_y):
                new_node = RRTNode(new_x, new_y, nearest)
                nodes.append(new_node)

                if ((new_x - goal[0]) ** 2 + (new_y - goal[1]) ** 2) ** 0.5 <= self.step_size:
                    if self._collision_free(new_x, new_y, goal[0], goal[1]):
                        goal_node.parent = new_node
                        return self._reconstruct(goal_node)

        return None

    def _nearest_idx(self, nodes: List[RRTNode], x: float, y: float) -> int:
        min_idx, min_dist = 0, float("inf")
        for i, n in enumerate(nodes):
            d = (n.x - x) ** 2 + (n.y - y) ** 2
            if d < min_dist:
                min_dist, min_idx = d, i
        return min_idx

    def _collision_free(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        """Check line segment vs circular obstacles (10-sample interpolation)."""
        samples = 10
        for i in range(samples + 1):
            t = i / samples
            px = x1 + t * (x2 - x1)
            py = y1 + t * (y2 - y1)
            for cx, cy, r in self.obstacles:
                if (px - cx) ** 2 + (py - cy) ** 2 < (r + self.margin) ** 2:
                    return False
        return True

    def _reconstruct(self, node: RRTNode) -> List[Tuple[float, float]]:
        path = []
        while node is not None:
            path.append((node.x, node.y))
            node = node.parent
        return path[::-1]
