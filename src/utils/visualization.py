"""Visualization utilities for path planning algorithms."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from typing import List, Tuple, Optional


class Visualizer:
    """Matplotlib-based visualization for 2D planning results."""

    def __init__(self, title: str = "Path Planner"):
        self.fig, self.ax = plt.subplots(figsize=(10, 8))
        self.ax.set_aspect("equal")
        self.ax.set_title(title)
        self.ax.set_xlabel("X [m]")
        self.ax.set_ylabel("Y [m]")

    def draw_grid(self, grid: np.ndarray, alpha: float = 0.3):
        """Overlay binary occupancy grid as grayscale background."""
        self.ax.imshow(grid, origin="lower", cmap="gray_r",
                       extent=[0, grid.shape[1], 0, grid.shape[0]], alpha=alpha)

    def draw_circle_obstacles(self, obstacles: List[Tuple[float, float, float]],
                               color: str = "red", alpha: float = 0.4):
        for cx, cy, r in obstacles:
            self.ax.add_patch(patches.Circle((cx, cy), r, fc=color, alpha=alpha, ec="darkred"))

    def draw_path(self, path, color: str = "lime", lw: float = 2.5, label: str = "Path"):
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        self.ax.plot(xs, ys, color=color, lw=lw, label=label)

    def draw_path_with_heading(self, path, color: str = "lime", lw: float = 2.0,
                                label: str = "Hybrid A*", arrow_every: int = 5):
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        self.ax.plot(xs, ys, color=color, lw=lw, label=label)
        for i, (x, y, theta) in enumerate(path):
            if i % arrow_every == 0:
                self.ax.arrow(x, y, 0.15 * np.cos(theta), 0.15 * np.sin(theta),
                              head_width=0.12, fc=color, ec=color, alpha=0.8)

    def draw_points(self, points, marker: str = "o", color: str = "blue",
                    size: float = 80, label: str = "Nodes"):
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        self.ax.scatter(xs, ys, c=color, s=size, marker=marker, label=label, zorder=3)

    def mark_start_goal(self, start, goal):
        self.ax.scatter(*start, c="cyan", s=200, marker="o", edgecolors="black",
                        linewidth=1.5, label="Start", zorder=5)
        self.ax.scatter(*goal, c="magenta", s=200, marker="*", edgecolors="black",
                        linewidth=1.5, label="Goal", zorder=5)

    def legend(self):
        self.ax.legend(loc="upper right")

    def show(self):
        plt.tight_layout()
        plt.show()

    def save(self, path: str, dpi: int = 150):
        plt.tight_layout()
        self.fig.savefig(path, dpi=dpi, bbox_inches="tight")

    # ----- animation helpers -----

    def init_anim(self):
        """Clear axes for animation frame."""
        self.ax.clear()
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("X [m]")
        self.ax.set_ylabel("Y [m]")

    def draw_anim_grid(self, grid, alpha=0.25):
        self.ax.imshow(grid, origin="lower", cmap="gray_r",
                       extent=[0, grid.shape[1], 0, grid.shape[0]], alpha=alpha)

    def draw_anim_obstacles(self, obstacles):
        for cx, cy, r in obstacles:
            self.ax.add_patch(patches.Circle((cx, cy), r, fc="red", alpha=0.35, ec="darkred"))

    def draw_anim_tree(self, nodes, edges, color="blue", alpha=0.15):
        for parent_idx, child_idx in edges:
            px, py = nodes[parent_idx][0], nodes[parent_idx][1]
            cx, cy = nodes[child_idx][0], nodes[child_idx][1]
            self.ax.plot([px, cx], [py, cy], color=color, lw=0.5, alpha=alpha)

    def draw_anim_path(self, path, color="lime", lw=2.5):
        if len(path) < 2:
            return
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        self.ax.plot(xs, ys, color=color, lw=lw)

    def draw_anim_point(self, point, color="cyan", size=80, marker="o"):
        self.ax.scatter(*point, c=color, s=size, marker=marker, zorder=5)

    def draw_anim_expanded(self, points, color="orange", size=15, alpha=0.4):
        if not points:
            return
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        self.ax.scatter(xs, ys, c=color, s=size, alpha=alpha, zorder=2)
