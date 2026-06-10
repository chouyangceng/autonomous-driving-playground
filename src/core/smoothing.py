"""Path smoothing: shortcutting + B-spline interpolation."""

import numpy as np
from typing import List, Tuple


def _collision_free_grid(p1, p2, grid, cell_size=1.0, samples=20):
    """Check line segment on grid (0=free, 1=obstacle)."""
    for i in range(samples + 1):
        t = i / samples
        px = p1[0] + t * (p2[0] - p1[0])
        py = p1[1] + t * (p2[1] - p1[1])
        r, c = int(py / cell_size), int(px / cell_size)
        if r < 0 or c < 0 or r >= grid.shape[0] or c >= grid.shape[1]:
            return False
        if grid[r, c]:
            return False
    return True


def shortcut_smooth(path: List[Tuple], grid=None, max_iter=200) -> List[Tuple]:
    """Random shortcutting: iteratively replace sub-paths with straighter lines."""
    if len(path) < 3 or grid is None:
        return path
    path = list(path)
    for _ in range(max_iter):
        i, j = sorted(np.random.choice(len(path), 2, replace=False))
        if j - i < 2:
            continue
        if _collision_free_grid(path[i], path[j], grid):
            path = path[:i + 1] + path[j:]
    return path


def _bspline_basis(t, k, i, knots):
    """Cox-de Boor recursion for B-spline basis."""
    if k == 0:
        return 1.0 if knots[i] <= t < knots[i + 1] else 0.0
    d1 = knots[i + k] - knots[i]
    d2 = knots[i + k + 1] - knots[i + 1]
    c1 = (t - knots[i]) / d1 * _bspline_basis(t, k - 1, i, knots) if abs(d1) > 1e-10 else 0
    c2 = (knots[i + k + 1] - t) / d2 * _bspline_basis(t, k - 1, i + 1, knots) if abs(d2) > 1e-10 else 0
    return c1 + c2


def bspline_smooth(path: List[Tuple], degree: int = 3, res: int = 100) -> List[Tuple[float, float]]:
    """Fit a clamped uniform B-spline through the waypoints.

    Args:
        path: [(x, y), ...] control points
        degree: spline degree (3=cubic)
        res: number of output points

    Returns:
        List of (x, y) interpolated points
    """
    n = len(path)
    if n <= degree:
        return path

    pts = np.array(path)
    m = n + degree + 1
    knots = np.concatenate([
        np.zeros(degree),
        np.linspace(0, 1, m - 2 * degree),
        np.ones(degree),
    ])

    t_vals = np.linspace(0, 1, res)
    result = []
    for t in t_vals:
        x, y = 0.0, 0.0
        for i in range(n):
            b = _bspline_basis(t, degree, i, knots)
            x += pts[i, 0] * b
            y += pts[i, 1] * b
        result.append((x, y))
    return result
