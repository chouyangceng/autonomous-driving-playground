"""Small safety helpers shared by occupancy-grid planners."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def is_valid_cell(grid: np.ndarray, cell: Sequence[int]) -> bool:
    """Return whether ``cell`` is a valid, free grid coordinate."""
    try:
        row, col = int(cell[0]), int(cell[1])
    except (IndexError, TypeError, ValueError):
        return False
    return 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and not bool(grid[row, col])


def is_valid_point(grid: np.ndarray, cell: Sequence[int]) -> bool:
    """Return whether ``cell`` is in bounds, independent of occupancy."""
    try:
        row, col = int(cell[0]), int(cell[1])
    except (IndexError, TypeError, ValueError):
        return False
    return 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]


def diagonal_is_clear(grid: np.ndarray, row: int, col: int, next_row: int, next_col: int) -> bool:
    """Prevent a diagonal move from squeezing through two blocked corners."""
    if row == next_row or col == next_col:
        return True
    return not bool(grid[row, next_col]) and not bool(grid[next_row, col])
