"""Grid type alias and small utilities.

A grid is a 2D list of integers in 0-9 (each integer is an arbitrary color).
We keep the canonical representation as nested Python lists, matching the
competition JSON exactly, and convert to numpy only where convenient.
"""

from __future__ import annotations

from typing import List

import numpy as np

# A grid as it appears in the competition JSON: rows of integer color codes.
Grid = List[List[int]]


def to_array(grid: Grid) -> np.ndarray:
    """Convert a JSON grid to a 2D int numpy array."""
    return np.asarray(grid, dtype=np.int64)


def to_grid(array: np.ndarray) -> Grid:
    """Convert a 2D numpy array back to the JSON grid representation."""
    return array.astype(int).tolist()


def shape(grid: Grid) -> tuple[int, int]:
    """Return (rows, cols) of a grid."""
    return (len(grid), len(grid[0]) if grid else 0)


def grids_equal(a: Grid, b: Grid) -> bool:
    """Exact equality used by the competition metric (shape + every cell)."""
    return a == b
