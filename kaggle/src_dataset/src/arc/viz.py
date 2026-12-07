"""Matplotlib visualization for ARC grids and tasks.

The 10 ARC colors use the conventional palette from the ARC viewer so plots
look familiar. Import lazily — matplotlib is only needed for exploration.
"""

from __future__ import annotations

from typing import Optional

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt

from .data import Task
from .grid import Grid

# Conventional ARC color palette indexed 0-9.
_ARC_COLORS = [
    "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
    "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
]
_CMAP = mcolors.ListedColormap(_ARC_COLORS)
_NORM = mcolors.BoundaryNorm(range(11), _CMAP.N)


def show_grid(grid: Grid, ax=None, title: Optional[str] = None):
    """Render a single grid on an axis (creates one if not given)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(grid, cmap=_CMAP, norm=_NORM)
    ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def show_task(task: Task, show_test_output: bool = True):
    """Plot all train pairs and test inputs of a task in a grid layout."""
    n = len(task.train) + len(task.test)
    fig, axes = plt.subplots(2, n, figsize=(2.2 * n, 4.6))
    if n == 1:
        axes = axes.reshape(2, 1)

    for i, pair in enumerate(task.train):
        show_grid(pair.input, axes[0, i], f"train {i} in")
        show_grid(pair.output, axes[1, i], f"train {i} out")

    for j, pair in enumerate(task.test):
        col = len(task.train) + j
        show_grid(pair.input, axes[0, col], f"test {j} in")
        if show_test_output and pair.output is not None:
            show_grid(pair.output, axes[1, col], f"test {j} out")
        else:
            axes[1, col].axis("off")

    fig.suptitle(task.task_id, fontsize=11)
    fig.tight_layout()
    return fig
