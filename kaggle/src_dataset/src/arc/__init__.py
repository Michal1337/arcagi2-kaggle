"""ARC-AGI-2 competition toolkit.

Lightweight, dependency-light helpers for loading tasks, scoring with the
official metric, building submissions, and prototyping solvers.
"""

from .data import Task, load_dataset, DATASETS
from .grid import Grid

__all__ = ["Task", "load_dataset", "DATASETS", "Grid"]
