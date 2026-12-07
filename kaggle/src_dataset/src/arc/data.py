"""Loading ARC-AGI-2 datasets.

The competition ships paired files:
  - ``*_challenges.json``: {task_id: {"train": [{input, output}...],
                                      "test":  [{input}...]}}
  - ``*_solutions.json`` : {task_id: [output_grid, ...]}  (one per test input)

Test challenges have no public solutions. Training and evaluation challenges do.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from .grid import Grid

# Resolve the data directory relative to the repo root, overridable via env var.
# On Kaggle the data lives at /kaggle/input/arc-prize-2026-arc-agi-2.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("ARC_DATA_DIR", os.path.join(_REPO_ROOT, "data", "raw"))

# Logical dataset name -> (challenges file, solutions file or None).
DATASETS: Dict[str, tuple[str, Optional[str]]] = {
    "training": ("arc-agi_training_challenges.json", "arc-agi_training_solutions.json"),
    "evaluation": ("arc-agi_evaluation_challenges.json", "arc-agi_evaluation_solutions.json"),
    "test": ("arc-agi_test_challenges.json", None),
}


@dataclass
class Pair:
    """A single input/output demonstration. ``output`` is None for hidden tests."""

    input: Grid
    output: Optional[Grid] = None


@dataclass
class Task:
    """One ARC task: a few train demos and one or more test inputs."""

    task_id: str
    train: List[Pair]
    test: List[Pair]


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_dataset(name: str, data_dir: Optional[str] = None) -> Dict[str, Task]:
    """Load a named dataset ("training" | "evaluation" | "test") into Tasks.

    Solutions, when available, are attached to each test Pair's ``output``.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(DATASETS)}")

    data_dir = data_dir or DATA_DIR
    challenges_file, solutions_file = DATASETS[name]
    challenges = _read_json(os.path.join(data_dir, challenges_file))
    solutions = _read_json(os.path.join(data_dir, solutions_file)) if solutions_file else {}

    tasks: Dict[str, Task] = {}
    for task_id, payload in challenges.items():
        train = [Pair(p["input"], p["output"]) for p in payload["train"]]
        sols = solutions.get(task_id)
        test = [
            Pair(p["input"], sols[i] if sols else None)
            for i, p in enumerate(payload["test"])
        ]
        tasks[task_id] = Task(task_id, train, test)
    return tasks
