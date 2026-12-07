"""Official-metric scoring and submission building.

Competition metric: for each test input you may submit two predictions
(``attempt_1`` and ``attempt_2``). The test output is solved if *either*
attempt is an exact match. The score is the fraction of test outputs solved,
averaged over all test inputs across all tasks.

Submission format (matches sample_submission.json):
    {task_id: [{"attempt_1": grid, "attempt_2": grid}, ...]}   # one entry per test input
"""

from __future__ import annotations

from typing import Dict, List

from .data import Task
from .grid import Grid, grids_equal

# A prediction for one test input.
Attempt = Dict[str, Grid]  # {"attempt_1": grid, "attempt_2": grid}
Submission = Dict[str, List[Attempt]]


def empty_attempt() -> Attempt:
    """A placeholder prediction (used as a safe default)."""
    return {"attempt_1": [[0]], "attempt_2": [[0]]}


def score_submission(submission: Submission, tasks: Dict[str, Task]) -> dict:
    """Score a submission against tasks that carry ground-truth test outputs.

    Returns a dict with per-output and per-task solve rates. Tasks whose test
    outputs are unknown (e.g. the hidden test set) are skipped.
    """
    total_outputs = 0
    solved_outputs = 0
    total_tasks = 0
    solved_tasks = 0

    for task_id, task in tasks.items():
        if any(p.output is None for p in task.test):
            continue  # no ground truth -> cannot score
        total_tasks += 1
        preds = submission.get(task_id, [])
        task_fully_solved = True
        for i, pair in enumerate(task.test):
            total_outputs += 1
            attempt = preds[i] if i < len(preds) else {}
            a1 = attempt.get("attempt_1")
            a2 = attempt.get("attempt_2")
            hit = (a1 is not None and grids_equal(a1, pair.output)) or (
                a2 is not None and grids_equal(a2, pair.output)
            )
            if hit:
                solved_outputs += 1
            else:
                task_fully_solved = False
        if task_fully_solved:
            solved_tasks += 1

    return {
        "score": solved_outputs / total_outputs if total_outputs else 0.0,
        "solved_outputs": solved_outputs,
        "total_outputs": total_outputs,
        "solved_tasks": solved_tasks,
        "total_tasks": total_tasks,
    }


def validate_submission(submission: Submission, tasks: Dict[str, Task]) -> List[str]:
    """Return a list of structural problems; empty list means the file is valid."""
    problems: List[str] = []
    for task_id, task in tasks.items():
        if task_id not in submission:
            problems.append(f"{task_id}: missing from submission")
            continue
        preds = submission[task_id]
        if len(preds) != len(task.test):
            problems.append(
                f"{task_id}: expected {len(task.test)} test prediction(s), got {len(preds)}"
            )
        for i, attempt in enumerate(preds):
            for key in ("attempt_1", "attempt_2"):
                if key not in attempt:
                    problems.append(f"{task_id}[{i}]: missing {key}")
    return problems
