"""Deterministic baseline solvers.

The strategy is "program search lite": a library of parameter-free candidate
transforms is tried against every training pair of a task. Transforms that
reproduce all training outputs are assumed to be the task's rule and are applied
to the test input. The first two *distinct* surviving predictions become
``attempt_1`` / ``attempt_2``; if nothing fits we fall back to identity and the
most common training output shape.

This solves only the simplest tasks (flips, rotations, tiling, recolor) but
gives a valid, non-trivial submission and a clean place to plug in stronger
solvers (e.g. an LLM-based reasoning model) later.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, List, Optional

import numpy as np

from .data import Task
from .grid import Grid, to_array, to_grid

# A candidate is a function from a numpy grid to a numpy grid (or None if N/A).
Candidate = Callable[[np.ndarray], Optional[np.ndarray]]


def _geometric_candidates() -> List[Candidate]:
    return [
        lambda g: g,                                  # identity
        lambda g: np.rot90(g, 1),
        lambda g: np.rot90(g, 2),
        lambda g: np.rot90(g, 3),
        lambda g: np.fliplr(g),
        lambda g: np.flipud(g),
        lambda g: g.T,                                # transpose
        lambda g: g[::-1, ::-1].T,                    # anti-transpose
    ]


def _tiling_candidate(task: Task) -> Optional[Candidate]:
    """If every train output is the input tiled by a fixed (r, c) factor, learn it."""
    factors = set()
    for pair in task.train:
        gi, go = to_array(pair.input), to_array(pair.output)
        if go.shape[0] % gi.shape[0] or go.shape[1] % gi.shape[1]:
            return None
        factors.add((go.shape[0] // gi.shape[0], go.shape[1] // gi.shape[1]))
    if len(factors) != 1:
        return None
    fr, fc = factors.pop()
    if (fr, fc) == (1, 1):
        return None
    return lambda g: np.tile(g, (fr, fc))


def _colormap_candidate(task: Task) -> Optional[Candidate]:
    """If the rule is a consistent per-color remap with unchanged shape, learn it."""
    mapping: dict[int, int] = {}
    for pair in task.train:
        gi, go = to_array(pair.input), to_array(pair.output)
        if gi.shape != go.shape:
            return None
        for a, b in zip(gi.ravel().tolist(), go.ravel().tolist()):
            if mapping.setdefault(a, b) != b:
                return None  # inconsistent mapping

    def apply(g: np.ndarray) -> np.ndarray:
        out = g.copy()
        for a, b in mapping.items():
            out[g == a] = b
        return out

    return apply


def _fits_all_train(candidate: Candidate, task: Task) -> bool:
    for pair in task.train:
        pred = candidate(to_array(pair.input))
        if pred is None or pred.tolist() != pair.output:
            return False
    return True


def solve(task: Task) -> List[dict]:
    """Return one {"attempt_1", "attempt_2"} dict per test input of the task."""
    candidates: List[Candidate] = list(_geometric_candidates())
    for builder in (_tiling_candidate, _colormap_candidate):
        c = builder(task)
        if c is not None:
            candidates.append(c)

    fitting = [c for c in candidates if _fits_all_train(c, task)]

    # Fallback prediction: the most common training-output grid, else the input.
    output_counts = Counter(
        tuple(map(tuple, p.output)) for p in task.train if p.output is not None
    )
    most_common = output_counts.most_common(1)[0][0] if output_counts else None

    results: List[dict] = []
    for pair in task.test:
        gi = to_array(pair.input)
        preds: List[Grid] = []
        for c in fitting:
            out = to_grid(c(gi))
            if out not in preds:
                preds.append(out)
            if len(preds) == 2:
                break

        # Pad to two distinct-ish attempts using sensible fallbacks.
        while len(preds) < 2:
            if not preds:
                preds.append(pair.input)              # identity
            elif most_common is not None and [list(r) for r in most_common] not in preds:
                preds.append([list(r) for r in most_common])
            else:
                preds.append(pair.input)
        results.append({"attempt_1": preds[0], "attempt_2": preds[1]})
    return results
