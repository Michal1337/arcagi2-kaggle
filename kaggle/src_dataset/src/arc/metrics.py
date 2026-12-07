"""Code-only quality and style metrics for ARC puzzles (no LLM in the loop).

A *puzzle* here is just a list of (input, output) grid pairs — the common
denominator between competition tasks (train + solved test pairs) and the NVARC
synthetic corpus (each JSON file is a bare list of pairs). Everything below is
computable in pure numpy + stdlib so it can stream over millions of puzzles on
the cluster.

Three layers:

1. ``puzzle_flags``    — hard defect detectors (contradictions, degeneracy,
                         trivially-solvable rules). A flagged puzzle is either
                         broken or near-worthless as SFT data.
2. ``puzzle_features`` — a numeric style/difficulty fingerprint (grid sizes,
                         palette, objects, symmetry, IO relations...).
3. ``Reference``       — feature distributions fitted on the real training
                         tasks; gives every synthetic puzzle an *atypicality*
                         score (robust z, higher = less ARC-like) and a
                         corpus-level per-feature Wasserstein shift report.

``canonical_hash`` / ``pair_hash`` are D8 x color-relabel invariant digests for
dedup and eval-contamination screening (NVARC augmentations are exactly D8 +
color permutation + pair shuffle, so collisions catch them).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, deque
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .data import Pair, Task
from .grid import Grid, to_array
from .solvers import (
    _colormap_candidate,
    _fits_all_train,
    _geometric_candidates,
    _tiling_candidate,
)

PairList = List[Tuple[Grid, Grid]]

MAX_DIM = 30  # ARC grids are at most 30x30


# ---------------------------------------------------------------------------
# Basic validity
# ---------------------------------------------------------------------------

def is_wellformed(grid: object) -> bool:
    """Rectangular, non-empty, ints in 0-9, dims within 1..MAX_DIM."""
    if not isinstance(grid, list) or not grid:
        return False
    if not all(isinstance(r, list) and r for r in grid):
        return False
    w = len(grid[0])
    if len(grid) > MAX_DIM or w > MAX_DIM:
        return False
    for row in grid:
        if len(row) != w:
            return False
        for v in row:
            if not isinstance(v, int) or isinstance(v, bool) or not 0 <= v <= 9:
                return False
    return True


# ---------------------------------------------------------------------------
# Per-grid primitives
# ---------------------------------------------------------------------------

def _background(g: np.ndarray) -> int:
    """Most frequent color (ARC convention: usually 0, but not always)."""
    return int(np.bincount(g.ravel(), minlength=10).argmax())


try:  # scipy is ~5x faster here; the BFS fallback keeps us dependency-light
    from scipy import ndimage as _ndimage
    _STRUCT8 = np.ones((3, 3), dtype=bool)
except ImportError:  # pragma: no cover - exercised only without scipy
    _ndimage = None


def _components(g: np.ndarray, background: int) -> List[int]:
    """Sizes of 8-connected same-color components, excluding the background."""
    if _ndimage is not None:
        sizes: List[int] = []
        for color in np.unique(g):
            if color == background:
                continue
            labeled, n = _ndimage.label(g == color, structure=_STRUCT8)
            if n:
                sizes.extend(np.bincount(labeled.ravel())[1:].tolist())
        return sizes
    h, w = g.shape
    seen = np.zeros((h, w), dtype=bool)
    sizes: List[int] = []
    for i in range(h):
        for j in range(w):
            if seen[i, j] or g[i, j] == background:
                continue
            color = g[i, j]
            size = 0
            q = deque([(i, j)])
            seen[i, j] = True
            while q:
                y, x = q.popleft()
                size += 1
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if (0 <= ny < h and 0 <= nx < w and not seen[ny, nx]
                                and g[ny, nx] == color):
                            seen[ny, nx] = True
                            q.append((ny, nx))
            sizes.append(size)
    return sizes


def _entropy(g: np.ndarray) -> float:
    """Shannon entropy (bits) of the color histogram."""
    counts = np.bincount(g.ravel(), minlength=10).astype(float)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _symmetry(g: np.ndarray) -> float:
    """Best cell-match fraction under mirror/180-rotation (1.0 = symmetric)."""
    return float(max(
        (g == np.fliplr(g)).mean(),
        (g == np.flipud(g)).mean(),
        (g == np.rot90(g, 2)).mean(),
    ))


def _size_relation(si: Tuple[int, int], so: Tuple[int, int]) -> str:
    """Classify how the output shape relates to the input shape."""
    if si == so:
        return "equal"
    if so == si[::-1]:
        return "transposed"
    if so[0] % si[0] == 0 and so[1] % si[1] == 0:
        return "int_up"
    if si[0] % so[0] == 0 and si[1] % so[1] == 0:
        return "int_down"
    return "other"


# ---------------------------------------------------------------------------
# Quality flags
# ---------------------------------------------------------------------------

def _trivial_rule(pairs: PairList) -> str:
    """Name of a baseline transform consistent with every pair, or ''."""
    task = Task("", [Pair(i, o) for i, o in pairs], [])
    named = list(zip(
        ["identity", "rot90", "rot180", "rot270", "fliplr", "flipud",
         "transpose", "anti_transpose"],
        _geometric_candidates(),
    ))
    for builder, name in ((_tiling_candidate, "tiling"), (_colormap_candidate, "colormap")):
        c = builder(task)
        if c is not None:
            named.append((name, c))
    for name, c in named:
        try:
            if _fits_all_train(c, task):
                return name
        except Exception:
            continue
    return ""


def puzzle_flags(pairs: PairList) -> Dict[str, object]:
    """Hard defect flags. ``malformed`` short-circuits the rest."""
    for i, o in pairs:
        if not (is_wellformed(i) and is_wellformed(o)):
            return {"malformed": True, "contradiction": False,
                    "duplicate_pair": False, "all_identity": False,
                    "constant_output": False, "single_pair": len(pairs) < 2,
                    "trivial_rule": ""}

    by_input: Dict[str, str] = {}
    contradiction = duplicate_pair = False
    pair_keys = set()
    for i, o in pairs:
        ki, ko = json.dumps(i), json.dumps(o)
        if by_input.setdefault(ki, ko) != ko:
            contradiction = True  # same input, different output: no single rule
        if (ki, ko) in pair_keys:
            duplicate_pair = True
        pair_keys.add((ki, ko))

    inputs_distinct = len(by_input) > 1
    return {
        "malformed": False,
        "contradiction": contradiction,
        "duplicate_pair": duplicate_pair,
        "all_identity": all(i == o for i, o in pairs),
        "constant_output": inputs_distinct and len({json.dumps(o) for _, o in pairs}) == 1,
        "single_pair": len(pairs) < 2,
        "trivial_rule": _trivial_rule(pairs),
    }


# ---------------------------------------------------------------------------
# Style / difficulty features
# ---------------------------------------------------------------------------

FEATURE_NAMES = [
    "n_pairs", "in_h", "in_w", "out_h", "out_w",
    "in_ncolors", "out_ncolors", "in_bg_frac", "out_bg_frac",
    "in_ncomp", "out_ncomp", "in_comp_size",
    "in_entropy", "out_entropy", "in_sym", "out_sym",
    "same_shape_frac", "out_shape_constant", "change_frac", "new_color_frac",
    "size_rel_agreement", "palette_agreement",
]


def puzzle_features(pairs: PairList) -> Dict[str, float]:
    """Numeric fingerprint of a puzzle (means over its pairs).

    Assumes well-formed grids — check ``puzzle_flags`` first.
    """
    per: Dict[str, List[float]] = {k: [] for k in FEATURE_NAMES}
    size_rels: List[str] = []
    introduced_sets: List[frozenset] = []
    out_shapes = set()

    for gi_raw, go_raw in pairs:
        gi, go = to_array(gi_raw), to_array(go_raw)
        bi, bo = _background(gi), _background(go)
        ci = set(np.unique(gi).tolist())
        co = set(np.unique(go).tolist())
        comps_i = _components(gi, bi)
        comps_o = _components(go, bo)

        per["in_h"].append(gi.shape[0]);  per["in_w"].append(gi.shape[1])
        per["out_h"].append(go.shape[0]); per["out_w"].append(go.shape[1])
        per["in_ncolors"].append(len(ci)); per["out_ncolors"].append(len(co))
        per["in_bg_frac"].append(float((gi == bi).mean()))
        per["out_bg_frac"].append(float((go == bo).mean()))
        per["in_ncomp"].append(len(comps_i)); per["out_ncomp"].append(len(comps_o))
        per["in_comp_size"].append(float(np.mean(comps_i)) if comps_i else 0.0)
        per["in_entropy"].append(_entropy(gi)); per["out_entropy"].append(_entropy(go))
        per["in_sym"].append(_symmetry(gi)); per["out_sym"].append(_symmetry(go))

        same = gi.shape == go.shape
        per["same_shape_frac"].append(float(same))
        per["change_frac"].append(float((gi != go).mean()) if same else 1.0)
        new = co - ci
        n_new = int(np.isin(go, list(new)).sum()) if new else 0
        per["new_color_frac"].append(n_new / go.size)

        size_rels.append(_size_relation(gi.shape, go.shape))
        introduced_sets.append(frozenset(new))
        out_shapes.add(go.shape)

    def modal_frac(items: Sequence) -> float:
        return Counter(items).most_common(1)[0][1] / len(items)

    feats = {k: float(np.mean(v)) for k, v in per.items() if v}
    feats["n_pairs"] = float(len(pairs))
    feats["out_shape_constant"] = float(len(out_shapes) == 1)
    feats["size_rel_agreement"] = modal_frac(size_rels)
    feats["palette_agreement"] = modal_frac(introduced_sets)
    return feats


# ---------------------------------------------------------------------------
# Augmentation-invariant hashing (dedup / contamination)
# ---------------------------------------------------------------------------

_D8 = [
    lambda g: g,
    lambda g: np.rot90(g, 1), lambda g: np.rot90(g, 2), lambda g: np.rot90(g, 3),
    lambda g: np.fliplr(g), lambda g: np.flipud(g),
    lambda g: g.T, lambda g: g[::-1, ::-1].T,
]


def _canon_serialize(grids: List[np.ndarray]) -> List[str]:
    """Serialize grids with colors relabeled by global frequency.

    Ties in frequency fall back to the raw color value, so two puzzles whose
    palettes differ only within an exact frequency tie may hash apart — an
    acceptable false-negative for dedup screening.
    """
    counts: Counter = Counter()
    for g in grids:
        counts.update(g.ravel().tolist())
    order = sorted(counts, key=lambda c: (-counts[c], c))
    relabel = np.zeros(10, dtype=np.int64)
    for new, old in enumerate(order):
        relabel[old] = new
    return ["|".join(",".join(map(str, row)) for row in relabel[g]) for g in grids]


def canonical_hash(pairs: PairList) -> str:
    """Digest invariant to D8 transforms, color permutation, and pair order."""
    best = None
    arrs = [(to_array(i), to_array(o)) for i, o in pairs]
    for t in _D8:
        grids = [g for i, o in arrs for g in (t(i), t(o))]
        ser = _canon_serialize(grids)
        pair_ser = sorted(f"{ser[k]}->{ser[k + 1]}" for k in range(0, len(ser), 2))
        digest = hashlib.md5(";".join(pair_ser).encode()).hexdigest()
        best = digest if best is None or digest < best else best
    return best  # type: ignore[return-value]


def pair_hash(inp: Grid, out: Grid) -> str:
    """Canonical digest of a single IO pair (for pair-level contamination)."""
    gi, go = to_array(inp), to_array(out)
    best = None
    for t in _D8:
        ser = _canon_serialize([t(gi), t(go)])
        digest = hashlib.md5(f"{ser[0]}->{ser[1]}".encode()).hexdigest()
        best = digest if best is None or digest < best else best
    return best  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Reference distributions + typicality
# ---------------------------------------------------------------------------

_N_QUANTILES = 256


class Reference:
    """Feature distributions of a reference corpus (the real training tasks).

    Stores per-feature quantile sketches; scores puzzles by robust z against
    the reference median/MAD and corpora by normalized Wasserstein-1 shift.
    """

    def __init__(self, quantiles: Dict[str, List[float]]):
        self.quantiles = quantiles
        self.median = {k: q[len(q) // 2] for k, q in quantiles.items()}
        self.scale = {}
        for k, q in quantiles.items():
            arr = np.asarray(q)
            mad = np.median(np.abs(arr - self.median[k]))
            iqr = np.percentile(arr, 75) - np.percentile(arr, 25)
            tail = (np.percentile(arr, 99) - np.percentile(arr, 1)) / 4.65
            # Floor keeps near-constant features (e.g. agreement scores that are
            # 1.0 for most real tasks) from blowing up z / W1 to absurd values.
            floor = 0.05 * max(1.0, abs(self.median[k]))
            self.scale[k] = float(max(1.4826 * mad, iqr / 1.349, tail, floor))

    @classmethod
    def fit(cls, feature_rows: Iterable[Dict[str, float]]) -> "Reference":
        cols: Dict[str, List[float]] = {k: [] for k in FEATURE_NAMES}
        for row in feature_rows:
            for k in FEATURE_NAMES:
                cols[k].append(row[k])
        probs = np.linspace(0, 1, _N_QUANTILES)
        return cls({k: np.quantile(np.asarray(v), probs).tolist()
                    for k, v in cols.items() if v})

    def atypicality(self, feats: Dict[str, float]) -> float:
        """Mean clipped robust |z| across features. ~<1 is ARC-like."""
        zs = [min(abs(feats[k] - self.median[k]) / self.scale[k], 10.0)
              for k in self.quantiles]
        return float(np.mean(zs))

    def corpus_shift(self, feature_rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
        """Per-feature Wasserstein-1 distance to the reference, in robust-scale
        units (0 = identical distribution, >1 = shifted by a typical spread)."""
        probs = np.linspace(0, 1, _N_QUANTILES)
        shifts = {}
        for k, ref_q in self.quantiles.items():
            vals = np.asarray([r[k] for r in feature_rows])
            corpus_q = np.quantile(vals, probs)
            w1 = float(np.mean(np.abs(corpus_q - np.asarray(ref_q))))
            shifts[k] = w1 / self.scale[k]
        return shifts

    # -- persistence ---------------------------------------------------------

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"quantiles": self.quantiles}, f)

    @classmethod
    def load(cls, path: str) -> "Reference":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f)["quantiles"])


# ---------------------------------------------------------------------------
# One-call scoring
# ---------------------------------------------------------------------------

def score_puzzle(pairs: PairList, ref: Optional[Reference] = None) -> Dict[str, object]:
    """Flags + features + hash (+ atypicality when a reference is given)."""
    row: Dict[str, object] = dict(puzzle_flags(pairs))
    if not row["malformed"]:
        feats = puzzle_features(pairs)
        row.update(feats)
        row["canonical_hash"] = canonical_hash(pairs)
        if ref is not None:
            row["atypicality"] = ref.atypicality(feats)
    return row


def task_pairs(task: Task, include_test: bool = True) -> PairList:
    """Flatten a competition Task into the pair-list form used here."""
    pairs = [(p.input, p.output) for p in task.train if p.output is not None]
    if include_test:
        pairs += [(p.input, p.output) for p in task.test if p.output is not None]
    return pairs
