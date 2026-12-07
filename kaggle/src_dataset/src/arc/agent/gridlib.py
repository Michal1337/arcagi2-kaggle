"""Grid perception toolkit — pure numpy + stdlib, no arc.* imports.

Injected into the sandbox namespace as `gridlib` (see sandbox.py) and its
docstrings are rendered verbatim into every prompt (prompts.gridlib_reference)
as the model's ONLY API reference — keep signatures and wording stable and
self-contained. Grids are row-major, values 0-9; functions accept numpy
arrays or nested lists interchangeably via np.asarray.
"""

from __future__ import annotations

from collections import Counter, deque
from typing import Callable, Collection, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict, Union

import numpy as np

Mask = np.ndarray  # bool array, same shape as the grid it was derived from
# The types the helpers' signatures use (user 2026-10-22: "all the gridlib functions should have the standard python
# typing and what they return"); prompts.gridlib_reference prints the aliases and every TypedDict's fields.
Grid = np.ndarray  # 2-D int array, colours 0-9 (nested lists of ints work too)
Box = Tuple[int, int, int, int]  # (r0, c0, r1, c1), inclusive
Cell = Tuple[int, int]  # (r, c)


class Object(TypedDict):
    """objects(): one same-colour connected piece."""
    color: int
    mask: Mask
    bbox: Box
    size: int


class Blob(TypedDict):
    """blobs(): one multi-colour object (touching non-background cells of any colour)."""
    color: int
    colors: Dict[int, int]
    mask: Mask
    bbox: Box
    size: int
    patch: Grid


class Frame(TypedDict):
    """frames(): one one-colour rectangle."""
    color: int
    bbox: Box
    kind: Literal["solid", "frame"]
    interior: Optional[Box]


class Panels(TypedDict):
    """panels(): the separators and the panels between them."""
    colors: List[int]
    rows: List[int]
    cols: List[int]
    boxes: List[List[Box]]


class Mirror(TypedDict):
    """mirrors(): one mirror or half-turn."""
    kind: Literal["rows", "cols", "rot180"]
    map: str
    cover: float
    off: List[Cell]


class Nest(TypedDict):
    """nesting(): one object and the objects inside its holes."""
    outer: Object
    inner: List[Object]


class ObjectMatch(TypedDict):
    """match_objects(): one object of a paired with one of b (None: appeared / disappeared)."""
    a: Optional[Object]
    b: Optional[Object]
    relation: str


def _steps(connectivity) -> List[Tuple[int, int]]:
    """Neighbour offsets for connectivity 4 (edges) or 8 (edges + diagonals). Anything else raises: it used to
    mean 8 silently (a session passed 1 and 2 to dilate and lost 10-15 turns, eval-120 feedback 2026-10-07)."""
    if connectivity == 4:
        return [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        return [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    raise ValueError(f"connectivity must be 4 (edges) or 8 (edges + diagonals), not {connectivity!r}")


def connected_components(grid: Grid, connectivity: int = 8,
                         ignore_color: Union[int, str, None] = "background") -> List[Tuple[int, Mask]]:
    """Same-colour connected components as (color, mask) pairs, in reading
    order; mask = a bool array shaped like `grid`. connectivity 4 (edges) or 8
    (+ diagonals). ignore_color: the colour skipped -- by default
    background(grid), the most frequent colour; pass the real one when you
    know it (e.g. 0), or None to keep every colour. A bool mask gives the
    groups of its True cells, as colour 1 (components(mask): just the masks)."""
    g = np.asarray(grid)
    if g.dtype == bool:
        return [(1, m) for m in _components(g, connectivity)]
    if isinstance(ignore_color, str):
        ignore_color = background(g)
    h, w = g.shape
    seen = np.zeros((h, w), dtype=bool)
    steps = _steps(connectivity)
    out: List[Tuple[int, Mask]] = []
    for r in range(h):
        for c in range(w):
            if seen[r, c] or (ignore_color is not None and g[r, c] == ignore_color):
                continue
            color = int(g[r, c])
            mask = np.zeros((h, w), dtype=bool)
            q = deque([(r, c)])
            seen[r, c] = True
            mask[r, c] = True
            while q:
                y, x = q.popleft()
                for dy, dx in steps:
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < h and 0 <= nx < w and not seen[ny, nx]
                            and g[ny, nx] == color):
                        seen[ny, nx] = True
                        mask[ny, nx] = True
                        q.append((ny, nx))
            out.append((color, mask))
    return out


def components(mask: Mask, connectivity: int = 8) -> List[Mask]:
    """The connected groups of the True cells of a bool mask, one mask each,
    in reading order: components(g == 3), components(g != 0, 4)."""
    return _components(np.asarray(mask, dtype=bool), connectivity)


def _cell_list(x) -> Optional[List[Tuple[int, int]]]:
    """`x` as (r, c) cells when it is a cell collection -- a set, a list/tuple of pairs or of cells()'
    (r, c, colour) triples, an integer (N, 2) array such as np.argwhere(...) -- else None (a mask)."""
    if isinstance(x, (set, frozenset)):
        return [(int(q[0]), int(q[1])) for q in x]
    if isinstance(x, (list, tuple)):
        if not x:
            return []
        first = x[0]
        if isinstance(first, tuple) or (isinstance(first, (list, np.ndarray)) and len(first) in (2, 3)
                                        and not isinstance(first[0], (bool, np.bool_))):
            return [(int(q[0]), int(q[1])) for q in x]
        return None
    # An integer (N, 2) array is ALWAYS cells, as in where() (a 2-column grid goes in as a bool mask). It used
    # to need a coordinate > 1: bbox(np.argwhere(g == c)) for the one cell (1, 1) read [[1, 1]] as a 1x2
    # mask and returned (0, 0, 0, 1) -- a program painted the top-left corner (eval-120 feedback 2026-10-07).
    if isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] == 2 and x.dtype.kind in "iu":
        return [(int(r), int(c)) for r, c in x]
    return None


def bbox(mask: Union[Mask, Sequence[Cell], Object, Blob, Tuple[int, Mask]]) -> Optional[Box]:
    """Inclusive bounding box (r0, c0, r1, c1) of the True cells of `mask` (or
    of (r, c) cells: a set, a list, np.argwhere(...), cells()), or None if
    there are none. Rows first: r0, c0 = top-left, r1, c1 = bottom-right; the
    window is g[r0:r1 + 1, c0:c1 + 1] (or crop(g, box)). Also takes one
    objects()/blobs() entry or one connected_components() (colour, mask) pair."""
    if isinstance(mask, dict) and "bbox" in mask:
        return mask["bbox"]
    if isinstance(mask, tuple) and len(mask) == 2 and np.ndim(mask[0]) == 0 and isinstance(mask[1], np.ndarray):
        mask = mask[1]                     # a (colour, mask) pair
    if isinstance(mask, (list, tuple)) and mask and (
            isinstance(mask[0], dict) or (isinstance(mask[0], tuple) and len(mask[0]) == 2
                                          and isinstance(mask[0][1], np.ndarray))):
        raise ValueError("bbox: got a list of objects / (colour, mask) pairs -- pass ONE mask (bbox(mask)) "
                         "or read each object's own 'bbox'")
    cl = _cell_list(mask)
    if cl is not None:
        if not cl:
            return None
        rs, cs = [r for r, _ in cl], [c for _, c in cl]
        return min(rs), min(cs), max(rs), max(cs)
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"bbox: expected a 2-D bool mask or (r, c) cells, got an array of shape {m.shape}")
    rs, cs = np.where(m)
    if rs.size == 0:
        return None
    return int(rs.min()), int(cs.min()), int(rs.max()), int(cs.max())


def crop(grid: Grid, box: Box) -> Grid:
    """Sub-grid (numpy array) of `grid` within the inclusive bbox (r0, c0, r1, c1)."""
    g = np.asarray(grid)
    r0, c0, r1, c1 = box
    return g[r0:r1 + 1, c0:c1 + 1].copy()


def palette(grid: Grid) -> Counter:
    """Colour -> cell count of `grid` (a Counter), e.g. Counter({0: 80, 3: 12, 5: 8})."""
    g = np.asarray(grid)
    return Counter(g.ravel().tolist())


def symmetry_axes(grid: Grid) -> Dict[str, bool]:
    """Which exact symmetries `grid` has: horizontal (left-right mirror),
    vertical (top-bottom), rot180, and for squares rot90, diag_main, diag_anti."""
    g = np.asarray(grid)
    square = g.shape[0] == g.shape[1]
    return {
        "horizontal": bool(np.array_equal(g, np.fliplr(g))),
        "vertical": bool(np.array_equal(g, np.flipud(g))),
        "rot180": bool(np.array_equal(g, np.rot90(g, 2))),
        "rot90": bool(square and np.array_equal(g, np.rot90(g, 1))),
        "diag_main": bool(square and np.array_equal(g, g.T)),
        "diag_anti": bool(square and np.array_equal(g, g[::-1, ::-1].T)),
    }


def find_tiling(grid: Grid) -> Optional[Tuple[int, int]]:
    """Smallest (tile_h, tile_w) whose repetition reproduces `grid` exactly,
    else None."""
    g = np.asarray(grid)
    h, w = g.shape
    for th in range(1, h + 1):
        if h % th:
            continue
        for tw in range(1, w + 1):
            if w % tw or (th == h and tw == w):
                continue
            tile = g[:th, :tw]
            if np.array_equal(np.tile(tile, (h // th, w // tw)), g):
                return th, tw
    return None


def grid_diff(a: Grid, b: Grid) -> List[Tuple[int, int, int, int]]:
    """Cell-level diff of two SAME-SHAPE grids: (r, c, val_a, val_b) for every
    mismatching cell, row-major order. Raises ValueError if shapes differ."""
    ga, gb = np.asarray(a), np.asarray(b)
    if ga.shape != gb.shape:
        raise ValueError(f"shape mismatch: {ga.shape} vs {gb.shape}")
    rs, cs = np.where(ga != gb)
    return [(int(r), int(c), int(ga[r, c]), int(gb[r, c]))
            for r, c in zip(rs.tolist(), cs.tolist())]


class _Obj(dict):
    """An objects() entry: a dict that also behaves like a connected_components()
    (color, mask) pair -- it unpacks, indexes (obj[0] = color, obj[1] = mask) and
    sorts (by colour, then position) like one. The models mixed the two up:
    `for col, mask in gridlib.objects(g)` raised "too many values to unpack" in
    5 Flash-Next eval-120 sessions; t[0] / t[1] raised KeyError and sorted(...)
    raised TypeError in the next run."""

    def __iter__(self):
        return iter((self["color"], self["mask"]))

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return (self["color"], self["mask"])[key]
        return super().__getitem__(key)

    def _key(self):
        return (self["color"], self["bbox"] or (0, 0, 0, 0), self["size"])

    def __lt__(self, other):
        return self._key() < other._key()

    def __le__(self, other):
        return self._key() <= other._key()

    def __gt__(self, other):
        return self._key() > other._key()

    def __ge__(self, other):
        return self._key() >= other._key()

    def __eq__(self, other):
        if not isinstance(other, _Obj):
            return NotImplemented
        return self._key() == other._key() and bool(np.array_equal(self["mask"], other["mask"]))

    __hash__ = None


def objects(grid: Grid, connectivity: int = 8, ignore_color: Union[int, str, None] = "background") -> List[Object]:
    """Connected components as dicts, one per component: {"color": int,
    "bbox": (r0,c0,r1,c1), "size": int (cell count), "mask": bool array
    shaped like `grid`}; ignore_color as in connected_components() (by
    default background(grid); None keeps every colour). Each also works like
    a connected_components() pair: `for color, mask in objects(g)`, obj[0] /
    obj[1], and sorted(...) (by colour, then position). E.g. objs =
    gridlib.objects(g); big = max(objs, key=lambda o: o["size"])."""
    out = []
    for color, mask in connected_components(grid, connectivity, ignore_color):
        out.append(_Obj(color=color, bbox=bbox(mask), size=int(mask.sum()), mask=mask))
    return out


# ---- structure helpers (the models' most requested additions, Flash-Next eval-120 feedback: describe,
# runs, holes, frames, panels, blobs, segments, a tolerant period, near symmetry, D4 shape matching) ----

def background(grid: Grid) -> int:
    """The grid's most frequent colour (ties: the smaller) -- usually its
    background, but a guess: a grid can be mostly one object's colour."""
    counts = Counter(np.asarray(grid).ravel().tolist())
    return min(counts, key=lambda c: (-counts[c], c)) if counts else 0


def _bg(grid, bg):
    return background(grid) if bg is None else bg


def _components(m, connectivity: int) -> List[Mask]:
    """Connected groups of the True cells of bool array `m`."""
    h, w = m.shape
    seen = np.zeros((h, w), dtype=bool)
    steps = _steps(connectivity)
    out = []
    for r in range(h):
        for c in range(w):
            if seen[r, c] or not m[r, c]:
                continue
            comp = np.zeros((h, w), dtype=bool)
            q = deque([(r, c)])
            seen[r, c] = comp[r, c] = True
            while q:
                y, x = q.popleft()
                for dy, dx in steps:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = comp[ny, nx] = True
                        q.append((ny, nx))
            out.append(comp)
    return out


def blobs(grid: Grid, bg: Optional[int] = None, connectivity: int = 8) -> List[Blob]:
    """Multi-colour objects: connected regions of non-bg cells whatever their
    colours (bg None: background()). Entries like objects(): {"color": its most
    frequent colour, "colors": {colour: count}, "bbox", "size", "mask",
    "patch": crop(grid, bbox)}, largest first. A ring's inside is not part of
    its blob: holes(blob["mask"]) gives it."""
    g = np.asarray(grid)
    out = []
    for m in _components(g != _bg(g, bg), connectivity):
        cols = Counter(g[m].tolist())
        box = bbox(m)
        out.append(_Obj(color=min(cols, key=lambda c: (-cols[c], c)), colors=dict(cols), bbox=box,
                        size=int(m.sum()), mask=m, patch=crop(g, box)))
    return sorted(out, key=lambda o: (-o["size"], o["bbox"]))


def holes(mask: Mask, connectivity: int = 4) -> List[Mask]:
    """The regions `mask` encloses: groups of cells outside `mask` that cannot
    reach the grid's edge without crossing it (moving between `connectivity`
    neighbours), one bool mask each, largest first. holes(g == 3): what the
    colour-3 outlines surround; holes(obj["mask"]): one object's holes."""
    m = np.asarray(mask, dtype=bool)
    out = []
    for comp in _components(~m, connectivity):
        rs, cs = np.where(comp)
        if rs.min() > 0 and cs.min() > 0 and rs.max() < m.shape[0] - 1 and cs.max() < m.shape[1] - 1:
            out.append(comp)
    return sorted(out, key=lambda x: -int(x.sum()))


def frames(grid: Grid, bg: Optional[int] = None) -> List[Frame]:
    """One-colour rectangles, largest first, as {"color", "bbox", "kind",
    "interior"} (bg None: background(), skipped): "solid" = a filled one (2x2
    or more; lines are segments()); "frame" = an outline (3x3+) with
    "interior" = the box inside --
    found also when other cells of its colour touch it (two boxes sharing a
    side are two frames) if nothing of its colour is inside."""
    g = np.asarray(grid)
    h, w = g.shape
    b = _bg(g, bg)
    out, seen = [], set()

    def add(color, box, kind):
        if (color, box) not in seen:
            seen.add((color, box))
            out.append({"color": int(color), "bbox": box, "kind": kind,
                        "interior": (box[0] + 1, box[1] + 1, box[2] - 1, box[3] - 1) if kind == "frame" else None})

    for color, m in connected_components(g, 4, b):
        r0, c0, r1, c1 = bbox(m)
        hh, ww = r1 - r0 + 1, c1 - c0 + 1
        n = int(m.sum())
        if n == hh * ww and hh >= 2 and ww >= 2:
            add(color, (r0, c0, r1, c1), "solid")
        elif hh >= 3 and ww >= 3 and n == 2 * (hh + ww) - 4 and m[r0, c0:c1 + 1].all() \
                and m[r1, c0:c1 + 1].all() and m[r0:r1 + 1, c0].all() and m[r0:r1 + 1, c1].all():
            add(color, (r0, c0, r1, c1), "frame")
    for color in sorted(set(np.unique(g).tolist()) - {b}):
        m = g == color
        right = np.zeros((h, w + 1), int)   # run of `color` from (r, c) rightwards
        down = np.zeros((h + 1, w), int)    # ... and downwards
        for c in range(w - 1, -1, -1):
            right[:, c] = np.where(m[:, c], right[:, c + 1] + 1, 0)
        for r in range(h - 1, -1, -1):
            down[r, :] = np.where(m[r, :], down[r + 1, :] + 1, 0)
        ps = np.zeros((h + 1, w + 1), int)
        ps[1:, 1:] = m.cumsum(0).cumsum(1)
        for r0 in range(h - 2):
            for c0 in range(w - 2):
                if not m[r0, c0] or m[r0 + 1, c0 + 1]:
                    continue
                done = False
                for hh in range(3, int(down[r0, c0]) + 1):
                    r1 = r0 + hh - 1
                    for ww in range(3, int(right[r0, c0]) + 1):
                        c1 = c0 + ww - 1
                        if right[r1, c0] >= ww and down[r0, c1] >= hh and \
                                ps[r1, c1] - ps[r0 + 1, c1] - ps[r1, c0 + 1] + ps[r0 + 1, c0 + 1] == 0:
                            add(color, (r0, c0, r1, c1), "frame")   # (the one outline from this corner
                            done = True                              # with nothing of its colour inside)
                            break
                    if done:
                        break
    return sorted(out, key=lambda f: (-(f["bbox"][2] - f["bbox"][0] + 1) * (f["bbox"][3] - f["bbox"][1] + 1),
                                      f["bbox"]))


def panels(grid: Grid, color: Optional[int] = None, min_fill: float = 1.0) -> Optional[Panels]:
    """Sub-grids split by separators: WHOLE rows/columns of one colour (color
    None: any but background(), or background()'s if they cut the grid both
    ways into equal panels). min_fill < 1 (e.g. 0.5): also lines with only
    that share of their cells in the colour -- dotted or broken separators.
    Returns {"colors", "rows", "cols" (separator indices), "boxes" (one list
    of (r0, c0, r1, c1) per band of rows; crop(grid, box) gives a panel)}, or
    None unless there are 2+ panels."""
    g = np.asarray(grid)
    h, w = g.shape
    bgc = background(g)
    line_color = {}

    def main(v) -> Optional[int]:
        counts = Counter(v.tolist())
        c = min(counts, key=lambda k: (-counts[k], k))
        return c if counts[c] >= min_fill * len(v) - 1e-9 else None

    for r in range(h):
        line_color[("r", r)] = main(g[r])
    for k in range(w):
        line_color[("c", k)] = main(g[:, k])

    def lines(ok):
        return ([r for r in range(h) if line_color[("r", r)] is not None and ok(line_color[("r", r)])],
                [k for k in range(w) if line_color[("c", k)] is not None and ok(line_color[("c", k)])])

    lattice = False
    if color is not None:
        rows, cols = lines(lambda v: v == color)
    else:
        rows, cols = lines(lambda v: v != bgc)
        if not rows and not cols:
            rows, cols = lines(lambda v: v == bgc)
            lattice = True  # (background lines: only a regular lattice, not the gaps between objects)

    def bands(seps, n):
        out, start = [], 0
        for i in list(seps) + [n]:
            if i > start:
                out.append((start, i - 1))
            start = i + 1
        return out

    boxes = [[(a, b, c, d) for b, d in bands(cols, w)] for a, c in bands(rows, h)]
    if sum(len(x) for x in boxes) < 2:
        return None
    if lattice and (len(boxes) < 2 or len(boxes[0]) < 2
                    or len({(c - a, d - b) for row in boxes for a, b, c, d in row}) > 1):
        return None
    colors = sorted({int(line_color[("r", r)]) for r in rows} | {int(line_color[("c", k)]) for k in cols})
    return {"colors": colors, "rows": rows, "cols": cols, "boxes": boxes}


def runs(seq: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Maximal runs of equal values in a 1-D sequence (a row g[r], a column
    g[:, c]) as (start, end inclusive, value), in order: runs([5, 5, 1, 1, 1, 5])
    -> [(0, 1, 5), (2, 4, 1), (5, 5, 5)]."""
    v = np.asarray(seq).ravel().tolist()
    out, start = [], 0
    for i in range(1, len(v) + 1):
        if i == len(v) or v[i] != v[start]:
            out.append((start, i - 1, int(v[start])))
            start = i
    return out


def segments(grid: Grid, min_len: int = 2, bg: Optional[int] = None,
             diagonal: bool = False) -> List[Tuple[int, int, int, int, int]]:
    """Straight lines: the maximal horizontal and vertical (with diagonal=True
    also diagonal) runs of one non-bg colour at least `min_len` long, as
    (r0, c0, r1, c1, color) from one end to the other, longest first (bg None:
    background()). Each direction is separate: an L gives a horizontal and a
    vertical segment sharing the corner cell."""
    g = np.asarray(grid)
    h, w = g.shape
    b = _bg(g, bg)
    out = []
    for r in range(h):
        out += [(r, s, r, e, v) for s, e, v in runs(g[r]) if v != b and e - s + 1 >= min_len]
    for c in range(w):
        out += [(s, c, e, c, v) for s, e, v in runs(g[:, c]) if v != b and e - s + 1 >= min_len]
    if diagonal:
        for k in range(-(h - 1), w):
            r_start = max(0, -k)   # down-right: cells (r, r + k)
            out += [(r_start + s, r_start + s + k, r_start + e, r_start + e + k, v)
                    for s, e, v in runs(np.diagonal(g, k)) if v != b and e - s + 1 >= min_len]
            # down-left: cells (r, w - 1 - (r + k)) of the mirrored grid
            out += [(r_start + s, w - 1 - (r_start + s + k), r_start + e, w - 1 - (r_start + e + k), v)
                    for s, e, v in runs(np.diagonal(np.fliplr(g), k)) if v != b and e - s + 1 >= min_len]
    return sorted(out, key=lambda t: (-max(abs(t[2] - t[0]), abs(t[3] - t[1])), t))


def period(grid: Grid, ignore_color: Optional[int] = None,
           max_errors: Union[int, float, None] = None) -> Optional[Tuple[int, int, Grid, List[Cell]]]:
    """The smallest repeating tile explaining the grid up to a few wrong cells
    -- a pattern with defects, or a hidden patch (its colour as ignore_color:
    those cells don't vote). Returns (ph, pw, tile, wrong): a tile of 2+
    colours repeating 3+ times, its majority leaving at most max_errors cells
    wrong -- a number of cells, or a share of them (a float below 1, e.g.
    0.05); default: exact if possible, else 5% -- wrong = their (r, c); or None.
    Repaired: np.tile(tile, (h // ph + 1, w // pw + 1))[:h, :w]."""
    g = np.asarray(grid)
    h, w = g.shape
    valid = np.ones((h, w), bool) if ignore_color is None else g != ignore_color
    if not valid.any():
        return None
    n_valid = int(valid.sum())
    if max_errors is None:
        limits = [0, int(0.05 * n_valid)]
    else:
        limits = [int(max_errors * n_valid) if 0 < max_errors < 1 else int(max_errors)]
    rr, cc = np.indices((h, w))
    vals = g.astype(int)
    k = int(vals.max()) + 1
    sizes = sorted(((a, b) for a in range(1, h + 1) for b in range(1, w + 1) if 3 * a * b <= h * w),
                   key=lambda t: (t[0] * t[1], t))
    for limit in limits:  # (an exact tile, when there is one, before a smaller one with errors)
        for ph, pw in sizes:
            key = (rr % ph) * pw + (cc % pw)
            counts = np.zeros((ph * pw, k), int)
            np.add.at(counts, (key[valid], vals[valid]), 1)
            mode = counts.argmax(1)
            tile = mode.reshape(ph, pw)
            if len(np.unique(tile)) < 2:
                continue
            bad = valid & (vals != mode[key])
            if int(bad.sum()) <= limit:
                return ph, pw, tile, [(int(r), int(c)) for r, c in zip(*np.where(bad))]
    return None


def symmetry_breaks(grid: Grid, ignore_color: Optional[int] = None) -> Dict[str, List[Cell]]:
    """For each symmetry of symmetry_axes(): the cells whose mirror cell has a
    different colour (cells of ignore_color skipped), as {"horizontal": [(r, c),
    ...], ...} -- [] = exact, a few = a symmetric pattern with defects to
    repair (copy each cell from its mirror). Square-only ones only for squares."""
    g = np.asarray(grid)
    maps = {"horizontal": np.fliplr(g), "vertical": np.flipud(g), "rot180": np.rot90(g, 2)}
    if g.shape[0] == g.shape[1]:
        maps.update(rot90=np.rot90(g, 1), diag_main=g.T, diag_anti=g[::-1, ::-1].T)
    out = {}
    for name, m in maps.items():
        bad = g != m
        if ignore_color is not None:
            bad &= (g != ignore_color) & (m != ignore_color)
        out[name] = [(int(r), int(c)) for r, c in zip(*np.where(bad))]
    return out


def mirrors(grid: Grid, ignore_color: Optional[int] = None, min_cover: float = 0.5,
            kinds: Sequence[str] = ("rows", "cols", "rot180")) -> List[Mirror]:
    """Symmetries whose axis need not be the grid's centre (a figure off-centre,
    part of the picture cut off by the edge): every top-bottom mirror (row r
    <-> s - r), left-right mirror (column c <-> s - c) and half-turn ((r, c)
    <-> (s - r, t - c)) that maps at least `min_cover` of the cells not of
    background() to cells inside the grid, with the cells whose image has
    another colour (cells of ignore_color don't count; nor do two background()
    cells, so a nearly empty grid is not called symmetric).
    Returns [{"kind": "rows" / "cols" / "rot180", "map": e.g. "r -> 31 - r",
    "cover": that share, "off": [(r, c), ...]}], fewest cells off first (more
    cover first on ties) -- those at most 10% off, up to 10; off == [] =
    exact. The centred ones are included."""
    g = np.asarray(grid)
    h, w = g.shape
    valid = np.ones((h, w), bool) if ignore_color is None else g != ignore_color
    fg = valid & (g != background(g))
    n_fg = max(1, int(fg.sum()))
    rr, cc = np.indices((h, w))
    out = []

    def check(kind, mr, mc, text):
        inside = (mr >= 0) & (mr < h) & (mc >= 0) & (mc < w)
        cover = float((inside & fg).sum()) / n_fg
        if cover < min_cover:
            return
        mr2, mc2 = np.clip(mr, 0, h - 1), np.clip(mc, 0, w - 1)
        both = inside & valid & valid[mr2, mc2] & (fg | fg[mr2, mc2])
        if not both.any():
            return
        bad = both & (g != g[mr2, mc2])
        if bad.sum() > 0.1 * both.sum():
            return
        out.append({"kind": kind, "map": text, "cover": round(cover, 2),
                    "off": [(int(r), int(c)) for r, c in zip(*np.where(bad))]})

    if "rows" in kinds:
        for sr in range(1, 2 * h - 2):
            check("rows", sr - rr, cc, f"r -> {sr} - r")
    if "cols" in kinds:
        for sc in range(1, 2 * w - 2):
            check("cols", rr, sc - cc, f"c -> {sc} - c")
    if "rot180" in kinds:
        for sr in range(1, 2 * h - 2):
            if (h - abs(sr - (h - 1))) < min_cover * h:
                continue
            for sc in range(1, 2 * w - 2):
                check("rot180", sr - rr, sc - cc, f"(r, c) -> ({sr} - r, {sc} - c)")
    out.sort(key=lambda m: (len(m["off"]), -m["cover"], m["kind"]))
    return out[:10]


def dihedral(grid: Grid) -> Dict[str, Grid]:
    """The 8 rotations and reflections of `grid`: {"id", "rot90" (counter-
    clockwise, as np.rot90), "rot180", "rot270", "flip_lr" (left-right),
    "flip_ud" (top-bottom), "transpose", "anti_transpose"}."""
    g = np.asarray(grid)
    return {"id": g, "rot90": np.rot90(g, 1), "rot180": np.rot90(g, 2), "rot270": np.rot90(g, 3),
            "flip_lr": np.fliplr(g), "flip_ud": np.flipud(g), "transpose": g.T, "anti_transpose": g[::-1, ::-1].T}


def _shape(a) -> np.ndarray:
    a = np.asarray(a)
    if a.dtype == bool:
        box = bbox(a)
        return a[box[0]:box[2] + 1, box[1]:box[3] + 1] if box else a[:0, :0]
    return a


def same_shape(a: Union[Grid, Mask], b: Union[Grid, Mask]) -> List[str]:
    """Which dihedral() transforms turn `a` into `b` exactly ([] if none): two
    grids, or two bool masks (each cropped to its bbox first) -- e.g.
    same_shape(o1["mask"], o2["mask"]) for two objects."""
    sa, sb = _shape(a), _shape(b)
    return [name for name, t in dihedral(sa).items() if t.shape == sb.shape and np.array_equal(t, sb)]


def shape_key(a: Union[Grid, Mask], rotations: bool = True) -> Tuple[Tuple[int, int], Tuple[int, ...]]:
    """A hashable key of a grid or bool mask (cropped to its bbox), equal for
    two that match exactly or, with rotations, up to a dihedral() transform --
    to group objects: Counter(shape_key(o["mask"]) for o in objs)."""
    s = _shape(a).astype(int)
    forms = dihedral(s).values() if rotations else [s]
    return min((t.shape, tuple(t.ravel().tolist())) for t in forms)


def ray(grid: Grid, start: Cell, step: Tuple[int, int],
        until: Union[int, Collection[int], None] = None) -> List[Cell]:
    """The cells from `start` (r, c; not included) stepping `step` (dr, dc) --
    (0, 1) right, (-1, -1) up-left -- to the grid's edge or the first cell
    whose colour is in `until` (an int or a collection; not included; None:
    to the edge), as a list of (r, c). E.g. paint a ray until it hits
    anything but 0: for r, c in gridlib.ray(g, (2, 3), (0, 1),
    until=set(range(1, 10))): g[r][c] = 4."""
    g = np.asarray(grid)
    stop = set() if until is None else {until} if isinstance(until, (int, np.integer)) else set(until)
    (r, c), (dr, dc) = start, step
    out = []
    while True:
        r, c = r + dr, c + dc
        if not (0 <= r < g.shape[0] and 0 <= c < g.shape[1]) or int(g[r, c]) in stop:
            return out
        out.append((r, c))


def dilate(mask: Mask, connectivity: int = 4) -> Mask:
    """`mask` grown by one cell: its 4- (or 8-) neighbours added (a bool array);
    dilate(m) & ~m are the cells bordering m."""
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    steps = _steps(connectivity)
    h, w = m.shape
    for dr, dc in steps:
        out[max(0, dr):h + min(0, dr), max(0, dc):w + min(0, dc)] |= \
            m[max(0, -dr):h + min(0, -dr), max(0, -dc):w + min(0, -dc)]
    return out


def touching(grid: Grid, mask: Mask, connectivity: int = 4) -> Counter:
    """Colour -> count (a Counter) of the cells just outside `mask` (dilate(mask)
    minus mask): what an object touches, e.g. Counter({0: 10, 2: 2})."""
    g = np.asarray(grid)
    m = np.asarray(mask, dtype=bool)
    return Counter(g[dilate(m, connectivity) & ~m].tolist())


def blocks(grid: Grid) -> Optional[Tuple[int, int, Grid]]:
    """Whether `grid` is made of uniform bh x bw blocks (an upscaled grid):
    (bh, bw, small) for the biggest such blocks, small = one cell per block
    (a numpy array; np.kron(small, np.ones((bh, bw), int)) rebuilds the grid),
    or None. E.g. a 6x9 grid of 2x3 one-colour blocks -> (2, 3, its 3x3 grid)."""
    g = np.asarray(grid)
    h, w = g.shape
    best = None
    for bh in range(1, h + 1):
        if h % bh:
            continue
        for bw in range(1, w + 1):
            if w % bw or (bh, bw) == (1, 1):
                continue
            small = g[::bh, ::bw]
            if np.array_equal(np.kron(small, np.ones((bh, bw), dtype=g.dtype)), g):
                if best is None or bh * bw > best[0] * best[1]:
                    best = (bh, bw, small.copy())
    return best


def nesting(grid: Grid, bg: Optional[int] = None, connectivity: int = 8) -> List[Nest]:
    """What lies inside what: for every object (as objects(), bg None:
    background()) whose holes hold other objects, {"outer": that object,
    "inner": [the objects entirely inside its holes]}, biggest outer first.
    E.g. a frame with two dots inside -> one entry with 2 inner objects; a
    frame inside a frame -> the outer one holds the inner one (and its dots)."""
    g = np.asarray(grid)
    objs = objects(g, connectivity, _bg(g, bg))
    out = []
    for o in objs:
        hs = holes(o["mask"])
        if not hs:
            continue
        inside = np.zeros(g.shape, dtype=bool)
        for hm in hs:
            inside |= hm
        inner = [q for q in objs if q is not o and not (q["mask"] & ~inside).any()]
        if inner:
            out.append({"outer": o, "inner": inner})
    return sorted(out, key=lambda e: -e["outer"]["size"])


def _features(o) -> dict:
    """What matching compares, computed once per object: the exact shape, the shape up to a rotation
    or flip, the cells (row-major positions, comparable across grids of any size)."""
    crop_ = _shape(o["mask"])
    rs, cs = np.where(o["mask"])
    return {"exact": (crop_.shape, crop_.tobytes()), "d4": shape_key(o["mask"]),
            "cells": set(zip(rs.tolist(), cs.tolist()))}


def match_objects(a: Grid, b: Grid, bg: Optional[int] = None, connectivity: int = 8) -> List[ObjectMatch]:
    """Pair the objects of grid `a` (e.g. an input) with those of `b` (its
    output) -- objects() of each, bg None: a's background() -- and say what
    each did: "unchanged", "moved by (dr, dc)", "recoloured c1->c2", "turned
    (rot90/flip_lr/...)", "reshaped (...)", "disappeared", "appeared". Returns
    [{"a": obj or None, "b": obj or None, "relation": str}], the cheapest
    explanations paired first (same shape and colour, then a recolour in
    place, then a rotation or flip, then a same-colour overlap); a move keeps
    the colour, a recolour keeps the place. The grids may differ in size."""
    ga, gb = np.asarray(a), np.asarray(b)
    b0 = _bg(ga, bg)
    oa, ob = objects(ga, connectivity, b0), objects(gb, connectivity, b0)
    fa, fb = [_features(o) for o in oa], [_features(o) for o in ob]
    by_exact: Dict[tuple, List[int]] = {}
    by_d4: Dict[tuple, List[int]] = {}
    by_colour: Dict[int, List[int]] = {}
    for j, (o, f) in enumerate(zip(ob, fb)):
        by_exact.setdefault(f["exact"], []).append(j)
        by_d4.setdefault(f["d4"], []).append(j)
        by_colour.setdefault(o["color"], []).append(j)
    cand = []
    for i, (x, f) in enumerate(zip(oa, fa)):
        for j in by_exact.get(f["exact"], []):
            y = ob[j]
            dr, dc = y["bbox"][0] - x["bbox"][0], y["bbox"][1] - x["bbox"][1]
            if x["color"] == y["color"]:
                cand.append(((abs(dr) + abs(dc)) / 100.0, i, j,
                             f"moved by ({dr}, {dc})" if (dr, dc) != (0, 0) else "unchanged"))
            elif (dr, dc) == (0, 0):
                cand.append((2.0, i, j, f"recoloured {x['color']}->{y['color']}"))
        for j in by_d4.get(f["d4"], []):
            if fb[j]["exact"] == f["exact"]:
                continue
            y = ob[j]
            dr, dc = y["bbox"][0] - x["bbox"][0], y["bbox"][1] - x["bbox"][1]
            if x["color"] != y["color"] and (dr, dc) != (0, 0):
                continue
            turn = next((t for t in same_shape(x["mask"], y["mask"]) if t != "id"), "turned")
            words = f"turned ({turn})" + (f", moved by ({dr}, {dc})" if (dr, dc) != (0, 0) else "")
            if x["color"] != y["color"]:
                words += f", recoloured {x['color']}->{y['color']}"
            cand.append((3 + (abs(dr) + abs(dc)) / 100.0 + (0.5 if x["color"] != y["color"] else 0), i, j, words))
        r0, c0, r1, c1 = x["bbox"]
        for j in by_colour.get(x["color"], []):
            y = ob[j]
            s0, d0, s1, d1 = y["bbox"]
            if s0 > r1 or s1 < r0 or d0 > c1 or d1 < c0 or fb[j]["exact"] == f["exact"]:
                continue
            if f["cells"] & fb[j]["cells"]:
                cand.append((4.0, i, j, f"reshaped (size {x['size']}->{y['size']}, bbox {x['bbox']}->{y['bbox']})"))
    used_a, used_b, out = set(), set(), []
    for cost, i, j, words in sorted(cand, key=lambda t: t[:3]):
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append({"a": oa[i], "b": ob[j], "relation": words})
    out += [{"a": x, "b": None, "relation": "disappeared"} for i, x in enumerate(oa) if i not in used_a]
    out += [{"a": None, "b": y, "relation": "appeared"} for j, y in enumerate(ob) if j not in used_b]
    return out


def changes(a: Grid, b: Grid, bg: Optional[int] = None) -> str:
    """What changed from grid `a` to grid `b`, as text (print it; '' if
    nothing): the changed cells in 8-connected regions -- each with its bbox,
    cell count and colour changes (old->new x n) -- then what the objects did
    (match_objects: moved, recoloured, turned, reshaped, appeared,
    disappeared; unchanged ones left out). Different shapes: both shapes."""
    ga, gb = np.asarray(a), np.asarray(b)
    if ga.shape != gb.shape:
        return f"shapes differ: {ga.shape[0]}x{ga.shape[1]} -> {gb.shape[0]}x{gb.shape[1]}"
    diff = ga != gb
    if not diff.any():
        return ""
    lines = [f"{int(diff.sum())} cells changed in {len(_components(diff, 8))} region(s):"]
    for m in sorted(_components(diff, 8), key=lambda x: -int(x.sum()))[:12]:
        trans = Counter(zip(ga[m].tolist(), gb[m].tolist())).most_common()
        lines.append(f"  bbox {bbox(m)}, {int(m.sum())} cells: "
                     + ", ".join(f"{x}->{y} x{n}" for (x, y), n in trans))
    moves = [e for e in match_objects(ga, gb, bg) if e["relation"] != "unchanged"]
    if moves:
        lines.append("objects:")
        for e in moves[:20]:
            o = e["a"] or e["b"]
            lines.append(f"  colour {o['color']} size {o['size']} at {o['bbox']}: {e['relation']}"
                         + (f" -> {e['b']['bbox']}" if e["a"] is not None and e["b"] is not None
                            and e["a"]["bbox"] != e["b"]["bbox"] else ""))
        if len(moves) > 20:
            lines.append(f"  ... {len(moves) - 20} more")
    return "\n".join(lines)


def _exc_text(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"


def _exc_at(e: BaseException) -> Optional[str]:
    """Where an exception came from: its innermost frame outside this module, as 'file line N: source'
    (the model's own code -- '<session>' for the python call itself, or one of its files)."""
    import os
    import traceback
    here = os.path.normcase(os.path.abspath(__file__))
    frames = [f for f in traceback.extract_tb(e.__traceback__)
              if os.path.normcase(os.path.abspath(f.filename)) != here]
    if not frames:
        return None
    f = frames[-1]
    name = f.filename if f.filename.startswith("<") else os.path.basename(f.filename)
    return f"{name} line {f.lineno}" + (f": {f.line.strip()}" if f.line else "")


def describe(grid: Grid) -> None:
    """Print a first look at a grid (it returns nothing), each line only when there is something to
    say: shape and colours, background, separator panels, objects per colour
    (size at bbox, largest first), multi-colour blobs, rectangles and frames,
    enclosed holes, exact symmetries and those at most 4 cells off, an exact
    repeating tile. A starting point, not a verdict: check what matters."""
    g = np.asarray(grid)
    b = background(g)
    lines = [f"{grid_summary(g)}; background {b}"]
    p = panels(g)
    if p:
        lines.append(f"panels: separator colours {p['colors']}, rows {p['rows']}, cols {p['cols']} -> "
                     f"{len(p['boxes'])}x{len(p['boxes'][0])} panels, first {p['boxes'][0][:3]}")
    objs = objects(g, 8, b)
    if objs:
        by = {}
        for o in objs:
            by.setdefault(o["color"], []).append(o)
        for color, os_ in sorted(by.items()):
            os_ = sorted(os_, key=lambda o: (-o["size"], o["bbox"]))
            each = ", ".join(f"{o['size']} at {o['bbox']}" for o in os_[:5]) + \
                (f", ... (+{len(os_) - 5} more: objects())" if len(os_) > 5 else "")
            lines.append(f"colour {color}: {len(os_)} object(s) (8-connected; size at bbox, largest "
                         f"first): {each}")
    multi = [x for x in blobs(g, b) if len(x["colors"]) > 1]
    if multi:
        lines.append(f"multi-colour blobs: {len(multi)}, e.g. bbox {multi[0]['bbox']} colours {multi[0]['colors']}")
    fr = [f for f in frames(g, b) if f["kind"] == "frame"]
    fr += [f for f in frames(g, b) if f["kind"] == "solid"
           and (f["bbox"][2] - f["bbox"][0] + 1) * (f["bbox"][3] - f["bbox"][1] + 1) >= 4]
    if fr:
        lines.append("rectangles: " + ", ".join(f"{f['kind']} {f['color']} {f['bbox']}" for f in fr[:6])
                     + (f" ... (+{len(fr) - 6} more: frames())" if len(fr) > 6 else ""))
    hs = [(c, len(holes(g == c))) for c in sorted(set(g.ravel().tolist()) - {b})]
    hs = [(c, n) for c, n in hs if n]
    if hs:
        lines.append("enclosed regions (holes) by colour: " + ", ".join(f"{c}: {n}" for c, n in hs))
    br = symmetry_breaks(g)
    exact = [k for k, v in br.items() if not v]
    near = [f"{k} ({len(v)} cells off: {where(v)})" for k, v in br.items() if v and len(v) <= 4]
    # (no pointers to mirrors() / blocks() / period(): not in the system prompt's gridlib list since
    # 2026-10-11, the rarely used helpers -- they still work when called)
    if exact or near:
        lines.append("symmetry: " + ", ".join(exact + near))
    else:
        lines.append("symmetry: none about the grid's centre")
    bl = blocks(g)
    if bl:
        lines.append(f"made of uniform {bl[0]}x{bl[1]} blocks: an upscaled "
                     f"{bl[2].shape[0]}x{bl[2].shape[1]} grid")
    t = period(g, max_errors=0)
    if t:
        lines.append(f"repeating tile {t[0]}x{t[1]} (exact)")
    print("\n".join(lines))


def _text(grid, idx: bool, box, bg, cell=None) -> Tuple[List[str], List[str]]:
    """(header lines, row lines) of `grid` as digit text: the window `box`
    (inclusive, clipped to the grid), colour `bg` as '.', `cell(r, c)` (if
    given) as each cell's character, and with `idx` the row numbers on the
    left and two header lines: the tens digit where it changes, then every
    column's units digit, all in the full grid's coordinates. (Runs 7-9 had
    the columns in groups of five under each group's first column number;
    161 of 240 session-end answers of the 231f6ce8 runs blamed misread
    positions on it and 215 asked for a number over every column -- the run-6
    header, back.)"""
    g = np.asarray(grid)
    if g.ndim != 2 or g.size == 0:
        return [], ["(empty grid)" if g.size == 0 else repr(g.tolist())]
    h, w = g.shape
    r0, c0, r1, c1 = box if box is not None else (0, 0, h - 1, w - 1)
    r0, c0, r1, c1 = max(0, r0), max(0, c0), min(h - 1, r1), min(w - 1, c1)
    if r0 > r1 or c0 > c1:
        return [], [f"(box {box} is outside the {h}x{w} grid)"]
    cols = range(c0, c1 + 1)

    def ch(r, c):
        return cell(r, c) if cell else "." if bg is not None and g[r, c] == bg else str(int(g[r, c]))

    if not idx:
        return [], ["".join(ch(r, c) for c in cols) for r in range(r0, r1 + 1)]
    rows = ["".join(ch(r, c) for c in cols) for r in range(r0, r1 + 1)]
    lw = len(str(r1))
    pad = " " * (lw + 2)
    head = []
    if c1 >= 10:  # tens digits, written where they change
        head.append((pad + "".join(str(c // 10) if c % 10 == 0 or c == c0 else " " for c in cols)).rstrip())
    head.append(pad + "".join(str(c % 10) for c in cols))
    return head, [f"{r:>{lw}}  {s}" for r, s in zip(range(r0, r1 + 1), rows)]


def show(grid: Grid, idx: bool = True, box: Optional[Box] = None, bg: Optional[int] = None) -> None:
    """Print `grid` as digits, rows numbered on the left, one digit per
    column under the column numbers: the tens digit where it changes, then
    every column's units digit (idx=False: the digits only). Exact
    positions: cells().
    box=(r0, c0, r1, c1): only that inclusive
    window (a bbox() result works), numbered in the full grid's coordinates.
    bg=c: colour c printed as '.'."""
    head, rows = _text(grid, idx, box, bg)
    print("\n".join(head + rows))


def _colours(p: Counter) -> str:
    return "{" + ", ".join(f"{c}: {n}" for c, n in sorted(p.items())) + "}"


def grid_summary(grid: Grid) -> str:
    """One line about a grid: its shape and how many cells of each colour."""
    g = np.asarray(grid)
    return f"{g.shape[0]}x{g.shape[1]}; colours {_colours(palette(g))}"


def where(cells: Union[Mask, Sequence[tuple]], limit: int = 6) -> str:
    """Where a set of (row, col) cells lies (or a bool mask, or cells()'
    triples), as text: every cell as (r,c) when there are at most `limit`,
    else the rows and columns they span."""
    if isinstance(cells, np.ndarray) and cells.dtype == bool and cells.ndim == 2:
        cells = list(zip(*np.where(cells)))
    cells = sorted((int(q[0]), int(q[1])) for q in cells)
    if not cells:
        return "nowhere"
    if len(cells) <= limit:
        return "at " + " ".join(f"({r},{c})" for r, c in cells)
    rs, cs = [r for r, _ in cells], [c for _, c in cells]
    return f"in rows {min(rs)}-{max(rs)}, cols {min(cs)}-{max(cs)}"


def cells(grid: Grid, color: Union[int, List[int], None] = None,
          bg: Optional[int] = None) -> List[Tuple[int, int, int]]:
    """Positions computed instead of read off printed digits: (r, c, colour)
    of every cell of `color` (one colour or a list of them), or with color
    None of every cell not of colour bg (None: background()), in reading
    order; for a bool mask, its True cells (as (r, c, 1)). E.g.
    gridlib.cells(g, 8) -> [(0, 3, 8), (2, 7, 8)]."""
    g = np.asarray(grid)
    if color is None:
        m = g != _bg(g, bg)
    else:
        m = np.isin(g, list(color) if isinstance(color, (list, tuple, set, frozenset)) else [color])
    return [(int(r), int(c), int(g[r, c])) for r, c in zip(*np.where(m))]


def pair_summary(a: Grid, b: Grid) -> str:
    """One line about an input/output pair: shapes, colour counts and (same
    shape) every colour change as old->new x count with its cells' (row,col),
    or the rows/columns they span past 12."""
    ga, gb = np.asarray(a), np.asarray(b)
    s = (f"{ga.shape[0]}x{ga.shape[1]} -> {gb.shape[0]}x{gb.shape[1]}; colours in "
         f"{_colours(palette(ga))}, out {_colours(palette(gb))}")
    if ga.shape != gb.shape:
        return s + "; shapes differ"
    diffs = grid_diff(ga, gb)
    if not diffs:
        return s + "; identical"
    by_change: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for r, c, x, y in diffs:
        by_change.setdefault((x, y), []).append((r, c))
    changes = sorted(by_change.items(), key=lambda kv: -len(kv[1]))
    return (s + f"; {len(diffs)} cells changed: "
            + ", ".join(f"{x}->{y} x{len(cells)} {where(cells, 12)}" for (x, y), cells in changes))


def show_pair(a: Grid, b: Grid, idx: bool = True, box: Optional[Box] = None, bg: Optional[int] = None) -> None:
    """Print grids `a` and `b` side by side (e.g. an input and its output),
    with show()'s options applied to both."""
    (ha, ra), (hb, rb) = _text(a, idx, box, bg), _text(b, idx, box, bg)
    n_head = max(len(ha), len(hb))
    left = [""] * (n_head - len(ha)) + ha + ra
    right = [""] * (n_head - len(hb)) + hb + rb
    width = max(len(s) for s in left)
    gap = "   |   "
    lines = [f"{left[i] if i < len(left) else '':<{width}}{gap}{right[i] if i < len(right) else ''}".rstrip()
             for i in range(max(len(left), len(right)))]
    print("\n".join(lines))


def show_diff(a: Grid, b: Grid, idx: bool = True, box: Optional[Box] = None, limit: int = 20) -> None:
    """Print `b` with every cell equal to `a`'s as '.', numbered, then the
    changed cells as (r, c, a_value, b_value), at most `limit` (different
    shapes: both shapes)."""
    ga, gb = np.asarray(a), np.asarray(b)
    if ga.shape != gb.shape:
        print(f"shapes differ: {'x'.join(map(str, ga.shape))} vs {'x'.join(map(str, gb.shape))}")
        return
    diffs = grid_diff(ga, gb)
    if not diffs:
        print(f"identical ({'x'.join(map(str, gb.shape))})")
        return
    head, rows = _text(gb, idx, box, None,
                       cell=lambda r, c: str(int(gb[r, c])) if ga[r, c] != gb[r, c] else ".")
    more = f" ... (+{len(diffs) - limit} more)" if len(diffs) > limit else ""
    print("\n".join(head + rows + [f"{len(diffs)} of {gb.size} cells differ, (r, c, a, b): "
                                   f"{diffs[:limit]}{more}"]))


# Canonical ARC palette (arcprize.org colors), index = cell value.
ARC_PALETTE = [
    (0, 0, 0),        # 0 black
    (0, 116, 217),    # 1 blue
    (255, 65, 54),    # 2 red
    (46, 204, 64),    # 3 green
    (255, 220, 0),    # 4 yellow
    (170, 170, 170),  # 5 grey
    (240, 18, 190),   # 6 magenta
    (255, 133, 27),   # 7 orange
    (127, 219, 255),  # 8 azure
    (135, 12, 37),    # 9 maroon
]
ARC_NAMES = ["black", "blue", "red", "green", "yellow", "grey", "magenta", "orange", "azure", "maroon"]
_SEP_RGB = (60, 60, 60)    # separator lines between cells
_RULER_RGB = (205, 205, 205)  # every 5th line (rows/columns 5, 10, ...): positions counted in fives
_FADED_RGB = (226, 226, 226)  # cells of the colours left out by only=
_MARK_DARK, _MARK_LIGHT = (0, 0, 0), (255, 255, 255)  # a crossed cell: black diagonals, white edges
_PAD_RGB = (255, 255, 255)  # outside the grids (white: no ARC colour; black is colour 0)
_ARROW_RGB = (90, 90, 90)

# ONE scale for every image: each cell a CELL_PX x CELL_PX square, SEP_PX grey lines between cells,
# so sizes compare directly across images, and row/column numbers every RULERS cells in margins on all
# four sides. The image bench (scripts/image_bench.py, 160 paired bounding-box questions, 2026-10-05):
# exact box 6% for the old 10 px image without numbers, 17.5% with rulers, 27% at 12 px, 37.5% at 20 px
# (numbered show() text: 86%, every answer given exactly right); pass 2 with PIL's font: 12 px 22.5%,
# 15 px 35.6%, 20 px 41.9% (the font itself made no difference at 12 px) -> 15 px + rulers (user
# 2026-10-05), ~1.5x the 12 px image tokens. The vision processor (Qwen3.x VL) shrinks anything over the
# server's max_pixels and resizes every side to a multiple of 32 (16 px patches merged 2x2); either
# resample blurs the cell edges, so each canvas is padded (white) to multiples of IMAGE_PATCH and the
# servers pass max_pixels = IMAGE_MAX_PIXELS (a 30x30 -> 30x30 pair: 1120 x 544, ~595 vision tokens;
# a 30x30 single: 544 x 544, ~289).
CELL_PX = 15
RULERS = 5
SEP_PX = 1
IMAGE_MAX_PIXELS = 1_048_576
IMAGE_PATCH = 32


def _pad(n: int) -> int:
    return -(-n // IMAGE_PATCH) * IMAGE_PATCH


def _extent(n: int, cell: int = CELL_PX) -> int:
    """Pixels spanned by n cells and their separator lines."""
    return n * (cell + SEP_PX) + SEP_PX


def _draw(canvas, g, y_off: int, x_off: int, r0: int = 0, c0: int = 0,
          mark=None, only=None, cell: int = CELL_PX) -> None:
    """Grid `g` at (y_off, x_off); (r0, c0) = its top-left cell in the full grid, so the ruler
    (every 5th line lighter) stays in full-grid coordinates for a window; `mark`: bool array
    shaped like `g`, those cells crossed; `only`: the colours drawn, the rest faded; `cell`:
    pixels per cell."""
    h, w = g.shape
    pitch = cell + SEP_PX
    canvas[y_off:y_off + _extent(h, cell), x_off:x_off + _extent(w, cell)] = _SEP_RGB
    for r in range(h + 1):
        if (r0 + r) % 5 == 0 and 0 < r0 + r:
            y = y_off + r * pitch
            canvas[y:y + SEP_PX, x_off:x_off + _extent(w, cell)] = _RULER_RGB
    for c in range(w + 1):
        if (c0 + c) % 5 == 0 and 0 < c0 + c:
            x = x_off + c * pitch
            canvas[y_off:y_off + _extent(h, cell), x:x + SEP_PX] = _RULER_RGB
    diag = np.arange(cell)
    for r in range(h):
        y0 = y_off + SEP_PX + r * pitch
        for c in range(w):
            x0 = x_off + SEP_PX + c * pitch
            v = int(g[r, c])
            sq = canvas[y0:y0 + cell, x0:x0 + cell]
            sq[:, :] = ARC_PALETTE[v % 10] if only is None or v in only else _FADED_RGB
            if mark is not None and mark[r, c]:
                for d in (-1, 1):   # white edges, then the black diagonals on top
                    ok = (diag + d >= 0) & (diag + d < cell)
                    sq[diag[ok], (diag + d)[ok]] = _MARK_LIGHT
                    sq[diag[ok], (cell - 1 - diag - d)[ok]] = _MARK_LIGHT
                sq[diag, diag] = _MARK_DARK
                sq[diag, cell - 1 - diag] = _MARK_DARK


# RULERS: row and column numbers in the image's margins. `rulers`=k labels every k-th row/column (5: in line
# with the lighter lines; 1: every one -- column numbers stacked tens over units); a tick marks every
# row/column, a longer one each labelled one. The numbers use PIL's scalable default font (anti-aliased,
# as arcagi3's frames); without PIL, a 5x7 bitmap font.
_FONT = {
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11111", "00010", "00100", "00010", "00001", "10001", "01110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
}
_LABEL_RGB = (40, 40, 40)
_TICK_RGB = (120, 120, 120)
_FONTS: Dict[Tuple[str, int], object] = {}
_LABELS: Dict[Tuple[str, str, int], np.ndarray] = {}


def _font_px(cell: int) -> int:
    return max(12, cell + 2)


def _pil_font(size: int):
    """PIL's scalable default font at `size` px, or None (no PIL, or a Pillow before 10.1)."""
    key = ("pil", size)
    if key not in _FONTS:
        try:
            from PIL import ImageFont
            _FONTS[key] = ImageFont.load_default(size=size)
        except Exception:  # noqa: BLE001 - the bitmap font instead
            _FONTS[key] = None
    return _FONTS[key]


def _label(text: str, size: int, font: str = "pil") -> np.ndarray:
    """Coverage (0..1 floats, cropped to the ink) of `text` at `size` px."""
    key = (font, text, size)
    if key in _LABELS:
        return _LABELS[key]
    f = _pil_font(size) if font == "pil" else None
    if f is not None:
        from PIL import Image, ImageDraw
        x0, y0, x1, y1 = f.getbbox("0123456789")       # one height for every number
        w = int(f.getlength(text)) + 2
        img = Image.new("L", (w, y1 - y0 + 2), 0)
        ImageDraw.Draw(img).text((1, 1 - y0), text, fill=255, font=f)
        a = np.asarray(img, dtype=np.float32) / 255.0
        cols = np.where(a.max(0) > 0)[0]
        a = a[:, cols.min():cols.max() + 1] if cols.size else a
    else:
        fs = max(1, round(size / 9))                     # (size 9*fs: glyphs 5x7 scaled by fs)
        rows = ["0".join(_FONT[ch][i] for ch in text) for i in range(7)]
        bm = np.array([[ch == "1" for ch in row] for row in rows], dtype=np.float32)
        a = np.kron(bm, np.ones((fs, fs), dtype=np.float32))
    _LABELS[key] = a
    return a


def _stamp(canvas, a, y: int, x: int, rgb=_LABEL_RGB) -> None:
    """Blend label coverage `a` onto the canvas at (y, x) in `rgb` (clipped to the canvas)."""
    h, w = a.shape
    H, W = canvas.shape[:2]
    y0, x0 = max(0, y), max(0, x)
    y1, x1 = min(H, y + h), min(W, x + w)
    if y1 <= y0 or x1 <= x0:
        return
    cov = a[y0 - y:y1 - y, x0 - x:x1 - x][..., None]
    region = canvas[y0:y1, x0:x1].astype(np.float32)
    canvas[y0:y1, x0:x1] = (region * (1 - cov) + np.array(rgb, np.float32) * cov).round().astype(np.uint8)


def _ruler_geometry(cell: int, font: str, every: int) -> Tuple[int, int, int, int, int]:
    """(label size, tick, gap, digit height, two-digit width) in px. The bitmap font keeps the
    image bench's pass-1 geometry (glyphs x2 unless a number at every 10-12 px row/column)."""
    if font == "pil" and _pil_font(_font_px(cell)) is not None:
        size, tick, gap = _font_px(cell), max(3, cell // 3), max(3, cell // 4)
    else:
        fs = 2 if (every > 1 or cell + SEP_PX >= 15) else 1
        size, tick, gap, font = 9 * fs, 3 * fs, 3 * fs, "bitmap"
    two = _label("88", size, font)
    return size, tick, gap, two.shape[0], two.shape[1]


def _ruler_margins(h: int, w: int, cell: int, every: int, font: str = "pil") -> Tuple[int, int]:
    """(top/bottom, left/right) margin in px for rulers labelled every `every` cells."""
    _, tick, gap, dh, w2 = _ruler_geometry(cell, font, every)
    side = tick + gap + w2 + 4                                   # two-digit row numbers, side by side
    top = tick + gap + (2 * dh + 2 if every == 1 and w > 10 else dh) + 4   # (dense: tens over units)
    return top, side


def _draw_rulers(canvas, h: int, w: int, y_off: int, x_off: int, r0: int, c0: int, cell: int,
                 every: int, font: str = "pil") -> None:
    size, tick, gap, dh, _ = _ruler_geometry(cell, font, every)
    if font == "pil" and _pil_font(size) is None:
        font = "bitmap"
    pitch = cell + SEP_PX
    y_end, x_end = y_off + _extent(h, cell), x_off + _extent(w, cell)
    for r in range(h):
        n = r0 + r
        yc = y_off + SEP_PX + r * pitch + cell // 2
        long_ = n % every == 0
        t = tick if long_ else max(2, tick // 2)
        canvas[yc:yc + 1, x_off - 1 - t:x_off - 1] = _TICK_RGB
        canvas[yc:yc + 1, x_end + 1:x_end + 1 + t] = _TICK_RGB
        if long_:
            a = _label(str(n), size, font)
            _stamp(canvas, a, yc - a.shape[0] // 2, x_off - 1 - tick - gap - a.shape[1])
            _stamp(canvas, a, yc - a.shape[0] // 2, x_end + 1 + tick + gap)
    dense = every == 1 and w > 10
    for c in range(w):
        n = c0 + c
        xc = x_off + SEP_PX + c * pitch + cell // 2
        long_ = n % every == 0
        t = tick if long_ else max(2, tick // 2)
        canvas[y_off - 1 - t:y_off - 1, xc:xc + 1] = _TICK_RGB
        canvas[y_end + 1:y_end + 1 + t, xc:xc + 1] = _TICK_RGB
        if not long_:
            continue
        if dense:  # tens over units, one digit wide
            top_y = y_off - 1 - tick - gap - (2 * dh + 2)
            bot_y = y_end + 1 + tick + gap
            for dy, txt in ((0, str(n // 10) if n >= 10 else ""), (dh + 2, str(n % 10))):
                if txt:
                    a = _label(txt, size, font)
                    _stamp(canvas, a, top_y + dy, xc - a.shape[1] // 2)
                    _stamp(canvas, a, bot_y + dy, xc - a.shape[1] // 2)
        else:
            a = _label(str(n), size, font)
            _stamp(canvas, a, y_off - 1 - tick - gap - a.shape[0], xc - a.shape[1] // 2)
            _stamp(canvas, a, y_end + 1 + tick + gap, xc - a.shape[1] // 2)


def _png(canvas) -> bytes:
    """RGB uint8 array -> PNG bytes. Pure stdlib (zlib), no PIL."""
    import struct
    import zlib
    height, width = canvas.shape[:2]
    raw = b"".join(b"\x00" + canvas[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _word(text: str, size: int) -> Optional[np.ndarray]:
    """Coverage of a word (letters with descenders) in the PIL font, or None without PIL."""
    key = ("word", text, size)
    if key in _LABELS:
        return _LABELS[key]
    f = _pil_font(size)
    if f is None:
        return None
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = f.getbbox("Agjpqy0123456789")
    img = Image.new("L", (int(f.getlength(text)) + 2, y1 - y0 + 2), 0)
    ImageDraw.Draw(img).text((1, 1 - y0), text, fill=255, font=f)
    a = np.asarray(img, dtype=np.float32) / 255.0
    _LABELS[key] = a
    return a


def _legend(colours, width: int, cell: int, font: str) -> np.ndarray:
    """THE COLOUR LEGEND (run-8 feedback: no key, 1 vs 9 and 5 vs 7 read alike): a white strip
    `width` px wide, for each colour a swatch with its digit inside and (PIL font) its name beside
    it, wrapped onto more rows when needed."""
    size = max(11, _font_px(cell) - 4)
    sw = size + 7                                     # swatch side

    def layout(named):
        items = []
        for c in colours:
            name = _word(ARC_NAMES[c], size) if named and font == "pil" else None
            items.append((c, name, sw + (5 + name.shape[1] if name is not None else 0) + 14))
        rows, cur, x = [], [], 8
        for it in items:
            if cur and x + it[2] > width - 4:
                rows.append(cur)
                cur, x = [], 8
            cur.append((x, it))
            x += it[2]
        return rows + ([cur] if cur else [])

    rows = layout(True)
    if len(rows) > 2:  # a narrow image (a small grid alone): the digits only
        rows = layout(False)
    row_h = sw + 8
    strip = np.empty((row_h * len(rows) + 4, width, 3), dtype=np.uint8)
    strip[:, :] = _PAD_RGB
    for i, row in enumerate(rows):
        y = 6 + i * row_h
        for x, (c, name, _) in row:
            strip[y:y + sw, x:x + sw] = _SEP_RGB
            strip[y + 1:y + sw - 1, x + 1:x + sw - 1] = ARC_PALETTE[c]
            d = _label(str(c), size, font)
            ink = (255, 255, 255) if sum(ARC_PALETTE[c]) < 300 else (0, 0, 0)
            _stamp(strip, d, y + (sw - d.shape[0]) // 2, x + (sw - d.shape[1]) // 2, ink)
            if name is not None:
                _stamp(strip, name, y + (sw - name.shape[0]) // 2, x + sw + 5)
    return strip


def _canvas(h: int, w: int, colours, cell: int, font: str) -> np.ndarray:
    """A white canvas for an h x w px picture with the colour legend under it (colours: those
    shown; empty: no legend), padded to the vision patch grid."""
    width = _pad(w)
    strip = _legend(colours, width, cell, font) if colours else None
    extra = strip.shape[0] if strip is not None else 0
    canvas = np.empty((_pad(h + extra), width, 3), dtype=np.uint8)
    canvas[:, :] = _PAD_RGB
    if strip is not None:
        canvas[h:h + extra] = strip
    return canvas


def _shown(*grids) -> List[int]:
    """The ARC colours present in the grids drawn (the legend's entries)."""
    out = set()
    for g in grids:
        out |= {int(v) for v in np.unique(g) if 0 <= int(v) <= 9}
    return sorted(out)


def _view(grid, box, mark):
    """(window, r0, c0, mark window) for box=(r0, c0, r1, c1) (inclusive, clipped); mark: a
    bool array shaped like `grid` or an iterable of (r, c) cells."""
    g = np.asarray(grid, dtype=int)
    m = None
    if mark is not None:
        arr = np.asarray(mark)
        if arr.shape == g.shape and arr.dtype == bool:
            m = arr
        else:
            m = np.zeros(g.shape, dtype=bool)
            for r, c in mark:
                if 0 <= r < g.shape[0] and 0 <= c < g.shape[1]:
                    m[r, c] = True
    if box is None:
        return g, 0, 0, m
    r0, c0 = max(0, box[0]), max(0, box[1])
    r1, c1 = min(g.shape[0] - 1, box[2]), min(g.shape[1] - 1, box[3])
    return (g[r0:r1 + 1, c0:c1 + 1], r0, c0,
            None if m is None else m[r0:r1 + 1, c0:c1 + 1])


def _panel(g, cell: int, rulers: int, font: str) -> Tuple[int, int, int, int]:
    """(height, width, top margin, side margin) of grid `g` drawn with its rulers."""
    h, w = g.shape
    top, side = _ruler_margins(h, w, cell, rulers, font) if rulers else (0, 0)
    return _extent(h, cell) + 2 * top, _extent(w, cell) + 2 * side, top, side


def _draw_panel(canvas, g, y: int, x: int, r0, c0, m, keep, cell: int, rulers: int, font: str) -> None:
    _, _, top, side = _panel(g, cell, rulers, font)
    _draw(canvas, g, y + top, x + side, r0, c0, m, keep, cell)
    if rulers:
        _draw_rulers(canvas, g.shape[0], g.shape[1], y + top, x + side, r0, c0, cell, rulers, font)


def render_png(grid: Grid, box: Optional[Box] = None, mark: Union[Mask, Sequence[Cell], None] = None,
               only: Optional[List[int]] = None, cell: int = CELL_PX, rulers: int = RULERS,
               font: str = "pil", legend: bool = True) -> bytes:
    """Render `grid` to PNG bytes: each cell a 15 x 15 px square (CELL_PX), 1 px grey lines
    between cells and every 5th line lighter, row and column numbers every 5 (RULERS) in margins
    on all four sides, canonical ARC palette, a colour legend underneath (legend=False: none),
    white outside the grid (the canvas is padded to the vision patch grid, see CELL_PX).
    box/mark/only: see save_png. cell: pixels per cell; rulers=k: numbers every k cells (0:
    none); font "pil" (anti-aliased) or "bitmap"."""
    g, r0, c0, m = _view(grid, box, mark)
    ph, pw, _, _ = _panel(g, cell, rulers, font)
    canvas = _canvas(ph, pw, _shown(g) if legend else [], cell, font)
    _draw_panel(canvas, g, 0, 0, r0, c0, m, None if only is None else set(only), cell, rulers, font)
    return _png(canvas)


def save_png(grid: Grid, path: str, box: Optional[Box] = None, mark: Union[Mask, Sequence[Cell], None] = None,
             only: Optional[List[int]] = None) -> str:
    """Render `grid` to a PNG file and return the path -- pair with the view_image tool to
    LOOK at any grid you construct. 15 px per cell, every 5th line lighter, row and column
    numbers every 5 in the margins, a colour legend underneath (each colour's digit and name).
    box=(r0, c0, r1, c1): only that inclusive window (a bbox() result works), same scale,
    numbered in the full grid's coordinates.
    mark=bool array shaped like grid, or a list of (r, c): those cells crossed out.
    only=[colours]: draw just these colours, the others faded."""
    data = render_png(grid, box, mark, only)
    with open(path, "wb") as f:
        f.write(data)
    return path


def render_pair_png(left: Grid, right: Grid, box: Optional[Box] = None,
                    mark: Union[Mask, Sequence[Cell], None] = None, only: Optional[List[int]] = None,
                    cell: int = CELL_PX, rulers: int = RULERS, font: str = "pil", legend: bool = True) -> bytes:
    """Render two grids side by side in ONE image, `left` then `right`, an
    arrow in the gap between them, both at 15 px per cell (CELL_PX) with their
    own row/column numbers, so a size change between them is visible directly
    (an 22x28 input next to a 3x4 output looks like what it is). Use for
    input->output pairs: seeing both in one frame beats holding one in memory
    while you look at the other. box/only as in save_png, for both; mark: the
    cells crossed on both."""
    def fits(g):  # a bool mask applies to a grid of its own shape; a cell list to both
        if mark is None:
            return None
        arr = np.asarray(mark)
        return None if arr.dtype == bool and arr.shape != np.asarray(g).shape else mark
    a, ra, ca, ma = _view(left, box, fits(left))
    b, rb, cb, mb = _view(right, box, fits(right))
    keep = None if only is None else set(only)
    (ha, wa, _, _), (hb, wb, _, _) = _panel(a, cell, rulers, font), _panel(b, cell, rulers, font)
    gap = 2 * cell
    height = max(ha, hb)
    canvas = _canvas(height, wa + gap + wb, _shown(a, b) if legend else [], cell, font)
    for g, x_off, ph, r0, c0, m in ((a, 0, ha, ra, ca, ma), (b, wa + gap, hb, rb, cb, mb)):
        _draw_panel(canvas, g, (height - ph) // 2, x_off, r0, c0, m, keep, cell, rulers, font)  # centred
    # the arrow in the gap: a horizontal stroke with a triangular head
    ymid = height // 2
    x0, x1 = wa + gap // 5, wa + gap - gap // 5
    canvas[ymid - 1:ymid + 2, x0:x1] = _ARROW_RGB
    for k in range(gap // 4):
        canvas[ymid - k - 1:ymid + k + 2, x1 - k - 1] = _ARROW_RGB
    return _png(canvas)


def save_pair_png(left: Grid, right: Grid, path: str, box: Optional[Box] = None,
                  mark: Union[Mask, Sequence[Cell], None] = None, only: Optional[List[int]] = None) -> str:
    """Render two grids side by side to a PNG file (left -> right, same scale);
    box/mark/only as in save_png, applied to both."""
    data = render_pair_png(left, right, box, mark, only)
    with open(path, "wb") as f:
        f.write(data)
    return path


def save_diff_png(a: Grid, b: Grid, path: str, box: Optional[Box] = None) -> str:
    """Render grids `a` and `b` side by side with every cell where they differ crossed
    out on both (e.g. expected vs your output); different shapes: just the pair."""
    ga, gb = np.asarray(a), np.asarray(b)
    mark = (ga != gb) if ga.shape == gb.shape else None
    return save_pair_png(ga, gb, path, box=box, mark=mark)
