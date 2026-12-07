"""Round prompt construction: task serialization, gridlib reference, pinned
ledger facts, and failure-feedback diffs (docs/agentic_harness_plan.md 3.1).

Grid text format matches scripts/eval_full_pipeline.py's token scheme
(digits 0-9 concatenated per row, rows newline-separated, no header) so a
human or a model conditioned on that convention reads it the same way.
"""

from __future__ import annotations

import ast
import inspect
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..grid import Grid
from . import gridlib

SYSTEM_PROMPT = (
    "You solve ARC-AGI puzzles: infer one transformation rule from a few "
    "input/output grid examples, then implement it as a Python function "
    "`transform(grid)` that takes a single grid (a 2-D numpy integer array, "
    "values 0-9) and returns the transformed grid (numpy array or nested "
    "list of ints). Use only numpy (`np`) and the provided `gridlib` helpers "
    "-- no other imports, no file or network access, no randomness. "
    "Put the complete function in one ```python fenced code block FIRST, "
    "before any other text -- the block is verified as soon as it closes. "
    "If you want to explain your reasoning, keep it brief and put it AFTER "
    "the code block: text before the code delays verification, and a long "
    "explanation after it risks being the part that gets cut off if you run "
    "out of tokens, not the code."
)

# Functions documented to the model — kept in sync with gridlib.py by
# introspection rather than a hand-copied blurb (see gridlib_reference).
# The reference in the system prompt, grouped by purpose (user 2026-10-05: in the system prompt and
# documented well -- a model looking a helper up with help() wastes a turn).
# Only the helpers the sessions use (user 2026-10-11: "just remove the rarely used ones"): in the eval-120 traces
# (248a9efc full docs, 120 sessions; 231f6ce8/b77d2c02 one-liners, 480) show_pair, nesting, panels, dilate,
# touching, match_objects, ray, symmetry_axes, symmetry_breaks, mirrors, find_tiling, period, blocks, same_shape,
# shape_key and save_diff_png were called in under ~5% of sessions (ray and symmetry_breaks never). They stay in
# gridlib (describe() uses several, and code that calls them still runs) -- just not listed.
_GRIDLIB_GROUPS = [
    ("Printing and summaries", ["show", "show_diff", "describe", "grid_summary", "pair_summary", "where",
                                "cells"]),
    ("Objects and regions", ["objects", "connected_components", "components", "blobs", "background",
                             "bbox", "crop", "palette", "holes", "frames"]),
    ("What changed between two grids", ["changes", "grid_diff"]),
    ("Lines", ["runs", "segments"]),
    ("Rotations and reflections", ["dihedral"]),
]
_GRIDLIB_IMAGES = ("Images (look at them with the view_image tool)",
                   ["save_png", "save_pair_png"])
_GRIDLIB_FUNCS = [name for _, names in _GRIDLIB_GROUPS for name in names]

_CODE_FENCE = re.compile(r"```(?:python)?[ \t]*\r?\n(.*?)```", re.DOTALL)
# Capturing group so callers can tell an explicit ```python open from a bare
# ``` open (see `extract_code`'s `_looks_like_code` gate on the latter).
_OPEN_FENCE = re.compile(r"```(python)?[ \t]*\r?\n")


def serialize_grid(grid: Grid) -> str:
    """Digit rows, newline-separated — the inverse of eval_full_pipeline's
    decode_grid. E.g. [[1,2],[3,4]] -> "12\\n34"."""
    return "\n".join("".join(str(int(v)) for v in row) for row in grid)


def _signature(fn, typed: bool = False) -> str:
    """name(a, b=1) -- the signature without type annotations (they only add noise); typed=True (the helpers in
    _GRIDLIB_TYPED) keeps them and the return type: (a: int, b: list | None = None) -> dict."""
    sig = inspect.signature(fn)

    def ann(a) -> str:
        return a if isinstance(a, str) else getattr(a, "__name__", repr(a))

    params = []
    for q in sig.parameters.values():
        s = q.name + (f": {ann(q.annotation)}" if typed and q.annotation is not inspect.Parameter.empty else "")
        if q.default is not inspect.Parameter.empty:
            s += f" = {q.default!r}" if typed and q.annotation is not inspect.Parameter.empty else f"={q.default!r}"
        params.append(s)
    ret = f" -> {ann(sig.return_annotation)}" if typed and sig.return_annotation is not inspect.Signature.empty else ""
    return f"({', '.join(params)}){ret}"


# One line per helper (user 2026-10-09: the system prompt was far too long -- the full docstrings were
# ~3,800 of its ~5,300 tokens; arcagi3's prompt is ~1,100). The full doc is help(gridlib.name).
_GRIDLIB_ONE_LINE = {
    "show": "print a grid as numbered digit rows (box=(r0, c0, r1, c1): a window; bg=c: c printed as '.')",
    "show_diff": "print b with the cells equal to a's as '.', then the changed cells (r, c, a, b)",
    "describe": "prints a first look at a grid -- background, panels, objects, holes, frames, symmetries, "
                "tiling -- and returns nothing",
    "grid_summary": "one line: shape and colour counts",
    "pair_summary": "one line about an input/output pair: shapes, counts, the colour changes and their cells",
    "where": "a set of cells (or a mask) as text: each (r,c), or the rows and columns they span",
    "cells": "(row, col, colour) triples of every cell of a colour (or of every cell not of the background; "
             "a bool mask: its True cells)",
    "objects": "same-colour connected pieces; 8-connected, skipping the background",
    "connected_components": "same-colour pieces as (colour, mask) pairs; 8-connected, skipping the background",
    "components": "the connected groups of a bool mask's True cells, one mask each",
    "blobs": "multi-colour objects: touching cells of any colour but the background; colors: colour -> count, "
             "patch: the cropped box",
    "background": "the most frequent colour",
    "bbox": "(r0, c0, r1, c1) inclusive box of a mask, of cells, of one object or one (colour, mask) pair",
    "crop": "the sub-grid inside an inclusive box",
    "palette": "colour -> cell count (a Counter)",
    "holes": "the regions a mask encloses (4-connected; open to the border = not a hole)",
    "frames": "one-colour rectangles (solid or outline), largest first, with their interiors",
    "changes": "what changed from grid a to grid b, object by object, as text",
    "grid_diff": "the cell-level diff of two same-shape grids: every differing cell as (r, c, a_value, b_value)",
    "runs": "runs of equal values in a 1-D sequence as (start, end inclusive, value)",
    "segments": "straight lines of one colour (horizontal, vertical, optionally diagonal) as (r0, c0, r1, c1, "
                "colour), longest first",
    "dihedral": "the 8 rotations and reflections of a grid by name: id, rot90, rot180, rot270, flip_lr, flip_ud, "
                "transpose, anti_transpose",
    "save_png": "render a grid to a PNG and return its path (look at it with view_image)",
    "save_pair_png": "render two grids side by side to a PNG and return its path",
}


# The dict types the helpers return (gridlib's TypedDicts), printed with their fields from the live annotations
_GRIDLIB_TYPED_DICTS = ("Object", "Blob", "Frame")


def _typed_dict_line(cls) -> str:
    """Object = {color: int, mask: Mask, ...} -- a TypedDict's fields from its live annotations."""
    def ann(v) -> str:   # (TypedDict wraps postponed annotations in ForwardRef)
        v = getattr(v, "__forward_arg__", v)
        return v if isinstance(v, str) else getattr(v, "__name__", repr(v))
    return f"  {cls.__name__} = {{" + ", ".join(f"{k}: {ann(v)}" for k, v in cls.__annotations__.items()) + "}"


def gridlib_reference() -> str:
    """The gridlib block that closes the system prompt: the types, then grouped by purpose one line per helper --
    its live typed signature with the return type (it can never drift; user 2026-10-22: "all the gridlib functions
    should have the standard python typing and what they return") and _GRIDLIB_ONE_LINE."""
    lines = ["# gridlib (pre-imported everywhere; help(gridlib.name) prints a helper's full doc)",
             "Types: Grid = 2-D int numpy array (colours 0-9; nested lists of ints work too); Mask = bool array of "
             "the grid's shape; Box = (r0, c0, r1, c1) inclusive, rows first; Cell = (r, c); positions from 0.",
             "Dicts returned (TypedDict):"]
    lines += [_typed_dict_line(getattr(gridlib, name)) for name in _GRIDLIB_TYPED_DICTS]
    groups = _GRIDLIB_GROUPS + [_GRIDLIB_IMAGES]
    for title, names in groups:
        lines.append(title.split(" (")[0] + ":")
        for name in names:
            lines.append(f"  gridlib.{name}{_signature(getattr(gridlib, name), typed=True)}: "
                         f"{_GRIDLIB_ONE_LINE[name]}")
    return "\n".join(lines)


def _grid_shape(got) -> Optional[Tuple[int, int]]:
    """(rows, cols) of an output that is a grid -- [] counts as 0x0 -- else None (a number, a flat
    list, rows of different lengths)."""
    try:
        a = np.asarray(got)
    except (ValueError, TypeError):
        return None
    if a.size == 0:
        return 0, 0
    if a.ndim != 2 or a.dtype == object:
        return None
    return int(a.shape[0]), int(a.shape[1])


def _degenerate(got, inp, expected) -> List[str]:
    """Plain words for an output that did nothing (run-8 feedback: "32 cells differ" read as a wrong
    rule when a branch never fired): identical to the input, empty, one colour."""
    g = np.asarray(got)
    if g.size == 0:
        return ["your output is empty"]
    if inp is not None:
        i = np.asarray(inp)
        if i.shape == g.shape and np.array_equal(i, g):
            return ["your output is identical to this example's input -- transform changed nothing"]
    vals = np.unique(g)
    if len(vals) == 1 and len(np.unique(np.asarray(expected))) > 1:
        return [f"your output is all one colour ({int(vals[0])})"]
    return []


def demo_feedback(idx: int, expected: Grid, got: object, label: str = "demo",
                  max_cells: int = 8, inp: Optional[Grid] = None) -> str:
    """One demo's compact failure diff (~<600 tokens): a one-line shape
    check FIRST (before any cell detail, so a wrong-domain program's
    feedback doesn't get buried in irrelevant cell-level noise), then, only
    when dims match, a "N/M cells correct" count, first 8 mismatched cells,
    and palette deltas -- so a near-miss (dims right, a handful of cells
    off) reads very differently from a wrong-domain guess (dims already
    wrong). `got` is either the candidate's output grid or an exception
    string (transform raised, including a sandbox timeout string). `label`
    names the examples ("demo"; the session harness: "example", as its intro).
    `max_cells`: how many mismatched cells are listed (the session harness: session.CELLS_LISTED = 80;
    past it, where all of them lie)."""
    if isinstance(got, str):
        if re.search(r"name '(train|test_inputs)' is not defined", got):
            got += ("\n  (train and test_inputs exist only in run_python and the modules it "
                    "imports; transform(grid) gets the grid and nothing else)")
        return f"{label} {idx}: transform raised: {got}"
    eh, ew = len(expected), len(expected[0]) if expected else 0
    shape = _grid_shape(got)
    if shape is None:  # (run 7, 4e34c42c: a returned int crashed the report and ended the session)
        return (f"{label} {idx}: your output is not a grid (a list of equal-length rows of "
                f"integers): got {type(got).__name__} {repr(got)[:120]}")
    gh, gw = shape
    flags = "".join(f"\n  {f}" for f in _degenerate(got, inp, expected))
    if (eh, ew) != (gh, gw):
        return f"{label} {idx}: shape mismatch, expected {eh}x{ew} got {gh}x{gw}" + flags
    diffs = gridlib.grid_diff(expected, got)
    if not diffs:
        return f"{label} {idx}: MATCH"
    total = eh * ew
    n_correct = total - len(diffs)
    exp_pal, got_pal = gridlib.palette(expected), gridlib.palette(got)
    colors = set(exp_pal) | set(got_pal)
    pal_delta = {c: got_pal.get(c, 0) - exp_pal.get(c, 0) for c in colors
                if got_pal.get(c, 0) != exp_pal.get(c, 0)}
    if len(diffs) <= max_cells:
        listed = f"  mismatches (r,c,expected,got): {diffs}\n"
    else:
        listed = (f"  first mismatches (r,c,expected,got): {diffs[:max_cells]}, ... all "
                  f"{len(diffs)} {gridlib.where([(r, c) for r, c, _, _ in diffs], 0)}\n")
    return (f"{label} {idx}: {n_correct}/{total} cells correct, {len(diffs)}/{total} cells differ "
           f"(dims match {eh}x{ew})" + flags + "\n" + listed
           + f"  palette delta (color: got-expected count): {pal_delta}")


def build_feedback(demos: Sequence[Tuple[Grid, Grid]],
                   per_demo: Sequence[Tuple[bool, object]], label: str = "demo",
                   max_cells: int = 8) -> str:
    """Feedback block for a failed round: one compact diff line/block per demo."""
    lines = []
    for i, ((inp, expected), (matched, got)) in enumerate(zip(demos, per_demo)):
        lines.append(f"{label} {i + 1}: MATCH" if matched
                     else demo_feedback(i + 1, expected, got, label, max_cells, inp))
    return "\n".join(lines)


def build_prompt(task_id: str, demos: Sequence[Tuple[Grid, Grid]], ledger_text: str = "",
                 feedback_text: Optional[str] = None,
                 prior_src: Optional[str] = None) -> List[Dict[str, str]]:
    """One round's full messages list. `feedback_text`/`prior_src` given ->
    revise framing; both None -> fresh propose framing."""
    parts = [f"TASK {task_id}: {len(demos)} training example(s) below."]
    for i, (gi, go) in enumerate(demos):
        parts.append(f"Example {i + 1} INPUT:\n{serialize_grid(gi)}\n"
                     f"Example {i + 1} OUTPUT:\n{serialize_grid(go)}")
    parts.append(gridlib_reference())
    if ledger_text:
        parts.append(ledger_text)
    if prior_src is not None:
        parts.append(f"Your previous attempt:\n```python\n{prior_src}\n```")
    if feedback_text:
        parts.append(
            "Your previous program is WRONG - it was executed against the examples and "
            "FAILED (results below). Do NOT resubmit it unchanged; that wastes the round. "
            "If you see the concrete bug, fix it; if the hypothesis itself is wrong, "
            "propose a structurally different rule.\n" + feedback_text)
        parts.append("Revise `transform` to fix the mismatches above without breaking "
                     "any example that already matched. Reply with the full corrected "
                     "function in one ```python fenced block FIRST, then at most a "
                     "couple of brief sentences on what changed.")
    else:
        parts.append("Write `transform(grid)` implementing the rule shown above. Reply "
                     "with the full function in one ```python fenced block FIRST; you "
                     "may add brief reasoning AFTER the code block if it helps.")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)}]


def _looks_like_code(tail: str) -> bool:
    """Heuristic gate for recovering an unterminated BARE ``` fence (no
    'python' label): only worth treating as real code if the trailing text
    actually looks like a Python function body. Every valid candidate must
    define `transform`, so 'def ' is a reliable, cheap signal -- this guards
    against a model's stray ``` used as a passing mention in prose (e.g. "I
    format code with ``` fences") being mistaken for a second, real,
    unterminated code block. A ```python-labeled open skips this check
    entirely -- an explicit language tag is unambiguous."""
    return "def " in tail


def extract_code(text: str) -> Optional[str]:
    """Source of the LAST COMPLETE ```(python)?...``` fenced block in
    `text` (matches scripts/author_programs.py's parsing convention), with a
    narrow fallback for a genuinely truncated completion.

    Bug this replaced (dev-A r2 postmortem): a closing ``` fence is
    textually indistinguishable from an opening one -- both are just
    "```" (optionally "python") followed by a newline. The old
    implementation searched the WHOLE text for "the last opening-fence-
    shaped thing" and compared its position to the last COMPLETE block's
    start; whenever a well-formed block was followed by ANY trailing prose,
    that search found the block's own CLOSING fence, decided it was a new
    unterminated "opening" fence, and returned the trailing prose as the
    "recovered" program -- discarding the real code entirely (measured on
    25% of r2's rounds). The fix: a trailing open fence is only ever
    searched for in the text STRICTLY AFTER the last complete block ends --
    never at or before it -- so the block's own closing fence can never be
    mistaken for a new opening one.

    Priority:
      1. A trailing fence found after the last complete block (or anywhere,
         if there is no complete block at all) is recovered as everything
         from its end to EOF -- but only if it has SOME non-whitespace
         content, and either opens with ```python outright, or is a bare
         ``` immediately followed by text that looks like Python source
         (`_looks_like_code`). This is the truncated-completion case
         (finish_reason == 'length'): the closing fence never arrived.
      2. Otherwise, the LAST complete block's code.
      3. None when there is no fenced block at all (complete or otherwise),
         or the only candidate trailing fence has nothing usable after it.
    """
    matches = list(_CODE_FENCE.finditer(text))
    search_from = matches[-1].end() if matches else 0
    fallback = matches[-1].group(1).strip() if matches else None

    trailing_open = None
    for m in _OPEN_FENCE.finditer(text, search_from):
        trailing_open = m  # keep the LAST open strictly after the last complete block
    if trailing_open is not None:
        tail = text[trailing_open.end():].strip()
        is_python_labeled = trailing_open.group(1) is not None
        if tail and (is_python_labeled or _looks_like_code(tail)):
            return tail

    return fallback


# ---------------------------------------------------------------------------
# Truncation salvage (r6-lite): last-resort recovery ONLY when finish_reason
# == 'length' AND extract_code above already returned None. By construction,
# extract_code returns None exactly when the text contains no COMPLETE
# ```...``` pair anywhere (a single complete pair, however it got paired,
# always gives extract_code a non-None `fallback`) -- so by the time these
# run, the completion is a genuinely bare, unterminated fragment: either no
# fence marker was ever opened, or exactly one was and its gates (empty
# tail, or a bare fence whose content doesn't "look like code") rejected it.
# These two heuristics are deliberately MORE PERMISSIVE than extract_code --
# no `_looks_like_code` gate, no python-label requirement -- because this
# path only ever runs after every careful rule already failed; a little
# extra false-positive risk (garbage that fails to compile and reads back as
# an ordinary 'mismatch' round) is strictly better than discarding a round's
# real work as reject_reason='truncated'.
# ---------------------------------------------------------------------------

def salvage_truncated_python_block(text: str) -> Optional[str]:
    """Salvage (a): the LAST fenced block opening ANYWHERE in `text` --
    bare ``` or ```python, complete or (far more likely, here) unterminated,
    including one still inside an unclosed <think> region -- with actual
    content after it. Scans candidates from the end of the text backward and
    returns the first (i.e. most recent) one with non-whitespace content, so
    a final, empty reconsideration ("...let me start over:\n```python\n"
    <cut off>) falls through to an earlier, still-recoverable attempt rather
    than shadowing it the way extract_code's single "keep the LAST open"
    scan would."""
    opens = list(_OPEN_FENCE.finditer(text))
    for m in reversed(opens):
        body = text[m.end():].strip()
        if body:
            return body
    return None


def salvage_bare_def_transform(text: str) -> Optional[str]:
    """Salvage (b): last resort when (a) also finds nothing (no fence marker
    at all -- the model was cut off mid-prose before ever opening one, or
    wrote the function without fencing it). Slices from the LAST occurrence
    of "def transform" to EOF and requires the slice to parse under
    `ast.parse`; a token-limit cutoff lands mid-statement far more often
    than not, so on a parse failure it strips trailing lines one at a time
    (up to 10) and retries, returning as soon as one parses. `None` if
    nothing parses within that budget, or "def transform" never appears."""
    idx = text.rfind("def transform")
    if idx == -1:
        return None
    lines = text[idx:].splitlines()
    for n_drop in range(11):  # 0..10 trailing lines dropped
        candidate = "\n".join(lines[: len(lines) - n_drop] if n_drop else lines)
        if not candidate.strip():
            break
        try:
            ast.parse(candidate)
        except SyntaxError:
            continue
        return candidate
    return None


def salvage_truncated_code(text: str) -> Optional[str]:
    """Combined truncation-salvage entry point (r6-lite): try (a) then (b)
    in order, return None if neither recovers anything. See harness.py's
    round loop for where this is called (only on finish_reason == 'length'
    with extract_code(text) is None) and RoundTrace.salvaged for how a
    successful recovery is recorded."""
    return salvage_truncated_python_block(text) or salvage_bare_def_transform(text)
