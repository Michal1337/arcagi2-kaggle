"""run_python: every call runs in a NEW process (the arcagi3 v4 harness's model, 2026-10-02).

Nothing from earlier calls exists - variables, functions, imports; only the files in the task's
working directory persist. The model keeps what it reuses in .py files and imports it
(`from transform import transform`): the working directory is the first import root, and a fresh
process always reads the current file (a persistent kernel kept serving the version imported
first). A timeout or crash costs that one call, never a kernel's worth of state.

Each call: the working directory as cwd and sys.path[0]; the pre-imported names (show, np,
gridlib, math, itertools, collections and its Counter / defaultdict / deque, heapq, re, json) as
builtins, so the model's own modules see them too; `train` and `test_inputs` as builtins of the
python call only (its modules see them; the program checker never does: transform(grid) gets the
grid alone -- the v4h eval run hit 21 NameErrors on `train` inside the model's own analysis
modules, written as the run_python description asks); REPL-style output (stdout + the repr of a trailing expression); the traceback of the
model's own frames on an error, after what was printed before it; on a timeout, what was printed
so far and where the code was: 2 s before the deadline the code is interrupted (POSIX; its own
`finally` blocks run, its traceback shows the line), and if it is stuck in C the parent kills it at
the deadline and reads the spill file and a faulthandler dump. No network, no other programs, only
the working directory readable/writable besides Python's library (sandbox.confine); memory and CPU
rlimits (POSIX).

forkserver (POSIX) forks each call from a server that has numpy and gridlib imported already;
spawn (Windows, tests) pays the imports per call.
"""

from __future__ import annotations

import ast
import contextlib
import io
import multiprocessing as mp
import os
import re
import sys
import tempfile
import time
import traceback
from typing import Optional

# One BLAS thread in every process started from here on (the python calls, the session's
# verification worker): OpenBLAS sizes per-thread buffers by the CPU count and, under the
# sandbox's 4 GB RLIMIT_AS, died with 'Memory allocation still failed' on a 64-CPU node (Eden
# 1818855); Kaggle's L4 box has 46 CPUs.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

TEXT_CAP = 200_000  # each captured text field, head + tail, before it crosses the pipe
SOURCE = "<session>"  # the filename tracebacks show for the call's own code


def truncate_middle(text: str, max_chars: int) -> str:
    """Head+tail cap with an explicit '[... N chars omitted ...]' marker -
    output is never silently dropped and never reformatted, only elided in
    the middle when it exceeds `max_chars`."""
    if len(text) <= max_chars:
        return text
    head = max(1, int(max_chars * 0.6))
    tail = max(1, max_chars - head)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}"


PREIMPORTED_TEXT = ("show(grid), np, gridlib, scipy, ndimage (= scipy.ndimage), math, itertools, "
                    "collections (and its Counter, defaultdict, deque), heapq, re and json")


def preimported() -> dict:
    """The names every python call, program file and module of the working directory has without
    importing them (models forget the imports they use most: 19 of the 33 NameErrors in the
    Flash-Next eval-120 run were `gridlib` inside the model's own module; arcagi3 v4.1: ndimage
    by its own name, "scipy.ndimage loaded" was read as ndimage given)."""
    import collections
    import heapq
    import itertools
    import json
    import math

    import numpy as np

    from . import gridlib
    mods = {"show": gridlib.show, "np": np, "gridlib": gridlib, "math": math, "itertools": itertools,
            "collections": collections, "heapq": heapq, "re": re, "json": json}
    mods.update({k: getattr(collections, k) for k in ("Counter", "defaultdict", "deque")})
    try:
        import scipy
        import scipy.ndimage
        mods["scipy"], mods["ndimage"] = scipy, scipy.ndimage
    except ImportError:  # an environment without scipy: the rest still works
        pass
    return mods


def install_preimported(workdir: Optional[str]) -> None:
    """This process: the working directory as cwd and first import root, the pre-imported names
    as builtins (seen by the model's own modules too), `import gridlib` -> the trusted module."""
    import builtins

    from . import gridlib
    if workdir:
        with contextlib.suppress(OSError):
            os.chdir(workdir)
        sys.path.insert(0, os.path.realpath(workdir))
    sys.dont_write_bytecode = True  # an edited file is always read again, never a stale .pyc
    for k, v in preimported().items():
        setattr(builtins, k, v)
    sys.modules.setdefault("gridlib", gridlib)


def _format_traceback(e: BaseException) -> str:
    """The traceback with the harness's exec/eval frame dropped: the first frame shown is the
    model's own code ('File "<session>", line N')."""
    tb = e.__traceback__
    if tb is not None:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(e), e, tb)).rstrip("\n")


def exec_repl(code: str, ns: dict, out) -> dict:
    """REPL-style execution: all statements; a trailing bare expression is evaluated separately
    and its repr returned (None suppressed). stdout and stderr go to `out`."""
    try:
        tree = ast.parse(code, filename=SOURCE, mode="exec")
    except SyntaxError as e:
        return {"value_repr": None,
                "error": "".join(traceback.format_exception_only(type(e), e)).rstrip("\n")}
    body, last = list(tree.body), None
    if body and isinstance(body[-1], ast.Expr):
        last = ast.Expression(body[-1].value)
        body = body[:-1]
    value_repr = error = None
    import linecache  # tracebacks of the call's own code show its source lines
    linecache.cache[SOURCE] = (len(code), None, code.splitlines(True), SOURCE)
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            exec(compile(ast.Module(body=body, type_ignores=[]), SOURCE, "exec"), ns)  # noqa: S102
            if last is not None:
                value = eval(compile(last, SOURCE, "eval"), ns)  # noqa: S307
                if value is not None:
                    value_repr = repr(value)
        except BaseException as e:  # noqa: BLE001 - untrusted code
            error = _format_traceback(e)
    return {"value_repr": value_repr, "error": error}


class _Tee(io.StringIO):
    """What the code prints, also written to the spill file as it goes: a timeout kills the
    process, and the parent then reads what was printed before."""

    def __init__(self, spill):
        super().__init__()
        self.spill = spill

    def write(self, s):
        self.spill.write(s)
        self.spill.flush()
        return super().write(s)


class _Deadline(BaseException):
    """Raised inside the model's code just before the hard kill (a BaseException, so a bare
    `except Exception` in a search loop does not swallow it; `finally` blocks still run)."""


NO_OUTPUT_HINT = ("Nothing was printed before the deadline: print progress inside a long loop "
                  "(or results as they are found) to see partial results.")


def _timeout_message(timeout: float, stdout: str) -> str:
    return (f"timed out after {timeout:g}s (an infinite loop, or too slow?)"
            + ("" if stdout.strip() else " " + NO_OUTPUT_HINT))


def _arm_soft_deadline(at: float, fired: list) -> None:
    """SIGALRM at `at` raises _Deadline in the running code (POSIX; on Windows only the parent's
    hard kill applies). eval-120 feedback 2026-10-09: killed searches returned no partial result
    (7 of 34 timeouts printed nothing) and "looked like 'no solution exists'"."""
    import signal
    if not hasattr(signal, "setitimer"):
        return

    def _fire(_sig, _frame):
        fired.append(True)
        raise _Deadline("stopped at the time limit")
    signal.signal(signal.SIGALRM, _fire)
    signal.setitimer(signal.ITIMER_REAL, max(0.1, at - time.time()))


def _own_frames(tb_text: str) -> str:
    """A soft-deadline traceback without the harness's signal-handler frame and the _Deadline
    line: the model's own frames, innermost last."""
    lines, out, skip = tb_text.splitlines(), [], False
    for line in lines:
        if line.startswith("Traceback ("):
            continue
        if line.startswith('  File "'):
            skip = line.rstrip().endswith("in _fire")
        if skip or "_Deadline" in line:
            continue
        out.append(line)
    return "\n".join(out)


def _disarm_soft_deadline() -> None:
    import signal
    if hasattr(signal, "setitimer"):
        signal.setitimer(signal.ITIMER_REAL, 0)


def _worker(conn, payload: dict) -> None:
    import faulthandler

    from . import sandbox
    spill = open(payload["spill"], "w", encoding="utf-8", errors="replace")  # noqa: SIM115
    out = _Tee(spill)
    tb = open(payload["spill"] + ".tb", "w", encoding="utf-8")  # noqa: SIM115
    faulthandler.dump_traceback_later(max(0.2, payload["dump_at"] - time.time()), file=tb)
    fired: list = []
    try:
        sandbox._block_network()
        sandbox._limit_resources(payload["memory_mb"])
        install_preimported(payload["workdir"])
        pre = payload.get("preload") or {}
        # numpy arrays, as transform(grid) receives them (run 6: code moved from a probe into
        # transform.py broke on lists vs arrays -- .shape on a list, g[r][c] habits)
        import numpy as np
        data = {"train": [{k: np.asarray(v) for k, v in pair.items()} for pair in pre.get("train", [])],
                "test_inputs": [np.asarray(g) for g in pre.get("test_inputs", [])]}
        import builtins
        for k, v in data.items():  # the python call's modules see the task data too
            setattr(builtins, k, v)
        ns = {"__name__": "__main__", **preimported(), **data}
        if payload["workdir"]:
            sandbox.confine(payload["workdir"])  # (after every harness import and file open above)
        if payload.get("soft_at"):
            _arm_soft_deadline(payload["soft_at"], fired)
        res = exec_repl(payload["code"], ns, out)
        _disarm_soft_deadline()
    except BaseException as e:  # noqa: BLE001 - setup failure: report, never hang the parent
        _disarm_soft_deadline()
        res = {"value_repr": None, "error": f"execution environment failure: {e!r}"}
    faulthandler.cancel_dump_traceback_later()
    res["stdout"] = out.getvalue()
    if fired:  # stopped by the soft deadline: what it printed + where it was (its own frames)
        res.update(timed_out=True, value_repr=None,
                   error=_timeout_message(payload["timeout"], res["stdout"])
                   + "; it was running:\n" + _own_frames(res.get("error") or ""))
    res = {k: (truncate_middle(v, TEXT_CAP) if isinstance(v, str) else v) for k, v in res.items()}
    try:
        conn.send(res)
    except Exception as e:  # noqa: BLE001 - e.g. a result the pipe refuses
        conn.send({"stdout": "", "value_repr": None, "error": f"could not return the result: {e!r}"})
    conn.close()


def _read_spill(path: str, n: int = 3000) -> str:
    """The head and tail of what a killed call printed (a loop can print megabytes)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read(n + 1)
            if len(text) <= n:
                return text
            f.seek(max(0, os.path.getsize(path) - 2 * n))
            return text[: n // 2] + "\n... [cut] ...\n" + f.read()[-n:]
    except OSError:
        return ""


def _stuck_where(tb_path: str, code: str, workdir: Optional[str]) -> str:
    """Where the code was when the deadline came: the call's own frames and those of the model's
    files, innermost last, with their source lines (faulthandler dumped them just before)."""
    try:
        with open(tb_path, encoding="utf-8", errors="replace") as f:
            dump = f.read()
    except OSError:
        return ""
    block = next((b for b in dump.split("\n\n") if f'File "{SOURCE}"' in b), "")
    root = os.path.normcase(os.path.realpath(workdir)) + os.sep if workdir else None
    frames = []  # faulthandler: most recent call first
    for m in re.finditer(r'File "([^"]+)", line (\d+) in (\S+)', block):
        path, line, name = m.group(1), int(m.group(2)), m.group(3)
        if path == SOURCE:
            lines = code.splitlines()
        elif root and os.path.normcase(os.path.realpath(path)).startswith(root):
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    lines = f.read().splitlines()
            except OSError:
                lines = []
            path = os.path.relpath(path, workdir)
        else:
            continue
        src = lines[line - 1].strip() if 0 < line <= len(lines) else ""
        frames.append(f'  File "{path}", line {line}, in {name}\n    {src}')
    return "\n".join(reversed(frames[:4]))


def _ctx():
    if "forkserver" in mp.get_all_start_methods():
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["numpy", "scipy.ndimage", "arc.agent.gridlib",
                                    "arc.agent.pyrun"])
        return ctx
    return mp.get_context("spawn")


def run(code: str, preload: dict, workdir: Optional[str], timeout: float = 30.0,
        memory_mb: int = 4096) -> dict:
    """One python call in a new process. Returns {"stdout", "value_repr", "error"} (error None on
    success) plus "timed_out": True when the deadline killed it."""
    ctx = _ctx()
    fd, spill = tempfile.mkstemp(prefix="arc_py_", suffix=".out")
    os.close(fd)
    t0 = time.time()
    # soft deadline (the code is interrupted, its output and traceback come back) 2 s before the
    # hard kill; the faulthandler dump at -1 s covers code stuck in C, where no signal lands
    payload = {"code": code, "preload": preload, "workdir": workdir, "memory_mb": memory_mb,
               "spill": spill, "timeout": timeout, "soft_at": t0 + max(0.5, timeout - 2.0),
               "dump_at": t0 + max(1.0, timeout - 1.0)}
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_worker, args=(child, payload), daemon=True)
    try:
        proc.start()
        child.close()
        if parent.poll(timeout):
            return parent.recv()
        where = _stuck_where(spill + ".tb", code, workdir)
        printed = _read_spill(spill)
        return {"stdout": printed, "value_repr": None, "timed_out": True,
                "error": (_timeout_message(timeout, printed)
                          + (f"; it was running:\n{where}" if where else ""))}
    except EOFError:
        return {"stdout": _read_spill(spill), "value_repr": None,
                "error": f"the process died (exit code {proc.exitcode}; out of memory?)"}
    finally:
        if proc.is_alive():
            proc.kill()
        proc.join(5)
        parent.close()
        for p in (spill, spill + ".tb"):
            with contextlib.suppress(OSError):
                os.remove(p)
