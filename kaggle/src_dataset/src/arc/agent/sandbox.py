"""Killable sandbox for untrusted generated code.

Two execution paths, sharing the same per-job exec logic:

  SandboxPool   -- N long-lived `spawn` worker processes (create once per
                   run) pulling jobs off a shared queue and posting results
                   keyed by job id. This is the path harness.py / ledger.py /
                   select.py use once a pool is threaded through them, and it
                   is FIX 1 for the dev-A cluster run: the old design spawned
                   a brand-new subprocess for every single candidate/check/
                   apply call. At concurrency=8 tasks x up to k_rounds=6
                   rounds x (1 candidate + several belief checks + 2 test
                   applies) each, that is unbounded concurrent process
                   creation with no ceiling -- fork/spawn calls fork(2) (or
                   CreateProcess) which needs a free slot in the cgroup's pid
                   cgroup (pids.max); once concurrent live-or-zombie
                   processes hit that ceiling, spawn() itself raises
                   ("can't start new thread" is CPython's multiprocessing
                   surfacing the OS's EAGAIN/thread-creation failure when the
                   pid cgroup is exhausted -- the *process* count cap starves
                   normal *thread* creation for the next spawn attempt too).
                   A fixed-size pool bounds live processes to `n_workers`
                   for the entire run, independent of how many tasks/rounds
                   are in flight -- pid usage becomes O(pool size), not
                   O(tasks x rounds x calls).
  run_candidate /
  run_check     -- standalone one-shot-subprocess convenience functions
                   (unchanged legacy behavior: exactly the old per-call
                   spawn). Kept for tests, ad hoc scripts, and as the
                   fallback when no pool is available. Each also accepts an
                   optional `pool=` to transparently route through a
                   SandboxPool instead of spawning.

Both paths: no network (socket is monkeypatched to raise in the child);
memory/cpu rlimits applied where the stdlib `resource` module exists (POSIX
only -- on Windows, the timeout/watchdog is the only enforced cap, per the
plan's Windows-compat note); a FRESH exec namespace per job either way, with
any sys.modules entries a program adds defensively removed afterward -- the
pool's workers are long-lived, so nothing else stands between candidate N and
candidate N+1's import namespace (a fresh subprocess per job gave us that for
free; the pool has to do it by hand, see `_scrub_new_modules`).

Result shape: `run_candidate` returns one `(ok, value)` per input grid, same
as before; `run_check` returns one bool per demo pair, same as before. A new
failure class, 'sandbox_error' (infra failure -- queue/thread/spawn/worker
errors), is now distinguishable from program errors (compile_error, a
per-item exception repr, 'timeout: ...', 'crash: ...') by the `sandbox_error:`
string prefix on the failure reason -- harness.py uses that prefix to bucket
a round as reject_reason='sandbox_error' instead of silently recording it as
an ordinary wrong-program 'mismatch' (the exact contamination the dev-A run
hit: a dead sandbox made every round look like a 0/N-matched bad program).

FIX 2 (dev-A r2 postmortem): a `SandboxPool` job's execution deadline now
starts at PICKUP (when a worker actually begins running it), not at
submission. Under a concurrent burst -- 6 tasks x ledger-seeding checks and
candidate verifies, all landing on a pool sized to concurrency -- queued jobs
used to blow their submission-time deadline before any worker was even free
to start them; the watchdog then resolved them with a generic timeout
message that harness.py had no way to distinguish from a genuinely slow
program, so the model was told "your program is wrong" on every round even
though replay showed real runtimes under 20ms. Two separate budgets now
apply: `queue_timeout` (generous, default 120s) bounds how long a job may
sit UNSTARTED in the queue -- a job that blows it resolves as a
'sandbox_error: queue backlog ...' and, critically, does NOT kill any worker
(nothing was running it yet, so there is nothing to kill); `timeout` (the
existing per-call argument) is the execution budget, counted from the
"started" message a worker sends the instant it picks the job up -- a job
that blows THIS one still gets its worker killed and replaced, but resolves
as 'timeout: exceeded {timeout}s after start' rather than the old generic
message, so harness.py can bucket it as reject_reason='timeout' (a real,
program-caused failure) and never as 'sandbox_error' or 'mismatch'.
"""

from __future__ import annotations

import itertools
import logging
import multiprocessing as mp
import os
import pickle
import queue as queue_mod
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..grid import Grid, to_array, to_grid
from . import gridlib

DEFAULT_TIMEOUT = 10.0
# RLIMIT_AS is a VIRTUAL address-space cap: numpy's mappings + glibc's
# per-thread arenas (64MB VIRT each on EL9) + queue feeder-thread stacks all
# count against it, so a snug cap kills healthy workers, not just runaway
# programs. 4GB VIRT still bounds a hostile allocation loop.
DEFAULT_MEMORY_MB = 4096
DEFAULT_N_WORKERS = 8  # fallback only -- real callers pass n_workers=driver concurrency
# Default queue-wait cap (BUG 1 fix): how long a job may sit in the shared
# queue before a worker picks it up. Deliberately generous -- this is NOT the
# execution budget (that is `timeout`, and it now starts at pickup, not
# submission) -- it only exists to bound how long a caller waits behind a
# genuine backlog before getting an honest "the sandbox never got to this"
# answer instead of hanging indefinitely.
DEFAULT_QUEUE_TIMEOUT = 120.0
# Workers are spawned one at a time. The FIRST pays the cold-filesystem import
# (numpy/gridlib off Lustre/NFS) and warms the page cache; give it a long
# window. Each subsequent worker imports from cache and should be quick.
_WORKER_READY_TIMEOUT_S = 180.0
_WORKER_WARM_READY_TIMEOUT_S = 60.0
_JOB_CPU_BUDGET_S = 60.0
_RESULT_POLL_S = 0.2
# A result bigger than this never gets near the shared result pipe: a killed
# writer mid-put corrupts a multiprocessing queue for EVERYONE (the h1
# eval-120 postmortem -- one poison brute-forcer, one execution-deadline
# kill, then 82% of all jobs dying at the queue cap against a jammed pipe).
# Real results are grids <=30x30; multi-megabyte payloads are only ever
# runaway programs.
_MAX_RESULT_BYTES = 4 * 1024 * 1024
# Full-rebuild trigger (same postmortem): this many consecutive queue-cap
# resolutions with NO reader progress for this long = the pipes themselves
# are gone; killing workers one at a time can never recover that.
_REBUILD_BACKLOG_N = 6
_REBUILD_STALL_S = 90.0
_SHUTDOWN_JOIN_S = 5.0
_BACKSTOP_MARGIN_S = 15.0
_SELF_TEST_TIMEOUT_S = 10.0

logger = logging.getLogger(__name__)

try:
    import resource
    _HAS_RESOURCE = True
except ImportError:  # Windows
    _HAS_RESOURCE = False


def _block_network() -> None:
    """Best-effort network block inside the child: no OS sandbox available
    cross-platform, so this is a cheap deterrent, not a security boundary."""
    import socket

    def _blocked(*_a, **_k):
        raise OSError("network access disabled in sandbox")
    socket.socket = _blocked  # type: ignore[assignment]
    socket.create_connection = _blocked  # type: ignore[assignment]


FS_WRITE = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod",
            "os.utime", "os.link", "os.symlink", "shutil.rmtree", "shutil.move", "os.chdir")
NO_PROGRAMS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn",
               "os.fork", "os.forkpty", "os.startfile", "ctypes.dlopen")


def confine(workdir: str) -> None:
    """Confine the model's code in THIS process (a python call, the session's verify worker) to its
    task's workspace, as arcagi3 does (src/arcagi3/agent/sandbox.py _isolate): files outside the
    workspace cannot be read, written or listed -- Python's own library stays readable (imports need
    it), and gridlib's source (tracebacks, help) -- and no other programs start. eval-120 2026-10-09:
    a session walked the cluster filesystem, read the harness source to get past a submit check, and
    could have read the evaluation solutions. This stops a curious model, not a hostile one (ctypes
    or an already-open descriptor get around it). An audit hook cannot be removed again."""
    import contextlib
    import site
    import sysconfig

    def norm(p) -> str:
        return os.path.normcase(os.path.realpath(os.fsdecode(p)))

    ws = norm(workdir)
    devnull = {norm(os.devnull), os.path.normcase("/dev/null")}
    paths = sysconfig.get_paths()
    lib = {sys.prefix, sys.base_prefix, sys.exec_prefix, paths["stdlib"], paths["purelib"],
           paths["platlib"], *site.getsitepackages()}
    with contextlib.suppress(Exception):
        lib.add(site.getusersitepackages())
    lib = {norm(p) for p in lib if p}
    readable = {norm(gridlib.__file__)}

    def within(p: str, root: str) -> bool:
        return p == root or p.startswith(root.rstrip(os.sep) + os.sep)

    def allowed(path, write: bool) -> bool:
        if isinstance(path, int) or path is None:  # a file descriptor / the working directory
            return True
        try:
            p = norm(path)
        except (TypeError, ValueError):
            return False
        if within(p, ws) or p in devnull:
            return True
        return not write and (p in readable or any(within(p, r) for r in lib))

    def refuse(what) -> None:
        raise PermissionError(f"{what}: only your working directory is accessible here")

    def hook(event: str, args: tuple) -> None:
        if event == "open":
            path, mode, flags = (*args, None, None)[:3]
            write = any(c in str(mode or "") for c in "wax+") or bool(
                (flags or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
            if not allowed(path, write):
                refuse(path)
        elif event in ("os.listdir", "os.scandir"):
            if not allowed(args[0] if args else None, write=False):
                refuse(args[0])
        elif event in FS_WRITE:
            for p in args[:2]:
                if isinstance(p, (str, bytes, os.PathLike)) and not allowed(p, write=True):
                    refuse(p)
        elif event.startswith(NO_PROGRAMS):
            raise PermissionError(f"{event}: running other programs is not available here")

    sys.addaudithook(hook)


def _limit_resources(memory_mb: int) -> None:
    """One-shot rlimits for the ephemeral (non-pooled) worker path: the
    process runs exactly ONE job, so an absolute CPU ceiling is safe."""
    if not _HAS_RESOURCE:
        return
    try:
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    except (ValueError, OSError):
        pass  # some platforms (e.g. macOS) reject RLIMIT_AS; degrade to timeout-only


def _limit_memory_once(memory_mb: int) -> None:
    """Pool-worker variant: memory cap only, applied once at worker startup.
    RLIMIT_AS is an instantaneous address-space ceiling (not cumulative), so
    setting it once for the worker's whole life is correct."""
    if not _HAS_RESOURCE:
        return
    try:
        limit = memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError):
        pass


def _extend_cpu_budget(seconds: float = _JOB_CPU_BUDGET_S) -> None:
    """Pool-worker variant: RLIMIT_CPU is CUMULATIVE process CPU time. A
    persistent worker must EXTEND its ceiling before each job rather than
    set an absolute 60s once -- an absolute one-shot limit would starve job
    #2 with whatever CPU time job #1 already spent, and eventually
    SIGXCPU-kill a perfectly healthy worker after enough small jobs, which
    would look exactly like the sandbox flakiness this module exists to
    eliminate."""
    if not _HAS_RESOURCE:
        return
    try:
        used = resource.getrusage(resource.RUSAGE_SELF)
        ceiling = int(used.ru_utime + used.ru_stime + seconds) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (ceiling, ceiling))
    except (ValueError, OSError):
        pass


def _raise_nproc_soft() -> None:
    """Best-effort: raise this process's RLIMIT_NPROC soft limit toward its
    hard limit (POSIX only; a silent no-op on Windows or platforms without
    RLIMIT_NPROC). Guarded and non-fatal either way -- the point is the log
    line: emit the effective limit ONCE per pool start so the ceiling that
    caused the dev-A "can't start new thread" failure is visible in every
    run's logs instead of only discoverable via a stack trace mid-run."""
    if not _HAS_RESOURCE or not hasattr(resource, "RLIMIT_NPROC"):
        logger.info("SandboxPool: RLIMIT_NPROC not available on this platform "
                    "(Windows, or a POSIX variant without it); no process-count "
                    "limit to raise -- relying on the pool's fixed worker count.")
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        if hard != resource.RLIM_INFINITY and soft < hard:
            resource.setrlimit(resource.RLIMIT_NPROC, (hard, hard))
        soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
        logger.info("SandboxPool: RLIMIT_NPROC effective soft=%s hard=%s", soft, hard)
    except (ValueError, OSError) as e:
        logger.info("SandboxPool: could not raise RLIMIT_NPROC (%r); "
                    "effective limit unchanged", e)


def _namespace() -> dict:
    """Fresh exec namespace with `np` and `gridlib` available both by name
    and via `import gridlib` (sys.modules injection)."""
    sys.modules.setdefault("gridlib", gridlib)
    return {"np": np, "gridlib": gridlib}


def _scrub_new_modules(baseline: set) -> None:
    """Remove any sys.modules entries a program added while executing, so a
    persistent pool worker's import namespace does not leak from candidate
    to candidate. `baseline` must be captured AFTER `_namespace()` (so the
    trusted, intentionally-persistent 'gridlib' entry is never scrubbed)."""
    for name in list(sys.modules.keys()):
        if name not in baseline:
            sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# Shared per-job exec logic (no process/queue concerns -- just "run this
# source against these inputs and return a result dict"). Used by both the
# ephemeral one-shot workers below and the persistent pool workers.
# ---------------------------------------------------------------------------

def _exec_transform_job(program_src: str, grids: List[Grid]) -> dict:
    namespace = _namespace()
    baseline = set(sys.modules.keys())
    try:
        try:
            exec(compile(program_src, "<candidate>", "exec"), namespace)
        except BaseException as e:  # noqa: BLE001 - untrusted source, incl. import-time errors
            return {"compile_error": repr(e)}
        transform = namespace.get("transform")
        if not callable(transform):
            return {"compile_error": "no callable 'transform' defined"}
        results: List[Tuple[bool, object]] = []
        for g in grids:
            try:
                out = to_grid(np.asarray(transform(to_array(g))))
                results.append((True, out))
            except BaseException as e:  # noqa: BLE001 - untrusted transform
                results.append((False, repr(e)))
        return {"results": results}
    finally:
        _scrub_new_modules(baseline)


def _exec_check_job(check_src: str, pairs: List[Tuple[Grid, Grid]]) -> dict:
    namespace = _namespace()
    baseline = set(sys.modules.keys())
    try:
        try:
            exec(compile(check_src, "<belief>", "exec"), namespace)
        except BaseException as e:  # noqa: BLE001
            return {"compile_error": repr(e)}
        check = namespace.get("check")
        if not callable(check):
            return {"compile_error": "no callable 'check' defined"}
        results: List[bool] = []
        for gi, go in pairs:
            try:
                results.append(bool(check(to_array(gi), to_array(go))))
            except BaseException:  # noqa: BLE001 - a failing check just means the belief is false
                results.append(False)
        return {"results": results}
    finally:
        _scrub_new_modules(baseline)


# ---------------------------------------------------------------------------
# Legacy path: one ephemeral `spawn` subprocess per call.
# ---------------------------------------------------------------------------

def _transform_worker(program_src: str, grids: List[Grid], memory_mb: int, out_q) -> None:
    _block_network()
    _limit_resources(memory_mb)
    out_q.put(_exec_transform_job(program_src, grids))


def _check_worker(check_src: str, pairs: List[Tuple[Grid, Grid]], memory_mb: int, out_q) -> None:
    _block_network()
    _limit_resources(memory_mb)
    out_q.put(_exec_check_job(check_src, pairs))


def _spawn_and_collect(target, args, timeout: float) -> dict:
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    proc = ctx.Process(target=target, args=(*args, out_q), daemon=True)
    proc.start()
    try:
        proc.join(timeout)
        if proc.is_alive():
            proc.terminate()
            proc.join(5.0)
            if proc.is_alive():  # pragma: no cover - terminate==kill on Windows
                proc.kill()
                proc.join(5.0)
            return {"error": f"timeout: killed after {timeout:g}s"}
        try:
            return out_q.get(timeout=5.0)
        except queue_mod.Empty:
            return {"error": f"crash: child exited without result (exitcode {proc.exitcode})"}
    finally:
        out_q.close()


def _unpack_transform_payload(payload: dict, n: int) -> List[Tuple[bool, object]]:
    if "sandbox_error" in payload:
        return [(False, f"sandbox_error: {payload['sandbox_error']}")] * n
    if "error" in payload:
        return [(False, payload["error"])] * n
    if "compile_error" in payload:
        return [(False, payload["compile_error"])] * n
    return payload["results"]


def _unpack_check_payload(payload: dict, n: int) -> List[bool]:
    # any failure mode (including sandbox_error) reads as "unverified", same
    # as the historical contract: a belief that can't be checked is false,
    # not fatal.
    if "error" in payload or "compile_error" in payload or "sandbox_error" in payload:
        return [False] * n
    return payload["results"]


def run_candidate(program_src: str, input_grids: Sequence[Grid],
                  timeout: float = DEFAULT_TIMEOUT,
                  memory_mb: int = DEFAULT_MEMORY_MB,
                  pool: "Optional[SandboxPool]" = None) -> List[Tuple[bool, object]]:
    """Run `transform` from `program_src` on each of `input_grids`. Returns
    one (ok, value) per input grid, in order: (True, output_grid) on
    success, (False, reason_str) on exception. A compile error / timeout /
    crash / sandbox_error fills every slot with the same reason (the last
    prefixed 'sandbox_error: ' when it's an infra failure, not a program
    one -- see the module docstring).

    Without `pool`: one ephemeral subprocess for this call (legacy/standalone
    behavior, fine for tests and one-off scripts). With `pool`: routed
    through the persistent worker pool -- the path every real driver run
    should use (see SandboxPool).
    """
    input_grids = list(input_grids)
    if pool is not None:
        return pool.run_candidate(program_src, input_grids, timeout=timeout)
    payload = _spawn_and_collect(_transform_worker, (program_src, input_grids, memory_mb), timeout)
    return _unpack_transform_payload(payload, len(input_grids))


def run_check(check_src: str, demo_pairs: Sequence[Tuple[Grid, Grid]],
             timeout: float = DEFAULT_TIMEOUT,
             memory_mb: int = DEFAULT_MEMORY_MB,
             pool: "Optional[SandboxPool]" = None) -> List[bool]:
    """Run `check(inp, out)` from `check_src` on each (input, output) demo
    pair. Any failure mode (compile error, exception, timeout, crash,
    sandbox_error) reads as False for every pair -- a belief that can't be
    verified is treated as unverified, not fatal. See `run_candidate` for
    the `pool` argument (only `pool.run_check`/`pool.run_candidate` are
    required -- any object implementing that pair works, not just a real
    SandboxPool; ledger.py's degraded-health detection relies on this
    staying true, see its module docstring)."""
    demo_pairs = list(demo_pairs)
    if pool is not None:
        return pool.run_check(check_src, demo_pairs, timeout=timeout)
    payload = _spawn_and_collect(_check_worker, (check_src, demo_pairs, memory_mb), timeout)
    return _unpack_check_payload(payload, len(demo_pairs))


# ---------------------------------------------------------------------------
# Pool path: persistent workers, job/result queues, timeout -> kill+respawn.
# ---------------------------------------------------------------------------

def _worker_loop(job_q, result_q, memory_mb: int) -> None:
    """Persistent worker body, run in its own `spawn` process. Pulls
    (job_id, kind, src, payload, timeout) tuples off `job_q` until the `None`
    shutdown sentinel; execs each in a fresh namespace (`_exec_*_job`) and
    reports `("done", job_id, result)` on `result_q`. Reports
    `("started", job_id, pid)` first so the pool's watchdog knows which
    worker owns which in-flight job.

    No per-job timeout enforcement HERE: a hung job (e.g. an infinite loop
    in untrusted code) blocks this process forever. That is intentional --
    the POOL, not the worker, owns the watchdog that kills and respawns a
    stuck worker, because a worker stuck in a tight `while True: pass` can't
    be trusted to police its own deadline.
    """
    _block_network()
    pid = os.getpid()
    # Announce readiness BEFORE applying the address-space cap: the first
    # queue put spawns the queue's feeder thread, and creating a thread
    # (stack mmap) under RLIMIT_AS -- with numpy's virtual mappings + glibc
    # arenas already counted -- is exactly what killed workers on EL9
    # ("can't start new thread" corpse notes, worker dead before ready).
    # Worker infrastructure must exist pre-cap; only untrusted job
    # execution needs to run under it.
    try:
        result_q.put(("ready", pid, None))
    except Exception:  # noqa: BLE001 - broken queue: the pool's ready-wait will time out and report it
        return
    _limit_memory_once(memory_mb)
    while True:
        item = job_q.get()
        if item is None:
            return
        job_id, kind, program_src, payload, _timeout = item
        _extend_cpu_budget()
        try:
            result_q.put(("started", job_id, pid))
        except Exception as e:  # noqa: BLE001 - queue itself is broken; the pool's watchdog will notice
            # Dying silently here is how the r2/r3b pid-exhaustion cascade hid
            # itself (queue puts need a feeder thread; thread creation is the
            # first casualty of cgroup pids pressure). Leave a corpse note.
            try:
                print(f"[sandbox worker {pid}] DYING: result queue put failed: {e!r}",
                      file=sys.__stderr__, flush=True)
            except Exception:  # noqa: BLE001
                pass
            return
        try:
            if kind == "transform":
                result = _exec_transform_job(program_src, payload)
            elif kind == "check":
                result = _exec_check_job(program_src, payload)
            else:
                result = {"sandbox_error": f"unknown job kind: {kind!r}"}
        except BaseException as e:  # noqa: BLE001 - never let an unexpected error take the worker down silently
            result = {"sandbox_error": f"worker exec failure: {e!r}"}
        try:
            n_bytes = len(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
            if n_bytes > _MAX_RESULT_BYTES:
                result = {"sandbox_error": f"result too large ({n_bytes} bytes > "
                                           f"{_MAX_RESULT_BYTES} cap) - discarded before the pipe"}
        except Exception as e:  # noqa: BLE001 - unpicklable result would also jam/crash the queue put
            result = {"sandbox_error": f"result not picklable: {e!r}"}
        try:
            result_q.put(("done", job_id, result))
        except Exception:  # noqa: BLE001
            return


class SandboxPool:
    """N persistent `spawn` worker processes sharing one job queue and one
    result queue -- replaces the old one-subprocess-per-candidate design
    (module docstring, FIX 1). Context-manager usable:

        with SandboxPool(n_workers=8) as pool:
            results = pool.run_candidate(src, grids, timeout=10.0)

    `n_workers` should be sized to the driver's concurrency (e.g.
    `--concurrency` in scripts/eval_agentic.py) -- with headroom, since a
    pool sized to EXACTLY the concurrency leaves no slack for a burst of
    simultaneous submissions (see FIX 2 in the module docstring, and
    eval_agentic.py's `--pool-workers` default of 2x concurrency).

    Two budgets per job, not one (FIX 2): `queue_timeout` (constructor
    argument, default `DEFAULT_QUEUE_TIMEOUT`) bounds how long a job may
    wait UNSTARTED in the queue before it gives up with a 'sandbox_error:
    queue backlog' result -- generous on purpose, and never kills a worker
    (nothing was running the job yet). `timeout` (the per-call argument to
    `submit`/`run_candidate`/`run_check`) is the execution budget, and now
    only starts counting once a worker reports it has actually started the
    job -- blowing it still kills+respawns the owning worker, same as
    before, but resolves as 'timeout: exceeded {timeout}s after start'.

    Thread-safety: `submit` / `run_candidate` / `run_check` may be called
    concurrently from multiple threads (this is how harness.py uses it, via
    `asyncio.to_thread` -- one call per in-flight task's current round). A
    background reader thread demultiplexes the shared result queue by job
    id; a background watchdog thread enforces both budgets above, killing
    and respawning a worker only for a post-pickup (execution) timeout, and
    resolves the affected job's waiter so the caller is never left hanging.
    """

    def __init__(self, n_workers: int = DEFAULT_N_WORKERS, memory_mb: int = DEFAULT_MEMORY_MB,
                queue_timeout: float = DEFAULT_QUEUE_TIMEOUT, self_test: bool = True):
        self.n_workers = max(1, int(n_workers))
        self.memory_mb = memory_mb
        self.queue_timeout = queue_timeout
        self._ctx = mp.get_context("spawn")
        self._job_q = self._ctx.Queue()
        self._result_q = self._ctx.Queue()
        self._lock = threading.Lock()
        # Workers announce ("ready", pid) once their spawn re-imports (numpy +
        # gridlib off a shared filesystem) finish and they reach the job loop.
        # start() blocks on this before the self-test or any real job, so a
        # trivial job can never lose a race against N cold imports -- the bug
        # that made the pool self-test fail at 4+ workers on Lustre.
        self._ready_cond = threading.Condition(self._lock)
        self._ready_pids: set = set()
        self._workers: Dict[int, object] = {}          # pid -> Process
        self._pending: Dict[str, "queue_mod.Queue"] = {}  # job_id -> 1-slot mailbox
        self._job_timeout: Dict[str, float] = {}          # job_id -> the execution timeout it was submitted with
        # job_id present in EXACTLY ONE of these two while in flight: queued
        # (not yet started -- subject to the queue-wait cap) or running
        # (started -- subject to the execution deadline). See BUG 1 fix.
        self._job_queue_deadline: Dict[str, float] = {}  # job_id -> monotonic queue-wait deadline
        self._job_deadline: Dict[str, float] = {}          # job_id -> monotonic execution deadline
        self._job_owner: Dict[str, int] = {}              # job_id -> pid presently running it
        self.respawn_count = 0
        # Jammed-pool self-heal state (h1 eval-120 postmortem): the reader
        # bumps _last_progress on EVERY message it sees; queue-cap
        # resolutions bump _consec_queue_timeouts, any started/done resets
        # it. Persistent backlog + reader silence = corrupt pipes -> the
        # watchdog rebuilds the whole pool (fresh queues, fresh workers).
        self.full_rebuilds = 0
        self._last_progress = time.monotonic()
        self._consec_queue_timeouts = 0
        # Pool health telemetry (BUG 3b): how many jobs finished the normal
        # way (reader thread delivered a "done" message to a still-waiting
        # caller) vs. how many needed the watchdog to step in (post-pickup
        # timeout OR queue-backlog). A high jobs_resolved_by_watchdog
        # fraction means the pool itself is unhealthy, independent of
        # whether any individual candidate program was ever actually wrong
        # -- eval_agentic.py surfaces this instead of letting it hide inside
        # an otherwise-plausible-looking pass@2 number.
        self.jobs_resolved_normally = 0
        self.jobs_resolved_by_watchdog = 0
        self._next_id = itertools.count()
        self._started = False
        self._closed = False
        self._self_test_enabled = self_test
        self._reader_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None

    # -- lifecycle --------------------------------------------------------
    def start(self) -> "SandboxPool":
        if self._started:
            return self
        _raise_nproc_soft()
        # Reader must be consuming the result queue BEFORE workers are spawned,
        # so their ("ready", pid) announcements are collected as they arrive.
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True,
                                               name="SandboxPool-reader")
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True,
                                                  name="SandboxPool-watchdog")
        self._reader_thread.start()
        self._watchdog_thread.start()
        self._started = True
        # Spawn workers ONE AT A TIME, waiting for each to import + signal
        # ready before starting the next. Simultaneous cold spawn re-imports
        # of numpy/gridlib off a shared filesystem stampede it (the failure at
        # >=4 workers); serialized, the first worker warms the page cache and
        # the rest import from cache. A worker that never reports ready is
        # caught here at its own index, not after a 180s barrier.
        for i in range(self.n_workers):
            self._spawn_worker()
            self._await_ready_count(i + 1, is_first=(i == 0))
        logger.info("SandboxPool: %d worker(s) ready", self.n_workers)
        if self._self_test_enabled:
            try:
                self._self_test()
            except Exception:
                # a pool that fails its own self-test must not be left half
                # -alive: tear down the workers/threads we just started
                # before propagating, so the caller's traceback is the
                # whole story, not "N zombie processes AND a RuntimeError".
                self.shutdown()
                raise
        return self

    def _await_ready_count(self, target: int, is_first: bool) -> None:
        """Block until at least `target` workers have announced readiness.
        The first worker pays the cold-filesystem import cost (longer
        timeout); subsequent ones import from the warmed page cache. On
        timeout, the worker just spawned is the one that died during import
        -- report it precisely rather than surfacing the downstream 'queue
        backlog' symptom later."""
        limit = _WORKER_READY_TIMEOUT_S if is_first else _WORKER_WARM_READY_TIMEOUT_S
        deadline = time.monotonic() + limit
        with self._ready_cond:
            while len(self._ready_pids) < target:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._ready_cond.wait(timeout=remaining)
            ready = len(self._ready_pids)
        if ready < target:
            with self._lock:
                alive = sum(1 for p in self._workers.values() if p.is_alive())
            self.shutdown()
            raise RuntimeError(
                f"SandboxPool: worker #{target} did not become ready within "
                f"{limit:.0f}s ({ready}/{self.n_workers} ready, {alive} alive). "
                f"It died during its spawn re-import (see stderr corpse notes) "
                f"or the result queue is broken.")

    def __enter__(self) -> "SandboxPool":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.shutdown()

    def _spawn_worker(self) -> None:
        proc = self._ctx.Process(target=_worker_loop,
                                 args=(self._job_q, self._result_q, self.memory_mb), daemon=True)
        proc.start()
        with self._lock:
            self._workers[proc.pid] = proc

    def shutdown(self, timeout: float = _SHUTDOWN_JOIN_S) -> None:
        if self._closed:
            return
        self._closed = True
        with self._lock:
            workers = list(self._workers.values())
        for _ in workers:
            try:
                self._job_q.put(None)
            except Exception:  # noqa: BLE001
                pass
        for proc in workers:
            proc.join(timeout)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout)
                if proc.is_alive():  # pragma: no cover - terminate==kill on Windows
                    proc.kill()
                    proc.join(timeout)
        if self._reader_thread is not None:
            self._reader_thread.join(timeout)
        if self._watchdog_thread is not None:
            self._watchdog_thread.join(timeout)
        for q in (self._job_q, self._result_q):
            try:
                q.close()
            except Exception:  # noqa: BLE001
                pass
        # unblock any submit() still waiting on a result that will now never
        # arrive (pool shut down while a job was outstanding)
        with self._lock:
            pending = list(self._pending.items())
            self._pending.clear()
            self._job_deadline.clear()
            self._job_queue_deadline.clear()
            self._job_timeout.clear()
            self._job_owner.clear()
        for _job_id, mailbox in pending:
            try:
                mailbox.put_nowait({"sandbox_error": "pool shut down before job completed"})
            except queue_mod.Full:
                pass
        logger.info("SandboxPool: shut down (%d respawn(s) over the pool's lifetime)",
                   self.respawn_count)

    # -- worker bookkeeping -------------------------------------------------
    def _replace_worker(self, pid: int) -> None:
        with self._lock:
            proc = self._workers.pop(pid, None)
        if proc is not None:
            try:
                proc.terminate()
                proc.join(2.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(2.0)
            except Exception:  # noqa: BLE001
                pass
            self.respawn_count += 1
        if not self._closed:
            self._spawn_worker()

    # -- reader / watchdog threads -------------------------------------------
    def _reader_loop(self) -> None:
        while not self._closed:
            try:
                msg = self._result_q.get(timeout=_RESULT_POLL_S)
            except queue_mod.Empty:
                continue
            except (EOFError, OSError):  # pragma: no cover - queue torn down mid-shutdown
                return
            tag, job_id, payload = msg
            self._last_progress = time.monotonic()
            if tag == "ready":
                with self._ready_cond:
                    self._ready_pids.add(job_id)  # job_id slot carries the pid
                    self._ready_cond.notify_all()
                continue
            if tag == "started":
                self._consec_queue_timeouts = 0
                with self._lock:
                    # No longer queued -- it's running now, regardless of
                    # whether the caller is still waiting on it (a job that
                    # already blew its QUEUE-wait cap keeps running to
                    # completion on its worker; the caller already got a
                    # 'sandbox_error: queue backlog' answer, but we still
                    # arm a normal execution deadline here so a worker that
                    # then hangs on it is still recoverable by the
                    # watchdog -- self-healing, not just caller-facing).
                    self._job_queue_deadline.pop(job_id, None)
                    self._job_owner[job_id] = payload  # payload is the pid here
                    timeout = self._job_timeout.get(job_id, DEFAULT_TIMEOUT)
                    self._job_deadline[job_id] = time.monotonic() + timeout
                continue
            # tag == "done"
            self._consec_queue_timeouts = 0
            with self._lock:
                self._job_owner.pop(job_id, None)
                self._job_deadline.pop(job_id, None)
                self._job_queue_deadline.pop(job_id, None)
                self._job_timeout.pop(job_id, None)
                mailbox = self._pending.pop(job_id, None)
            if mailbox is not None:
                self.jobs_resolved_normally += 1
                try:
                    mailbox.put_nowait(payload)
                except queue_mod.Full:  # pragma: no cover - mailbox is single-use maxsize=1
                    pass

    def _watchdog_loop(self) -> None:
        while not self._closed:
            time.sleep(_RESULT_POLL_S)
            now = time.monotonic()
            with self._lock:
                overdue_exec = [jid for jid, deadline in self._job_deadline.items() if now >= deadline]
                overdue_queue = [jid for jid, deadline in self._job_queue_deadline.items() if now >= deadline]
            for job_id in overdue_exec:
                self._handle_job_timeout(job_id)
            for job_id in overdue_queue:
                self._handle_queue_timeout(job_id)
            self._maybe_rebuild(time.monotonic())

    def _maybe_rebuild(self, now: float) -> None:
        """Jammed-pool detector (h1 eval-120 postmortem). Killing one worker
        can corrupt the shared result pipe mid-put; after that no started/done
        message ever arrives, every job dies at the queue cap, and per-worker
        respawns can never help because the QUEUES are the broken part. The
        signature is unmistakable: consecutive queue-cap resolutions pile up
        while the reader sees nothing at all. Rebuild everything once."""
        if self._closed or not self._started:
            return
        if (self._consec_queue_timeouts >= _REBUILD_BACKLOG_N
                and (now - self._last_progress) >= _REBUILD_STALL_S):
            self._rebuild_pool()

    def _rebuild_pool(self) -> None:
        logger.warning(
            "SandboxPool: REBUILD - %d consecutive queue-cap deaths with no reader "
            "progress for %.0fs; replacing queues and all %d workers",
            self._consec_queue_timeouts, time.monotonic() - self._last_progress,
            self.n_workers)
        with self._lock:
            workers = list(self._workers.values())
            self._workers.clear()
            pending = list(self._pending.values())
            self._pending.clear()
            self._job_timeout.clear()
            self._job_queue_deadline.clear()
            self._job_deadline.clear()
            self._job_owner.clear()
            self._ready_pids.clear()
            # Fresh pipes: the reader re-reads self._result_q every poll tick,
            # so swapping the attribute re-binds it within _RESULT_POLL_S.
            self._job_q = self._ctx.Queue()
            self._result_q = self._ctx.Queue()
            self.full_rebuilds += 1
            self.respawn_count += len(workers)
        for mailbox in pending:
            try:
                mailbox.put_nowait({"sandbox_error": "pool rebuilt after backlog stall"})
            except queue_mod.Full:  # pragma: no cover - single-use mailbox
                pass
        for proc in workers:
            try:
                proc.kill()
                proc.join(2.0)
            except Exception:  # noqa: BLE001
                pass
        # Lenient re-ready: mid-run we prefer a degraded pool over an
        # exception on the watchdog thread -- report shortfalls, keep going.
        for i in range(self.n_workers):
            if self._closed:
                return
            self._spawn_worker()
        deadline = time.monotonic() + _WORKER_READY_TIMEOUT_S
        with self._ready_cond:
            while len(self._ready_pids) < self.n_workers:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._ready_cond.wait(timeout=remaining)
            ready = len(self._ready_pids)
        if ready < self.n_workers:
            logger.warning("SandboxPool: rebuild brought back %d/%d workers", ready, self.n_workers)
        else:
            logger.info("SandboxPool: rebuild complete, %d worker(s) ready", ready)
        self._consec_queue_timeouts = 0
        self._last_progress = time.monotonic()

    def _handle_job_timeout(self, job_id: str) -> None:
        """A job that HAD started (a worker owns it) exceeded its execution
        deadline -- the program's fault (it ran too long), so the worker is
        killed and replaced and the job resolves as a 'timeout:', never a
        'sandbox_error:' (see the module docstring's FIX 2)."""
        with self._lock:
            if job_id not in self._job_deadline:
                return  # the reader resolved it between the scan and here
            del self._job_deadline[job_id]
            pid = self._job_owner.pop(job_id, None)
            timeout = self._job_timeout.pop(job_id, None)
            mailbox = self._pending.pop(job_id, None)
        self.jobs_resolved_by_watchdog += 1
        if pid is not None:
            logger.info("SandboxPool: job %s exceeded its %ss execution deadline; "
                       "killing worker pid=%s and respawning", job_id, timeout, pid)
            self._replace_worker(pid)
        else:  # pragma: no cover - a job in _job_deadline always has an owner (set together)
            logger.info("SandboxPool: job %s exceeded its execution deadline with no "
                       "recorded owner", job_id)
        if mailbox is not None:
            timeout_str = f"{timeout:g}" if timeout is not None else "?"
            try:
                mailbox.put_nowait({"error": f"timeout: exceeded {timeout_str}s after start"})
            except queue_mod.Full:  # pragma: no cover
                pass

    def _handle_queue_timeout(self, job_id: str) -> None:
        """A job that had NOT yet started exceeded the (generous) queue-wait
        cap -- infra backlog, not the program's fault, and there is no
        worker to kill (nothing was running it). Resolves as a
        'sandbox_error:' so harness.py never mistakes this for either a
        program timeout or a wrong-program mismatch (see the module
        docstring's FIX 2 / BUG 1)."""
        with self._lock:
            if job_id not in self._job_queue_deadline:
                return  # started (or otherwise resolved) between the scan and here
            del self._job_queue_deadline[job_id]
            mailbox = self._pending.pop(job_id, None)
        self.jobs_resolved_by_watchdog += 1
        self._consec_queue_timeouts += 1
        logger.info("SandboxPool: job %s exceeded the %ss queue-wait cap before any "
                   "worker picked it up (queue backlog) -- no worker killed", job_id,
                   self.queue_timeout)
        if mailbox is not None:
            try:
                mailbox.put_nowait({"sandbox_error": "queue backlog - job never started"})
            except queue_mod.Full:  # pragma: no cover
                pass

    # -- submission ----------------------------------------------------------
    def submit(self, kind: str, program_src: str, payload, timeout: float,
              queue_timeout: Optional[float] = None) -> dict:
        """Blocking submit-and-wait for one job; safe to call from any
        thread. Returns the raw result payload dict (see `_exec_*_job` /
        `_worker_loop`); use `run_candidate`/`run_check` for the typed,
        unpacked return shapes.

        The job's execution deadline is NOT set here (BUG 1 fix) -- only a
        queue-wait deadline is (`queue_timeout`, defaulting to the pool's
        `self.queue_timeout`; overridable per-call -- `_self_test` tightens
        it so a systemically stuck queue is caught within its own short
        budget rather than the pool's generous default). The execution
        deadline is armed by `_reader_loop` the instant a worker reports it
        has actually started the job, so a job queued behind a burst is
        never penalized for time it spent merely waiting for a free worker.
        """
        if self._closed:
            return {"sandbox_error": "pool is shut down"}
        if queue_timeout is None:
            queue_timeout = self.queue_timeout
        job_id = str(next(self._next_id))
        mailbox: "queue_mod.Queue" = queue_mod.Queue(maxsize=1)
        with self._lock:
            self._pending[job_id] = mailbox
            self._job_timeout[job_id] = timeout
            self._job_queue_deadline[job_id] = time.monotonic() + queue_timeout
        try:
            self._job_q.put((job_id, kind, program_src, payload, timeout))
        except Exception as e:  # noqa: BLE001 - queue/spawn-level infra failure
            with self._lock:
                self._pending.pop(job_id, None)
                self._job_queue_deadline.pop(job_id, None)
                self._job_timeout.pop(job_id, None)
            return {"sandbox_error": f"failed to submit job: {e!r}"}
        # backstop only: normal completion resolves via the reader thread,
        # normal queue-backlog/execution timeout resolves via the watchdog
        # thread. Reaching this get()'s own timeout means THAT machinery is
        # unhealthy -- infra, not a job timeout -- so it is a sandbox_error,
        # not a 'timeout'. Covers both phases (queue wait + execution) plus
        # margin.
        backstop = queue_timeout + timeout + _SHUTDOWN_JOIN_S + _BACKSTOP_MARGIN_S
        try:
            return mailbox.get(timeout=backstop)
        except queue_mod.Empty:
            with self._lock:
                self._pending.pop(job_id, None)
                self._job_deadline.pop(job_id, None)
                self._job_queue_deadline.pop(job_id, None)
                self._job_timeout.pop(job_id, None)
            logger.warning("SandboxPool: job %s got no result within backstop %.1fs; "
                          "pool reader/watchdog may be unhealthy", job_id, backstop)
            return {"sandbox_error": f"no result within backstop {backstop:g}s "
                                     f"(pool machinery unresponsive)"}

    def run_candidate(self, program_src: str, input_grids: Sequence[Grid],
                      timeout: float = DEFAULT_TIMEOUT) -> List[Tuple[bool, object]]:
        input_grids = list(input_grids)
        payload = self.submit("transform", program_src, input_grids, timeout)
        return _unpack_transform_payload(payload, len(input_grids))

    def run_check(self, check_src: str, demo_pairs: Sequence[Tuple[Grid, Grid]],
                 timeout: float = DEFAULT_TIMEOUT) -> List[bool]:
        demo_pairs = list(demo_pairs)
        payload = self.submit("check", check_src, demo_pairs, timeout)
        return _unpack_check_payload(payload, len(demo_pairs))

    # -- self-test / diagnostics (BUG 3a) ------------------------------------
    def _diagnostics(self) -> dict:
        """Cheap pool-health snapshot for error messages: worker pids/liveness
        and queue depth -- exactly the facts someone debugging "is the pool
        actually dead?" would otherwise have to go dig up by hand mid-incident."""
        with self._lock:
            worker_pids = list(self._workers.keys())
            alive_pids = [pid for pid, p in self._workers.items() if p.is_alive()]
        try:
            queue_depth = self._job_q.qsize()
        except (NotImplementedError, OSError):  # pragma: no cover - qsize() unsupported on some platforms
            queue_depth = None
        return {"n_workers": self.n_workers, "worker_pids": worker_pids,
               "alive_pids": alive_pids, "queue_depth": queue_depth,
               "respawn_count": self.respawn_count}

    def _self_test(self, timeout: float = _SELF_TEST_TIMEOUT_S) -> None:
        """Run a trivial identity job through the freshly-started pool and
        require it to complete correctly within `timeout`. Exists so a
        SYSTEMICALLY dead pool (every worker crashed at import time, the
        job/result queue is broken, ...) fails LOUDLY at startup with a
        diagnosable RuntimeError instead of silently going live -- the
        dev-A r2 run's actual failure mode was ~600 verify calls all reading
        as ordinary per-job timeouts with nobody noticing the sandbox
        itself was never working at all.

        Uses `timeout` for BOTH halves of the job's budget (queue-wait AND
        execution), not the pool's generous default `queue_timeout` -- a
        pool so broken that no worker ever reports "started" must still be
        caught within roughly `timeout`, not left waiting out a 120s
        default meant for real workloads."""
        src = "def transform(grid):\n    return grid\n"
        try:
            payload = self.submit("transform", src, [[[1]]], timeout, queue_timeout=timeout)
        except Exception as e:  # noqa: BLE001 - the self-test must itself never raise past this point
            payload = {"sandbox_error": f"self-test raised: {e!r}"}
        ok = payload.get("results") == [(True, [[1]])]
        if not ok:
            raise RuntimeError(
                "SandboxPool self-test failed: a trivial 'return grid unchanged' job did "
                f"not complete successfully within {timeout:g}s of pool startup "
                f"(payload={payload!r}). This means the pool is systemically broken (e.g. "
                "every worker crashed at import time, or the job/result queue is broken) "
                "-- left running, every real job submitted to it would silently resolve as "
                "a false timeout/sandbox_error, exactly what poisoned the dev-A r2 run "
                f"(~600 verify calls all misread as timeouts). Diagnostics: {self._diagnostics()}")
