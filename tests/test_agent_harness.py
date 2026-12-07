"""Offline tests for the agentic harness (arc.agent.*), all driven by MockLLM
-- no network, no real model. See docs/agentic_harness_plan.md."""

import asyncio
import concurrent.futures
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arc.agent import gridlib, prompts, sandbox  # noqa: E402
from arc.agent.harness import HarnessConfig, solve_task  # noqa: E402
from arc.agent.ledger import BeliefLedger  # noqa: E402
from arc.agent.llm import MockLLM, OpenAICompat  # noqa: E402
from arc.data import Pair, Task, load_dataset  # noqa: E402
from arc.grid import to_array, to_grid  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
AUTHORED_DIR = os.path.join(REPO_ROOT, "results", "synth", "authored_claude")

sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))
import eval_agentic  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic fixture tasks (full control, no dependency on data/raw contents)
# ---------------------------------------------------------------------------

def _task_transpose(task_id="synthetic_transpose"):
    train = [
        Pair([[1, 2], [3, 4]], [[1, 3], [2, 4]]),
        Pair([[5, 6], [7, 8]], [[5, 7], [6, 8]]),
    ]
    test = [Pair([[9, 1], [2, 3]], [[9, 2], [1, 3]])]
    return Task(task_id, train, test)


# ---------------------------------------------------------------------------
# (a) perfect-proposer: gold authored_claude programs solve in round 1
# ---------------------------------------------------------------------------

def _import_trusted_module(path):
    """In-process import of OUR OWN authored code, for test setup only --
    never used on model-generated (untrusted) source; that always goes
    through arc.agent.sandbox."""
    spec = importlib.util.spec_from_file_location("gold_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_gold_tasks(n=5, scan_limit=150):
    if not os.path.isdir(AUTHORED_DIR):
        return []
    training = load_dataset("training")
    found = []
    for fname in sorted(os.listdir(AUTHORED_DIR))[:scan_limit]:
        if not fname.endswith(".py"):
            continue
        task_id = fname[:-3]
        task = training.get(task_id)
        if task is None or len(task.train) < 2 or any(p.output is None for p in task.test):
            continue
        path = os.path.join(AUTHORED_DIR, fname)
        try:
            transform = _import_trusted_module(path).transform
        except Exception:
            continue
        ok = True
        for p in list(task.train) + list(task.test):
            try:
                got = to_grid(np.asarray(transform(to_array(p.input))))
            except Exception:
                ok = False
                break
            if got != p.output:
                ok = False
                break
        if ok:
            found.append((task, path))
        if len(found) >= n:
            break
    return found


GOLD_TASKS = _find_gold_tasks(5)


@pytest.mark.skipif(not GOLD_TASKS, reason="no gold authored_claude program matched a training task")
def test_perfect_proposer_solves_immediately():
    assert len(GOLD_TASKS) >= 1
    for task, path in GOLD_TASKS:
        with open(path, "r", encoding="utf-8") as f:
            src = f.read()
        mock = MockLLM([f"```python\n{src}\n```"])
        result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=2)))
        assert result.any_all_demo_verified, task.task_id
        assert result.any_loo_verified, task.task_id  # all picked tasks have >=2 train demos
        assert result.rounds_to_first_verify == 0, task.task_id
        for atts, pair in zip(result.attempts, task.test):
            assert pair.output in atts, (task.task_id, atts, pair.output)


# ---------------------------------------------------------------------------
# (b) revision path: broken round 1, fixed round 2 after feedback
# ---------------------------------------------------------------------------

def test_revision_path_fixes_after_feedback():
    task = _task_transpose()
    broken = "```python\ndef transform(grid):\n    return grid\n```"
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([broken, fixed])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=3)))

    assert len(mock.prompts) >= 2
    round2_user = mock.prompts[1][-1]["content"]
    # r6-lite: the old "It did not reproduce every example:" framing was
    # replaced with an assertive falsification block (prompts.build_prompt).
    assert "is WRONG" in round2_user and "FAILED" in round2_user
    assert "cells differ" in round2_user or "shape mismatch" in round2_user

    assert result.any_all_demo_verified
    verified_rounds = [c.round_idx for c in result.pool if c.all_demo_verified]
    assert 1 in verified_rounds
    assert 0 not in verified_rounds  # the broken round-1 program must NOT have verified
    assert result.attempts[0][0] == [[9, 2], [1, 3]] or result.attempts[0][1] == [[9, 2], [1, 3]]


# ---------------------------------------------------------------------------
# (c) hardcoder rejection: literal lookup table over the demo outputs
# ---------------------------------------------------------------------------

def test_hardcoder_rejected():
    task = _task_transpose("synthetic_hardcode")
    hardcoded = (
        "```python\n"
        "def transform(grid):\n"
        "    g = grid.tolist()\n"
        "    if g == [[1, 2], [3, 4]]:\n"
        "        return [[1, 3], [2, 4]]\n"
        "    if g == [[5, 6], [7, 8]]:\n"
        "        return [[5, 7], [6, 8]]\n"
        "    return g\n"
        "```"
    )
    mock = MockLLM([hardcoded])
    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=2)))

    assert result.pool, "expected at least one candidate recorded in the pool"
    cand = result.pool[0]
    # the program DOES reproduce every demo (it's a lookup table) -- only the
    # literal screen stands between it and admission
    assert cand.per_demo and all(m for m, _ in cand.per_demo)
    assert cand.literal_screen_flagged
    assert not cand.all_demo_verified
    assert not result.any_all_demo_verified


# ---------------------------------------------------------------------------
# (d) budget: stops at k_rounds, and separately at a token budget
# ---------------------------------------------------------------------------

def test_budget_stops_at_k_rounds():
    task = _task_transpose()
    never_verifies = "```python\ndef transform(grid):\n    return grid\n```"
    mock = MockLLM([never_verifies])
    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=3)))

    assert result.rounds_used == 3
    assert len(result.pool) == 3
    assert not result.any_all_demo_verified
    assert result.failure_bucket == "never_verified"


def test_budget_stops_at_token_budget():
    task = _task_transpose()
    never_verifies = "```python\ndef transform(grid):\n    return grid\n```"
    mock = MockLLM([never_verifies])
    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=10, budget_tokens=40)))

    assert result.rounds_used < 10
    assert result.failure_bucket == "budget_exceeded"
    assert result.tokens_used > 40  # charged before raising: no MORE calls happen after


# ---------------------------------------------------------------------------
# (e) gridlib unit tests
# ---------------------------------------------------------------------------

def test_gridlib_connected_components_and_bbox():
    grid = [[1, 1, 0], [0, 0, 2], [0, 2, 2]]
    comps = gridlib.connected_components(grid, connectivity=8, ignore_color=0)
    by_color = {color: mask for color, mask in comps}
    assert sorted(by_color) == [1, 2]
    assert by_color[1].sum() == 2
    assert gridlib.bbox(by_color[1]) == (0, 0, 0, 1)
    assert by_color[2].sum() == 3
    assert gridlib.bbox(by_color[2]) == (1, 1, 2, 2)


def test_gridlib_palette_and_diff():
    a = [[1, 2], [3, 4]]
    b = [[1, 9], [3, 4]]
    pal = gridlib.palette(a)
    assert pal[1] == 1 and pal[2] == 1 and pal[3] == 1 and pal[4] == 1
    assert gridlib.grid_diff(a, b) == [(0, 1, 2, 9)]
    assert gridlib.grid_diff(a, a) == []
    with pytest.raises(ValueError):
        gridlib.grid_diff(a, [[1, 2, 3], [4, 5, 6]])


def test_gridlib_crop_tiling_symmetry():
    grid = [[1, 2, 1, 2], [3, 4, 3, 4]]
    assert gridlib.find_tiling(grid) == (2, 2)
    cropped = gridlib.crop(np.asarray(grid), (0, 0, 1, 1))
    assert cropped.tolist() == [[1, 2], [3, 4]]
    sym = gridlib.symmetry_axes([[1, 2, 1], [3, 4, 3]])  # each row a palindrome, rows differ
    assert sym["horizontal"] is True
    assert sym["vertical"] is False


# ---------------------------------------------------------------------------
# (f) sandbox: killed on timeout, exceptions surface as strings
# ---------------------------------------------------------------------------

def test_sandbox_infinite_loop_is_killed():
    src = "def transform(grid):\n    while True:\n        pass\n"
    t0 = time.time()
    results = sandbox.run_candidate(src, [[[1]]], timeout=2.0)
    dt = time.time() - t0
    assert dt < 30  # killed, not waited out
    ok, val = results[0]
    assert ok is False
    assert "timeout" in str(val).lower()


def test_sandbox_exception_surfaces_as_string():
    src = "def transform(grid):\n    raise ValueError('boom')\n"
    results = sandbox.run_candidate(src, [[[1]]], timeout=5.0)
    ok, val = results[0]
    assert ok is False
    assert "boom" in str(val)


def test_sandbox_batches_all_demos_in_one_call():
    src = "import numpy as np\ndef transform(grid):\n    return np.asarray(grid) * 2\n"
    results = sandbox.run_candidate(src, [[[1, 2]], [[3, 4]]], timeout=5.0)
    assert [v for _, v in results] == [[[2, 4]], [[6, 8]]]


# ---------------------------------------------------------------------------
# (g) SandboxPool: persistent workers, reused across many jobs, no leak
# (FIX 1 -- see sandbox.py's module docstring for the pid-exhaustion story)
# ---------------------------------------------------------------------------

def test_sandbox_pool_reuses_workers_across_many_jobs():
    """>=40 candidate executions through a 2-worker pool: results must still
    be correct (job-id demultiplexing under concurrent submission from many
    threads, matching how harness.py calls in via asyncio.to_thread), and
    the pool must still have exactly 2 live workers afterward -- no leaked
    processes, no respawns (nothing timed out)."""
    src = "import numpy as np\ndef transform(grid):\n    return np.asarray(grid) + 1\n"
    n_jobs = 44

    def _one(i):
        results = pool.run_candidate(src, [[[i % 9]]], timeout=5.0)
        return i, results[0]

    with sandbox.SandboxPool(n_workers=2) as pool:
        assert len(pool._workers) == 2
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            outs = list(ex.map(_one, range(n_jobs)))

        for i, (ok, val) in outs:
            assert ok is True, (i, val)
            assert val == [[(i % 9) + 1]]

        assert pool.respawn_count == 0
        assert len(pool._workers) == 2  # no process leak: still exactly n_workers live
        assert all(p.is_alive() for p in pool._workers.values())


def test_sandbox_pool_timeout_kills_and_respawns_then_serves_next_job():
    """A hung candidate (infinite loop) must not hang or leak the pool: the
    owning worker is killed and replaced, the timed-out job gets a timeout
    result, and -- critically -- the pool goes on to serve the NEXT job
    correctly on the freshly-spawned replacement worker."""
    with sandbox.SandboxPool(n_workers=1) as pool:
        hang_src = "def transform(grid):\n    while True:\n        pass\n"
        t0 = time.time()
        results = pool.run_candidate(hang_src, [[[1]]], timeout=1.5)
        dt = time.time() - t0
        assert dt < 30  # killed, not waited out
        ok, val = results[0]
        assert ok is False
        assert "timeout" in str(val).lower()
        assert pool.respawn_count == 1

        ok_src = "def transform(grid):\n    return grid\n"
        results2 = pool.run_candidate(ok_src, [[[7]]], timeout=5.0)
        ok2, val2 = results2[0]
        assert ok2 is True
        assert val2 == [[7]]
        assert len(pool._workers) == 1  # replacement worker, pool still sized correctly


# ---------------------------------------------------------------------------
# (g2) SandboxPool: deadline starts at PICKUP, not submission (BUG 1, the
# dev-A r2 killer -- see sandbox.py's module docstring FIX 2)
# ---------------------------------------------------------------------------

def test_pool_deadline_starts_at_pickup_not_submission():
    """5 jobs, each sleeping ~1s, submitted near-simultaneously to a pool of
    ONE worker with timeout=2.0 (a PER-JOB post-pickup execution budget):
    job 5 does not get picked up until ~4s after it was submitted. If the
    deadline were (wrongly, the r2 bug) set at submission time, job 5's 2s
    budget would already be blown before any worker ever touched it. With
    the deadline starting at pickup, every job gets its own fresh 2s window
    once it actually starts, and a ~1s sleep comfortably finishes within
    that -- NONE of the 5 may time out."""
    src = "import time\ndef transform(grid):\n    time.sleep(1.0)\n    return grid\n"
    with sandbox.SandboxPool(n_workers=1) as pool:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(pool.run_candidate, src, [[[1]]], timeout=2.0) for _ in range(5)]
            results = [f.result(timeout=30) for f in futs]

        for ok, val in (r[0] for r in results):
            assert ok is True, val
            assert val == [[1]]
        assert pool.respawn_count == 0  # nothing timed out -- no worker should have been killed


def test_pool_queue_backlog_resolves_as_sandbox_error_worker_not_killed():
    """A job queued behind a DELIBERATELY hung job on a pool of size 1: the
    hung job gets its own post-pickup execution timeout (killed + respawned,
    a real 'timeout:' result), while the job that never got a chance to
    start before the (short, for this test) queue-wait cap fires resolves
    as a 'sandbox_error: queue backlog' -- never a false 'timeout' -- and
    does NOT cause an extra worker kill (nothing was running it)."""
    hang_src = "def transform(grid):\n    while True:\n        pass\n"
    ok_src = "def transform(grid):\n    return grid\n"
    with sandbox.SandboxPool(n_workers=1, queue_timeout=1.5) as pool:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fut_hang = ex.submit(pool.run_candidate, hang_src, [[[1]]], timeout=4.0)
            time.sleep(0.3)  # make sure the hang job is the one that gets picked up first
            fut_queued = ex.submit(pool.run_candidate, ok_src, [[[7]]], timeout=5.0)

            ok_q, val_q = fut_queued.result(timeout=30)[0]
            assert ok_q is False
            assert "sandbox_error" in str(val_q).lower()
            assert "queue backlog" in str(val_q).lower()
            assert "timeout" not in str(val_q).lower()  # never mistaken for an execution timeout

            ok_h, val_h = fut_hang.result(timeout=30)[0]
            assert ok_h is False
            assert "timeout" in str(val_h).lower()
            assert "sandbox_error" not in str(val_h).lower()  # never mistaken for infra/backlog

        # exactly one worker kill: the hung job's, not the queued job's --
        # "worker NOT killed, nothing to kill" for a pure queue-backlog case
        assert pool.respawn_count == 1


# ---------------------------------------------------------------------------
# (g3) SandboxPool: startup self-test + health metrics (BUG 3a/3b) -- makes
# a systemically dead pool fail loudly instead of silently poisoning a run
# ---------------------------------------------------------------------------

def test_pool_self_test_failure_raises_at_start():
    """A pool whose self-test job never resolves correctly must fail LOUDLY
    at start() with a diagnosable RuntimeError, instead of silently going
    live and producing a run where every real job "times out" -- the actual
    dev-A r2 failure mode was ~600 verify calls silently misread this way
    with nobody noticing the sandbox was already dead."""
    pool = sandbox.SandboxPool(n_workers=1)
    # Simulate a systemically broken pool without actually breaking real
    # worker processes: instance-patch submit() so the self-test's own
    # probe job gets a payload indistinguishable from "the pool is dead".
    pool.submit = lambda *a, **k: {"sandbox_error": "simulated dead pool"}
    try:
        with pytest.raises(RuntimeError, match="self-test"):
            pool.start()
        assert pool._closed  # start() must clean up the workers it spawned before failing
    finally:
        pool.shutdown()  # no-op if already closed; belt-and-suspenders against a leaked pool


def test_pool_self_test_passes_silently_on_a_healthy_pool():
    """The common case: a healthy pool's self-test must not raise, must not
    leave the pool closed, and must be reflected in the normal-resolution
    health counter (BUG 3b) -- i.e. self-testing itself is cheap and
    invisible to a normal caller."""
    with sandbox.SandboxPool(n_workers=1) as pool:
        assert pool._started
        assert not pool._closed
        assert pool.jobs_resolved_normally >= 1
        assert pool.jobs_resolved_by_watchdog == 0


def test_pool_health_metrics_present_and_accumulate():
    """respawn_count, jobs_resolved_normally, jobs_resolved_by_watchdog
    (BUG 3b) must exist and move independently: a normal job increments only
    the 'normally' counter, a hung job's post-pickup timeout increments only
    the 'watchdog' counter (plus a respawn) -- these are the two numbers
    eval_agentic.py's loud watchdog-fraction warning is built from."""
    with sandbox.SandboxPool(n_workers=1) as pool:
        baseline_normal = pool.jobs_resolved_normally  # the startup self-test itself counts
        assert pool.jobs_resolved_by_watchdog == 0
        assert pool.respawn_count == 0

        ok_src = "def transform(grid):\n    return grid\n"
        pool.run_candidate(ok_src, [[[3]]], timeout=5.0)
        assert pool.jobs_resolved_normally == baseline_normal + 1
        assert pool.jobs_resolved_by_watchdog == 0

        hang_src = "def transform(grid):\n    while True:\n        pass\n"
        pool.run_candidate(hang_src, [[[1]]], timeout=1.5)
        assert pool.jobs_resolved_by_watchdog == 1
        assert pool.respawn_count == 1
        assert pool.jobs_resolved_normally == baseline_normal + 1  # unchanged by the timeout


# ---------------------------------------------------------------------------
# (h) truncation: unterminated-fence recovery + reject_reason='truncated'
# ---------------------------------------------------------------------------

def test_extract_code_recovers_unterminated_trailing_fence():
    """Code is complete; the closing ``` (and any trailing commentary) never
    arrived because generation was cut off -- extract_code must still
    recover the function instead of returning None."""
    text = ("Sure, here is the solution.\n\n"
           "```python\n"
           "def transform(grid):\n"
           "    return grid\n")  # no closing fence -- truncated right here
    src = prompts.extract_code(text)
    assert src is not None
    assert "def transform(grid):" in src
    assert "return grid" in src


def test_extract_code_returns_none_with_no_fence_at_all():
    text = "Let me look at the examples carefully. The pattern seems to involve"
    assert prompts.extract_code(text) is None


def test_truncated_completion_with_complete_code_parses_normally():
    """finish_reason == 'length' but the code itself is complete: the round
    must proceed exactly like a normal round (not 'truncated', not
    'parse_error'), because extract_code's unterminated-fence recovery
    already gave the harness a usable program."""
    task = _task_transpose("synthetic_truncated_ok")
    cut_off = ("```python\n"
              "import numpy as np\n"
              "def transform(grid):\n"
              "    return np.asarray(grid).T\n")  # no closing fence
    mock = MockLLM([(cut_off, "length")])
    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=2)))

    assert result.trace[0].reject_reason is None
    assert result.trace[0].admitted is True
    assert result.any_all_demo_verified
    assert result.n_truncated == 0


def test_truncated_completion_mid_code_is_bucketed_truncated_not_parse_error():
    """finish_reason == 'length' AND no usable code could be recovered
    (generation was cut off before/inside the code, not after it): this must
    be reject_reason='truncated', distinct from 'parse_error' (which means
    the model replied in FULL but simply never used a fenced block)."""
    task = _task_transpose("synthetic_truncated_bad")
    cut_off = "Looking at the examples, I notice that the grid seems to be"  # cut off, no fence
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([(cut_off, "length"), fixed])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=3)))

    assert result.trace[0].reject_reason == "truncated"
    assert result.n_truncated == 1
    # next round recovers with a complete reply and verifies normally
    assert result.any_all_demo_verified


# ---------------------------------------------------------------------------
# (h2) BUG 2 regression: extract_code fence parsing (dev-A r2 postmortem --
# a complete block's own CLOSING fence used to be mistaken for a new
# OPENING fence, discarding the real code whenever trailing prose followed
# it; measured on 25% of r2's rounds). Four cases per the postmortem.
# ---------------------------------------------------------------------------

def test_extract_code_r2_pattern_a_complete_block_then_trailing_prose():
    """(a) complete block + trailing prose -> the block's code. This is the
    exact r2 defect: the old implementation matched the block's own closing
    fence as a new "opening" fence and returned the trailing prose itself as
    program_src, discarding the real code entirely."""
    text = ("```python\n"
           "def transform(grid):\n"
           "    return grid\n"
           "```\n"
           "This solves the puzzle by returning the grid unchanged.")
    assert prompts.extract_code(text) == "def transform(grid):\n    return grid"


def test_extract_code_r2_pattern_b_trailing_prose_with_bare_fence_marker():
    """(b) complete block + trailing prose containing a bare ``` -> still
    the block's code. A stray ``` the model uses mid-explanation (e.g.
    describing its own formatting convention) must not be mistaken for a
    second, real, unterminated code block."""
    text = ("```python\n"
           "def transform(grid):\n"
           "    return grid\n"
           "```\n"
           "Note: I format code with a fence like this:\n"
           "```\n"
           "not really code, just an example of my formatting style.")
    assert prompts.extract_code(text) == "def transform(grid):\n    return grid"


def test_extract_code_r2_pattern_c_truly_unterminated_fence_is_recovered():
    """(c) truly unterminated ```python at the end (generation cut off
    mid/after-code, closing fence never arrived) -> recovered."""
    text = ("Sure, here is my solution.\n\n"
           "```python\n"
           "def transform(grid):\n"
           "    return grid\n")  # no closing fence -- cut off right here
    src = prompts.extract_code(text)
    assert src is not None
    assert "def transform(grid):" in src
    assert "return grid" in src


def test_extract_code_r2_pattern_d_two_complete_blocks_returns_the_last():
    """(d) two complete blocks -> the LAST complete block (the model
    reconsidered and re-wrote its answer)."""
    first = "def transform(grid):\n    return grid"
    second = "import numpy as np\ndef transform(grid):\n    return np.asarray(grid).T"
    text = f"```python\n{first}\n```\nWait, let me reconsider.\n```python\n{second}\n```"
    assert prompts.extract_code(text) == second


def test_extract_code_recovers_bare_unterminated_fence_that_looks_like_code():
    """A bare (no 'python' label) unterminated fence IS still recovered when
    its content genuinely looks like Python source -- the r2 fix narrows
    what counts as a recoverable trailing fence, it doesn't remove bare-
    fence recovery outright."""
    text = "Here you go:\n```\ndef transform(grid):\n    return grid\n"  # cut off, bare fence
    src = prompts.extract_code(text)
    assert src is not None
    assert "def transform(grid):" in src


# ---------------------------------------------------------------------------
# (i) sandbox_error: infra failures bucketed separately from 'mismatch'
# ---------------------------------------------------------------------------

class _RaisingPool:
    """Stand-in for SandboxPool that RAISES instead of returning a result --
    exercises harness.py's own defensive handling of a failing sandbox
    dependency, independent of SandboxPool's internal (non-raising) error
    handling. The message is the literal dev-A cluster symptom."""

    def run_candidate(self, program_src, input_grids, timeout=None):
        raise RuntimeError("can't start new thread")

    def run_check(self, check_src, demo_pairs, timeout=None):
        return [False] * len(demo_pairs)


def test_sandbox_error_bucketed_separately_from_mismatch():
    task = _task_transpose("synthetic_sandbox_error")
    ok_src = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([ok_src])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=1),
                                    sandbox_pool=_RaisingPool()))

    assert result.trace[0].reject_reason == "sandbox_error"
    assert result.n_sandbox_errors == 1
    assert result.pool == []  # never actually verified -- no CandidateResult recorded
    assert not result.any_all_demo_verified
    # a sandbox failure must never be recorded as an ordinary wrong-program
    # mismatch -- that conflation is exactly the dev-A contamination bug
    assert result.trace[0].reject_reason != "mismatch"


def test_harness_buckets_real_sandbox_timeout_as_timeout_not_mismatch():
    """End-to-end with a REAL SandboxPool (not mocked): a candidate that
    hangs past its post-pickup execution deadline must be bucketed
    reject_reason='timeout' -- never 'sandbox_error' (it DID start running,
    unlike a queue-backlog case) and never 'mismatch' (it never finished, so
    there is no meaningful per-demo cell diff). The next round's feedback
    must honestly say the program ran too long, not "not your fault"
    (sandbox_error's framing) and not a cell-by-cell diff (mismatch's)."""
    task = _task_transpose("synthetic_real_timeout")
    hang_src = "```python\ndef transform(grid):\n    while True:\n        pass\n```"
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([hang_src, fixed])
    records = []

    with sandbox.SandboxPool(n_workers=1) as pool:
        result = asyncio.run(solve_task(
            task, mock, HarnessConfig(k_rounds=2, demo_timeout=1.5),
            sandbox_pool=pool, on_round=records.append))

    assert result.trace[0].reject_reason == "timeout"
    assert result.trace[0].reject_reason != "mismatch"
    assert result.trace[0].reject_reason != "sandbox_error"
    assert result.n_sandbox_errors == 0  # this is a real execution timeout, not infra
    assert "time limit" in records[0]["feedback_text"]
    assert result.pool and not result.pool[0].all_demo_verified
    # round 2 recovers with a working program after the honest timeout feedback
    assert result.any_all_demo_verified


# ---------------------------------------------------------------------------
# (j) --save-traces: full-fidelity per-round JSONL (scripts/eval_agentic.py)
# ---------------------------------------------------------------------------

def test_save_traces_writes_jsonl_with_expected_fields(tmp_path):
    task = _task_transpose("synthetic_trace")
    broken = "```python\ndef transform(grid):\n    return grid\n```"
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([broken, fixed])
    save_dir = str(tmp_path / "traces")
    sem = asyncio.Semaphore(1)

    result = asyncio.run(eval_agentic._run_one(
        task, mock, HarnessConfig(k_rounds=3), sem, None, save_dir))

    trace_path = os.path.join(save_dir, f"{task.task_id}.jsonl")
    assert os.path.isfile(trace_path)
    with open(trace_path, "r", encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]

    assert len(lines) == result.rounds_used
    expected_keys = {"round_idx", "raw_completion", "program_src", "verify_results",
                     "feedback_text", "ledger_state", "prompt_tokens", "completion_tokens",
                     "reject_reason"}
    for rec in lines:
        assert expected_keys <= set(rec.keys())

    assert lines[0]["round_idx"] == 0
    assert lines[0]["reject_reason"] == "mismatch"
    assert lines[0]["program_src"] is not None
    assert lines[0]["raw_completion"] == broken
    assert isinstance(lines[0]["verify_results"], list) and lines[0]["verify_results"]
    assert lines[1]["reject_reason"] is None
    assert lines[1]["program_src"] is not None


# ---------------------------------------------------------------------------
# (k) ledger_health: a systemically dead sandbox during ledger seeding must
# be distinguishable from "none of the generic structural facts hold"
# (BUG 3c -- both leave the ledger empty otherwise)
# ---------------------------------------------------------------------------

class _AlwaysSandboxErrorPool:
    """Stand-in pool whose EVERY job (belief-check or candidate) resolves as
    an infra sandbox_error -- simulates a totally dead sandbox during
    ledger seeding, independent of SandboxPool's own (non-raising) internal
    error handling. Deliberately implements ONLY the minimal
    run_candidate/run_check duck-type contract (no `submit`) -- the same
    contract `_RaisingPool` above uses -- so this also doubles as coverage
    that ledger.py's degraded-health detection never requires anything more
    than that minimal contract."""

    def run_candidate(self, program_src, input_grids, timeout=None):
        return [(False, "sandbox_error: simulated dead pool")] * len(input_grids)

    def run_check(self, check_src, demo_pairs, timeout=None):
        return [False] * len(demo_pairs)


def test_ledger_health_degraded_when_all_seed_checks_sandbox_error():
    demos = [([[1, 2]], [[1, 2]])]
    ledger = BeliefLedger()
    ledger.add("output shape equals input shape",
              "def check(inp, out):\n    return out.shape == inp.shape\n")
    ledger.verify_all(demos, timeout=1.0, pool=_AlwaysSandboxErrorPool())

    assert ledger.health == "degraded"
    # still empty either way -- health is the ONLY signal that distinguishes
    # "the sandbox couldn't run any check" from "none of these happen to hold"
    assert ledger.beliefs == []


def test_ledger_health_ok_when_checks_run_and_genuinely_fail():
    """Contrast case: checks that actually RUN (via the real sandbox path)
    and come back false must NOT be reported as degraded -- that is a
    legitimate, informative empty ledger, not an infra failure."""
    demos = [([[1, 2]], [[1, 2, 3]])]  # shapes differ -> the shape-equality belief is false
    ledger = BeliefLedger()
    ledger.add("output shape equals input shape",
              "def check(inp, out):\n    return out.shape == inp.shape\n")
    ledger.verify_all(demos, timeout=5.0)  # no pool -- real ephemeral-subprocess path

    assert ledger.health == "ok"
    assert ledger.beliefs == []


def test_task_result_reports_ledger_health_degraded():
    """The degraded flag must propagate all the way out to TaskResult, where
    eval_agentic.py's summary aggregates it -- not just live on the
    (otherwise invisible) BeliefLedger instance solve_task creates and
    discards internally."""
    task = _task_transpose("synthetic_ledger_degraded")
    mock = MockLLM(["```python\ndef transform(grid):\n    return grid\n```"])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=1),
                                    sandbox_pool=_AlwaysSandboxErrorPool()))

    assert result.ledger_health == "degraded"


# ---------------------------------------------------------------------------
# (l) r6-lite: truncation salvage -- extract_code found NOTHING (no complete
# ```...``` pair anywhere in the text -- see prompts.salvage_truncated_code's
# module note for why that is exactly when extract_code returns None) AND
# finish_reason == 'length'. Two extra, deliberately more permissive
# heuristics get one last try before the round is written off as
# reject_reason='truncated'.
# ---------------------------------------------------------------------------

def test_salvage_a_recovers_block_inside_unclosed_think_that_extract_code_misses():
    """(a) A bare (unlabeled) fence opened mid-<think>, cut off before the
    content ever grows a 'def' line -- extract_code's `_looks_like_code`
    gate correctly refuses to guess this is code (it deliberately guards
    against a stray ``` in prose), so extract_code returns None even though
    there IS real, salvageable content sitting right there. Salvage (a) has
    no such gate (it only ever runs after extract_code has already given
    up) and recovers it anyway."""
    text = ("<think>\nLet me draft this transformation in numpy before I "
           "commit to it:\n"
           "```\n"
           "import numpy as np\n")  # bare fence, unclosed <think>, no closing ``` anywhere
    assert prompts.extract_code(text) is None  # confirms this is a genuine salvage-only case
    salvaged = prompts.salvage_truncated_code(text)
    assert salvaged is not None
    assert "import numpy as np" in salvaged


def test_salvage_a_end_to_end_proceeds_to_verification_not_truncated():
    """Same shape as the unit test above, run through the full harness: the
    round must NOT be bucketed reject_reason='truncated' (salvage found
    something), RoundTrace.salvaged must be True, and -- since the salvaged
    fragment has no `transform` function at all -- verification legitimately
    fails as an ordinary 'mismatch', never re-flagged as a truncation loss.
    Round 2 then recovers normally with a complete reply."""
    task = _task_transpose("synthetic_salvage_a")
    cut_off_in_think = ("<think>\nLet me draft this transformation in numpy "
                        "before I commit to it:\n"
                        "```\n"
                        "import numpy as np\n")
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([(cut_off_in_think, "length"), fixed])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=3)))

    assert result.trace[0].salvaged is True
    assert result.trace[0].reject_reason == "mismatch"  # not 'truncated' -- salvage succeeded
    assert result.n_truncated == 0
    assert result.n_salvaged == 1
    assert result.any_all_demo_verified  # round 2 recovers normally


def test_salvage_b_bare_def_transform_with_trailing_garbage_solves():
    """(b) No fence at all (salvage (a) finds nothing to work with), but a
    genuine, complete `def transform` IS present, followed by a dangling,
    syntactically-invalid trailing line (a token-limit cutoff mid-statement
    -- exactly what finish_reason=='length' predicts). ast.parse fails on
    the full slice; dropping the one broken trailing line (of up to 10)
    makes it parse, and the recovered function is fully correct -- this
    salvaged program must verify and be admitted normally in round 0
    (salvaged=True, reject_reason=None), triggering stop-on-solve."""
    task = _task_transpose("synthetic_salvage_b")
    cut_off = ("Thinking about the examples, this looks like a transpose.\n"
              "def transform(grid):\n"
              "    import numpy as np\n"
              "    return np.asarray(grid).T\n"
              "if grid[0][0] ==")  # dangling comparison -- invalid trailing line, no fence anywhere
    mock = MockLLM([(cut_off, "length")])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=6)))

    assert result.trace[0].salvaged is True
    assert result.trace[0].reject_reason is None
    assert result.trace[0].admitted is True
    assert result.any_all_demo_verified
    assert result.any_loo_verified
    assert result.rounds_used == 1  # stop-on-solve: no extra round spent after this clean solve


def test_salvage_unsalvageable_stays_truncated():
    """Pure prose, cut off before any fence was ever opened and before
    'def transform' ever appears anywhere -- both salvage heuristics
    legitimately find nothing, and the round must still land as
    reject_reason='truncated' with RoundTrace.salvaged left at its False
    default, exactly like before this change existed."""
    task = _task_transpose("synthetic_salvage_unsalvageable")
    cut_off = "I'm thinking about this puzzle. The pattern seems to involve some sort of"
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([(cut_off, "length"), fixed])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=3)))

    assert result.trace[0].reject_reason == "truncated"
    assert result.trace[0].salvaged is False
    assert result.n_truncated == 1
    assert result.n_salvaged == 0
    assert result.any_all_demo_verified  # round 2 recovers normally


# ---------------------------------------------------------------------------
# (m) r6-lite: stop-on-solve -- the round loop must break IMMEDIATELY once a
# candidate clears the "solved" bar, never keep going to chase a redundant
# second verified program.
# ---------------------------------------------------------------------------

def test_stop_on_solve_breaks_after_round0_solve():
    task = _task_transpose("synthetic_stop_on_solve")
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    # a single script entry: MockLLM repeats it forever, so if the loop
    # DIDN'T stop on solve it would just keep "solving" every round up to
    # k_rounds -- rounds_used == 1 is only possible if the break fires.
    mock = MockLLM([fixed])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=6)))

    assert result.rounds_used == 1
    assert len(result.trace) == 1
    assert mock.calls == 1
    assert result.any_loo_verified
    assert result.rounds_to_first_verify == 0


# ---------------------------------------------------------------------------
# (n) r6-lite: LOO flag -- HarnessConfig.loo=False means every demo is
# visible every round (held_out_idx is always None) and admission is plain
# all-demo-verified; loo_verified must never fire in this mode.
# ---------------------------------------------------------------------------

def test_loo_off_all_demos_visible_and_all_demo_verified_tier():
    task = _task_transpose("synthetic_loo_off")
    fixed = "```python\nimport numpy as np\ndef transform(grid):\n    return np.asarray(grid).T\n```"
    mock = MockLLM([fixed])

    result = asyncio.run(solve_task(task, mock, HarnessConfig(k_rounds=3, loo=False)))

    assert result.loo_mode == "off"
    assert result.trace[0].held_out_idx is None
    assert result.trace[0].all_demo_verified is True
    assert result.trace[0].loo_verified is False  # LOO off -> never LOO-verified, by construction
    assert result.any_all_demo_verified is True
    assert result.any_loo_verified is False
    # nothing held out of the prompt: both examples must be visible round 0
    round1_user = mock.prompts[0][-1]["content"]
    assert "Example 1 INPUT" in round1_user and "Example 2 INPUT" in round1_user
    # stop-on-solve still fires in off mode -- all-demo-verified IS the bar there
    assert result.rounds_used == 1


def test_loo_on_is_still_the_default():
    assert HarnessConfig().loo is True


# ---------------------------------------------------------------------------
# (o) r6-lite: OpenAICompat's extra_body passthrough (scripts/eval_agentic.py
# --enable-thinking). MockLLM doesn't model this OpenAI-SDK-specific kwarg,
# so this is a OpenAICompat unit-level check with the SDK call stubbed --
# no real network access, no vllm server needed.
# ---------------------------------------------------------------------------

class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str, finish_reason: str) -> None:
        self.message = _FakeMessage(content)
        self.finish_reason = finish_reason


class _FakeUsage:
    prompt_tokens = 3
    completion_tokens = 4
    total_tokens = 7


class _FakeResponse:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.choices = [_FakeChoice(content, finish_reason)]
        self.usage = _FakeUsage()


def test_openai_compat_extra_body_passthrough():
    llm = OpenAICompat(base_url="http://localhost:1/v1", model="test-model",
                       extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    captured = {}

    async def _fake_create(**kwargs):
        captured.update(kwargs)
        return _FakeResponse("```python\ndef transform(grid):\n    return grid\n```")

    llm._client.chat.completions.create = _fake_create
    text, usage, finish_reason = asyncio.run(llm.chat([{"role": "user", "content": "hi"}], 100))

    assert captured.get("extra_body") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert text.startswith("```python")
    assert finish_reason == "stop"


def test_openai_compat_sends_no_extra_body_by_default():
    """Unaffected by the new passthrough: omitting `extra_body` (the
    default) must send nothing extra, exactly today's pre-r6-lite behavior."""
    llm = OpenAICompat(base_url="http://localhost:1/v1", model="test-model")
    captured = {}

    async def _fake_create(**kwargs):
        captured.update(kwargs)
        return _FakeResponse("```python\ndef transform(grid):\n    return grid\n```")

    llm._client.chat.completions.create = _fake_create
    asyncio.run(llm.chat([{"role": "user", "content": "hi"}], 100))

    assert "extra_body" not in captured


def test_eval_agentic_thinking_extra_body_mapping():
    """scripts/eval_agentic.py --enable-thinking {on,off,default} -> the
    extra_body handed to OpenAICompat. 'default' must send NOTHING (not
    even an explicit True) so a server's own default is left alone."""
    assert eval_agentic._thinking_extra_body("default") is None
    assert eval_agentic._thinking_extra_body("off") == {"chat_template_kwargs": {"enable_thinking": False}}
    assert eval_agentic._thinking_extra_body("on") == {"chat_template_kwargs": {"enable_thinking": True}}
