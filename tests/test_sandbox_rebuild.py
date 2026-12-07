"""Pool self-heal tests (h1 eval-120 postmortem): the giant-result cap that
keeps poison payloads out of the shared pipe, and the full-rebuild path that
recovers a pool whose queues are gone."""
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arc.agent import sandbox  # noqa: E402

OK_SRC = """
def transform(grid):
    return grid
"""

GIANT_SRC = """
def transform(grid):
    return [[0] * 4000 for _ in range(4000)]
"""


@pytest.fixture(scope="module")
def pool():
    p = sandbox.SandboxPool(n_workers=2, self_test=False).start()
    yield p
    p.shutdown()


def test_giant_result_capped_and_worker_survives(pool):
    res = pool.submit("transform", GIANT_SRC, [[[1]]], timeout=30.0)
    err = res.get("sandbox_error", "") + res.get("error", "")
    assert "too large" in err
    # the pipe was protected, so the same worker pool still works normally
    res2 = pool.submit("transform", OK_SRC, [[[1, 2]]], timeout=30.0)
    ok, grid = res2["results"][0]
    assert ok and grid == [[1, 2]]


def test_rebuild_recovers_pool(pool):
    before = pool.full_rebuilds
    pool._rebuild_pool()
    assert pool.full_rebuilds == before + 1
    res = pool.submit("transform", OK_SRC, [[[3]]], timeout=30.0)
    ok, grid = res["results"][0]
    assert ok and grid == [[3]]


def test_watchdog_trigger_condition(pool):
    calls = []
    orig = pool._rebuild_pool
    pool._rebuild_pool = lambda: calls.append(1)
    try:
        # below thresholds: no trigger
        pool._consec_queue_timeouts = sandbox._REBUILD_BACKLOG_N - 1
        pool._last_progress = time.monotonic() - sandbox._REBUILD_STALL_S - 5
        pool._maybe_rebuild(time.monotonic())
        assert not calls
        # backlog met but recent progress: no trigger
        pool._consec_queue_timeouts = sandbox._REBUILD_BACKLOG_N
        pool._last_progress = time.monotonic()
        pool._maybe_rebuild(time.monotonic())
        assert not calls
        # both met: trigger
        pool._last_progress = time.monotonic() - sandbox._REBUILD_STALL_S - 5
        pool._maybe_rebuild(time.monotonic())
        assert calls
    finally:
        pool._rebuild_pool = orig
        pool._consec_queue_timeouts = 0
        pool._last_progress = time.monotonic()
