"""The submission kernel's vLLM watchdog (kaggle/flashnext_submission/kernel.py, v14): the restart decision and the
restart loop, with the server, its probes and the boot faked."""
import importlib.util
import os
import threading

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture()
def kernel():
    spec = importlib.util.spec_from_file_location(
        "flashnext_kernel", os.path.join(ROOT, "kaggle", "flashnext_submission", "kernel.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_exit_stall_unhealthy(kernel):
    wd = kernel.Watchdog(0.0, stall_s=600)
    assert wd.check(30, None, True, (16, 1000)) is None
    assert wd.check(60, None, True, (16, 1500)) is None          # tokens move
    assert wd.check(600, None, True, (16, 1500)) is None         # 540 s without a token: not yet
    assert "stalled" in wd.check(700, None, True, (16, 1500))    # > 600 s with requests running
    wd.reset(700)
    assert wd.check(2000, None, True, (0, 1500)) is None         # idle (nothing running) is no stall
    assert wd.check(2030, None, False, (0, 1500)) is None
    assert wd.check(2060, None, False, None) is None
    assert wd.check(2090, None, True, None) is None              # /metrics failing counts as unhealthy too
    assert "unhealthy" in wd.check(2120, None, False, (0, 1500))
    assert kernel.Watchdog(0.0).check(10, -9, False, None) == "exited (-9)"


class _Proc:
    def __init__(self, rc=None):
        self.rc = rc

    def poll(self):
        return self.rc


def _fakes(kernel, monkeypatch, boots, probe=(True, (16, 5.0))):
    calls = {"serve": 0, "stop": [], "log": []}

    def serve(model_dir, mtp, boot_deadline=None):
        calls["serve"] += 1
        return boots.pop(0) if boots else (None, "vllm_x.log")

    monkeypatch.setattr(kernel, "WATCHDOG_PERIOD_S", 0.01)
    monkeypatch.setattr(kernel, "serve", serve)
    monkeypatch.setattr(kernel, "stop", lambda p: calls["stop"].append(p))
    monkeypatch.setattr(kernel, "tail", lambda *a: "")
    monkeypatch.setattr(kernel, "log", lambda m: calls["log"].append(m))
    monkeypatch.setattr(kernel, "server_probe", lambda: probe)
    return calls


def _run(kernel, srv, deadline, timeout=5.0):
    done = threading.Event()
    t = threading.Thread(target=kernel.watchdog, args=(srv, "/m", deadline, done), daemon=True)
    t.start()
    t.join(timeout)
    done.set()
    t.join(1)
    return t


def test_dead_server_restarted_until_the_cap(kernel, monkeypatch, tmp_path):
    log = tmp_path / "vllm_mtp3.log"
    log.write_text("boom")
    dead = [(_Proc(rc=1), str(log)) for _ in range(5)]       # every new server dies at once
    calls = _fakes(kernel, monkeypatch, dead)
    srv = {"proc": _Proc(rc=-9), "log": str(log), "restarts": 0, "down_s": 0.0}
    t = _run(kernel, srv, deadline=kernel.time.time() + 3600)
    assert not t.is_alive()
    assert srv["restarts"] == kernel.WATCHDOG_MAX_RESTARTS and calls["serve"] == kernel.WATCHDOG_MAX_RESTARTS
    assert any("NOT restarting" in m for m in calls["log"])
    assert (tmp_path / "vllm_mtp3.crash1.log").exists()          # the crashed server's log kept


def test_failed_mtp_boot_falls_back_to_v4(kernel, monkeypatch):
    v4 = _Proc()
    calls = _fakes(kernel, monkeypatch, [(None, "vllm_mtp3.log"), (v4, "vllm_v4.log")])
    srv = {"proc": _Proc(rc=1), "log": "missing.log", "restarts": 0, "down_s": 0.0}
    done = threading.Event()
    t = threading.Thread(target=kernel.watchdog, args=(srv, "/m", kernel.time.time() + 3600, done), daemon=True)
    t.start()
    for _ in range(500):
        if srv["proc"] is v4:
            break
        kernel.time.sleep(0.01)
    done.set()
    t.join(2)
    assert srv["proc"] is v4 and srv["restarts"] == 1 and calls["serve"] == 2


def test_no_restart_near_the_deadline(kernel, monkeypatch):
    calls = _fakes(kernel, monkeypatch, [])
    srv = {"proc": _Proc(rc=1), "log": "missing.log", "restarts": 0, "down_s": 0.0}
    _run(kernel, srv, deadline=kernel.time.time() + 60)
    assert calls["serve"] == 0 and srv["restarts"] == 0
    assert any("NOT restarting" in m for m in calls["log"])


def test_healthy_server_left_alone(kernel, monkeypatch):
    calls = _fakes(kernel, monkeypatch, [], probe=(True, (0, 5.0)))
    srv = {"proc": _Proc(), "log": "missing.log", "restarts": 0, "down_s": 0.0}
    t = _run(kernel, srv, deadline=kernel.time.time() + 3600, timeout=0.3)
    assert calls["serve"] == 0 and not calls["stop"]
    assert not t.is_alive()
