"""kaggle/flashnext_l4_probe: the built kernel is the submission's plus the listed edits, and its sampler parses the
caching patches' own log formats (taken from the patch sources), the server's /metrics and the eval score."""
import io
import json
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "kaggle/flashnext_l4_probe"
PATCHES = ROOT / "kaggle/flashnext_patches"
BUILT = Path(tempfile.mkdtemp(prefix="l4_probe_"))   # (not D: its kernel.py is the probe as pushed)


def _kernel():
    subprocess.run([sys.executable, str(D / "build_probe.py"), "--out", str(BUILT)], check=True, capture_output=True)
    ns = {"__name__": "probe_kernel"}
    exec(compile((BUILT / "kernel.py").read_text(encoding="utf-8"), "kernel.py", "exec"), ns)
    return ns


K = _kernel()


def _fmt(patch, start):
    """A logger format string of a patch, from its source (the adjacent literals joined)."""
    src = (PATCHES / patch).read_text(encoding="utf-8")
    m = re.search(r'"(' + re.escape(start) + r'[^"]*)"((?:\s*"[^"]*")*)', src)
    return m.group(1) + "".join(re.findall(r'"([^"]*)"', m.group(2)))


def test_main_is_the_submissions_runner():
    sub = (ROOT / "kaggle/flashnext_submission/kernel.py").read_text(encoding="utf-8")
    probe = (BUILT / "kernel.py").read_text(encoding="utf-8")
    cmd = sub[sub.index("    cmd = [sys.executable, runner"):sub.index('    log(f"runner: ')]
    assert cmd in probe and "    is_rerun = True" in probe
    # (v30: MEM_TRACE's patch is in the prebuilt runtime -- the diag group, before the cache fix)
    pts = K["RUNTIME_IDENTITY"]["patches"]
    assert pts.index("l4_memcap_patch") < pts.index("decode_tail_patch") and K["PROBE_CACHE"] is False
    assert K["PROBE_ENV"] == {"ARC_MEM_TRACE_S": "30", "ARC_DECODE_TAIL_DEBUG": "1"}
    shape = {k: re.search(rf"^{k} = (\S+)", sub, re.M).group(1) for k in ("MAX_SEQS", "KV_CACHE_MEMORY", "PRUNE", "RUNTIME_SHA")}
    assert {k: re.search(rf"^{k} = (\S+)", probe, re.M).group(1) for k in shape} == shape   # (no flag: the kernel's shape)
    meta, sub_meta = (json.loads(p.read_text()) for p in (BUILT / "kernel-metadata.json",
                                                          ROOT / "kaggle/flashnext_submission/kernel-metadata.json"))
    assert (meta["dataset_sources"], meta["kernel_sources"]) == (sub_meta["dataset_sources"], sub_meta["kernel_sources"])


def test_cache_variant_saves_and_reboots(tmp_path):
    subprocess.run([sys.executable, str(D / "build_probe.py"), "--cache", "--solve-h", "0.5", "--out", str(tmp_path),
                    "--id", "x/cache", "--title", "cache"], check=True, capture_output=True)
    k = (tmp_path / "kernel.py").read_text(encoding="utf-8")
    base = (BUILT / "kernel.py").read_text(encoding="utf-8")
    ns = {"__name__": "probe_cache"}
    exec(compile(k, "kernel.py", "exec"), ns)
    assert ns["PROBE_CACHE"] is True and ns["PROBE_SOLVE_S"] == 1800 and ns["CACHE_TGZ"][0] == "fn-cache.tgz"
    assert "        stop(srv[\"proc\"])\n        probe_cache(model_dir)" in k
    changed = ("PROBE_CACHE = ", "PROBE_SOLVE_S = ")
    assert [ln for ln in k.splitlines() if not ln.startswith(changed)] == [
        ln for ln in base.splitlines() if not ln.startswith(changed)]


def test_s36_variant_changes_only_the_shape(tmp_path):
    subprocess.run([sys.executable, str(D / "build_probe.py"), "--max-seqs", "36", "--kv-cache-memory", "7291000000",
                    "--prune", "prune192_step3_bal.json", "--every", "1", "--out", str(tmp_path), "--id", "x/s36",
                    "--title", "s36"], check=True, capture_output=True)
    k36 = (tmp_path / "kernel.py").read_text(encoding="utf-8")
    base = (BUILT / "kernel.py").read_text(encoding="utf-8")
    ns = {"__name__": "probe_s36"}
    exec(compile(k36, "kernel.py", "exec"), ns)
    assert ns["MAX_SEQS"] == 36 and ns["KV_CACHE_MEMORY"] == 7_291_000_000 and ns["PRUNE"] == "prune192_step3_bal.json"
    assert ns["PROBE_EVERY"] == 1 and "prune192_step3_bal.json" in ns["EMBEDDED"]
    spec = json.loads(__import__("zlib").decompress(__import__("base64").b64decode(ns["EMBEDDED"]["prune192_step3_bal.json"])))
    assert {len(v) for v in spec["order"].values()} == {320}
    # every other line is the base probe's
    drop = ("MAX_SEQS = ", "KV_CACHE_MEMORY = ", "PRUNE = ", "PROBE_EVERY = ", "EMBEDDED = {")
    assert [ln for ln in k36.splitlines() if not ln.startswith(drop)] == [ln for ln in base.splitlines() if not ln.startswith(drop)]
    assert json.loads((tmp_path / "kernel-metadata.json").read_text())["id"] == "x/s36"


def test_s3eq_variant_per_layer_mask_split_and_reply_pin(tmp_path):
    subprocess.run([sys.executable, str(D / "build_probe.py"), "--kv-cache-memory", "8040000000", "--prune",
                    "prune_t9216_s3eq_bal.json", "--pp-split", "24,24", "--reply-pin", "1", "--every", "1",
                    "--solve-h", "1.0", "--out", str(tmp_path), "--id", "x/s3eq", "--title", "s3eq"],
                   check=True, capture_output=True)
    k = (tmp_path / "kernel.py").read_text(encoding="utf-8")
    base = (BUILT / "kernel.py").read_text(encoding="utf-8")
    ns = {"__name__": "probe_s3eq"}
    exec(compile(k, "kernel.py", "exec"), ns)
    unz = lambda name: __import__("zlib").decompress(__import__("base64").b64decode(ns["EMBEDDED"][name]))
    assert ns["KV_CACHE_MEMORY"] == 8_040_000_000 and ns["PRUNE"] == "prune_t9216_s3eq_bal.json"
    assert ns["RUNTIME_IDENTITY"]["files"]["expert_prune_patch.py"] == __import__("hashlib").sha256(
        (PATCHES / "expert_prune_patch.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()   # (the per-layer one)
    assert {len(v) for v in json.loads(unz("prune_t9216_s3eq_bal.json"))["order"].values()} == {
        224, 256, 288, 320, 352, 384, 416}
    assert 'VLLM_PP_LAYER_PARTITION="24,24"' in k and 'ARC_REPLY_PIN="1")' in k
    changed = ("KV_CACHE_MEMORY = ", "PRUNE = ", "PROBE_EVERY = ", "PROBE_SOLVE_S = ", "EMBEDDED = {")
    a = [ln for ln in k.splitlines() if not ln.startswith(changed)]
    b = [ln for ln in base.splitlines() if not ln.startswith(changed)]
    assert len(a) == len(b)
    assert all(x == y or ("VLLM_PP_LAYER_PARTITION=" in x or "ARC_REPLY_PIN=" in x) for x, y in zip(a, b))


def test_cache_state_reads_the_patches_lines():
    jpin = _fmt("junction_pin_patch.py", "ARC junction pin %d")
    tails = _fmt("decode_tail_patch.py", "ARC decode tail: %d")
    dbg = _fmt("decode_tail_patch.py", "ARC tail debug: prompt")
    lines = [jpin % (1, 4096, 4096, 1), jpin % (2, 4096, 4096, 1), tails % (100, 128, 9000, 9100),
             dbg % (12000, 4096, 0, "no earlier tail for this task key", {}, {}, 5),
             dbg % (11000, 1024, 0, "no earlier tail for this task key", {}, {}, 5),
             dbg % (30000, 8000, 0, "last tail at 45000 (3 s ago), this prompt has it: False, cached in groups []", {}, {}, 5),
             dbg % (30000, 8000, 1, "last tail at 25000 (3 s ago), this prompt has it: True, cached in groups []", {}, {}, 5),
             dbg % (30000, 8000, 0, "last tail at 25000 (3 s ago), this prompt has it: True, cached in groups [0, 2]", {}, {}, 5)]
    lines += [dbg % (42621, 4096, 0, "last tail at 42496 (3 s ago), this prompt has it: False, cached in groups [0, 1, 2, 3, 5]", {}, {}, 5),
              dbg % (9900, 4096, 0, "last tail at 46208 (2205 s ago), this prompt has it: False, cached in groups []", {}, {}, 5),
              dbg % (45326, 4096, 0, "no earlier tail for this task key", {}, {}, 5)]
    c = K["cache_state"]("\n".join("(EngineCore pid=1) INFO 10-30 vllm.x: " + ln for ln in lines))
    assert c["junction_pins"] == 2 and c["system_pin_at"] == 4096 and c["reply_tails"] == 100 and not c["pins_off"]
    assert c["misses"] == {"first_call": 2, "trim": 1, "trim_key_changed": 1, "other_session": 1, "history_mismatch": 1,
                           "tail_evicted": 1, "tail_cached_not_hit": 1, "other": 0}
    assert c["first_call_hit_system_pin"] == 1 and c["debug_misses"] == 8
    assert c["miss_tokens"]["history_mismatch"] == 42621 - 4096 and c["miss_tokens"]["trim"] == 22000
    assert c["miss_tokens_recomputed"] == (12000 - 4096) + (11000 - 1024) + 3 * 22000 + (42621 - 4096) + (9900 - 4096) + (45326 - 4096)


METRICS = """# HELP x
vllm:prefix_cache_queries_total{engine="0",model_name="flashnext"} %d
vllm:prefix_cache_hits_total{engine="0",model_name="flashnext"} %d
vllm:prompt_tokens_total{engine="0",model_name="flashnext"} %d
vllm:prompt_tokens_cached_total{engine="0",model_name="flashnext"} 999999
vllm:request_prompt_tokens_sum{engine="0",model_name="flashnext"} 999999
vllm:generation_tokens_total{engine="0",model_name="flashnext"} %d
vllm:num_preemptions_total{engine="0",model_name="flashnext"} %d
vllm:spec_decode_num_drafts_total{engine="0",model_name="flashnext"} %d
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="flashnext"} %d
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",model_name="flashnext",position="0"} 999999
vllm:num_requests_running{engine="0",model_name="flashnext"} 28.0
vllm:num_requests_waiting{engine="0",model_name="flashnext"} 0.0
vllm:kv_cache_usage_perc{engine="0",model_name="flashnext"} 0.612
"""


def _serve_metrics(monkeypatch, values):
    def urlopen(url, timeout=None):
        assert url.endswith("/metrics")
        return io.BytesIO((METRICS % values).encode())   # (a context manager with .read())
    monkeypatch.setattr(K["urllib"].request, "urlopen", urlopen)


def test_metrics_and_delta(monkeypatch):
    _serve_metrics(monkeypatch, (1000, 600, 1000, 50, 1, 10, 15))
    a = K["metrics"]()
    _serve_metrics(monkeypatch, (21000, 18600, 21000, 60050, 3, 20010, 36015))
    b = K["metrics"]()
    b["t"] = a["t"] + 100
    d = K["delta"](a, b)
    assert d["gen_tok_s"] == 600.0 and d["prompt_computed"] == 2000 and d["hit_share"] == 0.9
    assert d["accept"] == 2.8 and d["preemptions"] == 2
    assert b["num_requests_running"] == 28 and b["kv_cache_usage_perc"] == 0.612


def test_sample_row_and_score(monkeypatch, tmp_path):
    _serve_metrics(monkeypatch, (100, 50, 100, 10, 0, 1, 1))
    log = tmp_path / "vllm.log"
    mem = "MEM_TRACE rank=%d reserved_mb=20000 max_reserved_mb=20400 allocated_mb=19000 max_allocated_mb=%d free_mb=80 retries=2 ooms=0"
    log.write_text("\n".join([mem % (0, 20100), mem % (1, 20200), _fmt("junction_pin_patch.py", "ARC junction pin %d")
                              % (1, 4096, 4096, 1), "Running: 28 reqs, Waiting: 0 reqs, GPU KV cache usage: 61.2%",
                              "partial MEM_TRA"]))
    out = []
    monkeypatch.setattr(K["time"], "sleep", lambda s: None)
    K["log"].__globals__["print"] = lambda *a, **k: out.append(" ".join(map(str, a)))
    K["PROBE"].clear()
    K["SUMMARY"]["timeline"].clear()
    K["WORK"] = str(tmp_path)
    K["PROBE"].update(t0=0.0, m0=K["metrics"]())
    srv = {"log": str(log), "proc": types.SimpleNamespace(poll=lambda: None)}
    K["probe_sample"](srv)
    K["PROBE"]["state"]["next"] = 0
    K["probe_sample"](srv)
    row = K["SUMMARY"]["timeline"][-1]
    assert row["running"] == 28 and row["kv"] == 61.2 and row["kv_log"] == 61.2 and row["jpins"] == 1
    assert row["peak_alloc_mib"] == [20100, 20200] and K["PROBE"]["state"]["carry"] == "partial MEM_TRA"
    assert row["alloc_retries"] == [2, 2] and row["ooms"] == 0
    assert isinstance(row["host"], dict) and row["host"].get("server") is None   # (a proc without a pid)
    assert any("PROBE t+" in ln and '"host"' in ln for ln in out)
    sols = tmp_path / "arc-agi_evaluation_solutions.json"
    sols.write_text(json.dumps({"aaaaaaaa": [[[1]], [[2]]], "bbbbbbbb": [[[3]]]}))
    ch = tmp_path / "challenges_probe.json"
    ch.write_text(json.dumps({"aaaaaaaa": {}, "bbbbbbbb": {}}))
    sub = tmp_path / "submission.json"
    sub.write_text(json.dumps({"aaaaaaaa": [{"attempt_1": [[0]], "attempt_2": [[1]]}, {"attempt_1": [[0]], "attempt_2": [[0]]}],
                               "bbbbbbbb": [{"attempt_1": [[3]], "attempt_2": [[0]]}]}))
    K["SUB_PATH"] = str(sub)
    monkeypatch.setattr(K["glob"], "glob", lambda pat, recursive=False: [str(sols)])
    s = K["probe_score"](str(ch))
    assert s["score_pct"] == 75.0 and s["tasks_full"] == 1 and s["per_task"]["aaaaaaaa"] == 0.5
