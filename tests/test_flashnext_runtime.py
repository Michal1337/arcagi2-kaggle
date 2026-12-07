"""kaggle/flashnext_runtime: the runtime kernel embeds exactly the repo files its IDENTITY hashes, the submission kernel
needs that identity, and (Linux + GNU tar only: Eden / Kaggle, skipped on Windows) runtime_parts.py's pack / unpack
round trip keeps files, symlinks, hard links, modes and mtimes -- so the .pyc compiled in the runtime build stay valid --
and the shard window reads ahead of a fake vLLM log, drops what it passed and logs every shard."""
import base64
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "kaggle/flashnext_runtime"
_spec = importlib.util.spec_from_file_location("build_runtime", D / "build_runtime.py")
BR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BR)


def _gnu_tar():
    tar = shutil.which("tar")
    if not tar or not hasattr(os, "posix_fadvise"):
        return False
    return "GNU tar" in subprocess.run([tar, "--version"], capture_output=True, text=True).stdout


def _parts():
    """runtime_parts.py's functions with a recording log and the kernels' sh."""
    logs = []
    ns = {"__name__": "runtime_parts", "log": logs.append,
          "sh": lambda cmd: subprocess.run(cmd, shell=True, capture_output=True, text=True)}
    exec(compile((D / "runtime_parts.py").read_text(encoding="utf-8"), "runtime_parts.py", "exec"), ns)
    return ns, logs


def test_runtime_kernel_embeds_the_identity_files(tmp_path):
    ident, sha = BR.identity()
    assert ident["patches"] == BR.R.resolve("kaggle", ["diag"])["patches"]
    assert {"ple_pack_patch", "marlin_mpad_patch", "l4_memcap_patch", "kv_layout_dump_patch"} <= set(ident["patches"])
    BR.build(str(tmp_path))
    src = (tmp_path / "kernel.py").read_text(encoding="utf-8")
    ns = {"__name__": "runtime_kernel"}
    exec(compile(src, "kernel.py", "exec"), ns)
    assert ns["IDENTITY"] == ident and ns["IDENTITY_SHA"] == sha
    assert set(ns["EMBEDDED"]) == set(ident["files"])
    for name in ident["files"]:
        data = ns["unz"](name)
        assert data == (ROOT / "kaggle/flashnext_patches" / name).read_bytes().replace(b"\r\n", b"\n")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["id"] == BR.RUNTIME_KERNEL and not meta["enable_gpu"] and meta["dataset_sources"] == [BR.LAYERS]
    assert meta["title"].replace(" ", "-") == meta["id"].split("/")[1]


def test_submission_kernel_needs_this_runtime():
    sub = (ROOT / "kaggle/flashnext_submission/kernel.py").read_text(encoding="utf-8")
    ident, sha = BR.identity()
    assert re.search(r'^RUNTIME_SHA = "([0-9a-f]+)"', sub, re.M).group(1) == sha, "rebuild: build_kernel.py"
    assert re.search(r'^RUNTIME_KERNEL = "([^"]+)"', sub, re.M).group(1) == BR.RUNTIME_KERNEL
    meta = json.loads((ROOT / "kaggle/flashnext_submission/kernel-metadata.json").read_text())
    assert BR.RUNTIME_KERNEL in meta["kernel_sources"]
    assert "lordhansolo/vllm-main-e975732-arc3" not in meta["dataset_sources"]
    assert "RUNTIME[\"manifest\"] = unpack_runtime(RUNTIME_SHA)" in sub and "install_arc3" not in sub.split("def main(")[1]


@pytest.mark.skipif(not _gnu_tar(), reason="needs Linux + GNU tar (Eden / Kaggle)")
def test_pack_unpack_round_trip_keeps_pyc_valid(tmp_path):
    ns, logs = _parts()
    rt, out, dst = tmp_path / "rt", tmp_path / "out", tmp_path / "dst"
    pkg = rt / "usr/local/lib/python3.12/dist-packages/arcpkg"
    (pkg / "sub").mkdir(parents=True)
    (rt / "empty/dir").mkdir(parents=True)
    (pkg / "__init__.py").write_text("X = 1\n")
    (pkg / "sub/__init__.py").write_text("")
    (pkg / "sub/mod.py").write_text("def f():\n    return 42\n")
    (pkg / "big.bin").write_bytes(os.urandom(300_000))
    os.link(pkg / "big.bin", pkg / "big_link.bin")
    (pkg / "tool.sh").write_text("#!/bin/sh\necho hi\n")
    os.chmod(pkg / "tool.sh", 0o755)
    os.symlink("sub/mod.py", pkg / "mod_link.py")
    os.symlink("sub", pkg / "sub_link")
    old = time.time() - 86400
    os.utime(pkg / "sub/mod.py", (old, old))
    subprocess.run([sys.executable, "-m", "compileall", "-q", str(rt)], check=True)
    out.mkdir()
    parts, unpacked, entries = ns["pack_parts"](str(rt), str(out), 3)
    assert len(parts) == 3 and sum(p["entries"] for p in parts) == entries and unpacked >= 600_000
    man = {"identity": {"arc3": "x"}, "identity_sha": "abc", "parts": parts, "unpacked_bytes": unpacked,
           "entries": entries, "patches_applied": 0, "pyc": 2}
    (out / ns["RUNTIME_MANIFEST"]).write_text(json.dumps(man))
    ns["find"] = lambda pattern: str(out / ns["RUNTIME_MANIFEST"])
    with pytest.raises(RuntimeError, match="this kernel needs"):
        ns["unpack_runtime"]("other", str(dst))
    got = ns["unpack_runtime"]("abc", str(dst))
    assert got["identity_sha"] == "abc" and any("prebuilt runtime abc unpacked" in m for m in logs)
    for p in rt.rglob("*"):
        q = dst / p.relative_to(rt)
        assert q.is_symlink() == p.is_symlink() and q.exists(), p
        if p.is_symlink():
            assert os.readlink(q) == os.readlink(p)
        elif p.is_file():
            assert q.read_bytes() == p.read_bytes() and int(q.stat().st_mtime) == int(p.stat().st_mtime)
            assert (q.stat().st_mode & 0o777) == (p.stat().st_mode & 0o777)
    assert (dst / "empty/dir").is_dir()
    site = dst / "usr/local/lib/python3.12/dist-packages"
    r = subprocess.run([sys.executable, "-v", "-c", "import arcpkg.sub.mod as m; print(m.f())"],
                       env={**os.environ, "PYTHONPATH": str(site)}, capture_output=True, text=True)
    assert r.stdout.strip() == "42"
    mod_pyc = [ln for ln in r.stderr.splitlines() if "mod.cpython" in ln and "matches" in ln]
    assert mod_pyc, "the unpacked .pyc was not used"


@pytest.mark.skipif(not _gnu_tar(), reason="needs Linux (posix_fadvise)")
def test_shard_window_reads_ahead_and_logs(tmp_path):
    ns, logs = _parts()
    model = tmp_path / "model"
    model.mkdir()
    names = [f"model-{i:05d}-of-00006.safetensors" for i in range(1, 7)]
    for n in names:
        (model / n).write_bytes(os.urandom(200_000))
    (model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {f"t{i}": n for i, n in enumerate(names)}}))
    ns["SHARD_WINDOW"] = 500_000            # 2 shards ahead
    ns["WINDOW_SPARE"] = 0
    logf = tmp_path / "vllm.log"
    logf.write_text("starting\n")
    t = threading.Thread(target=ns["shard_window"], args=(str(model), str(logf), 60), daemon=True)
    t.start()
    with open(logf, "a") as f:
        for i in range(7):
            time.sleep(1.2)
            f.write(f"Loading safetensors checkpoint shards:  {i * 16}% Completed | {i}/6 [00:0{i}<00:00]\n")
            f.flush()
    t.join(30)
    assert not t.is_alive()
    stats = ns["WINDOW_STATS"][-1]
    assert stats[0] == "vllm.log" and stats[1] == 6 and stats[2] == 6, stats
    loads = [m for m in logs if m.startswith("LOAD model-")]
    assert len(loads) == 6 and all("None" not in m.split(" ", 3)[3].split(",")[0] for m in loads), loads
