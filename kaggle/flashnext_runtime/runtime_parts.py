"""The prebuilt runtime's helpers: pasted (ast source segments) into the runtime-build kernel (build_runtime.py) and the
submission kernel (../flashnext_submission/build_kernel.py), so both run the same code. Not imported anywhere.

The host kernel provides: os, sys, re, json, glob, time, shutil, subprocess, cf (concurrent.futures), log(msg) and
sh(cmd) (subprocess.run(cmd, shell=True, capture_output=True, text=True)).

  unpack_layers  the vLLM image's layers (dataset lordhansolo/vllm-main-e975732-arc3) + their overlay: what every kernel
                 up to v29 did on every start (install_arc3, ~150 s with our patches); now once, in the runtime build
  pack_parts     the patched runtime in PARTS tar.gz parts of about equal size (arcagi3 4241b00's --runtime kernel)
  unpack_runtime the parts read with parallel streams and unpacked at once, after the identity check
  runtime_env    the server's python + environment on it (install_arc3's) + every compile / tuning cache under CACHE
  shard_window   the checkpoint's shards read ahead of vLLM's loader (arcagi3 4241b00): from the server's start, 4
                 readers x 12 streams, bounded by MemAvailable, the window's reads repeated at vLLM's first progress
                 line, per-shard LOAD lines
  restore_caches the compile / autotune caches of an L4 run of this server (fn-cache.tgz) unpacked into CACHE
"""
import concurrent.futures as cf
import glob
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time

RT = "/tmp/fn-runtime"                       # the runtime, unpacked
SITE_REL = "usr/local/lib/python3.12/dist-packages"
RUNTIME_MANIFEST = "flashnext-runtime.json"  # (the runtime kernel's output: parts + identity)
CACHE = "/tmp/fn-cache"                      # every compile / tuning cache of the server
CACHE_TGZ = ("fn-cache.tgz", "fn_cache_v20.tgz")   # (an L4 cache probe's output; v20-v29: the v20 probe's first arm)
# The shard window (arcagi3 4241b00; ours v8-v29: from vLLM's first progress line, 2 readers x 8 streams, 10 GB ahead
# -- the v29 probe read 80 GB in 284 s, ~280 MB/s, while vLLM waited on every shard). Kaggle's input disk is slow per
# stream but fast in parallel (arcagi3: 12 x 8 streams ~800 MB/s, 2 x 8 360-410 MB/s). Our shards are ~6.7 GB (theirs
# 1.4-2.4 GB), so the window holds ~4 shards to keep the 4 readers busy.
SHARD_WINDOW = 28 << 30
WINDOW_SPARE = 8 << 30                       # MemAvailable left free (it counts the window's own clean pages)
SHARD_READERS = 4
SHARD_STREAMS = 12
PROGRESS = re.compile(r"Loading safetensors checkpoint shards:\s+\d+% Completed \| (\d+)/(\d+)")
WINDOW_STATS = []  # per server start: (log, shards read, shards, GB read, s from vLLM's first progress line, min room GB)


def warm(path, streams=16, block=8 << 20):
    """Read a file into the page cache with parallel streams, each over its own byte range."""
    size = os.path.getsize(path)
    part = -(-size // streams)

    def read_range(i):
        buf = memoryview(bytearray(block))
        with open(path, "rb", buffering=0) as f:
            f.seek(i * part)
            left = max(0, min(part, size - i * part))
            while left > 0:
                n = f.readinto(buf[:min(block, left)])
                if not n:
                    break
                left -= n

    with cf.ThreadPoolExecutor(streams) as pool:
        list(pool.map(read_range, range(streams)))


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def cuda_driver_dir():
    """The real (non-stub) libcuda.so.1: on Kaggle it is not in the ld cache but in the container's
    LD_LIBRARY_PATH / /usr/local/nvidia/lib64."""
    ld_cache = sh("ldconfig -p").stdout
    hits = [ln.split("=>", 1)[1].strip() for ln in ld_cache.splitlines() if "libcuda.so.1" in ln and "=>" in ln]
    dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    hits += [f"{d}/libcuda.so.1" for d in dirs + ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu"]]
    hits = [h for h in hits if os.path.isfile(h) and "stubs" not in os.path.realpath(h)]
    if not hits:
        raise RuntimeError("no libcuda.so.1 found")
    return os.path.dirname(max(hits, key=lambda h: os.path.getsize(os.path.realpath(h))))


def unpack_layers(rt=RT):
    """The layer blobs read into the page cache with 16 streams each, in layer order, while tar unpacks the ones already
    read; whiteouts applied; then the overlay (it verifies every stock file). Returns the layers' digests."""
    manifest_path = find("/kaggle/input/**/runtime-manifest.json")
    layers = sorted(json.load(open(manifest_path))["selected_layers"], key=lambda r: r["index"])
    blobs = []
    for layer in layers:
        src = os.path.join(os.path.dirname(manifest_path), layer["file"])
        blobs.append(src if os.path.exists(src) else src + ".blob")
    reader = cf.ThreadPoolExecutor(1)
    read = [reader.submit(warm, b) for b in blobs]
    os.makedirs(rt, exist_ok=True)
    unzip = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]
    for src, done in zip(blobs, read):
        done.result()
        names = subprocess.run(["tar", *unzip, "-xvf", src, "-C", rt, "--no-same-owner",
                                "--exclude=*/__pycache__", "--exclude=*/__pycache__/*",
                                "--exclude=*.pyc", "--exclude=*.pyo"],
                               check=True, capture_output=True, text=True, errors="surrogateescape").stdout.splitlines()
        whiteouts = [os.path.join(rt, n) for n in names if os.path.basename(n).startswith(".wh.")]
        for wh in sorted(whiteouts, key=lambda p: -p.count("/")):   # files this layer deleted
            target = os.path.join(os.path.dirname(wh), os.path.basename(wh)[4:])
            if os.path.isdir(target) and not os.path.islink(target):
                shutil.rmtree(target)
            elif os.path.lexists(target):
                os.unlink(target)
            if os.path.lexists(wh):
                os.unlink(wh)
    reader.shutdown(wait=True)
    subprocess.run([sys.executable, "-B", find("/kaggle/input/**/apply_vllm_main_e975732_arc3.py"),
                    f"{rt}/{SITE_REL}"], check=True)
    return [layer.get("digest") for layer in layers]


def pack_parts(rt, out, parts):
    """rt in `parts` tar.gz parts of about equal size (files spread by size + 4 KB an entry, every directory in the
    first part, hard links stored as files): [{file, bytes, entries}]."""
    entries, dirs = [], []
    for root, dnames, fnames in os.walk(rt):
        for name in dnames + fnames:
            p = os.path.join(root, name)
            st = os.lstat(p)
            if stat.S_ISDIR(st.st_mode):
                dirs.append(os.path.relpath(p, rt))
            else:
                entries.append((st.st_size if stat.S_ISREG(st.st_mode) else 0, os.path.relpath(p, rt)))
    loads, lists = [0] * parts, [sorted(dirs)] + [[] for _ in range(parts - 1)]
    for size, rel in sorted(entries, reverse=True):
        i = loads.index(min(loads))
        loads[i] += size + 4096
        lists[i].append(rel)
    gz = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]
    done = []
    for i, names in enumerate(lists):
        lst, name = f"/tmp/part{i:02d}.lst", f"runtime-{i:02d}.tar.gz"
        with open(lst, "wb") as f:
            f.write(b"\0".join(os.fsencode(n) for n in names) + b"\0")
        subprocess.run(["tar", "-C", rt, "--no-recursion", "--hard-dereference", "--null", "-T", lst, *gz,
                        "-cf", os.path.join(out, name)], check=True)   # (-C before -T: the list's names are under rt)
        done.append({"file": name, "bytes": os.path.getsize(os.path.join(out, name)), "entries": len(names)})
        log(f"{name}: {len(names)} entries, {loads[i] / 1e9:.2f} GB -> {done[-1]['bytes'] / 1e9:.2f} GB")
    return done, sum(s for s, _ in entries), len(entries) + len(dirs)


def unpack_runtime(want_sha, rt=RT):
    """The prebuilt runtime's parts (the runtime kernel's output, attached): each read with parallel streams, all
    unpacked at once. Refuses a runtime built from anything but the identity this kernel was built for."""
    t0 = time.time()
    path = find(f"/kaggle/input/**/{RUNTIME_MANIFEST}")
    man = json.load(open(path))
    if man.get("identity_sha") != want_sha:
        raise RuntimeError(f"the prebuilt runtime {path} is {man.get('identity_sha')}, built from "
                           f"{man.get('identity')}; this kernel needs {want_sha}: rebuild the runtime "
                           f"(kaggle/flashnext_runtime/build_runtime.py), push it, then this kernel")
    os.makedirs(rt, exist_ok=True)
    unzip = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]

    def one(part):
        p = os.path.join(os.path.dirname(path), part["file"])
        warm(p, 8)
        subprocess.run(["tar", *unzip, "-xf", p, "-C", rt, "--no-same-owner"], check=True)

    with cf.ThreadPoolExecutor(len(man["parts"])) as pool:
        list(pool.map(one, man["parts"]))
    log(f"prebuilt runtime {man['identity_sha'][:12]} unpacked in {time.time() - t0:.0f}s: {len(man['parts'])} parts, "
        f"{sum(p['bytes'] for p in man['parts']) / 1e9:.1f} -> {man['unpacked_bytes'] / 1e9:.1f} GB, "
        f"{man['patches_applied']} patches + arc3 {man['identity']['arc3']}, {man.get('pyc', 0)} .pyc, pigz "
        f"{unzip[0] == '-I'}")
    return man


def runtime_env(rt=RT):
    """The server's python + environment on the unpacked runtime (install_arc3's, v8-v29) + every compile / tuning cache
    under CACHE (Triton's autotune winners too: off by default; the driver's PTX JIT cache)."""
    site = f"{rt}/{SITE_REL}"
    cuda = f"{rt}/usr/local/cuda-13.0"
    lib_dirs = [f"{cuda}/targets/x86_64-linux/lib", f"{cuda}/lib64", f"{site}/torch/lib",
                *glob.glob(f"{site}/nvidia/*/lib"), cuda_driver_dir(), "/usr/local/nvidia/lib64",
                "/usr/lib/x86_64-linux-gnu"]
    env = {**os.environ,
           "PYTHONPATH": f"{site}/nvidia_cutlass_dsl/dsl_packages:{site}", "PYTHONNOUSERSITE": "1",
           "PATH": f"{cuda}/bin:{rt}/usr/local/bin:{os.environ['PATH']}",
           "CUDA_HOME": cuda, "CUDACXX": f"{cuda}/bin/nvcc", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "LD_LIBRARY_PATH": ":".join([d for d in lib_dirs if os.path.isdir(d)]
                                       + [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]),
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
           "VLLM_GDN_DECODE_KERNEL": "triton",
           "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0",   # (v3/v4: estimated 0.48 GiB, used 0.15)
           "VLLM_ENABLE_CUDA_COMPATIBILITY": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
           "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "TORCH_CUDA_ARCH_LIST": "8.9", "OMP_NUM_THREADS": "4",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
           "HF_HOME": f"{CACHE}/hf", "XDG_CACHE_HOME": CACHE, "TORCHINDUCTOR_CACHE_DIR": f"{CACHE}/inductor",
           "TRITON_CACHE_DIR": f"{CACHE}/triton", "FLASHINFER_WORKSPACE_BASE": f"{CACHE}/flashinfer",
           "VLLM_CACHE_ROOT": f"{CACHE}/vllm", "TRITON_CACHE_AUTOTUNING": "1",
           "CUDA_CACHE_PATH": f"{CACHE}/nv", "CUDA_CACHE_MAXSIZE": str(4 << 30)}
    # (the PLE offload is --engram-config; MTP / RecoverSSM are set per server)
    for k in ("PYTORCH_ALLOC_CONF", "VLLM_PLE_CPU_OFFLOAD", "VLLM_PLE_OFFLOAD_READY_TIMEOUT",
              "VLLM_ARC3_GDN_RECOVERSSM", "VLLM_QWEN4_EXP_DRAFT_VOCAB", "CUDA_VISIBLE_DEVICES"):
        env.pop(k, None)
    return {"python": [sys.executable, "-s", "-m", "vllm.entrypoints.cli.main", "serve"], "env": env, "site": site}


def model_shards(model_dir):
    """The checkpoint's shards in vLLM's load order (sorted: the names are zero-padded)."""
    try:
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        return [os.path.join(model_dir, f) for f in sorted(set(idx["weight_map"].values()))]
    except (OSError, ValueError, KeyError):
        return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


def mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) << 10
    except OSError:
        pass
    return SHARD_WINDOW + WINDOW_SPARE


def shard_window(model_dir, logf, timeout=2700):
    """Run alongside one server start (only a speed-up: vLLM loads without it)."""
    try:
        _window(model_dir, logf, timeout)
    except Exception as e:  # noqa: BLE001
        WINDOW_STATS.append((os.path.basename(logf), f"window failed: {e!r}"))


def _window(model_dir, logf, timeout):
    """From the server's start on, the next shards in vLLM's load order are read with SHARD_READERS x SHARD_STREAMS --
    at most SHARD_WINDOW bytes ahead of the shard vLLM reads, leaving WINDOW_SPARE of MemAvailable; at vLLM's first
    progress line (its pinned PLE / embedding buffers are allocated by then and may have evicted them) what the window
    read so far is read again; the shards vLLM has passed (one shard of slack: its 4 workers read every shard) are
    dropped from the page cache. LOAD lines per shard at the end: [read start, read end, vLLM done] s from the server's
    start, MemAvailable GB then -- a read ending after vLLM was done means vLLM read it itself, through one stream."""
    every = model_shards(model_dir)
    gpu = [p for p in every if not os.path.basename(p).startswith("ple-")]
    shards = list(every)
    t_start = time.time()
    t_end, passed, first, tail_txt, low = t_start + timeout, -1, None, "", SHARD_WINDOW
    reads, dropped, times = {}, set(), {}
    pool = cf.ThreadPoolExecutor(SHARD_READERS)

    def read_one(p):
        times.setdefault(p, [None] * 4)[0] = round(time.time() - t_start, 1)
        warm(p, SHARD_STREAMS)
        times[p][1] = round(time.time() - t_start, 1)

    def read(p):
        reads[p] = pool.submit(read_one, p)

    with open(logf, "rb") as lg:
        while time.time() < t_end and passed < len(shards):
            tail_txt = (tail_txt + lg.read().decode("utf-8", "replace"))[-4000:]
            before = passed
            for m in PROGRESS.finditer(tail_txt):
                total = int(m.group(2))
                if first is None and total == len(gpu) != len(shards):
                    shards = gpu            # (the PLE shards are not in vLLM's progress count)
                if total == len(shards):
                    passed = max(passed, int(m.group(1)))   # vLLM reads shards[passed]
            if passed >= 0 and first is None:
                first = time.time()
                for p in [p for p in reads if p in shards[passed:]]:
                    read(p)
            for p in shards[max(before, 0):max(passed, 0)]:
                times.setdefault(p, [None] * 4)[2:] = [round(time.time() - t_start, 1),
                                                       round(mem_available() / 1e9, 1)]
            for p in shards[:max(passed - 1, 0)]:
                if p in reads and reads[p].done() and p not in dropped:
                    drop_cache(p)
                    dropped.add(p)
            at = max(passed, 0)
            ahead = sum(os.path.getsize(p) for p in reads if p in shards[at:])
            room = min(SHARD_WINDOW, mem_available() - WINDOW_SPARE)
            low = min(low, room)
            for p in shards[at:]:
                if p in reads:
                    continue
                if ahead and ahead + os.path.getsize(p) > room:
                    break
                read(p)
                ahead += os.path.getsize(p)
            time.sleep(0.5)
    pool.shutdown(wait=False, cancel_futures=True)
    WINDOW_STATS.append((os.path.basename(logf), len(reads), len(shards),
                         round(sum(os.path.getsize(p) for p in reads) / 1e9, 1),
                         round(time.time() - (first or time.time())), round(low / 1e9, 1)))
    log(f"LOAD shard GB [read start, read end, vLLM done, MemAvailable GB] (s from the server's start); vLLM's first "
        f"progress line at {round((first or t_start) - t_start)}s")
    for p in shards:
        log(f"LOAD {os.path.basename(p)} {os.path.getsize(p) / 1e9:.2f} {times.get(p)}")


def cache_counts():
    """Files per compile / tuning cache under CACHE."""
    if not os.path.isdir(CACHE):
        return {}
    return {d: sum(len(f) for _, _, f in os.walk(os.path.join(CACHE, d))) for d in sorted(os.listdir(CACHE))
            if os.path.isdir(os.path.join(CACHE, d))}


def cache_new(since):
    """What had to be built since `since` (a cache_counts()): {cache: new files}."""
    now = cache_counts()
    return {k: v - since.get(k, 0) for k, v in now.items() if v != since.get(k, 0)}


def restore_caches(path=None):
    """The compile / autotune caches of an L4 run of this server (an L4 cache probe's fn-cache.tgz, else the v20 probe's
    fn_cache_v20.tgz) unpacked into CACHE before the boot; Triton / Inductor / FlashInfer key their entries by source and
    options, so a stale entry is a miss, never a wrong kernel. Not attached: a cold boot."""
    if path is None:
        hits = [h for name in CACHE_TGZ for h in sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))]
        if not hits:
            log("compiled caches not attached -> cold boot")
            return None
        path = hits[0]
    t = time.time()
    warm(path, 8)
    p = sh(f"tar -xzf {path} -C {os.path.dirname(CACHE)}")
    log(f"compiled caches {path} -> {CACHE}: rc={p.returncode}, {cache_counts()} files in {time.time() - t:.0f}s")
    return path
