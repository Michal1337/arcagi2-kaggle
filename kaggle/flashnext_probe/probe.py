"""Kaggle L4x4 probe, v14: decode speed at the harness's context lengths, per serving config (user 2026-10-06:
"write and submit one script, that will handle all arms, log everything you will need for analysis").

Why: v13's long-context number (186.7 tok/s at 16 x 62.7k, MTP-3) was taken while the server was still
re-prefilling -- its vLLM log shows 7,942 then 2,815 prompt tok/s inside the "decode" window, 7 of 16 requests
running at first, KV 95% -- so it does not say how fast MTP decodes at long context, and v9's no-MTP 241 came from
the same method. This probe reads decode speed only from the server's clean stats intervals (all streams
running, none waiting, prompt throughput ~0).

Arms (REAP-448 pruned to 384 experts per layer, TP2 x PP2, FP8 KV + FP8 projections, 139,264 window, 24 seqs):
  p384_mtp3_is  MTP-3 + RecoverSSM, 26/22 split, draft steps reuse step 0's QSA top-k
                (index_share_for_mtp_iteration, the arcagi3 submission's setting)
  p384_nomtp    no MTP, 24/24 (the submission's serving + the pruning)
  p384_mtp2_is  MTP-2, otherwise as p384_mtp3_is
  p384_split    the faster MTP arm (clean decode at 40k + 60k) with 2 layers moved off the busier pipeline stage,
                run only if that arm's stages differ by >= SPLIT_GAP points of SM busy % at long context
An MTP arm that does not come up healthy with index share is rerun without it (<name>_nois), and later arms
then drop it too.

Per arm: boot (load time, weights per GPU, pool); bursts at short context: v13's code prompt x 16 without
thinking (= v13's burst, the health gate), 16 ARC evaluation tasks with thinking, the code prompt x 20 and x 24;
the context ladder: 16 distinct digit-row prompts at 20k / 40k / 60k (each point's prompts extend the last
point's, so only the new part is prefilled), prefilled with max_tokens 1, then 1024 tokens decoded from the
prefix cache; 20 and 24 streams at ~40k the same way (more sessions: the pruned pool, 1.19M with MTP-3, holds 20
at the harness's ~47k median live context). Logged: client timings + usage (cached tokens via --enable-prompt-tokens-details),
the vLLM log (stats every 5 s; SpecDecoding with per-position acceptance), nvidia-smi dmon every second per GPU
(SM / memory busy, power, clocks) -> per phase: clean decode tok/s, acceptance, per-sequence cycle time, SM busy
per pipeline stage, peak KV usage, allocator OOM warnings.
"""
import concurrent.futures as cf
import glob
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request

T0 = time.time()
WORK = "/kaggle/working"
PORT = 8017
NAME = "flashnext"
SUMMARY = os.path.join(WORK, "probe_summary.json")
MAX_LEN = 139264         # the harness: 64k context limit + the 32k reply over it + the notes turn
MAX_SEQS = 24            # every arm: the 16-stream ladder + one 24-stream point (more sessions)
KV_DTYPE = "fp8_e4m3"
DECODE_TOKENS = 1024     # per stream per decode phase: >= 4 clean 5-s stats intervals at long context
LADDER = (20000, 40000, 60000)   # context per stream, 16 streams (harness live context: median ~47k, max 64k)
WIDE = ((20, 40000), (24, 40000))   # (streams, context): the more-sessions points, next to 16 x 40k
KV_FILL = 0.85           # a phase's prompts + decodes stay under this share of the pool (v13 hit 95% and evicted)
STATS_INTERVAL = 5       # VLLM_LOG_STATS_INTERVAL
SPLIT_GAP = 10           # SM busy % points between the pipeline stages that justify the split arm
MODELS = {"reap": "boristown/qwen3-8-flash-next-nvfp4-reap-448e"}
ARMS = [
    {"name": "p384_mtp3_is", "mtp": 3, "index_share": True, "split": "26,22", "retry": True},
    {"name": "p384_nomtp", "mtp": 0, "split": None},
    {"name": "p384_mtp2_is", "mtp": 2, "index_share": True, "split": "26,22", "retry": True},
    {"name": "p384_split", "mtp": "best"},
]
RT = "/tmp/fn-runtime"              # the arcagi3 runtime, unpacked
RUNTIME = {}                        # "arc3" -> {"python": [...], "env": {...}, "site": path}
summary = {"stages": {}, "config": {"max_seqs": MAX_SEQS, "decode_tokens": DECODE_TOKENS, "ladder": LADDER,
                                    "wide": WIDE, "kv_fill": KV_FILL, "stats_interval": STATS_INTERVAL,
                                    "max_len": MAX_LEN, "arms": ARMS}}
YEAR = time.localtime().tm_year


def sh(cmd, timeout=None):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def save():
    with open(SUMMARY + ".tmp", "w") as f:
        json.dump(summary, f, indent=1)
    os.replace(SUMMARY + ".tmp", SUMMARY)


def post(path, body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


CODE_PROMPT = ("Write a complete, well-commented Python module that parses ARC grids from JSON, "
               "finds 4-connected objects of each colour, and prints a table of object sizes, "
               "bounding boxes and colours. Then explain the algorithm step by step.")


def batch(prompts, max_tokens, thinking):
    """All prompts at once, one request each (chat, temperature 0.6, ignore_eos), with per-request timing."""
    def one(p):
        body = {"model": NAME, "max_tokens": max_tokens, "temperature": 0.6, "ignore_eos": True,
                "messages": [{"role": "user", "content": p}]}
        if not thinking:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        t = time.time()
        try:
            r = post("/v1/chat/completions", body)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "err": repr(e)[:200], "s": time.time() - t, "gen": 0, "prompt": 0, "cached": 0}
        u = r.get("usage") or {}
        return {"ok": bool(r.get("choices")), "s": time.time() - t, "gen": int(u.get("completion_tokens") or 0),
                "prompt": int(u.get("prompt_tokens") or 0),
                "cached": int(((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)}

    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        got = list(ex.map(one, prompts))
    t1 = time.time()
    gen = sum(g["gen"] for g in got)
    return {"n": len(prompts), "ok": sum(g["ok"] for g in got), "t0": round(t0, 2), "t1": round(t1, 2),
            "wall_s": round(t1 - t0, 1), "gen": gen, "agg_tok_s": round(gen / max(1e-9, t1 - t0), 1),
            "prompt_tokens": sum(g["prompt"] for g in got), "cached_tokens": sum(g["cached"] for g in got),
            "latency_s": sorted(round(g["s"], 1) for g in got),
            "errors": [g["err"] for g in got if "err" in g][:3]}


def long_prompt(seed, n_tokens):
    """~n_tokens of distinct digit rows (this tokenizer never merges digits: 1 digit = 1 token), a different
    prompt per stream; the rows come from the seed alone, so a longer prompt of the same seed extends a
    shorter one and the shorter one's blocks are prefix-cache hits."""
    rng = random.Random(seed)
    rows = [("".join(rng.choice("0123456789") for _ in range(30))) for _ in range(n_tokens // 31)]
    return (f"Stream {seed}. Below are rows of digits.\n" + "\n".join(rows)
            + "\nWrite a Python program that counts each digit in every row above and prints the rows with "
              "the most sevens, then explain how it works.")


def grid_text(g):
    return "\n".join("".join(str(c) for c in row) for row in g)


def arc_prompts(n):
    """n ARC tasks as plain digit rows, asking for a solve() function (thinking on: the harness's kind of output)."""
    paths = (glob.glob("/kaggle/input/**/arc-agi_evaluation_challenges.json", recursive=True)
             or glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True))
    tasks = json.load(open(paths[0]))
    ids = sorted(tasks)
    out = []
    for i in range(n):
        tid = ids[i % len(ids)]
        t = tasks[tid]
        parts = [f"ARC task {tid}. Each example maps an input grid to an output grid; digits are colours."]
        for j, p in enumerate(t["train"], 1):
            parts.append(f"Example {j} input:\n{grid_text(p['input'])}\nExample {j} output:\n{grid_text(p['output'])}")
        parts.append(f"Test input:\n{grid_text(t['test'][0]['input'])}\n"
                     "Find the rule, then write a Python function solve(grid) that implements it.")
        out.append("\n\n".join(parts))
    return out


def faults(logf):
    pat = "illegal memory access|EngineDeadError|Engine core proc|Traceback|CUDA out of memory|OutOfMemoryError"
    return int(sh(f"grep -c -E '{pat}' {logf}").stdout.strip() or 0)


def oom_warnings(logf):
    """CUDACachingAllocator 'memory allocation failed with OOM' warnings (v13: 18, on the stage-2 GPUs)."""
    return int(sh(f"grep -c 'allocation failed with OOM' {logf}").stdout.strip() or 0)


def tail(logf, n):
    lines = [ln for ln in open(logf, errors="replace").read().splitlines() if "it/s]" not in ln]
    return "\n".join(lines[-n:])


# --- the server's stats lines -> clean decode intervals --------------------------------------------------
STAT_RE = re.compile(r" (\d\d-\d\d \d\d:\d\d:\d\d)\S* \[loggers\.py:\d+\] Engine \d+: Avg prompt throughput: "
                     r"([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, "
                     r"Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
SPEC_RE = re.compile(r" (\d\d-\d\d \d\d:\d\d:\d\d)\S* \[metrics\.py:\d+\] SpecDecoding metrics: Mean acceptance "
                     r"length: ([\d.]+), Accepted throughput: ([\d.]+) tokens/s, Drafted throughput: ([\d.]+) "
                     r"tokens/s, Accepted: (\d+) tokens, Drafted: (\d+) tokens"
                     r"(?:, Per-position acceptance rate: ([\d.]+(?:, [\d.]+)*))?")


def log_ts(s):
    return time.mktime(time.strptime(f"{YEAR}-{s}", "%Y-%m-%d %H:%M:%S"))


def server_window(logf, t0, t1, n, k):
    """The stats lines of [t0, t1]: all of them (times relative to t0) and the clean decode intervals -- inside
    the batch, n running, none waiting, < 50 prompt tok/s (a stats line's Running is its last moment; the
    prompt throughput covers the whole interval, so ramp-up and re-prefill intervals drop out) -- summed into
    decode tok/s, acceptance (1 + accepted / drafts) and the per-sequence cycle time (one forward of a sequence's
    micro-batch: drafts per sequence, or tokens without MTP)."""
    txt = open(logf, errors="replace").read()
    spec = {}
    for m in SPEC_RE.finditer(txt):
        spec[round(log_ts(m[1]))] = (int(m[5]), int(m[6]), [float(x) for x in m[7].split(",")] if m[7] else [])
    lines, clean, prev = [], [], None
    for m in STAT_RE.finditer(txt):
        ts = log_ts(m[1])
        dt = min(ts - prev, 1.5 * STATS_INTERVAL) if prev is not None and ts > prev else STATS_INTERVAL
        prev = ts
        if ts - dt < t0 - 1 or ts > t1 + STATS_INTERVAL:
            continue
        ptps, gtps, run, wait, kv = float(m[2]), float(m[3]), int(m[4]), int(m[5]), float(m[6])
        sp = spec.get(round(ts)) or spec.get(round(ts) - 1) or spec.get(round(ts) + 1)
        lines.append([round(ts - t0, 1), round(dt, 1), ptps, gtps, run, wait, kv] + (list(sp[:2]) if sp else []))
        inside = ts - dt >= t0 - 1 and ts <= t1 + 1      # (log times are whole seconds)
        if inside and run == n and wait == 0 and ptps < 50 and gtps > 0:
            clean.append((ts, dt, gtps, kv, sp))
    out = {"lines": lines, "kv_max": max([ln[6] for ln in lines], default=None),
           "prompt_tok_s_mean": (round(sum(ln[2] for ln in lines if ln[2] > 0)
                                       / max(1, sum(1 for ln in lines if ln[2] > 0)), 1)),
           "clean_n": len(clean)}
    T = sum(c[1] for c in clean)
    if not T:
        return out
    gen = sum(c[2] * c[1] for c in clean)
    out.update({"clean_s": round(T, 1), "gen_tok_s": round(gen / T, 1), "per_stream_tok_s": round(gen / T / n, 2),
                "clean_span": [round(clean[0][0] - clean[0][1] - t0, 1), round(clean[-1][0] - t0, 1)]})
    if k:
        acc = sum(c[4][0] for c in clean if c[4])
        drafted = sum(c[4][1] for c in clean if c[4])
        drafts = drafted / k
        pos = [c[4][2] for c in clean if c[4] and c[4][2]]
        out.update({"accept_len": round(1 + acc / drafts, 3) if drafts else None,
                    "cycle_ms": round(1000 * T * n / drafts, 1) if drafts else None,
                    "per_position": ([round(sum(p[i] for p in pos) / len(pos), 3) for i in range(len(pos[0]))]
                                     if pos else None),
                    "spec_lines": sum(1 for c in clean if c[4])})
    else:
        out["cycle_ms"] = round(1000 * T * n / gen, 1) if gen else None
    return out


# --- nvidia-smi dmon: per-GPU SM / memory busy, power, clocks every second ---------------------------
def dmon_start(name):
    f = os.path.join(WORK, f"dmon_{name}.log")
    p = subprocess.Popen(["nvidia-smi", "dmon", "-s", "pucm", "-d", "1", "-o", "DT"], stdout=open(f, "w"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    return p, f


def dmon_window(f, t0, t1):
    names, acc = None, {}
    try:
        lines = open(f, errors="replace").read().splitlines()
    except OSError:
        return {}
    for ln in lines:
        if ln.startswith("#"):
            low = ln.lower()
            if names is None and "gpu" in low and "date" in low:
                names = ln.lstrip("#").split()
            continue
        parts = ln.split()
        if not names or len(parts) != len(names):
            continue
        rec = dict(zip(names, parts))
        try:
            ts = time.mktime(time.strptime(f"{rec['Date']} {rec['Time']}", "%Y%m%d %H:%M:%S"))
        except (KeyError, ValueError):
            continue
        if not t0 <= ts <= t1:
            continue
        g = acc.setdefault(rec.get("gpu", "?"), {})
        for key in ("sm", "mem", "pwr", "pclk", "mclk", "fb", "gtemp"):
            v = rec.get(key)
            try:
                g.setdefault(key, []).append(float(v))
            except (TypeError, ValueError):
                pass
    return {gpu: {key: round(sum(v) / len(v), 1) for key, v in d.items() if v} for gpu, d in sorted(acc.items())}


def stage_sm(dm):
    """Mean SM busy % of pipeline stage 1 (GPUs 0, 1) and stage 2 (GPUs 2, 3): with CUDA_DEVICE_ORDER=PCI_BUS_ID
    the ranks are nvidia-smi's indices, TP pairs (0, 1) and (2, 3)."""
    def mean(ids):
        v = [dm[i]["sm"] for i in ids if i in dm and "sm" in dm[i]]
        return round(sum(v) / len(v), 1) if v else None
    return {"stage1": mean(("0", "1")), "stage2": mean(("2", "3"))}


def phase(name, a, tag, logf, dmf, k, prompts, max_tokens, thinking, extra=None):
    """One batch -> client numbers + the server's stats over it + dmon over its clean span (else the whole batch)."""
    n = len(prompts)
    o0 = oom_warnings(logf)
    b = batch(prompts, max_tokens, thinking)
    time.sleep(STATS_INTERVAL + 1)             # the batch's last stats line
    sv = server_window(logf, b["t0"], b["t1"], n, k)
    span = ([b["t0"] + sv["clean_span"][0], b["t0"] + sv["clean_span"][1]] if sv.get("clean_span")
            else [b["t0"], b["t1"]])
    dm = dmon_window(dmf, *span)
    rec = {"client": b, "server": sv, "dmon": dm, "stage_sm": stage_sm(dm), "oom_warnings": oom_warnings(logf) - o0,
           **(extra or {})}
    a.setdefault("phases", {})[tag] = rec
    save()
    if max_tokens > 1:
        log(f"[{name}] {tag}: n={n} clean {sv.get('gen_tok_s')} tok/s ({sv.get('per_stream_tok_s')}/stream, "
            f"{sv.get('clean_n')} intervals {sv.get('clean_s')}s), accept {sv.get('accept_len')}, cycle "
            f"{sv.get('cycle_ms')} ms, per-pos {sv.get('per_position')}; client {b['agg_tok_s']} tok/s ok "
            f"{b['ok']}/{n}, cached {b['cached_tokens']}/{b['prompt_tokens']}; SM {rec['stage_sm']}; "
            f"KV max {sv.get('kv_max')}%; OOM warn +{rec['oom_warnings']}")
    else:
        log(f"[{name}] {tag}: n={n} prefill {b['prompt_tokens'] - b['cached_tokens']} new tokens in {b['wall_s']}s "
            f"(server mean {sv.get('prompt_tok_s_mean')} tok/s), cached {b['cached_tokens']}, ok {b['ok']}/{n}")
    return rec


def fit(pool, n, ctx):
    """The largest context <= ctx whose n prompts + decodes stay under KV_FILL of the pool."""
    return min(ctx, int(KV_FILL * pool / n) - DECODE_TOKENS - 2000)


def ladder(name, a, proc, logf, dmf, k):
    pool = a["kv_tokens"]
    points = [(16, ctx) for ctx in LADDER]
    points[2:2] = [w for w in WIDE if w[0] <= MAX_SEQS]   # after 40k: their first 16 prompts are cached prefixes
    for n, ctx in points:
        L = fit(pool, n, ctx)
        tag = f"ctx{ctx // 1000}k" + (f"_n{n}" if n != 16 else "")
        if L < 8000:
            a.setdefault("phases", {})[tag] = {"skipped": f"{n} x {ctx} does not fit pool {pool}"}
            log(f"[{name}] {tag}: skipped, {n} streams do not fit pool {pool}")
            continue
        prompts = [long_prompt(s, L) for s in range(n)]
        phase(name, a, tag + "_prefill", logf, dmf, k, prompts, 1, True, {"context": L})
        phase(name, a, tag, logf, dmf, k, prompts, DECODE_TOKENS, True, {"context": L})
        if proc.poll() is not None:
            log(f"[{name}] server died during {tag}")
            return


# --- the arcagi3 submission notebook's weight loading (scripts/build_notebook.py there) ---------------
# vLLM's loader reads each shard through ONE stream of the input disk (Kaggle: ~10 s per 1.4 GB shard),
# while 8-16 parallel streams reach ~500 MB/s. Reading every shard ahead does not work (the pinned PLE
# table leaves too little page cache: they are evicted before vLLM gets there), so: from vLLM's first
# progress line on, the next SHARD_WINDOW bytes of shards are read in its load order, 8 streams each,
# and the shards it has passed are dropped from the page cache.
SHARD_WINDOW = 10 << 30  # (the arcagi3 notebook's window: this checkpoint has 1-2.4 GB shards like theirs)
PROGRESS = re.compile(r"Loading safetensors checkpoint shards:\s+\d+% Completed \| (\d+)/(\d+)")
WINDOW_STATS = []  # per server start: shards read, GB, seconds from vLLM's first progress line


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


def model_shards(model_dir):
    """The checkpoint's shards in vLLM's load order (sorted: the names are zero-padded)."""
    try:
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        return [os.path.join(model_dir, f) for f in sorted(set(idx["weight_map"].values()))]
    except (OSError, ValueError, KeyError):
        return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


def shard_window(model_dir, logf, timeout=2700):
    """Run alongside one server start (only a speed-up: vLLM loads without it)."""
    try:
        every = model_shards(model_dir)
        gpu = [p for p in every if not os.path.basename(p).startswith("ple-")]
        shards = every
        size = {i: os.path.getsize(p) for i, p in enumerate(shards)}
        t_end, passed, first, tail_txt = time.time() + timeout, -1, None, ""
        reads, dropped = {}, set()
        pool = cf.ThreadPoolExecutor(2)
        with open(logf, "rb") as lg:
            while time.time() < t_end and passed < len(shards):
                tail_txt = (tail_txt + lg.read().decode("utf-8", "replace"))[-4000:]
                for m in PROGRESS.finditer(tail_txt):
                    total = int(m.group(2))
                    if first is None and total == len(gpu) != len(every):
                        shards = gpu            # the PLE shards are not in vLLM's progress count
                        size = {i: os.path.getsize(p) for i, p in enumerate(shards)}
                    if total == len(shards):
                        passed = max(passed, int(m.group(1)))   # vLLM reads shards[passed]
                if passed < 0:
                    time.sleep(0.5)
                    continue
                first = first or time.time()
                for i, f in list(reads.items()):
                    if i < passed and f.done() and i not in dropped:
                        drop_cache(shards[i])
                        dropped.add(i)
                ahead = sum(size[i] for i in reads if i >= passed)
                for i in range(len(shards)):
                    if i < passed or i in reads:
                        continue
                    if ahead and ahead + size[i] > SHARD_WINDOW:
                        break
                    reads[i] = pool.submit(warm, shards[i], 8)
                    ahead += size[i]
                time.sleep(0.5)
        pool.shutdown(wait=False, cancel_futures=True)
        WINDOW_STATS.append((os.path.basename(logf), len(reads), len(shards),
                             round(sum(size[i] for i in reads) / 1e9, 1),
                             round(time.time() - (first or time.time()))))
    except Exception as e:  # noqa: BLE001
        WINDOW_STATS.append((os.path.basename(logf), f"window failed: {e!r}"))


def stop(proc):
    """Stop the server and everything it started: its process group (the arcagi3 notebook's way),
    then any straggler by name -- v4's pkill -f 'vllm' missed the workers ("VLLM::Worker_TP0_EP0"),
    their pinned host RAM and GPU memory survived, and the next boot timed out with 5.4 GiB of host
    RAM left. Then /dev/shm is freed and the GPUs must be empty."""
    if proc is not None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                proc.wait(timeout=60)
                break
            except Exception:  # noqa: BLE001
                continue
    time.sleep(5)
    sh("pkill -9 -i -f 'vllm|enginecore' || true")
    sh("rm -f /dev/shm/psm_* /dev/shm/sem.mp-* /dev/shm/torch_* 2>/dev/null || true")
    used = []
    for _ in range(30):                      # the GPUs must be empty before the next boot
        used = [int(x) for x in sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
                .stdout.split() if x.strip().isdigit()]
        if used and max(used) < 1500:
            break
        time.sleep(10)
    left = sh("ps -eo pid,args | grep -i vllm | grep -v grep | head -5").stdout.strip()
    log(f"stopped; gpu used {used} MiB; host {sh('free -g | sed -n 2p').stdout.strip()}"
        + (f"; still running: {left}" if left else ""))


def pool_info(logf):
    txt = open(logf, errors="replace").read()
    kv = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", txt)
    return {"kv_tokens": min(int(k.replace(",", "")) for k in kv) if kv else None,
            "kv_tokens_all": kv[:4],
            "max_conc_at_len": re.findall(r"Maximum concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x", txt)[:1],
            "model_load_gib": re.findall(r"Model loading took ([0-9.]+) Gi?B", txt)[:4],
            "avail_kv_gib": re.findall(r"Available KV cache memory: (-?[0-9.]+) Gi?B", txt)[:4],
            "attn_block": re.findall(r"Setting attention block size to ([0-9]+) tokens", txt)[:1],
            "kv_groups": re.findall(r"kv cache group sizes (\[[^\]]*\])", txt)[:1],
            "cuda_graph": re.findall(r"CUDA graph pool memory: [^\n]*", txt)[:1],
            "weight_load_s": re.findall(r"Loading weights took ([0-9.]+) seconds", txt)[:1],
            "fp8_online_kernel_lines": sorted(set(re.findall(r"Selected \S+ for Fp8PerTensorOnline\S*", txt)))[:3],
            "pruned_log": sh(f"grep -oE 'EXPERT_PRUNE_PATCH: [^(]*' {logf} | sort | uniq -c").stdout.strip(),
            "spec_config_line": re.findall(r"speculative_config=[^\n]{0,300}", txt)[:1]}


# --- the arcagi3 runtime (scripts/build_notebook.py there: LLM_SERVER), adapted to L4x4 ---------------
def find(pattern):
    hits = glob.glob(pattern, recursive=True)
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


def install_arc3():
    """Read the layer blobs into the page cache with 16 streams each, in layer order, while tar unpacks
    the ones already read; whiteouts applied; the overlay applied (it verifies every stock file); then
    our patches: pp_ple + pp_kv (the PP fixes), online_fp8_attn (ARC_ONLINE_FP8=1), mtp_tp (the MTP draft
    under TP), recoverssm_pp (VLLM_ARC3_GDN_RECOVERSSM=1 under PP), expert_prune (ARC_EXPERT_PRUNE).
    Returns the server's python + environment."""
    import shutil
    from pathlib import Path
    t0 = time.time()
    manifest_path = find("/kaggle/input/**/runtime-manifest.json")
    layers = sorted(json.load(open(manifest_path))["selected_layers"], key=lambda r: r["index"])
    blobs = []
    for layer in layers:
        src = Path(manifest_path).parent / layer["file"]
        blobs.append(src if src.exists() else src.with_name(src.name + ".blob"))
    reader = cf.ThreadPoolExecutor(1)
    read = [reader.submit(warm, str(b)) for b in blobs]
    Path(RT).mkdir(parents=True, exist_ok=True)
    unzip = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]
    for src, done in zip(blobs, read):
        done.result()
        names = subprocess.run(["tar", *unzip, "-xvf", str(src), "-C", RT, "--no-same-owner",
                                "--exclude=*/__pycache__", "--exclude=*/__pycache__/*",
                                "--exclude=*.pyc", "--exclude=*.pyo"],
                               check=True, capture_output=True, text=True,
                               errors="surrogateescape").stdout.splitlines()
        whiteouts = [Path(RT) / n for n in names if Path(n).name.startswith(".wh.")]
        for wh in sorted(whiteouts, key=lambda p: -len(p.parts)):   # files this layer deleted
            target = wh.with_name(wh.name[4:])
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
            wh.unlink(missing_ok=True)
    reader.shutdown(wait=True)
    site = f"{RT}/usr/local/lib/python3.12/dist-packages"
    subprocess.run([sys.executable, "-B", find("/kaggle/input/**/apply_vllm_main_e975732_arc3.py"), site],
                   check=True)
    for patch in ("pp_ple_patch.py", "pp_kv_patch.py", "online_fp8_attn_patch.py", "mtp_tp_patch.py",
                  "recoverssm_pp_patch.py", "expert_prune_patch.py"):
        p = sh(f"{sys.executable} {find(f'/kaggle/input/**/{patch}')} {site}")
        log(f"arc3 {patch} rc={p.returncode}: {(p.stdout + p.stderr).strip()[-300:]}")
        assert p.returncode == 0, f"{patch} failed"
    cuda = f"{RT}/usr/local/cuda-13.0"
    driver_dir = cuda_driver_dir()
    lib_dirs = [f"{cuda}/targets/x86_64-linux/lib", f"{cuda}/lib64", f"{site}/torch/lib",
                *glob.glob(f"{site}/nvidia/*/lib"), driver_dir, "/usr/local/nvidia/lib64",
                "/usr/lib/x86_64-linux-gnu"]
    cache = "/tmp/fn-cache"
    env = {**os.environ,
           "PYTHONPATH": f"{site}/nvidia_cutlass_dsl/dsl_packages:{site}", "PYTHONNOUSERSITE": "1",
           "PATH": f"{cuda}/bin:{RT}/usr/local/bin:{os.environ['PATH']}",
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
           "HF_HOME": f"{cache}/hf", "XDG_CACHE_HOME": cache, "TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor",
           "TRITON_CACHE_DIR": f"{cache}/triton", "FLASHINFER_WORKSPACE_BASE": f"{cache}/flashinfer",
           "VLLM_CACHE_ROOT": f"{cache}/vllm"}
    # (their notebook drops these: the PLE offload is --engram-config there; MTP / RecoverSSM are per arm)
    for k in ("PYTORCH_ALLOC_CONF", "VLLM_PLE_CPU_OFFLOAD", "VLLM_PLE_OFFLOAD_READY_TIMEOUT",
              "VLLM_ARC3_GDN_RECOVERSSM", "VLLM_QWEN4_EXP_DRAFT_VOCAB", "CUDA_VISIBLE_DEVICES"):
        env.pop(k, None)
    ver = subprocess.run([sys.executable, "-s", "-c", "import vllm, torch; print(vllm.__version__, "
                          "torch.__version__, torch.cuda.get_device_capability(0))"],
                         env=env, capture_output=True, text=True)
    log(f"arc3 runtime ready in {time.time() - t0:.0f}s: {ver.stdout.strip()} {ver.stderr.strip()[-300:]}; "
        f"disk {sh(f'du -sh {RT}').stdout.split()[0]}, /tmp {sh('df -h /tmp | tail -1').stdout.strip()}")
    return {"python": [sys.executable, "-s", "-m", "vllm.entrypoints.cli.main", "serve"], "env": env,
            "site": site, "version": ver.stdout.strip()}


def serve(name, arm, model_dir):
    """One vLLM server on the arcagi3 runtime in its own process group (stop() kills the whole group),
    weights through the plain safetensors loader with the shard window alongside: the submission's flags
    (TP2 x PP2, EP, Marlin MoE, FP8 KV + projections, PLE / embeddings in host memory) + the pruning, 24 seqs,
    prompt-token details, stats every 5 s, and per arm MTP k (draft vocab, local argmax, RecoverSSM, index share)
    and the pipeline split."""
    rt = RUNTIME["arc3"]
    k = arm["mtp"]
    env = dict(rt["env"], ARC_ONLINE_FP8="1", ARC_EXPERT_PRUNE=find("/kaggle/input/**/prune64.json"),
               VLLM_LOG_STATS_INTERVAL=str(STATS_INTERVAL),
               VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1" if k else "0")   # (as v13 / as the submission)
    if k:
        env.update(VLLM_QWEN4_EXP_DRAFT_VOCAB=find("/kaggle/input/**/draft_vocab_32k.json"),
                   VLLM_ARC3_GDN_RECOVERSSM="1")
    if arm.get("split"):
        env["VLLM_PP_LAYER_PARTITION"] = arm["split"]
    cmd = [model_dir, "--served-model-name", NAME, "--host", "127.0.0.1", "--port", str(PORT),
           "--load-format", "safetensors", "--dtype", "bfloat16",
           "--tensor-parallel-size", "2", "--pipeline-parallel-size", "2", "--distributed-executor-backend", "mp",
           "--gpu-memory-utilization", "0.96", "--max-model-len", str(MAX_LEN),
           "--max-num-seqs", str(MAX_SEQS), "--enable-chunked-prefill", "--enable-prefix-caching",
           "--mm-processor-kwargs", json.dumps({"max_pixels": 1048576}),
           "--limit-mm-per-prompt", json.dumps({"image": 64, "video": 0}),
           "--kv-cache-dtype", KV_DTYPE, "--async-scheduling", "--no-enable-log-requests",
           "--enable-prompt-tokens-details",
           "--enable-expert-parallel", "--moe-backend", "marlin", "--max-num-batched-tokens", "2048",
           "--max-cudagraph-capture-size", str(-(-MAX_SEQS * (1 + k) // 8) * 8),
           "--cpu-offload-params", "embed_tokens",
           "--mamba-ssm-cache-dtype", "bfloat16",
           "--prefix-cache-retention-interval", "0",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
           "--reasoning-parser", "qwen3", "--generation-config", "vllm",
           "--engram-config", json.dumps({"cpu_offload": True}),
           "--attention-config", json.dumps({"indexer_kv_dtype": "fp8"}),
           "--default-chat-template-kwargs", json.dumps({"preserve_thinking": True, "reasoning_effort": "xhigh"})]
    template = os.path.join(model_dir, "chat_template.jinja")
    if os.path.exists(template):
        cmd += ["--chat-template", template]
    if k:
        spec = {"method": "mtp", "num_speculative_tokens": k, "use_local_argmax_reduction": True}
        if arm.get("index_share"):
            spec["index_share_for_mtp_iteration"] = True
        cmd += ["--speculative-config", json.dumps(spec)]
    logf = os.path.join(WORK, f"vllm_{name}.log")
    t = time.time()
    shown_env = {key: env[key] for key in sorted(env) if key.startswith(("VLLM_", "ARC_"))}
    log(f"[{name}] serve: {' '.join(cmd)}; env {shown_env}")
    proc = subprocess.Popen(rt["python"] + cmd, stdout=open(logf, "w"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    threading.Thread(target=shard_window, args=(model_dir, logf), daemon=True).start()
    for _ in range(270):                     # 45 min
        time.sleep(10)
        if proc.poll() is not None:
            log(f"[{name}] server EXITED during boot (rc={proc.returncode})")
            print(tail(logf, 60), flush=True)
            return None, logf, time.time() - t, cmd, shown_env
        if NAME in (sh(f"curl -s -m 5 http://127.0.0.1:{PORT}/v1/models").stdout or ""):
            return proc, logf, time.time() - t, cmd, shown_env
    log(f"[{name}] boot TIMEOUT")
    print(tail(logf, 40), flush=True)
    stop(proc)
    return None, logf, time.time() - t, cmd, shown_env


def find_model(key):
    """The attached checkpoint MODELS[key] names: a config.json next to its safetensors, under a mount
    point containing that name (the one with the most shards)."""
    best = None
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(cfg)
        if MODELS[key] not in d.lower():
            continue
        try:
            arch = json.load(open(cfg)).get("architectures") or []
        except Exception:  # noqa: BLE001
            continue
        n = len(glob.glob(os.path.join(d, "*.safetensors")))
        if arch and n and (best is None or n > best[1]):
            best = (d, n)
    return best[0] if best else None


def run_arm(arms, arm, model_dir):
    name, k = arm["name"], arm["mtp"]
    a = arms.setdefault(name, {})
    a["config"] = dict(arm)
    summary["stages"]["arms"] = arms
    proc = logf = dmp = None
    t_arm = time.time()
    try:
        dmp, dmf = dmon_start(name)
        proc, logf, boot_s, a["cmd"], a["env"] = serve(name, arm, model_dir)
        a.update({"boot_s": round(boot_s), **pool_info(logf), "shard_window": WINDOW_STATS[-1:],
                  "gpu_mem": sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")
                  .stdout.split("\n")[:4], "host_mem": sh("free -g | head -2").stdout})
        if proc is None:
            a.update({"boot": "FAILED", "healthy": False, "log_tail": tail(logf, 60)})
            return
        log(f"[{name}] up in {boot_s:.0f}s; pool {a['kv_tokens']} tokens ({a['kv_tokens_all']}); load "
            f"{a['model_load_gib']}; kv {a['avail_kv_gib']} GiB; block {a['attn_block']}; {a['pruned_log']}")
        save()
        rec = phase(name, a, "code16", logf, dmf, k, [CODE_PROMPT] * 16, DECODE_TOKENS, False)   # = v13's burst
        a["faults"] = faults(logf)
        a["healthy"] = bool(proc.poll() is None and rec["client"]["ok"] == 16 and a["faults"] == 0)
        log(f"[{name}] gate: healthy {a['healthy']} (faults {a['faults']})")
        if not a["healthy"]:
            a["log_tail"] = tail(logf, 60)
            return
        phase(name, a, "arc16", logf, dmf, k, arc_prompts(16), DECODE_TOKENS, True)
        for n, _ in WIDE:
            if n <= MAX_SEQS:
                phase(name, a, f"code{n}", logf, dmf, k, [CODE_PROMPT] * n, DECODE_TOKENS, False)
        ladder(name, a, proc, logf, dmf, k)
    except Exception as e:  # noqa: BLE001
        a["error"] = repr(e)[:400]
        log(f"[{name}] ERROR {e!r}")
    finally:
        if logf and os.path.exists(logf):
            a.update({"faults_end": faults(logf), "oom_warnings": oom_warnings(logf),
                      "alive_end": proc is not None and proc.poll() is None})
        a.update({"host_mem_serving": sh("free -g | sed -n 2p").stdout.strip(), "arm_s": round(time.time() - t_arm)})
        save()
        stop(proc)
        if dmp is not None:
            try:
                os.killpg(dmp.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass


def long_score(a):
    """Mean clean decode tok/s at 40k and 60k (16 streams)."""
    v = [(((a.get("phases") or {}).get(t) or {}).get("server") or {}).get("gen_tok_s") for t in ("ctx40k", "ctx60k")]
    v = [x for x in v if x]
    return sum(v) / len(v) if v else None


def pick_split(arms):
    """The split arm's config, or why it is skipped: the faster healthy MTP arm at long context, 2 layers moved
    off the stage whose GPUs were busier (SM %) in its longest decode phase."""
    cands = [(long_score(a), n, a) for n, a in arms.items()
             if (a.get("config") or {}).get("mtp") and a.get("healthy") and long_score(a)]
    if not cands:
        return "no healthy MTP arm with long-context results"
    _, n, a = max(cands)
    tag = "ctx60k" if (a["phases"].get("ctx60k") or {}).get("stage_sm") else "ctx40k"
    st = a["phases"][tag].get("stage_sm") or {}
    s1, s2 = st.get("stage1"), st.get("stage2")
    if s1 is None or s2 is None:
        return f"no dmon data for {n} {tag}"
    l1, l2 = map(int, a["config"]["split"].split(","))
    if s2 - s1 >= SPLIT_GAP:
        split = f"{l1 + 2},{l2 - 2}"
    elif s1 - s2 >= SPLIT_GAP:
        split = f"{l1 - 2},{l2 + 2}"
    else:
        return f"stages balanced in {n} {tag}: SM busy {s1}% vs {s2}%"
    return {"mtp": a["config"]["mtp"], "index_share": a["config"].get("index_share"), "split": split,
            "from_arm": n, "from_stage_sm": st}


def report(arms):
    for name, a in arms.items():
        if a.get("skipped"):
            log(f"RESULT {name}: skipped ({a['skipped']})")
            continue
        log(f"RESULT {name}: pool {a.get('kv_tokens')} boot {a.get('boot_s')}s load {a.get('model_load_gib')} "
            f"healthy {a.get('healthy')} faults {a.get('faults_end')} OOM warnings {a.get('oom_warnings')} "
            f"{a.get('error') or a.get('boot') or ''}")
        for tag, p in (a.get("phases") or {}).items():
            if tag.endswith("_prefill"):
                c = p["client"]
                log(f"   {tag:16s} ctx {p.get('context')}: new {c['prompt_tokens'] - c['cached_tokens']} tokens in "
                    f"{c['wall_s']}s (server {p['server'].get('prompt_tok_s_mean')} tok/s)")
                continue
            if p.get("skipped"):
                log(f"   {tag:16s} skipped: {p['skipped']}")
                continue
            s, c = p["server"], p["client"]
            log(f"   {tag:16s} n {c['n']} ctx {p.get('context', '-')}: clean {s.get('gen_tok_s')} tok/s "
                f"({s.get('per_stream_tok_s')}/stream, {s.get('clean_n')} int) accept {s.get('accept_len')} cycle "
                f"{s.get('cycle_ms')} ms SM {p.get('stage_sm')} KV {s.get('kv_max')}% | client {c['agg_tok_s']} "
                f"cached {c['cached_tokens']}/{c['prompt_tokens']}")


def main():
    if os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None:
        # never a submission: write a valid dummy and stop
        test = glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True)[0]
        ch = json.load(open(test))
        json.dump({t: [{"attempt_1": p["input"], "attempt_2": p["input"]} for p in v["test"]]
                   for t, v in ch.items()}, open(os.path.join(WORK, "submission.json"), "w"))
        return
    summary["box"] = {"gpus": sh("nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,"
                                 "clocks.max.sm --format=csv,noheader").stdout,
                      "mem": sh("free -g | head -2").stdout, "cpus": os.cpu_count(),
                      "disk_tmp": sh("df -h /tmp | tail -1").stdout.strip(), "tz": time.strftime("%Z")}
    model_dir = find_model("reap")
    summary["models"] = {"reap": {"dir": model_dir, "size": sh(f"du -sh {model_dir}").stdout.strip() if model_dir else None}}
    log(f"models {summary['models']}; box {summary['box']}")
    if not model_dir:
        raise RuntimeError("REAP-448 checkpoint not attached")
    RUNTIME["arc3"] = install_arc3()
    summary["stages"]["install_arc3"] = {"version": RUNTIME["arc3"]["version"], "s": round(time.time() - T0)}
    save()
    arms, no_index_share = {}, False
    for arm in ARMS:
        arm = dict(arm)
        if arm["mtp"] == "best":
            pick = pick_split(arms)
            if isinstance(pick, str):
                arms[arm["name"]] = {"skipped": pick}
                log(f"[{arm['name']}] skipped: {pick}")
                save()
                continue
            arm.update(pick)
            log(f"[{arm['name']}] {pick}")
        if no_index_share and arm.get("index_share"):
            arm.update(index_share=False, name=arm["name"] + "_nois")
        run_arm(arms, arm, model_dir)
        if arm.get("retry") and arm.get("index_share") and not arms[arm["name"]].get("healthy"):
            log(f"[{arm['name']}] not healthy with index share: rerun without it")
            run_arm(arms, dict(arm, index_share=False, name=arm["name"] + "_nois", retry=False), model_dir)
            no_index_share = bool(arms[arm["name"] + "_nois"].get("healthy"))
    summary["shard_windows"] = WINDOW_STATS
    save()
    report(arms)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        summary["fatal"] = repr(e)[:500]
        save()
        log(f"FATAL {e!r}")
    log("PROBE_DONE")
