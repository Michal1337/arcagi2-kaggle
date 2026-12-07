# ======================================================================================================
# L4 PROBE (build_probe.py): the v27 submission as the rerun runs it, on 40 eval tasks for PROBE_SOLVE_S, sampled.
# Everything above is the shipped kernel; main() below is its main() with the edits build_probe.py lists.
# Every SAMPLE_S (PROBE lines): generated tok/s, prompt tokens computed, prefix hit share, MTP acceptance, preemptions,
# running / waiting / KV %, min free MiB per GPU, PyTorch's peak allocated MiB per worker (MEM_TRACE), the pins' and
# tails' counters, the tail-debug misses so far, host RAM (MemAvailable, the cgroup's usage / limit / anonymous part, the
# server's and the runner's private RSS). At the end (PROBE_RESULT lines + probe_summary.json): the window's
# totals, the misses by cause, the boot facts, the harness's session ends, the eval score of the 40 tasks.
# ======================================================================================================
PROBE_SOLVE_S = 2 * 3600
PROBE_EVERY = 3                    # (every Nth sorted eval id; 3 = 40 tasks)
PROBE_CACHE = False                # (build_probe.py --cache: save the caches, boot again on them)
PROBE_ENV = {"ARC_MEM_TRACE_S": "30", "ARC_DECODE_TAIL_DEBUG": "1"}
SAMPLE_S = 60
SUMMARY = {"timeline": []}
GPU_FREE = []                      # (t, [free MiB per GPU])
PROBE = {}
STAT = re.compile(r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs")
STAT_FULL = re.compile(r"Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
MEMT = re.compile(r"MEM_TRACE rank=(\d+) reserved_mb=(\d+) max_reserved_mb=(\d+) allocated_mb=(\d+) max_allocated_mb=(\d+)")
MEMR = re.compile(r"MEM_TRACE rank=(\d+) [^\n]*?retries=(\d+) ooms=(\d+)")   # (PyTorch's num_alloc_retries / num_ooms)
FIRST_MAX = 20000                  # (a task's opening prompt: 8.2k-14.6k in the 2h probe; its key-changed trims 28k+)
JPIN = re.compile(r"ARC junction pin (\d+): state at (\d+), attention at (\d+) \((\d+) pins held\)")
TAILS = re.compile(r"ARC decode tail: (\d+) reply-tail checkpoints registered")
TDBG = re.compile(r"ARC tail debug: prompt (\d+) hit (\d+) images (\d+) \| (.*?) \| longest entry per group")
EMPTY = re.compile(r"EMPTY_CACHE after warm-up: device free (\d+) -> (\d+) MiB")
CRASH = re.compile(r"illegal memory access|EngineDeadError|died unexpectedly|EngineCore encountered a fatal error"
                   r"|CUDA out of memory|OutOfMemoryError")
END = re.compile(r"^\[(\w+)\] [0-9a-f]{8}: end=(\w+)", re.M)


def save_summary():
    try:
        with open(os.path.join(WORK, "probe_summary.json"), "w") as f:
            json.dump(SUMMARY, f, indent=1)
    except Exception as e:  # noqa: BLE001
        log(f"probe summary not saved: {e!r}")


def free_now():
    p = sh("nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits", timeout=30)
    try:
        return [int(x) for x in p.stdout.split()]
    except ValueError:
        return []


def _group_anon_gib(pid):
    """Private (anonymous) resident memory of the process group led by pid, GiB -- pinned host buffers count, shared
    memory is not summed once per process."""
    if pid is None:
        return None
    try:
        pgid, kb = os.getpgid(pid), 0
    except OSError:
        return None
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.getpgid(int(d)) == pgid:
                    with open(f"/proc/{d}/status") as f:
                        kb += next((int(ln.split()[1]) for ln in f if ln.startswith("RssAnon:")), 0)
            except OSError:
                continue
    return round(kb / 2 ** 20, 1)


def host_mem(srv=None):
    """Host RAM (user 2026-10-31: "watch out for ram, are we close to limit"), GiB: MemAvailable, the container cgroup's
    usage / limit and its anonymous part (what cannot be dropped like page cache), the server's and the runner's (with
    its sandboxes) process groups."""
    G, out = 2 ** 30, {}
    try:
        mi = dict(ln.split(":", 1) for ln in open("/proc/meminfo"))
        out["avail"] = round(int(mi["MemAvailable"].split()[0]) * 1024 / G, 1)
    except (OSError, KeyError, ValueError):
        pass
    for cur, lim, stat, anon in (("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max",
                                  "/sys/fs/cgroup/memory.stat", "anon"),
                                 ("/sys/fs/cgroup/memory/memory.usage_in_bytes",
                                  "/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.stat",
                                  "total_rss")):
        try:
            out["cg"] = round(int(open(cur).read()) / G, 1)
            v = open(lim).read().strip()
            out["cg_max"] = None if v == "max" or int(v) > 2 ** 50 else round(int(v) / G, 1)
            st = dict(ln.split() for ln in open(stat) if len(ln.split()) == 2)
            out["cg_anon"] = round(int(st[anon]) / G, 1)
            break
        except (OSError, KeyError, ValueError):
            continue
    if srv is not None:
        out["server"] = _group_anon_gib(getattr(srv.get("proc"), "pid", None))
        out["runner"] = _group_anon_gib(getattr(PROBE.get("child"), "pid", None))
    return out


def gpu_sampler(period=15):
    while True:
        f = free_now()
        if f:
            GPU_FREE.append((round(time.time() - T0), f))
        time.sleep(period)


def probe_tasks():
    """Every PROBE_EVERY-th eval task (sorted ids) -> WORK/challenges_probe.json; the GPU sampler starts."""
    threading.Thread(target=gpu_sampler, daemon=True).start()
    ev = glob.glob("/kaggle/input/**/arc-agi_evaluation_challenges.json", recursive=True)[0]
    allc = json.load(open(ev))
    challenges = {t: allc[t] for t in sorted(allc)[::PROBE_EVERY]}
    path = os.path.join(WORK, "challenges_probe.json")
    json.dump(challenges, open(path, "w"))
    SUMMARY.update(tasks=sorted(challenges), solve_s=PROBE_SOLVE_S, sample_s=SAMPLE_S, probe_env=PROBE_ENV)
    log(f"PROBE: {len(challenges)} of {len(allc)} eval tasks (every {PROBE_EVERY} of the sorted ids), solving window "
        f"{PROBE_SOLVE_S / 3600:.1f} h, sample {SAMPLE_S} s, diagnostic env {PROBE_ENV}")
    return path, challenges


def metrics():
    """The server's counters (summed over label sets) and gauges + a timestamp; {} if /metrics fails."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30) as r:
            text = r.read().decode()
    except Exception:  # noqa: BLE001
        return {}
    out = {"t": time.time()}
    for key in ("prefix_cache_hits", "prefix_cache_queries", "prompt_tokens", "generation_tokens", "num_preemptions",
                "spec_decode_num_accepted_tokens", "spec_decode_num_drafts", "num_requests_running",
                "num_requests_waiting", "kv_cache_usage_perc", "gpu_cache_usage_perc"):
        out[key] = sum(float(v) for v in re.findall(r"^vllm:" + key + r"(?:_total)?(?:\{[^}]*\})? ([0-9.e+-]+)$",
                                                    text, re.M))
    return out


def delta(a, b):
    if not a or not b:
        return {"metrics": "unavailable"}
    d = {k: b[k] - a.get(k, 0) for k in b}
    q, h = d["prefix_cache_queries"], d["prefix_cache_hits"]
    dr = d["spec_decode_num_drafts"]
    return {"s": round(d["t"]), "gen_tok_s": round(d["generation_tokens"] / max(1.0, d["t"]), 1),
            "gen_tokens": int(d["generation_tokens"]), "prompt_tokens": int(d["prompt_tokens"]),
            "prompt_computed": int(q - h), "hit_share": round(h / q, 3) if q else None,
            "accept": round(1 + d["spec_decode_num_accepted_tokens"] / dr, 2) if dr else None,
            "preemptions": int(d["num_preemptions"])}


def log_stats(text, conc):
    """crash_repro_eden.py's numbers from the server log."""
    pairs = [(float(g), int(r)) for g, r in STAT.findall(text)]
    full = [g for g, r in pairs if r >= conc][3:]          # every session running; the ramp's first 3 left out
    acc = [float(a) for a in re.findall(r"Mean acceptance length: ([\d.]+)", text)]
    kv = [float(x) for x in re.findall(r"GPU KV cache usage: ([\d.]+)%", text)]
    waiting = [int(w) for w in re.findall(r"Waiting: (\d+) reqs", text)]
    q = sorted(kv) or [0]
    return {"decode_mean_full": round(sum(full) / len(full), 1) if full else 0, "n_full": len(full),
            "intervals": len(pairs), "accept_log": round(sum(acc) / max(1, len(acc)), 2), "kv_peak": max(kv or [0]),
            "kv_p50": q[len(q) // 2], "kv_p90": q[int(0.9 * (len(q) - 1))],
            "waiting_intervals": f"{sum(w > 0 for w in waiting)}/{len(waiting)}"}


def mem_peaks(text):
    """{rank: (peak allocated MiB, peak reserved MiB)} from l4_memcap_patch's MEM_TRACE lines."""
    out = {}
    for r, _res, mres, _alloc, malloc in MEMT.findall(text):
        a, b = out.get(int(r), (0, 0))
        out[int(r)] = (max(a, int(malloc)), max(b, int(mres)))
    return out


def mem_retries(text):
    """{rank: (allocator retries, OOMs)} so far: the newest MEM_TRACE counters (cumulative in PyTorch)."""
    out = {}
    for r, retries, ooms in MEMR.findall(text):
        a, b = out.get(int(r), (0, 0))
        out[int(r)] = (max(a, int(retries)), max(b, int(ooms)))
    return out


def miss_cause(prompt, prev):
    """A tail-debug line's cause. The debug keys a task on the chain hash of its first 8,192 tokens, so (2h probe,
    2026-10-30): a tail repeat's first call finds the original session's old tail under the same key, and a trim of a
    session whose task message is short changes the key (no earlier tail). Hence:
      no earlier tail, prompt < FIRST_MAX  -> first_call;  >= FIRST_MAX -> trim_key_changed
      the task's last tail > 600 s old     -> other_session (a repeat's first call / a session of the same task)
      prompt < the last tail's position    -> trim (the history got shorter)
      prompt >= it, has it: False          -> history_mismatch (same history + the new message, a token differs:
                                              a re-tokenized reply without its prompt-tail fallback = whole context)
      has it: True, cached in groups []    -> tail_evicted;  has it: True, still cached -> tail_cached_not_hit"""
    if prev.startswith("no earlier tail"):
        return "first_call" if prompt < FIRST_MAX else "trim_key_changed"
    m = re.search(r"last tail at (\d+) \((\d+) s ago\), this prompt has it: (True|False), cached in groups (\[[^\]]*\])",
                  prev)
    if not m:
        return "other"
    at, ago, has, groups = int(m.group(1)), int(m.group(2)), m.group(3) == "True", m.group(4)
    if has:
        return "tail_evicted" if groups == "[]" else "tail_cached_not_hit"
    if ago > 600:
        return "other_session"
    return "trim" if prompt < at else "history_mismatch"


def cache_state(text):
    """The caching patches' own lines: junction pins created (+ where the first sat), reply tails registered, the
    tail-debug misses (hit < half of a > 8k prompt) by cause with their recomputed tokens, pins switched off."""
    pins = JPIN.findall(text)
    tails = TAILS.findall(text)
    causes = ("first_call", "trim", "trim_key_changed", "other_session", "history_mismatch", "tail_evicted",
              "tail_cached_not_hit", "other")
    miss = dict.fromkeys(causes, 0)
    tokens = dict.fromkeys(causes, 0)
    pin_at = int(pins[0][1]) if pins else None
    first_pin = 0
    dbg = TDBG.findall(text)
    for prompt, hit, _img, prev in dbg:
        cause = miss_cause(int(prompt), prev)
        miss[cause] += 1
        tokens[cause] += int(prompt) - int(hit)
        if cause == "first_call" and pin_at is not None and int(hit) >= pin_at:
            first_pin += 1
    return {"junction_pins": int(pins[-1][0]) if pins else 0, "pins_held": int(pins[-1][3]) if pins else 0,
            "system_pin_at": pin_at, "pins_off": "ARC junction pins OFF" in text or "ARC junction pins off" in text,
            "reply_tails": int(tails[-1]) if tails else 0, "debug_misses": len(dbg), "misses": miss,
            "miss_tokens": tokens, "first_call_hit_system_pin": first_pin,
            "miss_tokens_recomputed": sum(tokens.values()),
            "eagle_drop_off": "EAGLE trailing prefix-cache block dropping is disabled" in text,
            "ari8_uses": int((re.findall(r"ARC_AR_INT8_LARGE: all-reduce #(\d+)", text) or ["0"])[-1]),
            "ari8_unavailable": "ARC_AR_INT8_LARGE unavailable" in text}


def probe_boot(vlog):
    """The boot's facts from the server log (pool, prune, MTP experts, vision, empty_cache, all-reduce backends)."""
    text = open(vlog, errors="replace").read()
    b = {"log": os.path.basename(vlog), "boot_at_s": round(time.time() - T0),
         "pool": (re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text) or ["?"])[0],
         "weights_gib": re.findall(r"Model loading took ([\d.]+) GiB", text)[:4],
         "prune": (re.findall(r"EXPERT_PRUNE_PATCH: (\d+ of \d+)", text) or ["?"])[0],
         "mtp_experts": (re.findall(r"MTP draft: (\d+) routed experts", text) or ["?"])[0],
         "vision": sorted(set(re.findall(r"ARC_VISION_(?:WQ=\w+: \d+ vision linears|DROP: pipeline stage \d+)[^\n]*",
                                         text)))[-8:],
         "empty_cache_free_mib": [(int(a), int(c)) for a, c in EMPTY.findall(text)],
         "allreduce": sorted(set(re.findall(r"Using (\[[^\]]*\]) all-reduce backends \(in dispatch order\) for group "
                                            r"'([^']+)'", text))),
         "eagle_drop_off": "EAGLE trailing prefix-cache block dropping is disabled" in text,
         "free_after_boot_mib": free_now(), "host_gib": host_mem(),
         "weights_load_s": re.findall(r"Loading weights took ([\d.]+) seconds", text)[:1],
         "shard_window": WINDOW_STATS[-1:], "cache_files": cache_counts()}
    SUMMARY["boot"] = b
    log(f"PROBE boot: {json.dumps(b)}")
    save_summary()


def probe_sample(srv):
    """One timeline row every SAMPLE_S: /metrics deltas + the server log since the last row."""
    st = PROBE.setdefault("state", {"next": time.time() + SAMPLE_S, "last": PROBE.get("m0"), "log": None,
                                    "off": 0, "carry": "", "text": "", "crash": None})
    if time.time() < st["next"]:
        return
    if st["log"] != srv["log"]:               # (a restarted server writes a new log: none here -- no watchdog)
        st.update(log=srv["log"], off=0, carry="")
    try:
        with open(srv["log"], "rb") as f:
            f.seek(st["off"])
            data = f.read()
            st["off"] += len(data)
    except OSError:
        data = b""
    lines = (st["carry"] + data.decode("utf-8", "replace")).split("\n")
    st["carry"] = lines.pop()                 # (an unfinished last line waits for the next row)
    new = "\n".join(lines)
    st["text"] += "".join(ln + "\n" for ln in lines if "MEM_TRACE" in ln or "ARC " in ln or "ARC_AR_INT8" in ln)
    m = metrics()
    row = {"min": round((time.time() - PROBE["t0"]) / 60, 1), **delta(st["last"], m)}
    if m:
        row.update(running=int(m["num_requests_running"]), waiting=int(m["num_requests_waiting"]),
                   kv=round(100 * (m["kv_cache_usage_perc"] or m["gpu_cache_usage_perc"]), 1),
                   preempt_total=int(m["num_preemptions"] - (PROBE.get("m0") or {}).get("num_preemptions", 0)))
    stat = STAT_FULL.findall(new[-20000:])
    if stat:
        row["kv_log"] = float(stat[-1][2])
    recent = [f_ for t_, f_ in GPU_FREE if t_ >= time.time() - T0 - SAMPLE_S]
    if recent:
        row["min_free_mib"] = [min(f_[i] for f_ in recent) for i in range(len(recent[0]))]
    pk = mem_peaks(st["text"])
    if pk:
        row["peak_alloc_mib"] = [pk[r][0] for r in sorted(pk)]
    rt = mem_retries(st["text"])
    if rt:
        row["alloc_retries"] = [rt[r][0] for r in sorted(rt)]
        row["ooms"] = sum(rt[r][1] for r in rt)
    c = cache_state(st["text"])
    row.update(jpins=c["junction_pins"], tails=c["reply_tails"], misses=c["debug_misses"], host=host_mem(srv))
    if st["crash"] is None and (CRASH.search(new) or srv["proc"] is None or srv["proc"].poll() is not None):
        st["crash"] = row["min"]
        log(f"PROBE CRASH {row['min']} min into the window (server rc "
            f"{srv['proc'].poll() if srv['proc'] is not None else None}); the log's last lines:")
        print(tail(srv["log"], 40), flush=True)
    SUMMARY["timeline"].append(row)
    log("PROBE t+{} min: {}".format(row["min"], json.dumps({k: row.get(k) for k in (
        "gen_tok_s", "accept", "prompt_computed", "hit_share", "preemptions", "preempt_total", "running", "waiting",
        "kv", "min_free_mib", "peak_alloc_mib", "alloc_retries", "ooms", "jpins", "tails", "misses", "host")})))
    st.update(last=m or st["last"], next=st["next"] + SAMPLE_S)
    if len(SUMMARY["timeline"]) % 10 == 0:
        save_summary()


def probe_wait(child, timeout, srv):
    """child.wait(timeout), sampling the server every SAMPLE_S meanwhile."""
    PROBE.setdefault("t0", time.time())
    PROBE.setdefault("m0", metrics())
    PROBE["child"] = child                    # (host_mem: the runner's process group)
    end = time.time() + timeout
    while child.poll() is None:
        if time.time() >= end:
            raise subprocess.TimeoutExpired(child.args, timeout)
        time.sleep(5)
        probe_sample(srv)
    return child.returncode


def probe_score(challenges_path):
    """The LB metric on the probe's tasks: per task, the share of its test outputs either attempt matches; averaged."""
    sols = json.load(open(glob.glob("/kaggle/input/**/arc-agi_evaluation_solutions.json", recursive=True)[0]))
    tasks = json.load(open(challenges_path))
    sub = json.load(open(SUB_PATH))
    per = {}
    for t in tasks:
        got = sub.get(t) or []
        hits = [any(a.get(k) == s for k in ("attempt_1", "attempt_2")) for a, s in zip(got, sols[t])]
        per[t] = sum(hits) / len(sols[t])
    return {"score_pct": round(100 * sum(per.values()) / len(per), 2), "tasks_full": sum(v == 1 for v in per.values()),
            "tasks": len(per), "per_task": per}


def probe_cache(model_dir):
    """--cache (after the window, the server stopped): this run's compile / autotune caches -> WORK/fn-cache.tgz (the
    submission's restore_caches() input once this kernel's output is attached), then a second boot on exactly those
    caches in a fresh CACHE, as the submission starts: the files it still had to build during its boot and gate, and
    the gate's JIT events (Triton kernels compiled while serving). Never raises."""
    if not PROBE_CACHE:
        return
    try:
        t = time.time()
        counts = cache_counts()
        tgz = os.path.join(WORK, CACHE_TGZ[0])
        gz = "pigz" if shutil.which("pigz") else "gzip"
        p = sh(f"tar -I {gz} -cf {tgz} -C {os.path.dirname(CACHE)} {os.path.basename(CACHE)}")
        outside = sh("du -sh ~/.cache/* ~/.triton ~/.nv /tmp/*/ 2>/dev/null | sort -h | tail -12").stdout
        log(f"PROBE_CACHE saved {tgz}: rc={p.returncode}, {os.path.getsize(tgz) >> 20} MB, files {counts} "
            f"({time.time() - t:.0f}s); the largest dirs outside it:\n{outside}")
        shutil.rmtree(CACHE, ignore_errors=True)
        restore_caches(tgz)
        cache0 = cache_counts()
        first = os.path.join(WORK, "vllm_mtp3.log")
        if os.path.exists(first):                 # (serve() rewrites it: the window's log kept)
            os.replace(first, first.replace(".log", ".window.log"))
        t = time.time()
        proc, vlog = serve(model_dir, mtp=True)
        text = open(vlog, errors="replace").read() if os.path.exists(vlog) else ""
        jit = re.findall(r"JIT compilation during inference: (\w+)", text)
        res = {"boot_s": round(time.time() - t), "up": proc is not None, "tgz_mb": os.path.getsize(tgz) >> 20,
               "files": counts, "new_files": cache_new(cache0), "jit_events": len(jit), "jit_kernels": sorted(set(jit)),
               "window": WINDOW_STATS[-1:]}
        SUMMARY["cache_build"] = res
        save_summary()
        log(f"PROBE_CACHE rewarm: {json.dumps(res)}")
        stop(proc)
    except Exception as e:  # noqa: BLE001 - the probe's results are in already
        log(f"PROBE_CACHE failed: {e!r}")


def probe_report(srv):
    """The window's totals, the misses by cause, memory, the harness's session ends and the score; never raises."""
    try:
        m1 = metrics()
        text = open(srv["log"], errors="replace").read() if srv.get("log") and os.path.exists(srv["log"]) else ""
        win = {**delta(PROBE.get("m0"), m1), **log_stats(text, MAX_SEQS)}
        tl = SUMMARY["timeline"]
        late = [r["gen_tok_s"] for r in tl if r.get("min", 0) >= 5 and isinstance(r.get("gen_tok_s"), (int, float))]
        win["gen_tok_s_after5"] = round(sum(late) / len(late), 1) if late else None
        full = [r["gen_tok_s"] for r in tl if r.get("running", 0) >= MAX_SEQS and isinstance(r.get("gen_tok_s"), (int, float))]
        win["gen_tok_s_full_conc"] = round(sum(full) / len(full), 1) if full else None
        kvs = [r["kv"] for r in tl if isinstance(r.get("kv"), (int, float))]
        win["kv_peak_metrics"] = max(kvs) if kvs else None
        win["jit_events"] = len(re.findall(r"JIT compilation during inference", text))
        w0 = PROBE.get("t0", time.time())
        fr = [f_ for t_, f_ in GPU_FREE if t_ >= w0 - T0]
        pk = mem_peaks(text)
        rt = mem_retries(text)
        mem = {"min_free_mib_window": [min(f_[i] for f_ in fr) for i in range(len(fr[0]))] if fr else None,
               "peak_alloc_mib": {r: pk[r][0] for r in sorted(pk)}, "peak_reserved_mib": {r: pk[r][1] for r in sorted(pk)},
               "alloc_retries": {r: rt[r][0] for r in sorted(rt)}, "ooms": {r: rt[r][1] for r in sorted(rt)}}
        hs = [r["host"] for r in tl if isinstance(r.get("host"), dict)]
        mem["host_gib"] = {"min_avail": min((h["avail"] for h in hs if h.get("avail") is not None), default=None),
                           **{f"max_{k}": max((h[k] for h in hs if h.get(k) is not None), default=None)
                              for k in ("cg", "cg_anon", "server", "runner")},
                           "cg_max": next((h["cg_max"] for h in hs if h.get("cg_max")), None)}
        cache = cache_state(text)
        run = open(RUN_LOG, errors="replace").read() if os.path.exists(RUN_LOG) else ""
        ends = {}
        for label, reason in END.findall(run):
            ends[f"{label}:{reason}"] = ends.get(f"{label}:{reason}", 0) + 1
        harness = {"ends": ends, "done": (re.findall(r"^done: .*$", run, re.M) or [None])[-1],
                   "tail": (re.findall(r"^\[tail\] repeats started .*$", run, re.M) or [None])[-1],
                   "errors": len(re.findall(r"task-level error", run))}
        crash = (PROBE.get("state") or {}).get("crash")
        SUMMARY.update(window=win, memory=mem, cache=cache, harness=harness, crash_at_min=crash,
                       restarts=srv.get("restarts"))
        try:
            SUMMARY["score"] = probe_score(os.path.join(WORK, "challenges_probe.json"))
        except Exception as e:  # noqa: BLE001
            SUMMARY["score"] = {"error": repr(e)[:300]}
        save_summary()
        sc = SUMMARY["score"]
        log(f"PROBE_RESULT window: {win.get('gen_tok_s')} tok/s over {win.get('s')} s (after 5 min "
            f"{win.get('gen_tok_s_after5')}, all {MAX_SEQS} running {win.get('gen_tok_s_full_conc')}, log full-conc "
            f"decode {win.get('decode_mean_full')}), accept {win.get('accept')} (log {win.get('accept_log')}), "
            f"preemptions {win.get('preemptions')}, prefix hit share {win.get('hit_share')}, prompt computed "
            f"{win.get('prompt_computed')} of {win.get('prompt_tokens')}, generated {win.get('gen_tokens')}")
        log(f"PROBE_RESULT kv: peak {win.get('kv_peak')}% (metrics {win.get('kv_peak_metrics')}), p50 {win.get('kv_p50')}, "
            f"p90 {win.get('kv_p90')}, waiting intervals {win.get('waiting_intervals')}; pool "
            f"{(SUMMARY.get('boot') or {}).get('pool')}")
        log(f"PROBE_RESULT memory: min free MiB {mem['min_free_mib_window']}, peak allocated MiB "
            f"{mem['peak_alloc_mib']}, peak reserved MiB {mem['peak_reserved_mib']}, allocator retries "
            f"{mem['alloc_retries']}, OOMs {mem['ooms']}; host GiB {json.dumps(mem['host_gib'])}")
        log(f"PROBE_RESULT pins: {json.dumps(cache)}")
        log(f"PROBE_RESULT harness: {json.dumps(harness)}; crash {crash}; restarts {srv.get('restarts')}")
        log(f"PROBE_RESULT score: {sc.get('score_pct')}% on {sc.get('tasks')} eval tasks "
            f"({sc.get('tasks_full')} fully solved){' ' + sc['error'] if 'error' in sc else ''}")
    except Exception as e:  # noqa: BLE001 - the report never takes the run down
        import traceback
        traceback.print_exc()
        log(f"PROBE report failed: {e!r}")
        save_summary()
