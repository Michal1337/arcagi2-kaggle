"""kvdump.py > F.json: this host's finished eval runs and finished 500k rerun jobs - the KV pool (tokens), the start
line's conc / ctx / max_len, vllm.log's 10 s stats windows [minutes into the run, prompt tok/s, generation tok/s,
running, waiting, KV use %], preemption lines, and the generated tokens per session (traces tokens_used)."""
import glob
import json
import os
import re

R = os.path.expanduser("~/arc3/arcagi_runs/runs")
J = os.path.expanduser("~/arc3/rerun500/runs")
LINE = re.compile(r"\d\d-\d\d (\d\d):(\d\d):(\d\d) \[loggers\.py:\d+\] Engine 000: Avg prompt throughput: ([\d.]+) "
                  r"tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, "
                  r"GPU KV cache usage: ([\d.]+)%")


def toks(globpat):
    out = []
    for f in glob.glob(globpat):
        try:
            out.append(json.load(open(f)).get("tokens_used") or 0)
        except (OSError, ValueError):
            pass
    return out


def one(d, st, tok):
    log = open(f"{d}/vllm.log", errors="replace").read()
    size = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    g = lambda k: (re.search(rf"\b{k}=(\S+)", st) or [None, None])[1]   # noqa: E731
    win, t0, prev, day = [], None, None, 0
    for h, m, s, pt, gt, run, wait, use in LINE.findall(log):
        sec = int(h) * 3600 + int(m) * 60 + int(s)
        if prev is not None and sec < prev:
            day += 86400
        prev = sec
        sec += day
        t0 = sec if t0 is None else t0
        win.append([round((sec - t0) / 60, 2), float(pt), float(gt), int(run), int(wait), float(use)])
    return dict(pool=int(size.group(1).replace(",", "")) if size else 0, conc=int(g("conc") or 0),
                ctx=int(g("ctx") or 0), max_len=int(g("max_len") or 0), arm=g("arm"), prune=g("prune"), kv=g("kv"),
                submits=g("submits"), win=win, preempt=len(re.findall(r"preempt", log, re.I)), tok=tok)


out = {}
for d in sorted(glob.glob(f"{R}/clean_*")):
    n = os.path.basename(d)
    st = open(f"{d}/status").read() if os.path.exists(f"{d}/status") else ""
    tok = toks(f"{d}/traces/*.json")
    if not os.path.exists(f"{d}/vllm.log") or not (re.search(rf"^{n}\s.*final", st, re.M) or len(tok) >= 115):
        continue
    out[n] = one(d, st, tok)
for d in sorted(glob.glob(f"{J}/r5_*")):
    st = open(f"{d}/status").read() if os.path.exists(f"{d}/status") else ""
    if not re.search(r"^DONE", st, re.M):
        continue
    out[os.path.basename(d)] = one(d, st, toks(f"{d}/clean_*/traces/*.json"))
print(json.dumps(out))
