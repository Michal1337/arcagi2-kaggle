"""r5dump.py > F.json: this host's finished runs (original traces) and finished 500k rerun jobs (rerun500, keyed by
source run) - per task: att [[slot 1, slot 2] per test output], acc1 (a first accepted submit), two (a second one),
end, tok, cut1 (estimated tokens up to the first accepted submit, from the share of the model's own text generated
before it - firstcut.py; = tok without one); per run: hours (the progress table's h) and concurrency."""
import glob
import json
import os
import re

R = os.path.expanduser("~/arc3/arcagi_runs/runs")
J = os.path.expanduser("~/arc3/rerun500/runs")
SOL = json.load(open(os.path.expanduser("~/arc3/arcagi/data/raw/arc-agi_evaluation_solutions.json")))


def text(m):
    s = len(m.get("reasoning_content") or "") + (len(m["content"]) if isinstance(m.get("content"), str) else 0)
    for tc in m.get("tool_calls") or []:
        s += len(str(tc.get("function", {}).get("arguments", "")))
    return s


def task_recs(tdir):
    out = {}
    for f in glob.glob(f"{tdir}/*.json"):
        try:
            tr = json.load(open(f))
        except (OSError, ValueError):
            continue
        t = tr.get("task_id") or os.path.basename(f)[:-5]
        if t not in SOL:
            continue
        msgs = tr["messages"]
        tools = [m["content"] for m in msgs if m.get("role") == "tool" and isinstance(m.get("content"), str)]
        k = next((i for i, m in enumerate(msgs) if m.get("role") == "tool" and isinstance(m.get("content"), str)
                  and "accepted as your FIRST submission" in m["content"]), None)
        tok = tr.get("tokens_used") or 0
        all_ = sum(text(m) for m in msgs if m.get("role") == "assistant")
        before = sum(text(m) for m in msgs[:k] if m.get("role") == "assistant") if k is not None else all_
        out[t] = dict(att=[list(a) + [None] * (2 - len(a)) if a else [None, None] for a in (tr.get("attempts") or [])],
                      acc1=k is not None or tr.get("end_reason") == "solved_submit",
                      two=any("second submission accepted" in x for x in tools),
                      end=tr.get("end_reason"), tok=tok,
                      cut1=round(tok * before / all_) if (k is not None and all_) else tok)
    return out


runs, r5, meta = {}, {}, {}
for d in sorted(glob.glob(f"{R}/clean_*")):
    n = os.path.basename(d)
    st = open(f"{d}/status").read() if os.path.exists(f"{d}/status") else ""
    fin = re.search(rf"^{n}\s+\d+\s+[\d.]+\s+[\d.]+%\s+([\d.]+)\s+final", st, re.M)
    recs = task_recs(f"{d}/traces")
    if not fin and len(recs) < 115:   # (clean_q_a / _b lost their status tail, 10-31: complete by their traces)
        continue
    runs[n] = recs
    conc = re.search(r"\bconc=(\d+)", st)
    meta[n] = dict(h=float(fin.group(1)) if fin else None, conc=int(conc.group(1)) if conc else None)
for d in sorted(glob.glob(f"{J}/r5_*")):
    if not os.path.exists(f"{d}/status") or not re.search(r"^DONE", open(f"{d}/status").read(), re.M):
        continue
    for s in sorted(glob.glob(f"{d}/clean_*")):
        r5[os.path.basename(s)] = task_recs(f"{s}/traces")
print(json.dumps(dict(runs=runs, r5=r5, meta=meta)))
