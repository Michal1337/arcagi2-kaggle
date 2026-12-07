"""r5ids.py: for every finished eval-120 run (status DONE, shard_0.json with 120 tasks), ~/arc3/rerun500/ids/RUN.json:
its start line (the config), its score, the tasks its 200k token budget ended (end_reason budget_tokens) and their
scores and tokens - what rerun500.sh reruns at 500k and r5sum.py compares against. Existing files are kept."""
import json, os, re

R = os.path.expanduser("~/arc3/arcagi_runs/runs")
I = os.path.expanduser("~/arc3/rerun500/ids")
os.makedirs(I, exist_ok=True)


def score(v):
    return v.get("solved", 0) / max(1, v.get("total", 1))


for run in sorted(os.listdir(R)):
    f, st, out = f"{R}/{run}/shard_0.json", f"{R}/{run}/status", f"{I}/{run}.json"
    if not run.startswith("clean_") or os.path.exists(out) or not (os.path.exists(f) and os.path.exists(st)):
        continue
    s = open(st).read()
    m = re.search(r"^start .*", s, re.M)
    if not m or "limit=all" not in m.group(0) or not re.search(r"^DONE", s, re.M):
        continue
    t = json.load(open(f))["tasks"]
    if len(t) != 120:
        continue
    cap = sorted(k for k, v in t.items() if v.get("end_reason") == "budget_tokens")
    json.dump({"start": m.group(0), "score": sum(map(score, t.values())), "capped": cap,
               "orig": {k: {"score": score(t[k]), "tokens": t[k].get("tokens_used")} for k in cap}},
              open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
