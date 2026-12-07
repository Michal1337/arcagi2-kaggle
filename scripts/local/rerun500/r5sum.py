"""r5sum.py [JOB...]: the 500k reruns against their source runs - per source: the capped tasks' score at 200k and at
500k, how many still hit 500k, their mean tokens, and the run's score with the reruns in place of its capped tasks
(sources whose harness has not written shard_0.json yet are skipped). No JOB: every job in ~/arc3/rerun500/runs."""
import json, os, sys

D = os.path.expanduser("~/arc3/rerun500")


def score(v):
    return v.get("solved", 0) / max(1, v.get("total", 1))


jobs = sys.argv[1:] or sorted(os.listdir(f"{D}/runs"))
print(f"{'source':22s} {'job':10s} capped  @200k  @500k  still  tok@500k   run@200k  run@500k")
for job in jobs:
    for src in sorted(os.listdir(f"{D}/runs/{job}")):
        f = f"{D}/runs/{job}/{src}/shard_0.json"
        if not os.path.exists(f):
            continue
        ids, t = json.load(open(f"{D}/ids/{src}.json")), json.load(open(f))["tasks"]
        a = sum(o["score"] for o in ids["orig"].values())
        b = sum(score(v) for v in t.values())
        still = sum(v.get("end_reason") == "budget_tokens" for v in t.values())
        tok = sum(v.get("tokens_used", 0) for v in t.values()) / max(1, len(t))
        print(f"{src:22s} {job:10s} {len(t):4d}  {a:6.2f} {b:6.2f}  {still:4d}  {tok/1e3:7.0f}k   {ids['score']:7.2f}  "
              f"{ids['score'] - a + b:7.2f}")
