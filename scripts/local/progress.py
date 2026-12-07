"""progress.py NAME [NAME ...]: eval.sh runs' progress and score (plain python3, no packages).

Score = the eval references' number: sum over tasks of solved / total test outputs (pass@2, either attempt exact),
out of the tasks run (120). Live from traces/<task>.json (written as each session ends) against the solutions;
shard_0.json's per-task numbers once the harness has finished. Also: tasks done, hours since start, the server's
status lines (up / KV / failures) from the run's status file."""
import glob
import json
import os
import sys
import time

AOUT = os.environ.get("AOUT", os.path.expanduser("~/arc3/arcagi_runs"))
ADATA = os.environ.get("ADATA", os.path.expanduser("~/arc3/arcagi/data/raw"))


def task_score(attempts, solutions):
    """(solved, total) for one task: an output counts when either attempt equals the solution grid."""
    solved = 0
    for i, sol in enumerate(solutions):
        tries = attempts[i] if i < len(attempts) and attempts[i] else []
        solved += any(a == sol for a in tries if a is not None)
    return solved, len(solutions)


def run_info(name, solutions):
    d = os.path.join(AOUT, "runs", name)
    st = open(os.path.join(d, "status")).read().splitlines() if os.path.exists(os.path.join(d, "status")) else []
    start = next((ln for ln in st if ln.startswith("start ")), "")
    hours = None
    if start:
        try:
            t0 = time.mktime(time.strptime(start.split()[2] + " " + start.split()[1], "%Y-%m-%d %H:%M:%S"))
            hours = (time.time() - t0) / 3600
        except (ValueError, IndexError):
            pass
    shard = os.path.join(d, "shard_0.json")
    if os.path.exists(shard):
        tasks = json.load(open(shard))["tasks"]
        per = {t: (v["solved"], v["total"]) for t, v in tasks.items()}
        final = True
    else:
        per = {}
        for f in glob.glob(os.path.join(d, "traces", "*.json")):
            try:
                tr = json.load(open(f))
            except (OSError, ValueError):
                continue  # (being written)
            tid = tr.get("task_id") or os.path.basename(f)[:-5]
            if tid in solutions:
                per[tid] = task_score(tr.get("attempts") or [], solutions[tid])
        final = False
    score = sum(s / t for s, t in per.values() if t)
    outputs = sum(t for _, t in per.values())
    solved = sum(s for s, _ in per.values())
    notes = [ln for ln in st if ln.split()[0] in ("up", "FAILED", "STOPPED", "DONE", "harness")
             or "FAILED" in ln or "throughput" in ln]
    return {"name": name, "done": len(per), "score": score, "pass2": solved / outputs if outputs else 0.0,
            "final": final, "hours": hours, "notes": notes}


def main():
    names = sys.argv[1:] or sorted(os.listdir(os.path.join(AOUT, "runs")))
    solutions = json.load(open(os.path.join(ADATA, "arc-agi_evaluation_solutions.json")))
    print(f"{'run':24s} {'tasks':>6s} {'score':>8s} {'pass@2':>7s} {'h':>5s}  state")
    for n in names:
        r = run_info(n, solutions)
        state = "final" if r["final"] else "live"
        h = f"{r['hours']:.1f}" if r["hours"] is not None else "-"
        print(f"{n:24s} {r['done']:6d} {r['score']:8.2f} {100 * r['pass2']:6.1f}% {h:>5s}  {state}")
        for ln in r["notes"][-4:]:
            print(f"{'':26s}{ln[:150]}")


if __name__ == "__main__":
    main()
