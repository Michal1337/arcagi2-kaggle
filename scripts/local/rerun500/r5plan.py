"""r5plan.py F.json ... (r5dump.py output): the Kaggle plan question on the uncapped runs (each run's 200k-capped
tasks replaced by their 500k reruns) - A = single-submit pass 1 + single-submit repeats, B = 2-submit pass 1 +
single-submit repeats (the runner with --submits 2), C = 2-submit pass 1 + 2-submit repeats (all four answers) -
under a per-session token cap (on both passes, or pass 1 / the repeats only: section 3), and what happens to a task
whose session hit the cap: no repeat (the runner), its repeat first, or last. Matched configs: pass 1 and repeats from the same model config's runs (A: X, Y
single; B: X 2-submit, Y single; C: X, Y 2-submit), every pair. Budget = Kaggle 13.85M tokens per 120 tasks / (1 +
harder); repeats in TAIL_ORDER (by the first session's tokens; a capped one counts the cap), skipped when they do not
fit; merge as the runner: [X1, Y1, X2] (C: [X1, Y1, X2, Y2]). "500k" = the reruns' own cap (= no cap here)."""
import itertools
import json
import os
import statistics
import sys

SOL = json.load(open(os.path.expanduser("~/arc3/arcagi/data/raw/arc-agi_evaluation_solutions.json")))
runs, r5 = {}, {}
for f in sys.argv[1:]:
    d = json.load(open(f))
    runs |= d["runs"]
    r5 |= d["r5"]
CAPPED, DONE, KAGGLE = "budget_tokens", ("solved_submit", "model_stopped"), 13.85e6
GROUPS = {"unpruned INT": (["clean_q_a", "clean_q_b", "clean_q_c"], ["clean_q2s_p1", "clean_q2s_p2", "clean_q2s_p3"]),
          "s3": (["clean_s3_p1", "clean_s3_p2", "clean_s3_p3"], ["clean_q2s3_p1", "clean_q2s3_p2", "clean_q2s3_p3"]),
          "NVFP4": (["clean_qnv4_p1", "clean_qnv4_p2", "clean_qnv4_p3"],
                    ["clean_q2snv_p1", "clean_q2snv_p2", "clean_q2snv_p3"])}
TAIL_ORDER = ((50_000, 250_000), (0, 25_000), (25_000, 50_000), (250_000, float("inf")))
HARDER = (0, 20, 40)


def score(t, picks):
    s = 0
    for i, want in enumerate(SOL[t]):
        seen = []
        for a in picks[i] if i < len(picks) else []:
            if a is not None and a not in seen:
                seen.append(a)
        s += want in seen[:2]
    return s / len(SOL[t])


def slot(att, i, k):
    return att[i][k] if att and i < len(att) else None


def sess(run, t, unc):
    o = runs[run][t]
    if unc and o["end"] == CAPPED and t in r5.get(run, {}):
        return dict(r5[run][t], fb=o["att"])
    return dict(o, fb=None)


def at_cap(s, cap):
    """pass 1 under a cap: (cost, attempts, finished on its own)"""
    if cap is None or s["tok"] <= cap:
        return s["tok"], s["att"], s["end"] in DONE
    n = len(s["att"])
    if s["acc1"] and s["cut1"] <= cap:
        return cap, [[slot(s["att"], i, 0), slot(s["fb"], i, 1)] for i in range(n)], False
    return cap, s["fb"] or [[None, None]] * n, False


def repeat(s, cap, two):
    """a repeat session: (cost, its accepted answers per output [slot 1, slot 2] or None)"""
    n = len(s["att"])
    if not two:
        if s["acc1"] and (cap is None or s["cut1"] <= cap):
            return s["cut1"], [[slot(s["att"], i, 0), None] for i in range(n)]
        return (s["tok"] if cap is None else min(s["tok"], cap)), None
    cost = s["tok"] if cap is None else min(s["tok"], cap)
    a1 = s["acc1"] and (cap is None or s["cut1"] <= cap)
    a2 = s["two"] and (cap is None or s["tok"] <= cap)
    if not a1:
        return cost, None
    return cost, [[slot(s["att"], i, 0), slot(s["att"], i, 1) if a2 else None] for i in range(n)]


def tband(tok):
    return next(k for k, (lo, hi) in enumerate(TAIL_ORDER) if lo <= tok < hi)


def pair(x, y, tasks, budget, cap, atcap, two_rep, unc, scope="both"):
    p1 = {t: at_cap(sess(x, t, unc), None if scope == "repeats" else cap) for t in tasks}
    left = budget - sum(c for c, _, _ in p1.values()) if budget else 1e18
    key = lambda t: (tband(p1[t][0]), -p1[t][0])   # noqa: E731
    fin = sorted((t for t in tasks if p1[t][2]), key=key)
    hit = sorted((t for t in tasks if not p1[t][2]), key=key)
    order = {"no repeat": fin, "repeat first": hit + fin, "repeat last": fin + hit,
             "repeat in band": sorted(fin + hit, key=key)}[atcap]
    final = {t: p1[t][1] for t in tasks}
    used = 0
    for t in order:
        c, ans = repeat(sess(y, t, unc), None if scope == "pass1" else cap, two_rep)
        if c > left:
            continue
        left -= c
        used += c
        if ans is not None:
            final[t] = [[slot(p1[t][1], i, 0), ans[i][0] if i < len(ans) else None, slot(p1[t][1], i, 1),
                         ans[i][1] if i < len(ans) else None] for i in range(len(SOL[t]))]
    return sum(score(t, final[t]) for t in tasks), sum(c for c, _, _ in p1.values()), used


def plan(name, g, budget, cap, atcap, unc, scope="both"):
    single, two = [n for n in GROUPS[g][0] if n in runs], [n for n in GROUPS[g][1] if n in runs]
    tasks = sorted(set.intersection(*(set(runs[n]) for n in single + two)))
    xs, ys, two_rep = {"A": (single, single, False), "B": (two, single, False), "C": (two, two, True)}[name]
    res = [pair(x, y, tasks, budget, cap, atcap, two_rep, unc, scope) for x in xs for y in ys if x != y]
    return statistics.mean(r[0] for r in res), statistics.mean(r[1] for r in res), statistics.mean(r[2] for r in res)


def has_unc(g):
    return all(n in r5 or not any(o["end"] == CAPPED for o in runs[n].values()) for n in GROUPS[g][0] + GROUPS[g][1]
               if n in runs)


UNC = [g for g in GROUPS if has_unc(g)]
print(f"uncapped groups (reruns done): {UNC}; 200k-only: {[g for g in GROUPS if g not in UNC]}")
budgets = [KAGGLE / (1 + p / 100) for p in HARDER] + [None]
blab = " | ".join(f"+{p}% ({KAGGLE / (1 + p / 100) / 1e6:.1f}M)" for p in HARDER) + " | no budget"

print("\n1. plans per config, runner as now (no repeat at a cap): pass 1 cost, then the score per budget")
for unc, caps in ((True, (None, 300e3)), (False, (None,))):
    for g in (UNC if unc else GROUPS):
        for cap in caps:
            for p in "ABC":
                cells = [plan(p, g, b, cap, "no repeat", unc) for b in budgets]
                lab = f"{g} {'uncapped' if unc else '@200k'}, cap {'500k' if cap is None else f'{cap / 1e3:.0f}k'}"
                print(f"  {lab:34s} {p}: pass 1 {cells[0][1] / 1e6:5.2f}M | " +
                      " | ".join(f"{s:7.2f}" for s, _, _ in cells))

print(f"\n2. cap x what happens at the cap, uncapped data, mean over {UNC}; per budget: {blab}")
for p in "BA":
    for cap in (None, 400e3, 300e3, 250e3, 200e3):
        for atcap in ("no repeat", "repeat first", "repeat last"):
            cells = [statistics.mean(plan(p, g, b, cap, atcap, True)[0] for g in UNC) for b in budgets]
            lab = f"{'500k' if cap is None else f'{cap / 1e3:.0f}k'}, {atcap}"
            print(f"  {p} {lab:24s} | " + " | ".join(f"{s:7.2f}" for s in cells))

print(f"\n3. where the cap applies (no repeat at the cap), mean over {UNC}; per budget: {blab}")
for p in "BA":
    for cap in (300e3, 250e3):
        for scope in ("both", "pass1", "repeats"):
            cells = [statistics.mean(plan(p, g, b, cap, "no repeat", True, scope)[0] for g in UNC) for b in budgets]
            print(f"  {p} {cap / 1e3:.0f}k {scope:8s} | " + " | ".join(f"{s:7.2f}" for s in cells))
    cells = [statistics.mean(plan(p, g, b, None, "no repeat", True)[0] for g in UNC) for b in budgets]
    print(f"  {p} none          | " + " | ".join(f"{s:7.2f}" for s in cells))
