"""r5ana.py F.json ... (r5dump.py output of both hosts): what the 500k reruns say about
  1. configs and ensembles, at the 200k cap and uncapped (a run's 200k-capped tasks replaced by their 500k reruns);
  2. what a session still running at X tokens goes on to win (the per-session token cap question);
  3. the Kaggle runner's tail repeats (kaggle_session_run.py) on the uncapped runs: a cap and the band order.
Scoring: pass@2 per test output, the first two distinct answers of a pick list. Sims as strat.py sim5 (repeats skipped
when they do not fit the budget left, every ordered pair of a pool, Kaggle 13.85M tokens per 120 tasks / (1 + harder));
the runner's merge (attempt 2 = the repeat's accepted answer where it differs) = picks [X1, Y1, X2]; a repeat is
single submit: a 2-submit run's session stands in for it up to its first accepted submit (cut1)."""
import itertools
import json
import os
import statistics
import sys

SOL = json.load(open(os.path.expanduser("~/arc3/arcagi/data/raw/arc-agi_evaluation_solutions.json")))
runs, r5, meta = {}, {}, {}
for f in sys.argv[1:]:
    d = json.load(open(f))
    runs |= d["runs"]
    r5 |= d["r5"]
    meta |= d["meta"]
CAPPED, DONE = "budget_tokens", ("solved_submit", "model_stopped")
KAGGLE = 13.85e6
CONF = [
    ("64k (pin on + off)", ["clean_a", "clean_b", "clean_pinon_d", "clean_off_g1", "clean_off_g2", "clean_off_g3"]),
    ("64k trim 0.4", ["clean_trim04_p1", "clean_trim04_p2", "clean_trim04_p3"]),
    ("90k", ["clean_ctx90_p1", "clean_ctx90_p2", "clean_ctx90_p3"]),
    ("90k trim 0.4", ["clean_c90t04_p1", "clean_c90t04_p2", "clean_c90t04_p3"]),
    ("quant INT", ["clean_q_a", "clean_q_b", "clean_q_c"]),
    ("quant 90k", ["clean_q90_p1", "clean_q90_p2"]),
    ("quant NVFP4", ["clean_qnv4_p1", "clean_qnv4_p2", "clean_qnv4_p3"]),
    ("s1 chain", ["clean_s1_p1", "clean_s1_p2", "clean_s1_p3"]),
    ("s2 chain", ["clean_s2_p1", "clean_s2_p2", "clean_s2_p3"]),
    ("s3 chain", ["clean_s3_p1", "clean_s3_p2", "clean_s3_p3"]),
    ("2sub INT", ["clean_q2s_p1", "clean_q2s_p2", "clean_q2s_p3"]),
    ("2sub NVFP4", ["clean_q2snv_p1", "clean_q2snv_p2", "clean_q2snv_p3"]),
    ("2sub s1 ladder", ["clean_q2s1_p1", "clean_q2s1_p2", "clean_q2s1_p3"]),
    ("2sub s2 ladder", ["clean_q2c2_p1", "clean_q2c2_p2", "clean_q2c2_p3"]),
    ("2sub s3 ladder", ["clean_q2c3_p1", "clean_q2c3_p2", "clean_q2c3_p3"]),
    ("2sub s3 pushed", ["clean_q2s3_p1", "clean_q2s3_p2", "clean_q2s3_p3"]),
    ("2sub s3 singleton", ["clean_q2s3sg_p1", "clean_q2s3sg_p2", "clean_q2s3sg_p3"]),
]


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


def unc_ok(run):
    return run in r5 or not any(o["end"] == CAPPED for o in runs[run].values())


def sess(run, t, unc):
    """run's session on t; with unc, its 500k rerun where the original hit the 200k cap (fb = the original's
    attempts: the harness fallback when the rerun is cut short)"""
    o = runs[run][t]
    if unc and o["end"] == CAPPED and t in r5.get(run, {}):
        return dict(r5[run][t], fb=o["att"])
    return dict(o, fb=None)


def at_cap(s, cap):
    """the session under a per-session token cap: (cost, attempts, finished on its own)"""
    if cap is None or s["tok"] <= cap:
        return s["tok"], s["att"], s["end"] in DONE
    n = len(s["att"])
    if s["acc1"] and s["cut1"] <= cap:
        return cap, [[slot(s["att"], i, 0), None] for i in range(n)], False
    return cap, s["fb"] or [[None, None]] * n, False


def own(t, att):
    return score(t, [[slot(att, i, 0), slot(att, i, 1)] for i in range(len(SOL[t]))])


def common(names):
    return sorted(set.intersection(*(set(runs[n]) for n in names)))


# 1. configs and ensembles
print("1. configs: single runs and 2-run ensembles (every ordered pair; 1-submit [X1, Y1], 2-submit [X1, Y1, X2] = "
      "the runner's merge with no budget, and all four [X1, Y1, X2, Y2])")
print(f"{'config':20s} {'runs':>4s} {'h':>4s} | {'single @200k':>13s} {'uncapped':>9s} | {'ens @200k':>10s} {'uncapped':>9s}"
      f" | {'all4 @200k':>10s} {'uncapped':>9s}")
for label, names in CONF:
    names = [n for n in names if n in runs]
    if len(names) < 2:
        continue
    tasks = common(names)
    two = any(o["two"] for n in names for o in runs[n].values())
    ok = all(unc_ok(n) for n in names)
    cells = []
    for unc in (False, True):
        if unc and not ok:
            cells.append(("", "", ""))
            continue
        S = {n: {t: sess(n, t, unc) for t in tasks} for n in names}
        one = statistics.mean(sum(own(t, S[n][t]["att"]) for t in tasks) for n in names)
        e1, e4 = [], []
        for x, y in itertools.permutations(names, 2):
            X, Y = S[x], S[y]
            if two:
                e1.append(sum(score(t, [[slot(X[t]["att"], i, 0), slot(Y[t]["att"], i, 0), slot(X[t]["att"], i, 1)]
                                        for i in range(len(SOL[t]))]) for t in tasks))
                e4.append(sum(score(t, [[slot(X[t]["att"], i, 0), slot(Y[t]["att"], i, 0), slot(X[t]["att"], i, 1),
                                         slot(Y[t]["att"], i, 1)] for i in range(len(SOL[t]))]) for t in tasks))
            else:
                e1.append(sum(score(t, [[slot(X[t]["att"], i, 0), slot(Y[t]["att"], i, 0)] for i in range(len(SOL[t]))])
                              for t in tasks))
        cells.append((f"{one:.2f}", f"{statistics.mean(e1):.2f}", f"{statistics.mean(e4):.2f}" if e4 else ""))
    hs = [meta[n]["h"] for n in names if meta[n]["h"]]
    h = statistics.mean(hs) if hs else 0.0
    print(f"{label:20s} {len(names):4d} {h:4.1f} | {cells[0][0]:>13s} {cells[1][0]:>9s} | {cells[0][1]:>10s} {cells[1][1]:>9s}"
          f" | {cells[0][2]:>10s} {cells[1][2]:>9s}" + ("" if len(tasks) == 120 else f"  ({len(tasks)} tasks)"))

# 2. sessions past 200k (the reruns)
print("\n2. the 500k reruns: a session still running at X tokens - what it wins by its end (vs cut at X, the harness"
      " fallback = the original's), the tokens it spends past X")
src = [n for n in r5 if n in runs]
for grp, sel in (("1-submit", lambda n: not any(o["two"] for o in runs[n].values())),
                 ("2-submit", lambda n: any(o["two"] for o in runs[n].values()))):
    ss = [dict(r5[n][t], fb=runs[n][t]["att"], t=t) for n in src if sel(n) for t in r5[n] if t in runs[n]]
    nr = len([n for n in src if sel(n)])
    if not ss:
        continue
    b = {"<=200k": 0, "200-250k": 0, "250-300k": 0, "300-400k": 0, "400-500k": 0, "capped 500k": 0}
    for s in ss:
        k = ("capped 500k" if s["end"] == CAPPED else "<=200k" if s["tok"] <= 2e5 else "200-250k" if s["tok"] <= 2.5e5
             else "250-300k" if s["tok"] <= 3e5 else "300-400k" if s["tok"] <= 4e5 else "400-500k")
        b[k] += 1
    print(f"  {grp}: {nr} runs, {len(ss)} rerun sessions; ended at: " + ", ".join(f"{k} {v}" for k, v in b.items()))
    print(f"    {'still running at':>16s} {'sessions/run':>12s} {'points/run':>10s} {'tokens/run':>10s} {'points per 1M':>13s}")
    for X in (200e3, 250e3, 300e3, 350e3, 400e3):
        live = [s for s in ss if s["tok"] > X]
        gain = sum(own(s["t"], s["att"]) - own(s["t"], at_cap(s, X)[1]) for s in live)
        extra = sum(s["tok"] - X for s in live)
        print(f"    {X / 1e3:14.0f}k {len(live) / nr:12.2f} {gain / nr:10.2f} {extra / nr / 1e6:9.2f}M "
              f"{gain / extra * 1e6 if extra else 0:13.2f}")

# 3. tail repeats on the uncapped runs
TAIL_ORDER = ((50_000, 250_000), (0, 25_000), (25_000, 50_000), (250_000, float("inf")))
NEW_A = ((50_000, 250_000), (25_000, 50_000), (0, 25_000), (250_000, float("inf")))
NEW_B = ((50_000, 250_000), (25_000, 50_000), (250_000, float("inf")), (0, 25_000))
EDGES = (0, 25e3, 50e3, 75e3, 100e3, 150e3, 200e3, 250e3, 350e3, float("inf"))


def tband(tok, order=TAIL_ORDER):
    return next(k for k, (lo, hi) in enumerate(order) if lo <= tok < hi)


def fine(tok):
    return next(k for k in range(len(EDGES) - 1) if EDGES[k] <= tok < EDGES[k + 1])


def repeat(s, cap):
    """a single-submit repeat: (cost, its accepted answers or None)"""
    if s["acc1"] and (cap is None or s["cut1"] <= cap):
        return s["cut1"], [slot(s["att"], i, 0) for i in range(len(s["att"]))]
    return (s["tok"] if cap is None else min(s["tok"], cap)), None


def sim(pool, budget, cap, cap1, key, per_band=None, unc=True):
    res, used, cov = [], [], []
    tasks = common(pool)
    for x, y in itertools.permutations(pool, 2):
        p1 = {t: at_cap(sess(x, t, unc), cap if cap1 else None) for t in tasks}
        left = (budget - sum(c for c, _, _ in p1.values())) if budget else 1e18
        start = left
        cand = sorted((t for t in tasks if p1[t][2]), key=lambda t: key(p1[t][0]))
        merged, n = {}, 0
        for t in cand:
            c, ans = repeat(sess(y, t, unc), cap)
            if c > left:
                continue
            left -= c
            n += 1
            if ans is not None:
                merged[t] = [[slot(p1[t][1], i, 0), ans[i] if i < len(ans) else None, slot(p1[t][1], i, 1)]
                             for i in range(len(SOL[t]))]
            if per_band is not None:
                g = (score(t, merged[t]) if t in merged else own(t, p1[t][1])) - own(t, p1[t][1])
                b = per_band.setdefault(fine(p1[t][0]), [0, 0.0, 0.0])
                b[0] += 1
                b[1] += g
                b[2] += c
        res.append(sum(score(t, merged[t]) if t in merged else own(t, p1[t][1]) for t in tasks))
        used.append(start - left if budget else 0)
        cov.append(n)
    return statistics.mean(res), statistics.mean(used), statistics.mean(cov)


POOLS = {"1-submit (quant INT, s1, s2, s3 chain)": [n for _, ns in CONF[4:5] + CONF[7:10] for n in ns],
         "2-submit (INT, NVFP4, s3 pushed, singleton)": [n for _, ns in CONF[10:12] + CONF[15:17] for n in ns]}
HARDER = (0, 20, 40)
print("\n3. tail repeats on the uncapped runs (pass 1 = run X, repeats = run Y's sessions)")
for pname, pool in POOLS.items():
    pool = [n for n in pool if n in runs and unc_ok(n)]
    if len(pool) < 2:
        continue
    print(f"  pool {pname}: {len(pool)} runs ({' '.join(pool)})")
    cur = lambda tok: (tband(tok), -tok)   # noqa: E731
    pb = {}
    base = sim(pool, None, None, False, cur, per_band=pb)
    p1only = statistics.mean(sum(own(t, sess(x, t, True)["att"]) for t in common(pool)) for x in pool)
    p1cost = statistics.mean(sum(sess(x, t, True)["tok"] for t in common(pool)) for x in pool)
    print(f"    pass 1 alone {p1only:.2f} for {p1cost / 1e6:.2f}M tokens; repeats of every finished task {base[0]:.2f}")
    print(f"    repeat value by the first session's tokens (no budget, no cap): band, repeats per run, points per run,"
          f" points per 1M")
    npairs = len(pool) * (len(pool) - 1)
    yields = {}
    for k in sorted(pb):
        cnt, g, c = pb[k]
        yields[k] = g / c * 1e6 if c else 0
        print(f"      {EDGES[k] / 1e3:5.0f}-{EDGES[k + 1] / 1e3:<5.0f}k {cnt / npairs:6.1f} {g / npairs:6.2f} {yields[k]:7.2f}")
    rank = sorted(yields, key=lambda k: -yields[k])
    derived = lambda tok: (rank.index(fine(tok)), -tok)   # noqa: E731
    orders = {"current TAIL_ORDER": cur, "most tokens first": lambda tok: -tok,
              "50-250k, >250k, 0-50k": lambda tok: (0 if 50e3 <= tok < 250e3 else 1 if tok >= 250e3 else 2, -tok),
              "50-250k, 25-50k, 0-25k, >250k": lambda tok: (tband(tok, NEW_A), -tok),
              "50-250k, 25-50k, >250k, 0-25k": lambda tok: (tband(tok, NEW_B), -tok),
              "by measured yield (in-sample)": derived}
    hdr = " | ".join(f"+{p}% harder ({KAGGLE / (1 + p / 100) / 1e6:.1f}M)" for p in HARDER)
    print(f"    {'order (no cap)':34s} | {hdr}")
    for oname, key in orders.items():
        cells = [sim(pool, KAGGLE / (1 + p / 100), None, False, key) for p in HARDER]
        print(f"    {oname:34s} | " + " | ".join(f"{s:7.2f} ({c:4.1f} rep, {u / 1e6:4.2f}M)" for s, u, c in cells))
    print(f"    {'cap (current order)':34s} | {hdr}")
    for cap in (None, 400e3, 300e3, 250e3, 200e3):
        for cap1 in ((False,) if cap is None else (True, False)):
            cells = [sim(pool, KAGGLE / (1 + p / 100), cap, cap1, cur) for p in HARDER]
            lab = "none" if cap is None else f"{cap / 1e3:.0f}k " + ("both passes" if cap1 else "repeats only")
            print(f"    {lab:34s} | " + " | ".join(f"{s:7.2f} ({c:4.1f} rep, {u / 1e6:4.2f}M)" for s, u, c in cells))

# 4. each config on Kaggle's token budget (pairs within the config; the runner as it is: current order, no cap)
print("\n4. each config with tail repeats on the Kaggle budget (its own runs paired; current order, no cap): pass 1 alone,"
      " then +0 / +20 / +40% harder; 'uncapped' where its reruns are done")
cur = lambda tok: (tband(tok), -tok)   # noqa: E731
print(f"{'config':20s} {'data':>8s} {'pass 1':>7s} {'tokens':>7s} | " + " | ".join(f"+{p}%" for p in HARDER))
for label, names in CONF:
    names = [n for n in names if n in runs]
    if len(names) < 2:
        continue
    for unc in (False, True):
        if unc and not all(unc_ok(n) for n in names):
            continue
        tasks = common(names)
        p1 = statistics.mean(sum(own(t, sess(x, t, unc)["att"]) for t in tasks) for x in names)
        c1 = statistics.mean(sum(sess(x, t, unc)["tok"] for t in tasks) for x in names)
        cells = [sim(names, KAGGLE / (1 + p / 100), None, False, cur, unc=unc)[0] for p in HARDER]
        print(f"{label:20s} {'uncapped' if unc else '@200k':>8s} {p1:7.2f} {c1 / 1e6:6.2f}M | "
              + " | ".join(f"{c:6.2f}" for c in cells))
