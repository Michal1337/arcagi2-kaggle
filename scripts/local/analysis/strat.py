"""strat.py dump RUN ... > F.json | strat.py sim F.json ...: the Kaggle time-allocation question on local runs.

Kaggle (user 11-01): 240 tasks, ~11h50 of solving at ~650 generated tok/s = ~27.7M tokens = 13.85M per 120 tasks.
dump: per run and task: each test output's attempts [slot 1, slot 2], whether slot 2 is the model's own (a second
accepted submit), end reason, generated tokens. sim: option A = two single-submit passes, the second pass in some
task order until the budget is spent (first pass = run X, second = run Y over every ordered pair of the pool);
answers per test output = the first two distinct of [X slot 1, Y slot 1, X slot 2, Y slot 2] on a covered task,
X's own two otherwise. Also: one run alone (pass@2 with its own slot 2) and the 2-run ensemble with no budget."""
import glob
import itertools
import json
import os
import statistics
import sys

R = os.path.expanduser("~/arc3/arcagi_runs/runs")
SOL = json.load(open(os.path.expanduser("~/arc3/arcagi/data/raw/arc-agi_evaluation_solutions.json")))
BUDGET = 27.7e6 * 120 / 240


def dump(names):
    out = {}
    for n in names:
        r = out[n] = {}
        for f in glob.glob(f"{R}/{n}/traces/*.json"):
            try:
                tr = json.load(open(f))
            except (OSError, ValueError):
                continue
            t = tr.get("task_id") or os.path.basename(f)[:-5]
            if t not in SOL:
                continue
            tools = [m["content"] for m in tr["messages"] if m.get("role") == "tool" and isinstance(m.get("content"), str)]
            r[t] = dict(att=[list(a) + [None] * (2 - len(a)) if a else [None, None] for a in (tr.get("attempts") or [])],
                        two=any("second submission accepted" in x for x in tools),
                        end=tr.get("end_reason"), tok=tr.get("tokens_used") or 0)
    json.dump(out, sys.stdout)


def score(t, picks):   # picks: per test output, the answers in order (first two distinct count)
    s = 0
    for i, want in enumerate(SOL[t]):
        seen = []
        for a in picks[i]:
            if a is not None and a not in seen:
                seen.append(a)
        s += want in seen[:2]
    return s / len(SOL[t])


def att(run, t, i, slot):
    a = run[t]["att"]
    return a[i][slot] if i < len(a) else None


def sim(files):
    runs = {}
    for f in files:
        runs |= json.load(open(f))
    pools = {k: [n for n in v if n in runs] for k, v in {
        "64k single submit (current, quant, NVFP4)": ["clean_a", "clean_b", "clean_pinon_d", "clean_off_g1", "clean_off_g2",
                                                     "clean_off_g3", "clean_q_a", "clean_q_b", "clean_q_c",
                                                     "clean_qnv4_p1", "clean_qnv4_p2", "clean_qnv4_p3"]}.items()}
    for name, pool in pools.items():
        tasks = sorted(set.intersection(*(set(runs[n]) for n in pool)))
        one = [sum(score(t, [[att(runs[x], t, i, 0), att(runs[x], t, i, 1)] for i in range(len(SOL[t]))]) for t in tasks)
               for x in pool]
        one_a1 = [sum(score(t, [[att(runs[x], t, i, 0)] for i in range(len(SOL[t]))]) for t in tasks) for x in pool]
        toks = [sum(runs[x][t]["tok"] for t in tasks) for x in pool]
        print(f"{name}: {len(pool)} runs, {len(tasks)} tasks; budget {BUDGET / 1e6:.2f}M tokens per 120 tasks")
        print(f"  one pass: slot 1 only {statistics.mean(one_a1):.2f}, with its own slot 2 {statistics.mean(one):.2f}; "
              f"tokens {statistics.mean(toks) / 1e6:.2f}M (leaves {(BUDGET - statistics.mean(toks)) / 1e6:.2f}M)")
        orders = {
            "no budget (2nd pass on every task)": None,
            "task order": lambda X, t: 0,
            "unverified first, then cheapest": lambda X, t: (X[t]["end"] == "solved_submit", X[t]["tok"]),
            "cheapest first (by pass-1 tokens)": lambda X, t: X[t]["tok"],
            "dearest first": lambda X, t: -X[t]["tok"],
            "verified first, cheapest": lambda X, t: (X[t]["end"] != "solved_submit", X[t]["tok"]),
            "dearest verified first, budget-ended last": lambda X, t: (X[t]["end"] != "solved_submit", -X[t]["tok"]),
            "dearest first, skip > 150k": lambda X, t: (X[t]["tok"] > 150000, -X[t]["tok"]),
            "verified with 40k+ tokens, dearest first": lambda X, t: (not (X[t]["end"] == "solved_submit"
                                                                           and X[t]["tok"] >= 40000), -X[t]["tok"]),
        }
        for oname, key in orders.items():
            res, cov = [], []
            for x, y in itertools.permutations(pool, 2):
                X, Y = runs[x], runs[y]
                left = BUDGET - sum(X[t]["tok"] for t in tasks)
                order = tasks if key is None else sorted(tasks, key=lambda t: key(X, t))
                covered = set()
                for t in order:
                    if key is not None and Y[t]["tok"] > left:
                        break   # (the pass runs in this order until the time is up)
                    covered.add(t)
                    if key is not None:
                        left -= Y[t]["tok"]
                s = 0
                for t in tasks:
                    n = len(SOL[t])
                    if t in covered:
                        s += score(t, [[att(X, t, i, 0), att(Y, t, i, 0), att(X, t, i, 1), att(Y, t, i, 1)] for i in range(n)])
                    else:
                        s += score(t, [[att(X, t, i, 0), att(X, t, i, 1)] for i in range(n)])
                res.append(s)
                cov.append(len(covered))
            print(f"  2x single, 2nd pass {oname:36s}: {statistics.mean(res):6.2f} (pairs {min(res):.2f}-{max(res):.2f}),"
                  f" 2nd pass covers {statistics.mean(cov):5.1f} tasks")


def sim2(files):
    """Tighter budgets (harder Kaggle tasks: a pass costs a larger share): budget = K x the first pass's own tokens;
    the second pass runs in an order with a per-session cap C (a session past C is cut: its answer is lost - a
    single submit comes at the session's end); the first pass uncapped (as on Kaggle; locally 200k)."""
    runs = {}
    for f in files:
        runs |= json.load(open(f))
    pool = [n for n in ["clean_a", "clean_b", "clean_pinon_d", "clean_off_g1", "clean_off_g2", "clean_off_g3",
                        "clean_q_a", "clean_q_b", "clean_q_c", "clean_qnv4_p1", "clean_qnv4_p2", "clean_qnv4_p3"] if n in runs]
    tasks = sorted(set.intersection(*(set(runs[n]) for n in pool)))
    orders = {"hardest first": lambda X, t: -X[t]["tok"], "task order": lambda X, t: 0,
              "cheapest first": lambda X, t: X[t]["tok"]}
    print(f"{len(pool)} runs, {len(tasks)} tasks; one pass alone (own slot 2): "
          f"{statistics.mean(sum(score(t, [[att(runs[x], t, i, 0), att(runs[x], t, i, 1)] for i in range(len(SOL[t]))]) for t in tasks) for x in pool):.2f}")
    print("budget = K x pass 1 | 2nd-pass cap | " + " | ".join(f"{o:>22s}" for o in orders))
    for K in (1.72, 1.5, 1.3, 1.15):
        for cap in (10 ** 9, 150000, 100000, 70000):
            cells = []
            for oname, key in orders.items():
                res, cov = [], []
                for x, y in itertools.permutations(pool, 2):
                    X, Y = runs[x], runs[y]
                    left = (K - 1) * sum(X[t]["tok"] for t in tasks)
                    covered = set()
                    for t in sorted(tasks, key=lambda t: key(X, t)):
                        c = min(Y[t]["tok"], cap)
                        if c > left:
                            break
                        left -= c
                        covered.add(t)
                    s = 0
                    for t in tasks:
                        n = len(SOL[t])
                        ok = t in covered and Y[t]["tok"] <= cap
                        s += score(t, [[att(X, t, i, 0)] + ([att(Y, t, i, 0)] if ok else []) + [att(X, t, i, 1)]
                                       + ([att(Y, t, i, 1)] if ok else []) for i in range(n)])
                    res.append(s)
                    cov.append(len(covered))
                cells.append(f"{statistics.mean(res):6.2f} ({statistics.mean(cov):5.1f} t)")
            print(f"K = {K:4.2f}            | {'none' if cap > 10 ** 8 else str(cap // 1000) + 'k':>12s} | "
                  + " | ".join(f"{c:>22s}" for c in cells))


SINGLE = ["clean_a", "clean_b", "clean_pinon_d", "clean_off_g1", "clean_off_g2", "clean_off_g3",
          "clean_q_a", "clean_q_b", "clean_q_c", "clean_qnv4_p1", "clean_qnv4_p2", "clean_qnv4_p3"]


def sim3(files, two_runs=("clean_q2snv_p1", "clean_q2snv_p2", "clean_q2snv_p3")):
    """Plan A (single pass 1 + single pass 2) vs plan B (2-submit pass 1 + single pass 2) on the same absolute budget
    K x the mean single-pass cost; pass 2 hardest first (by pass 1's tokens), uncapped, until the budget is spent.
    Plan B's answers on a covered task: rule 'keep' = [pass-1 slot 1, pass-1 slot 2 if the model's own, pass-2 slot 1,
    ...]; rule 'swap' = [pass-1 slot 1, pass-2 slot 1, pass-1 slot 2, ...] (the independent answer before the second
    reading)."""
    runs = {}
    for f in files:
        runs |= json.load(open(f))
    single = [n for n in SINGLE if n in runs]
    two = [n for n in two_runs if n in runs]
    tasks = sorted(set.intersection(*(set(runs[n]) for n in single + two)))
    cbar = statistics.mean(sum(runs[x][t]["tok"] for t in tasks) for x in single)
    c2 = statistics.mean(sum(runs[x][t]["tok"] for t in tasks) for x in two)
    own = lambda R, t: [[att(R, t, i, 0), att(R, t, i, 1)] for i in range(len(SOL[t]))]   # noqa: E731
    print(f"{len(single)} single runs, {len(two)} 2-submit runs, {len(tasks)} tasks; pass cost: single {cbar / 1e6:.2f}M,"
          f" 2-submit {c2 / 1e6:.2f}M ({c2 / cbar - 1:+.0%})")
    print(f"one pass: single {statistics.mean(sum(score(t, own(runs[x], t)) for t in tasks) for x in single):.2f}, "
          f"2-submit {statistics.mean(sum(score(t, own(runs[x], t)) for t in tasks) for x in two):.2f}")

    def plan(firsts, K, rule):
        res, cov = [], []
        for x in firsts:
            for y in single:
                if y == x:
                    continue
                X, Y = runs[x], runs[y]
                left = K * cbar - sum(X[t]["tok"] for t in tasks) if K else 1e18
                covered = set()
                for t in sorted(tasks, key=lambda t: -X[t]["tok"]):
                    if Y[t]["tok"] > left:
                        break
                    left -= Y[t]["tok"]
                    covered.add(t)
                s = 0
                for t in tasks:
                    n = len(SOL[t])
                    if t not in covered:
                        s += score(t, own(X, t))
                        continue
                    picks = []
                    for i in range(n):
                        x1, x2, y1, y2 = att(X, t, i, 0), att(X, t, i, 1), att(Y, t, i, 0), att(Y, t, i, 1)
                        if rule == "keep" and X[t]["two"]:
                            picks.append([x1, x2, y1, y2])
                        else:
                            picks.append([x1, y1, x2, y2])
                    s += score(t, picks)
                res.append(s)
                cov.append(len(covered))
        return statistics.mean(res), statistics.mean(cov)

    print(f"{'budget':>12s} | {'A: 2x single':>22s} | {'B: 2-submit + single, keep':>28s} | {'B: ..., swap':>22s}")
    extra = os.environ.get("STRAT_MORE")   # e.g. "0,10,20": Kaggle tasks need that % more tokens than local ones
    ks = [1.72 / (1 + int(p) / 100) for p in extra.split(",")] if extra else [1.15, 1.3, 1.5, 1.72, None]
    labels = [f"+{p}% tokens" for p in extra.split(",")] if extra else None
    for j, K in enumerate(ks):
        a = plan(single, K, "swap")
        bk = plan(two, K, "keep")
        bs = plan(two, K, "swap")
        lab = (f"{labels[j]} ({K:.2f}x)" if labels else f"{K:.2f}x") if K else "no budget"
        print(f"{lab:>12s} | {a[0]:7.2f} ({a[1]:5.1f} t) | {bk[0]:7.2f} ({bk[1]:5.1f} t) {bk[0] - a[0]:+5.2f}"
              f" | {bs[0]:7.2f} ({bs[1]:5.1f} t) {bs[0] - a[0]:+5.2f}")


TAIL_ORDER = ((50_000, 250_000), (0, 25_000), (25_000, 50_000), (250_000, float("inf")))


def sim4(files):
    """The runner's TAIL_ORDER (kaggle_session_run.py: bands by the first session's tokens, 50-250k first, then
    0-25k, 25-50k, >250k; fewest tokens first within a band) vs hardest first, plan A (single + single repeats),
    with the runner's fit semantics: a repeat that does not fit the budget left is skipped and the next one tried."""
    runs = {}
    for f in files:
        runs |= json.load(open(f))
    single = [n for n in SINGLE if n in runs]
    tasks = sorted(set.intersection(*(set(runs[n]) for n in single)))
    cbar = statistics.mean(sum(runs[x][t]["tok"] for t in tasks) for x in single)
    band = lambda tok: next(k for k, (lo, hi) in enumerate(TAIL_ORDER) if lo <= tok < hi)   # noqa: E731
    orders = {"TAIL_ORDER (current)": lambda X, t: (band(X[t]["tok"]), X[t]["tok"]),
              "hardest first": lambda X, t: -X[t]["tok"],
              "50-250k hardest first, then rest": lambda X, t: (band(X[t]["tok"]), -X[t]["tok"]),
              "task order": lambda X, t: 0}
    extra = os.environ.get("STRAT_MORE", "0,10,20,30,40,50")
    print(f"{'Kaggle tasks need':>20s} | " + " | ".join(f"{o:>33s}" for o in orders))
    for p in extra.split(","):
        K = 1.72 / (1 + int(p) / 100)
        cells = []
        for oname, key in orders.items():
            for mode in ("skip",):
                res, cov = [], []
                for x, y in itertools.permutations(single, 2):
                    X, Y = runs[x], runs[y]
                    left = K * cbar - sum(X[t]["tok"] for t in tasks)
                    covered = set()
                    for t in sorted(tasks, key=lambda t: key(X, t)):
                        if Y[t]["tok"] > left:
                            continue
                        left -= Y[t]["tok"]
                        covered.add(t)
                    s = 0
                    for t in tasks:
                        n = len(SOL[t])
                        if t in covered:
                            s += score(t, [[att(X, t, i, 0), att(Y, t, i, 0), att(X, t, i, 1), att(Y, t, i, 1)] for i in range(n)])
                        else:
                            s += score(t, [[att(X, t, i, 0), att(X, t, i, 1)] for i in range(n)])
                    res.append(s)
                    cov.append(len(covered))
                cells.append(f"{statistics.mean(res):7.2f} ({statistics.mean(cov):5.1f} t)")
        print(f"{'+' + p + '% (' + format(K, '.2f') + 'x)':>20s} | " + " | ".join(f"{c:>33s}" for c in cells))


TWO = ["clean_q2snv_p1", "clean_q2snv_p2", "clean_q2snv_p3", "clean_q2s_p1", "clean_q2s_p2", "clean_q2s_p3"]


def sim5(files):
    """Plans on the same absolute budget (K x the mean single-pass cost), repeats hardest first (by pass 1's tokens),
    skipped when they do not fit: A = single + single repeats [X1, Y1, X2, Y2]; B = 2-submit + single repeats, swap
    [X1, Y1, X2, Y2]; C = 2-submit + 2-submit repeats, all four [X1, Y1, X2, Y2] (the repeat's second answer kept as
    a fallback too). Pools: the 12 single 64k runs, the 6 2-submit runs (3 INT + 3 NVFP4)."""
    runs = {}
    for f in files:
        runs |= json.load(open(f))
    single = [n for n in SINGLE if n in runs]
    two = [n for n in TWO if n in runs]
    tasks = sorted(set.intersection(*(set(runs[n]) for n in single + two)))
    cbar = statistics.mean(sum(runs[x][t]["tok"] for t in tasks) for x in single)
    c2 = statistics.mean(sum(runs[x][t]["tok"] for t in tasks) for x in two)
    print(f"{len(single)} single, {len(two)} 2-submit runs; pass cost single {cbar / 1e6:.2f}M, 2-submit {c2 / 1e6:.2f}M")

    def plan(firsts, seconds, K, use_y2=True):
        res = []
        for x in firsts:
            for y in seconds:
                if y == x:
                    continue
                X, Y = runs[x], runs[y]
                left = K * cbar - sum(X[t]["tok"] for t in tasks) if K else 1e18
                covered = set()
                for t in sorted(tasks, key=lambda t: -X[t]["tok"]):
                    if Y[t]["tok"] > left:
                        continue
                    left -= Y[t]["tok"]
                    covered.add(t)
                s = 0
                for t in tasks:
                    n = len(SOL[t])
                    if t in covered:
                        s += score(t, [[att(X, t, i, 0), att(Y, t, i, 0), att(X, t, i, 1)]
                                       + ([att(Y, t, i, 1)] if use_y2 else []) for i in range(n)])
                    else:
                        s += score(t, [[att(X, t, i, 0), att(X, t, i, 1)] for i in range(n)])
                res.append(s)
        return statistics.mean(res)

    print(f"{'Kaggle tasks need':>20s} | {'A':>8s} | {'B (repeat 1st only)':>20s} | {'C (repeat 1st only)':>20s} | {'C (+ repeat 2nd)':>18s}")
    for p in ("0", "10", "20", "30", "40", "50", None):
        K = 1.72 / (1 + int(p) / 100) if p else None
        a = plan(single, single, K)
        b1 = plan(two, single, K, use_y2=False)
        c1 = plan(two, two, K, use_y2=False)
        c = plan(two, two, K)
        lab = f"+{p}% ({K:.2f}x)" if p else "no budget"
        print(f"{lab:>20s} | {a:8.2f} | {b1:11.2f} ({b1 - a:+.2f}) | {c1:11.2f} ({c1 - a:+.2f}) | {c:9.2f} ({c - a:+.2f})")


def sim6(files):
    """Plan C' (user 11-01: "first run a 2submit then run 2submit, but just stop session after first submit"): pass 1
    2-submit (full), repeats = 2-submit sessions ended at their first accepted submit - their cost = the tokens up to
    it (firstcut.py estimates, files named cut_*.json), their answer = the first submission only; rule [X1, Y1, X2].
    Against A (single + single) and B (2-submit + single repeats). Same budget / order / fit as sim5."""
    runs, cut = {}, {}
    for f in files:
        (cut if os.path.basename(f).startswith("cut_") else runs).update(json.load(open(f)))
    single = [n for n in SINGLE if n in runs]
    two = [n for n in TWO if n in runs and n in cut]
    tasks = sorted(set.intersection(*(set(runs[n]) for n in single + two)))
    cbar = statistics.mean(sum(runs[x][t]["tok"] for t in tasks) for x in single)
    ccut = statistics.mean(sum(cut[x][t] for t in tasks) for x in two)
    print(f"pass cost: single {cbar / 1e6:.2f}M, 2-submit stopped at the first submit {ccut / 1e6:.2f}M")

    def plan(firsts, seconds, K, stopped):
        res = []
        for x in firsts:
            for y in seconds:
                if y == x:
                    continue
                X, Y = runs[x], runs[y]
                cost = (lambda t: cut[y][t]) if stopped else (lambda t: Y[t]["tok"])
                left = K * cbar - sum(X[t]["tok"] for t in tasks) if K else 1e18
                covered = set()
                for t in sorted(tasks, key=lambda t: -X[t]["tok"]):
                    if cost(t) > left:
                        continue
                    left -= cost(t)
                    covered.add(t)
                s = 0
                for t in tasks:
                    n = len(SOL[t])
                    if t in covered:
                        s += score(t, [[att(X, t, i, 0), att(Y, t, i, 0), att(X, t, i, 1)]
                                       + ([] if stopped else [att(Y, t, i, 1)]) for i in range(n)])
                    else:
                        s += score(t, [[att(X, t, i, 0), att(X, t, i, 1)] for i in range(n)])
                res.append(s)
        return statistics.mean(res)

    print(f"{'Kaggle tasks need':>20s} | {'A':>8s} | {'B: 2sub + single':>18s} | {'C prime: 2sub + 2sub stopped':>30s}")
    for p in ("0", "10", "20", "30", "40", "50", None):
        K = 1.72 / (1 + int(p) / 100) if p else None
        a, b, cp = plan(single, single, K, False), plan(two, single, K, False), plan(two, two, K, True)
        lab = f"+{p}% ({K:.2f}x)" if p else "no budget"
        print(f"{lab:>20s} | {a:8.2f} | {b:10.2f} ({b - a:+.2f}) | {cp:22.2f} ({cp - a:+.2f})")


if __name__ == "__main__":
    {"dump": dump, "sim": sim, "sim2": sim2, "sim3": sim3, "sim4": sim4, "sim5": sim5,
     "sim6": sim6}[sys.argv[1]](sys.argv[2:])
