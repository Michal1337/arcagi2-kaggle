"""ens2.py F.json ...: 2-run ensembles (no budget: both runs on every task), per KV format.
  single:          two single-submit runs, [X slot 1, Y slot 1]                         (the 1st + 1st reference)
  2-submit 1st+1st: two 2-submit runs, only their first answers [X slot 1, Y slot 1]
  2-submit all:    two 2-submit runs, all four answers, first two distinct of [X1, Y1, X2, Y2]
  mixed 1st+1st:   a 2-submit run X + a single run Y, [X slot 1, Y slot 1]
  mixed swap:      the same with X's own second answer as the fallback [X1, Y1, X2]      (the plan B rule)
plus each group's single-run pass@2 (own two slots) and slot 1."""
import itertools, json, os, statistics, sys

SOL = json.load(open(os.path.expanduser("~/arc3/arcagi/data/raw/arc-agi_evaluation_solutions.json")))
runs = {}
for f in sys.argv[1:]:
    runs |= json.load(open(f))
G = {"INT": dict(single=["clean_q_a", "clean_q_b", "clean_q_c"], two=["clean_q2s_p1", "clean_q2s_p2", "clean_q2s_p3"]),
     "NVFP4": dict(single=["clean_qnv4_p1", "clean_qnv4_p2", "clean_qnv4_p3"],
                   two=["clean_q2snv_p1", "clean_q2snv_p2", "clean_q2snv_p3"])}


def a(r, t, i, k):
    v = runs[r][t]["att"]
    return v[i][k] if i < len(v) else None


def score(t, picks):
    s = 0
    for i, w in enumerate(SOL[t]):
        seen = []
        for x in picks[i]:
            if x is not None and x not in seen:
                seen.append(x)
        s += w in seen[:2]
    return s / len(SOL[t])


def total(rule, x, y, tasks):
    return sum(score(t, [rule(x, y, t, i) for i in range(len(SOL[t]))]) for t in tasks)


rules = {
    "1st+1st": lambda x, y, t, i: [a(x, t, i, 0), a(y, t, i, 0)],
    "all four": lambda x, y, t, i: [a(x, t, i, 0), a(y, t, i, 0), a(x, t, i, 1), a(y, t, i, 1)],
    "swap": lambda x, y, t, i: [a(x, t, i, 0), a(y, t, i, 0), a(x, t, i, 1)],
}
for kv, g in G.items():
    single, two = [r for r in g["single"] if r in runs], [r for r in g["two"] if r in runs]
    tasks = sorted(set.intersection(*(set(runs[r]) for r in single + two)) & set(SOL))
    own = lambda r: sum(score(t, [[a(r, t, i, 0), a(r, t, i, 1)] for i in range(len(SOL[t]))]) for t in tasks)  # noqa
    s1 = lambda r: sum(score(t, [[a(r, t, i, 0)] for i in range(len(SOL[t]))]) for t in tasks)  # noqa
    print(f"== {kv}: {len(single)} single, {len(two)} 2-submit runs, {len(tasks)} tasks")
    print(f"   one run:  single  slot 1 {statistics.mean(map(s1, single)):6.2f}, pass@2 {statistics.mean(map(own, single)):6.2f}"
          f" | 2-submit slot 1 {statistics.mean(map(s1, two)):6.2f}, pass@2 {statistics.mean(map(own, two)):6.2f}")
    rows = [("single + single, 1st+1st", [(x, y) for x, y in itertools.combinations(single, 2)], "1st+1st"),
            ("2-submit + 2-submit, 1st+1st", [(x, y) for x, y in itertools.combinations(two, 2)], "1st+1st"),
            ("2-submit + 2-submit, all four", [(x, y) for x, y in itertools.combinations(two, 2)], "all four"),
            ("2-submit + single, 1st+1st", [(x, y) for x in two for y in single], "1st+1st"),
            ("2-submit + single, swap (plan B)", [(x, y) for x in two for y in single], "swap")]
    for name, pairs, rule in rows:
        vals = [total(rules[rule], x, y, tasks) for x, y in pairs]
        print(f"   {name:34s}: mean {statistics.mean(vals):6.2f}  ({len(vals)} pairs, {min(vals):.2f}-{max(vals):.2f})")
