"""tokens.py NAME [NAME ...]: generated-token use of eval.sh runs (plain python3, no packages).

Per run, over its finished tasks (traces/<task>.json): generated tokens per task (tokens_used = the completion
counter the --budget-tokens cap checks) - total, mean, median, p90, max - LLM calls and wall time per task, the
tokens of solved vs unsolved tasks (solved = every test output right by the model's submitted answer, attempt 1),
tokens per solved output, tasks that ended on the token budget, replies cut at max_completion_tokens, end reasons.
With two or more runs: the same on their common tasks, and per pair the task-by-task comparison (total ratio, median
per-task ratio, rank correlation, the tasks one run solved and the other did not).
"""
import glob
import json
import os
import statistics
import sys

AOUT = os.environ.get("AOUT", os.path.expanduser("~/arc3/arcagi_runs"))
ADATA = os.environ.get("ADATA", os.path.expanduser("~/arc3/arcagi/data/raw"))
CAP = int(os.environ.get("MAX_COMPLETION", "32768"))  # eval.sh's --max-completion-tokens: a cut reply used all of it


def load(name, solutions):
    out = {}
    for f in glob.glob(os.path.join(AOUT, "runs", name, "traces", "*.json")):
        try:
            tr = json.load(open(f))
        except (OSError, ValueError):
            continue  # (being written)
        tid = tr.get("task_id") or os.path.basename(f)[:-5]
        if tid not in solutions:
            continue
        att = tr.get("attempts") or []
        right = [bool(i < len(att) and att[i] and att[i][0] == want) for i, want in enumerate(solutions[tid])]
        out[tid] = dict(tokens=tr.get("tokens_used") or 0, calls=tr.get("n_llm_calls") or 0,
                        secs=tr.get("time_seconds") or 0.0, end=tr.get("end_reason") or "?",
                        cut=tr.get("n_cut_replies") or 0, trims=len(tr.get("trims") or []),
                        right=sum(right), outputs=len(right), solved=all(right))
    return out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def summary(name, tasks):
    if not tasks:
        return f"{name}: no finished tasks"
    tok = [t["tokens"] for t in tasks.values()]
    sol = [t["tokens"] for t in tasks.values() if t["solved"]]
    uns = [t["tokens"] for t in tasks.values() if not t["solved"]]
    right = sum(t["right"] for t in tasks.values())
    ends = {}
    for t in tasks.values():
        ends[t["end"]] = ends.get(t["end"], 0) + 1
    lines = [
        f"{name}: {len(tasks)} tasks, {sum(tok) / 1e6:.2f}M generated tokens"
        f" | per task mean {statistics.mean(tok) / 1e3:.0f}k, median {statistics.median(tok) / 1e3:.0f}k,"
        f" p90 {pct(tok, 0.9) / 1e3:.0f}k, max {max(tok) / 1e3:.0f}k",
        f"   calls/task {statistics.mean(t['calls'] for t in tasks.values()):.1f},"
        f" minutes/task {statistics.mean(t['secs'] for t in tasks.values()) / 60:.1f},"
        f" trims/task {statistics.mean(t['trims'] for t in tasks.values()):.1f},"
        f" replies cut at the token cap {sum(t['cut'] for t in tasks.values())}"
        f" (~{100 * sum(t['cut'] for t in tasks.values()) * CAP / max(1, sum(tok)):.0f}% of the generated tokens)",
        f"   solved {len(sol)} (mean {statistics.mean(sol) / 1e3 if sol else 0:.0f}k)"
        f" / unsolved {len(uns)} (mean {statistics.mean(uns) / 1e3 if uns else 0:.0f}k);"
        f" {sum(tok) / max(1, right) / 1e3:.0f}k tokens per solved output ({right} outputs)",
        "   end reasons: " + ", ".join(f"{k} {v}" for k, v in sorted(ends.items(), key=lambda kv: -kv[1])),
    ]
    return "\n".join(lines)


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    for k, i in enumerate(order):
        r[i] = k
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = statistics.mean(ra), statistics.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else 0.0


def pair(na, a, nb, b):
    common = sorted(set(a) & set(b))
    if not common:
        return f"{na} vs {nb}: no common tasks"
    ta, tb = [a[t]["tokens"] for t in common], [b[t]["tokens"] for t in common]
    ratios = [y / x for x, y in zip(ta, tb) if x]
    only_a = [t for t in common if a[t]["solved"] and not b[t]["solved"]]
    only_b = [t for t in common if b[t]["solved"] and not a[t]["solved"]]
    both = [t for t in common if a[t]["solved"] and b[t]["solved"]]
    lines = [
        f"{na} vs {nb}: {len(common)} common tasks | total {sum(ta) / 1e6:.2f}M vs {sum(tb) / 1e6:.2f}M"
        f" ({100 * (sum(tb) / sum(ta) - 1):+.1f}%), median per-task ratio {statistics.median(ratios):.2f},"
        f" rank correlation {spearman(ta, tb):.2f}",
        f"   solved by both {len(both)}: mean {statistics.mean(a[t]['tokens'] for t in both) / 1e3 if both else 0:.0f}k"
        f" vs {statistics.mean(b[t]['tokens'] for t in both) / 1e3 if both else 0:.0f}k;"
        f" only {na} {len(only_a)}, only {nb} {len(only_b)}",
    ]
    for t in only_a + only_b:
        lines.append(f"     {t} solved by {na if t in only_a else nb}: {a[t]['tokens'] / 1e3:.0f}k ({a[t]['end']})"
                     f" vs {b[t]['tokens'] / 1e3:.0f}k ({b[t]['end']})")
    return "\n".join(lines)


def main():
    names = sys.argv[1:]
    if not names:
        sys.exit(__doc__)
    solutions = json.load(open(os.path.join(ADATA, "arc-agi_evaluation_solutions.json")))
    runs = {n: load(n, solutions) for n in names}
    for n in names:
        print(summary(n, runs[n]))
    if len(names) > 1:
        common = set.intersection(*(set(r) for r in runs.values()))
        print(f"\n== on the {len(common)} tasks every run finished")
        for n in names:
            print(summary(n, {t: v for t, v in runs[n].items() if t in common}))
        print()
        for i, na in enumerate(names):
            for nb in names[i + 1:]:
                print(pair(na, runs[na], nb, runs[nb]))


if __name__ == "__main__":
    main()
