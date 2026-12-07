"""ens.py dump RUN ... > FILE.json      the model's own submission (attempt 1) per task and test output, finished tasks
   ens.py score FILE.json ...           per config: single runs, every 2-run ensemble, the 3-run ensemble (plain python3)

Ensembles use the model submissions only (not the harness-filled attempt 2). Scoring is pass@2 per test output: a
2-run ensemble's attempts = the two runs' submissions (an output counts when either is right). A 3-run ensemble still
has 2 attempts: the two most common distinct answers of the three (ties: the earlier run in the list); "any of 3" =
the oracle bound."""
import glob
import itertools
import json
import os
import sys

RUNS = os.path.expanduser("~/arc3/arcagi_runs/runs")
SOL = os.path.expanduser("~/arc3/arcagi/data/raw/arc-agi_evaluation_solutions.json")
CONFIGS = {
    "current, pin on": ["clean_a", "clean_b", "clean_pinon_d"],
    "current, pin off": ["clean_off_g1", "clean_off_g2", "clean_off_g3"],
    "quant (v27), pin on": ["clean_q_a", "clean_q_b"],
    "trim 0.4": ["clean_trim04_p1", "clean_trim04_p2", "clean_trim04_p3"],
    "90k ctx": ["clean_ctx90_p1", "clean_ctx90_p2", "clean_ctx90_p3"],
    "90k + trim 0.4": ["clean_c90t04_p1", "clean_c90t04_p2", "clean_c90t04_p3"],
    "90k + quant": ["clean_q90_p1", "clean_q90_p2"],
    "quant, 3 runs": ["clean_q_a", "clean_q_b", "clean_q_c"],
    "quant + NVFP4 KV": ["clean_qnv4_p1", "clean_qnv4_p2", "clean_qnv4_p3"],
    "s1 pruned (quant, INT)": ["clean_s1_p1", "clean_s1_p2", "clean_s1_p3"],
    "s2 pruned (quant, INT)": ["clean_s2_p1", "clean_s2_p2", "clean_s2_p3"],
}


def dump(names):
    out = {}
    for n in names:
        r = out[n] = {}
        for f in glob.glob(os.path.join(RUNS, n, "traces", "*.json")):
            try:
                tr = json.load(open(f))
            except (OSError, ValueError):
                continue
            tid = tr.get("task_id") or os.path.basename(f)[:-5]
            r[tid] = [a[0] if a else None for a in (tr.get("attempts") or [])]
    json.dump(out, sys.stdout)


def score(files):
    sol = json.load(open(SOL))
    runs = {}
    for f in files:
        runs |= json.load(open(f))

    def pick(answers, k=2):  # the k most common distinct answers, ties by list order
        seen = {}
        for i, a in enumerate(answers):
            if a is not None:
                key = json.dumps(a)
                c, first, _ = seen.get(key, (0, i, a))
                seen[key] = (c + 1, first, a)
        return [a for _, _, a in sorted(seen.values(), key=lambda x: (-x[0], x[1]))[:k]]

    def total(names, common, rule):
        s = 0.0
        for t in common:
            want = sol[t]
            ok = 0
            for i, w in enumerate(want):
                answers = [(runs[n][t][i] if i < len(runs[n][t]) else None) for n in names]
                ok += w in rule(answers)
            s += ok / len(want)
        return s

    for cfg, names in CONFIGS.items():
        names = [n for n in names if n in runs]
        if not names:
            continue
        common = sorted(set.intersection(*(set(runs[n]) & set(sol) for n in names)))
        part = "" if len(common) == 120 else f" (common finished tasks only)"
        single = {n: total([n], common, lambda a: a) for n in names}
        print(f"{cfg}: {len(names)} runs, {len(common)} tasks{part}")
        print("   single runs (model submissions): " + ", ".join(f"{n} {v:.2f}" for n, v in single.items())
              + f" | mean {sum(single.values()) / len(single):.2f}")
        pairs = {p: total(list(p), common, lambda a: a) for p in itertools.combinations(names, 2)}
        short = lambda n: n.replace("clean_", "")  # noqa: E731
        print("   2-run ensembles: " + ", ".join(f"{short(a)}+{short(b)} {v:.2f}" for (a, b), v in pairs.items())
              + f" | mean {sum(pairs.values()) / len(pairs):.2f}")
        if len(names) >= 3:
            print(f"   3-run ensemble (top-2 vote) {total(names, common, pick):.2f} | any of 3 (bound) "
                  f"{total(names, common, lambda a: a):.2f}")


if __name__ == "__main__":
    {"dump": dump, "score": score}[sys.argv[1]](sys.argv[2:])
