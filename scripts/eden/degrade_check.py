"""Degradation gate of the iterative pruning loop (user 2026-10-27: "if 192 degrades test 160. the signs of degredation
are mangled tool calls, looping, junk characters"), on anomaly_scan.py's per-run lines (per 100 sessions). A candidate
run is DEGRADED when any sign exceeds the worst reference run by the margin:
    mangled tool calls = bad_name + bad_args   > ref max + 5     (unpruned runs: 0 - 8.3; the eval-chosen one-shot
    junk characters    = fffd + junk           > ref max + 1.5    masks that garbled: 11.7 - 26.7 bad names, FFFD /
    looping            = loops                 > ref max + 1.5    junk up to 1.7, loops up to 4.2)
Exit code 2 when any candidate is degraded, 0 otherwise; the per-run values and thresholds are printed.
    python3 degrade_check.py SCAN.txt --ref NAME_REGEX [...] --cand NAME_REGEX [...]
"""
import argparse
import re
import sys

LINE = re.compile(r"^(\S+): (\d+) tasks, score ([\d.]+) \| per 100 sessions: (.*?) \|")
SIGNS = {"mangled": (("bad_name", "bad_args"), 5.0), "junk": (("fffd", "junk"), 1.5), "loops": (("loops",), 1.5)}


def parse(path):
    runs = {}
    for line in open(path):
        m = LINE.match(line.strip())
        if m:
            vals = {k: float(v) for k, v in (kv.split() for kv in m.group(4).split(", "))}
            runs[m.group(1)] = dict(vals, tasks=int(m.group(2)), score=float(m.group(3)))
    return runs


def signs(r):
    return {s: sum(r[k] for k in keys) for s, (keys, _) in SIGNS.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scan")
    p.add_argument("--ref", nargs="+", required=True)
    p.add_argument("--cand", nargs="+", required=True)
    a = p.parse_args()
    runs = parse(a.scan)
    # (regexes, searched: anomaly_scan strips "fn_eval120_mtp3_nvidia512_" only, so an unpruned run's name is a
    # substring of a pruned one's -- anchor the reference with ^)
    pick = lambda parts: {n: r for n, r in runs.items() if any(re.search(x, n) for x in parts)}   # noqa: E731
    ref, cand = pick(a.ref), pick(a.cand)
    if not ref or not cand:
        sys.exit(f"degrade_check: {len(ref)} reference / {len(cand)} candidate runs found in {a.scan}")
    top = {s: max(signs(r)[s] for r in ref.values()) for s in SIGNS}
    print("reference max per 100 sessions: " + ", ".join(f"{s} {v:.1f}" for s, v in top.items()) +
          f" ({len(ref)} runs, scores {', '.join(f'{r['score']:.2f}' for r in ref.values())})")
    bad = False
    for n, r in cand.items():
        v = signs(r)
        over = [s for s in SIGNS if v[s] > top[s] + SIGNS[s][1]]
        bad |= bool(over)
        print(f"{n}: score {r['score']:.2f} ({r['tasks']} tasks) | " +
              ", ".join(f"{s} {v[s]:.1f} (limit {top[s] + SIGNS[s][1]:.1f})" for s in SIGNS) +
              f" -> {'DEGRADED: ' + ', '.join(over) if over else 'ok'}")
    print("VERDICT", "DEGRADED" if bad else "OK")
    sys.exit(2 if bad else 0)


if __name__ == "__main__":
    main()
