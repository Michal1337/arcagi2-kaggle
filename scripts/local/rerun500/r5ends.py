"""r5ends.py F.json ...: how the finished 500k reruns ended - per end reason x token bucket, and per task (every rerun
session: source run, tokens, end, score; the original 200k session's score next to it)."""
import collections, json, os, sys
SOL = json.load(open(os.path.expanduser("~/arc3/arcagi/data/raw/arc-agi_evaluation_solutions.json")))
runs, r5 = {}, {}
for f in sys.argv[1:]:
    d = json.load(open(f)); runs |= d["runs"]; r5 |= d["r5"]


def own(t, att):
    s = 0
    for i, want in enumerate(SOL[t]):
        a = att[i] if att and i < len(att) else [None, None]
        s += want in [x for x in a[:2] if x is not None]
    return s / len(SOL[t])


rows = []
for src in sorted(r5):
    if src not in runs:
        continue
    two = any(o["two"] for o in runs[src].values())
    for t, r in r5[src].items():
        o = runs[src][t]
        rows.append(dict(src=src, t=t, two=two, tok=r["tok"], end=r["end"], acc=r["acc1"], cut1=r["cut1"],
                         sc=own(t, r["att"]), osc=own(t, o["att"]), otok=o["tok"]))
B = [(0, 100e3, "<100k"), (100e3, 150e3, "100-150k"), (150e3, 200e3, "150-200k"), (200e3, 250e3, "200-250k"),
     (250e3, 300e3, "250-300k"), (300e3, 400e3, "300-400k"), (400e3, 1e9, "400-500k")]
for grp in (False, True):
    rs = [r for r in rows if r["two"] == grp]
    print(f"== {'2-submit' if grp else '1-submit'}: {len(rs)} rerun sessions from {len({r['src'] for r in rs})} runs;"
          f" the original 200k sessions scored {sum(r['osc'] for r in rs):.2f}, the reruns {sum(r['sc'] for r in rs):.2f}")
    print(f"   {'ended at':10s} {'sessions':>8s} {'accepted':>8s} {'stopped':>7s} {'500k cap':>8s} {'other':>5s} {'points':>6s}"
          f" {'orig pts':>8s}")
    for lo, hi, lab in B:
        b = [r for r in rs if lo < r["tok"] <= hi]
        c = collections.Counter(r["end"] for r in b)
        print(f"   {lab:10s} {len(b):8d} {c['solved_submit']:8d} {c['model_stopped']:7d} {c['budget_tokens']:8d}"
              f" {len(b) - c['solved_submit'] - c['model_stopped'] - c['budget_tokens']:5d} {sum(r['sc'] for r in b):6.2f}"
              f" {sum(r['osc'] for r in b):8.2f}")
    print(f"   other end reasons: {dict(collections.Counter(r['end'] for r in rs if r['end'] not in ('solved_submit', 'model_stopped', 'budget_tokens')))}")
print("\n== per task (rerun sessions: tokens k / end / score, original 200k score in brackets when > 0)")
E = {"solved_submit": "acc", "model_stopped": "stop", "budget_tokens": "CAP"}
by = collections.defaultdict(list)
for r in rows:
    by[r["t"]].append(r)
for t in sorted(by, key=lambda t: (-len(by[t]), t)):
    rs = sorted(by[t], key=lambda r: r["src"])
    pts = sum(r["sc"] for r in rs)
    cells = [f"{r['src'].replace('clean_', '')}:{r['tok'] / 1e3:.0f}/{E.get(r['end'], r['end'])}/{r['sc']:.2g}"
             + (f"({r['osc']:.2g})" if r["osc"] else "") for r in rs]
    print(f"{t} n={len(rs):2d} pts={pts:4.1f}  " + "  ".join(cells))
print("\n== per task summary: sessions, tokens min / median / max, accepted / stopped / 500k cap, rerun points, original points")
import statistics
for t in sorted(by, key=lambda t: (-len(by[t]), t)):
    rs = by[t]
    tk = sorted(r["tok"] for r in rs)
    c = collections.Counter(r["end"] for r in rs)
    print(f"| {t} | {len(rs)} | {tk[0] / 1e3:.0f} / {statistics.median(tk) / 1e3:.0f} / {tk[-1] / 1e3:.0f}k | "
          f"{c['solved_submit']} / {c['model_stopped']} / {c['budget_tokens']} | {sum(r['sc'] for r in rs):.2f} | "
          f"{sum(r['osc'] for r in rs):.2f} | {sum(max(0, r['tok'] - 2e5) for r in rs) / 1e6:.2f}M |")
