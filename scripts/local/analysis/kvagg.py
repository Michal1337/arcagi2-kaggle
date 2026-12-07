"""kvagg.py F.json ... (kvdump.py of both hosts): KV use and token use per config (r5ana.py's CONF) and per 500k
rerun job. busy = the first to the last 10 s window with >= 75% of the run's full concurrency running (min(conc, the
most that ran)); tail = after it. KV per session = use% x pool / running (the GDN state included, as the pool counts
it)."""
import json
import statistics
import sys

runs = {}
for f in sys.argv[1:]:
    runs |= json.load(open(f))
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


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def stats(r):
    w = [x for x in r["win"] if x[3] > 0]
    if not w or not r["pool"]:
        return None
    pool, mx = r["pool"], max(x[3] for x in w)
    full = min(r["conc"], mx) if r["conc"] else mx
    hi = [i for i, x in enumerate(w) if x[3] >= 0.75 * full]
    busy, tail = w[hi[0]:hi[-1] + 1], w[hi[-1] + 1:]
    pk = max(w, key=lambda x: x[5])
    per = [x[5] / 100 * pool / x[3] for x in busy]
    pmax = max(w, key=lambda x: x[5] / 100 * pool / x[3])
    wait = [x for x in w if x[0] > 3 and x[4] > 0]
    gfull = [x[2] for x in busy if x[3] >= 0.9 * full]
    return dict(pool=pool, conc=r["conc"], ctx=r["ctx"], mx=mx, dur=w[-1][0], busy_end=busy[-1][0],
                peak=pk[5], peak_t=pk[0], peak_run=pk[3], peak_wait=pk[4], p95=pct([x[5] for x in busy], .95),
                med=pct([x[5] for x in busy], .5), per_peak=pk[5] / 100 * pool / pk[3], per_p95=pct(per, .95),
                per_med=pct(per, .5), per_max=pmax[5] / 100 * pool / pmax[3], per_max_run=pmax[3],
                wait_win=len(wait), wait_max=max((x[4] for x in wait), default=0), pre=r["preempt"],
                gen_full=statistics.mean(gfull) if gfull else 0,
                gen_tail=statistics.mean(x[2] for x in tail) if tail else 0, tok=r["tok"])


def k(x):
    return f"{x / 1e3:.0f}k"


def row(label, ss):
    m = lambda key: statistics.mean(s[key] for s in ss)   # noqa: E731
    tok = [t for s in ss for t in s["tok"]]
    return (f"| {label} | {len(ss)} | {m('pool') / 1e6:.2f}M | {m('conc'):.0f} | {m('ctx') / 1e3:.0f}k | "
            f"{min(s['peak'] for s in ss):.0f}-{max(s['peak'] for s in ss):.0f}% @{m('peak_t'):.0f}m | {m('p95'):.0f}% / {m('med'):.0f}% | "
            f"{m('peak_run'):.0f} (w {max(s['peak_wait'] for s in ss)}) | {k(m('per_peak'))} / {k(m('per_p95'))} / {k(m('per_med'))} | "
            f"{k(max(s['per_max'] for s in ss))} | {sum(s['wait_win'] for s in ss)} (max {max(s['wait_max'] for s in ss)}) | "
            f"{m('gen_full'):.0f} / {m('gen_tail'):.0f} | {m('busy_end'):.0f} / {m('dur'):.0f}m | "
            f"{k(pct(tok, .5))} / {k(pct(tok, .9))} / {k(max(tok))} |")


HDR = ("| config | runs | pool | conc | ctx | peak KV (min into run) | busy p95 / median | running at peak (waiting) | "
       "KV per session peak / p95 / median | max per session | waiting windows | gen tok/s full / tail | "
       "busy end / run length | gen tokens per session median / p90 / max |\n|" + "---|" * 14)
print(HDR)
for label, names in CONF:
    ss = [s for s in (stats(runs[n]) for n in names if n in runs) if s]
    if ss:
        print(row(label, ss))
print("\n500k rerun jobs (DONE)\n" + HDR)
for n in sorted(x for x in runs if x.startswith("r5_")):
    s = stats(runs[n])
    if s:
        print(row(n, [s]))
print("\nper run: name pool conc mx peak% @min run(wait) per-session peak/p95/max(running) pre-lines")
for n in sorted(runs):
    s = stats(runs[n])
    if s:
        print(f"  {n:18s} {s['pool'] / 1e6:5.2f}M c{s['conc']:3d} mx{s['mx']:3d} {s['peak']:5.1f}% @{s['peak_t']:5.0f}m "
              f"r{s['peak_run']}(w{s['peak_wait']}) {k(s['per_peak'])}/{k(s['per_p95'])}/{k(s['per_max'])}(r{s['per_max_run']}) "
              f"pre {s['pre']} waitwin {s['wait_win']}")
