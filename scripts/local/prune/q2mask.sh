#!/usr/bin/env bash
# q2mask.sh STATS_DIR PREV OUT: one 2-submit ladder step's mask on main (q2chain.sh) - masks.py --prev PREV --total
# 3072 (one step) on the router stats in STATS_DIR (RUN.pt + RUN.start.pt per run; non-finite mass repaired in place,
# as arcagi_prune_chain_v3.sh). The report next to OUT (.report.json, .log).
source ~/arc3/arcagi/scripts/local/env.sh > /dev/null 2>&1
D=${1:?STATS_DIR} PREV=${2:?PREV} OUT=${3:?OUT}
PY="env PYTHONNOUSERSITE=1 PYTHONPATH=$SITE LD_LIBRARY_PATH=$SITE/torch/lib python3.12 -s"
stats=$(ls $D/*.pt | grep -v '\.start\.pt$' | sed 's/\.pt$//' | while read r; do [ -s $r.start.pt ] && echo $r; done | tr '\n' ' ')
[ -n "$stats" ] || { echo "no stats in $D"; exit 1; }
[ -s $PREV ] || { echo "no prev mask $PREV"; exit 1; }
$PY - $stats <<'EOF'
import sys, torch
n = 0
for run in sys.argv[1:]:
    for f in (run + ".pt", run + ".start.pt"):
        d = torch.load(f)
        bad = False
        for v in d["stats"].values():
            for row, e in (~torch.isfinite(v)).nonzero().tolist():
                c = v[0].double(); m = v[1].double(); ok = (c > 0) & torch.isfinite(m)
                v[1, e] = (v[0, e].double() * ((m[ok] / c[ok]).median() if ok.any() else 0.0)).to(v.dtype); n += 1; bad = True
        if bad:
            torch.save(d, f)
print(f"stats {len(sys.argv) - 1} runs, repaired {n} non-finite mass entries")
EOF
(cd $ARCAGI/scripts/local/prune && $PY masks.py --stats $stats --prev $PREV --total 3072 --out $OUT \
   --json-report ${OUT%.json}.report.json) > ${OUT%.json}.log 2>&1 || { echo "masks.py failed: $(tail -2 ${OUT%.json}.log)"; exit 1; }
echo "$(basename $OUT): $(grep -E '^wrote|share in sample' ${OUT%.json}.log | cut -c1-230 | tr '\n' ' ')"
