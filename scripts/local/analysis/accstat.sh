# accstat.sh: whole-run MTP acceptance per run from vLLM's SpecDecoding interval counters (Accepted / Drafted tokens,
# per-position rates weighted by draft count), next to eval.sh's tail figure (mean of the last 30 intervals)
for d in ~/arc3/arcagi_runs/runs/clean_*/ ~/arc3/rerun500/runs/r5_*/; do
  r=$(basename $d); [ -s $d/vllm.log ] || continue
  st=$d/status; mtp=$(grep -om1 "mtp=[0-9]*" $st | cut -d= -f2); [ -n "$mtp" ] || mtp=3
  fin=$(awk -v r=$r '$1==r && $NF=="final" {print $3, $5}' $st)
  tail30=$(grep -om1 "mean acceptance length: [0-9.]*" $st | awk '{print $4}')
  cfg=$(head -1 $st | grep -oE "(arm|prune|kv|submits|single|ctx)=[^ ]*" | sed 's#prune=.*/#prune=#' | tr '\n' ' ')
  awk -v r=$r -v m=$mtp -v fin="$fin" -v t30="$tail30" -v cfg="$cfg" '
    /SpecDecoding metrics/ {
      match($0, /Accepted: [0-9]+/); a = substr($0, RSTART + 10, RLENGTH - 10)
      match($0, /Drafted: [0-9]+/); dr = substr($0, RSTART + 9, RLENGTH - 9)
      A += a; D += dr
      if (match($0, /rate: [0-9.]+, [0-9.]+, [0-9.]+/)) { n = split(substr($0, RSTART + 6, RLENGTH - 6), p, ", "); for (i = 1; i <= n; i++) P[i] += p[i] * dr / m }
    }
    END { if (D) printf "%-18s %-14s acc %.2f  tail30 %-5s  pos %.3f %.3f %.3f  drafts %5.1fM  | %s\n", r, fin, 1 + A / (D / m), t30, P[1] / (D / m), P[2] / (D / m), P[3] / (D / m), D / m / 1e6, cfg }' $d/vllm.log
done
