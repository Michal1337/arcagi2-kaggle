#!/usr/bin/env bash
# rerun500.sh JOB GPUS SRC...: the budget-capped tasks of finished eval runs (end_reason budget_tokens at 200k;
# ~/arc3/rerun500/ids/SRC.json from r5ids.py) rerun with a 500k token budget under each run's own config: one server
# for the job (the sources must share its config: arm, prune mask, KV, singleton tau, context, reply pin) with
# max-num-seqs = all their capped tasks, and one harness per source (its submits / trim / capped ids, all started at
# once). eval.sh's server and harness lines otherwise. Out: ~/arc3/rerun500/runs/JOB/ (status, vllm.log, SRC/shard_0.json).
set -uo pipefail
JOB=${1:?JOB} GPUS=${2:?GPUS}; shift 2; SRCS=("$@")
HERE=$(cd "$(dirname "$0")" && pwd) D=~/arc3/rerun500 OUT=~/arc3/rerun500/runs/$JOB ST=~/arc3/rerun500/runs/$JOB/status
[ -e $OUT ] && { echo "$OUT exists"; exit 1; }
log() { mkdir -p $OUT; echo "$*" >> $ST; }   # (R5_DRY=1: the job's config on stdout, nothing written or started)
[ -n "${R5_DRY:-}" ] && log() { echo "$*"; }
field() {  # SRC -> arm prune kv single ctx submits trim pin ids (the defaults for start lines older than the field)
  python3 - "$D/ids/$1.json" <<'EOF'
import json, re, sys
d = json.load(open(sys.argv[1])); s = d["start"]
g = lambda k, dflt: (re.search(rf"\b{k}=(\S+)", s) or [None, dflt])[1]
pin = g("pin", "1")
print(g("arm", "?"), g("prune", "none"), g("kv", "int"), g("single", "off"), g("ctx", "?"), g("submits", "1"),
      g("trim", "0.6"), "1" if pin == "arm" else pin, ",".join(d["capped"]) or "-")
EOF
}
declare -A SUB TRIM IDS N
total=0 key0=""
for s in "${SRCS[@]}"; do
  [ -s $D/ids/$s.json ] || { log "FAILED no ids for $s"; exit 1; }
  read -r arm pr kv sg ctx sub trim pin ids <<< "$(field $s)"
  key="$arm $pr $kv $sg $ctx $pin"
  [ -z "$key0" ] && { key0=$key; read -r ARM PR KV_ SG CTX PIN <<< "$key"; }
  [ "$key" = "$key0" ] || { log "FAILED $s: server config $key != $key0"; exit 1; }
  [ "$ids" = - ] && ids=""
  SUB[$s]=$sub TRIM[$s]=$trim IDS[$s]=$ids N[$s]=$(tr , '\n' <<< "$ids" | grep -c .)
  total=$(( total + N[$s] ))
done
[ $total -gt 0 ] || { log "DONE nothing capped"; exit 0; }
# the singleton rule runs on the router-topk-triton path only (<= 128 rows = 32 sessions at MTP 3)
[ "$SG" != off ] && [ $total -gt 32 ] && { log "FAILED singleton job with $total sessions (> 32)"; exit 1; }
export A_CTX=$CTX A_CONC=$total A_BUDGET_TOKENS=500000 A_REPLY_PIN=$PIN
[ "$PR" != none ] && export PRUNE=$PR
[ "$KV_" = nvfp4 ] && export KVQ=nvfp4
[ "$SG" != off ] && export ROUTE_SINGLE=$SG
source $HERE/../env.sh
arm_config $ARM || { log "FAILED arm $ARM"; exit 1; }
[ -z "${PRUNE:-}" ] || [ -s "$PRUNE" ] || { log "FAILED prune mask $PRUNE not found"; exit 1; }
if [ -n "${R5_DRY:-}" ]; then
  echo "$JOB: arm=$ARM prune=$PR kv=$KV_ single=$SG ctx=$CTX pin=$PIN conc=$A_CONC max_len=$A_MAX_LEN groups=[${PARGS[*]}]"
  for s in "${SRCS[@]}"; do echo "  $s: ${N[$s]} tasks submits=${SUB[$s]} trim=${TRIM[$s]}"; done
  exit 0
fi
mkdir -p $OUT
PORT=$(port_of $GPUS)
log "start $(date +%T) $(date +%F) gpus=$GPUS port=$PORT arm=$ARM prune=$PR kv=$KV_ single=$SG ctx=$CTX pin=$PIN conc=$A_CONC budget=${A_BUDGET_TOKENS}tok max_len=$A_MAX_LEN mtp=$A_MTP commit=$(git -C $ARCAGI rev-parse --short HEAD) sources=${SRCS[*]}"
curl -sf -m 5 localhost:$PORT/v1/models > /dev/null && { log "FAILED port $PORT already served"; exit 1; }
SPID=""
cleanup() { [ -n "$SPID" ] && stop_server $GPUS; }
trap cleanup EXIT

mkdir -p $OUT/rt && cp -r --preserve=timestamps $SITE/vllm $OUT/rt/vllm || { log "FAILED runtime copy"; exit 1; }
python3 $AP $OUT/rt "${PARGS[@]}" > $OUT/patches.log 2>&1 || { log "FAILED patches: $(tail -3 $OUT/patches.log | tr '\n' ' ')"; exit 1; }
log "patches: $(tail -1 $OUT/patches.log | cut -c1-200)"
extra=()
[ -n "${PRUNE:-}" ] && extra+=(VLLM_ARC3_EXPERT_PRUNE=$PRUNE)
[ -n "${ROUTE_SINGLE:-}" ] && extra+=(VLLM_ARC3_ROUTE_SINGLE=$ROUTE_SINGLE VLLM_ARC3_ROUTE_SINGLE_PROTECT=${ROUTE_PROTECT:-3}
                                     VLLM_ARC3_ROUTE_SUBST=${ROUTE_SUBST:-1})
[ "${KVQ:-int}" = nvfp4 ] && extra+=(VLLM_ARC3_QSA_KV_INT= VLLM_ARC3_QSA_KV_INT_MTP=)
SPID=$(start_server $JOB $GPUS $OUT/rt $OUT/vllm.log "${extra[@]}")
t0=$(date +%s) pat="cli.main serve .*--port $PORT"
sleep 5
until curl -sf -m 5 localhost:$PORT/v1/models > /dev/null; do
  pgrep -f "$pat" > /dev/null || { log "FAILED server died: $(grep -E 'Error|error' $OUT/vllm.log | tail -2 | cut -c1-200)"; exit 1; }
  (( $(date +%s) - t0 > 3600 )) && { log "FAILED server not up in 3600 s"; exit 1; }
  sleep 15
done
log "up $(date +%T) after $(( $(date +%s) - t0 )) s: $(grep -oE 'GPU KV cache size: [0-9,]+ tokens' $OUT/vllm.log | head -1); $(grep -oE 'Model loading took [0-9.]+ GiB' $OUT/vllm.log | head -1)"

pids=()
for s in "${SRCS[@]}"; do
  [ ${N[$s]} -gt 0 ] || { log "harness $s: nothing capped"; continue; }
  mkdir -p $OUT/$s/traces
  (cd $ARCAGI/kaggle/src_dataset && env PYTHONUNBUFFERED=1 OPENAI_API_KEY=local-dummy OPENBLAS_NUM_THREADS=1 \
     OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:scripts $AVENV/bin/python scripts/eval_session.py \
     --tasks $ADATA/arc-agi_evaluation_challenges.json --solutions $ADATA/arc-agi_evaluation_solutions.json \
     --provider openai --base-url http://127.0.0.1:$PORT/v1 --model flashnext --task-ids "${IDS[$s]}" \
     --concurrency ${N[$s]} --budget-seconds $A_BUDGET --budget-tokens $A_BUDGET_TOKENS --submits ${SUB[$s]} \
     --schedule fixed --gate-quantum 0 \
     --max-completion-tokens 32768 --preserve-thinking on --enable-thinking on --reasoning-effort xhigh \
     --sampling thinking --context-tokens $A_CTX --max-model-len $A_MAX_LEN --final-feedback on \
     --preview-images off --trim-keep ${TRIM[$s]} --save-traces $OUT/$s/traces --out $OUT/$s/shard_0.json \
     > $OUT/$s/shard_0.log 2>&1 < /dev/null) &
  pids+=($!)
  log "harness $s: ${N[$s]} tasks submits=${SUB[$s]} trim=${TRIM[$s]}"
done
for p in "${pids[@]}"; do wait $p || log "harness pid $p exit $?"; done
log "harnesses done $(date +%T)"
log "throughput: $(grep -h 'Avg generation throughput' $OUT/vllm.log | tail -1 | cut -c1-160)"
log "preemptions: $(curl -s -m 3 localhost:$PORT/metrics | grep -E '^vllm:num_preemptions' | awk '{s+=$2} END {print s+0}')"
stop_server $GPUS; SPID=""
python3 $HERE/r5sum.py $JOB >> $ST 2>&1
log "DONE $(date +%T)"
