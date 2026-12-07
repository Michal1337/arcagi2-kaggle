#!/usr/bin/env bash
# scripts/local/eval.sh NAME ARM GPUS [MASK]: one eval-120 run on the RTX PRO 6000 server - a private patched copy of
# the runtime's vllm package (apply_patches.py, the arm's set), one TP server on GPUS ("0,1" = TP2), the harness
# (eval_session.py: all 120 tasks, A_CONC sessions, A_BUDGET s per task), then the score. ARM: noq | q (env.sh).
# MASK: an expert mask in this repo's ARC_EXPERT_MASK format ({"layers": {L: [ids]}}; prune/to_arc_mask.py makes
# one from a prune/masks.py mask): the router never picks those experts (all weights still loaded).
# PIN_DUMP=1: the reply-pin cases (pin on + debug) to pin_cases.jsonl, for scripts/local/probe.sh.
# PRUNE=MASK.json: load-time pruning with per-layer counts (a prune/masks.py mask {L: [pruned ids]}; arcagi3's
# expert-prune, group prune): the pruned experts are never loaded, the freed memory goes to the KV cache.
# KVQ=nvfp4: plain NVFP4 KV (VLLM_ARC3_QSA_KV_INT / _MTP empty, as arcagi3's nvfp4 variant) instead of the eval
# profile's INT KV (K5/V6, MTP K7/V4 - the Kaggle submission's).
# A_SUBMITS=2: the harness's 2-submit mode (v18's two answer slots; default 1 = single submit).
# ROUTE_SINGLE=tau: singleton routing (arcagi3 route-core, group single; ROUTE_PROTECT=3, ROUTE_SUBST=1 defaults).
# STATS=1: router statistics (rstats.pt + .start.pt + .snaps/, for prune/masks.py). A_LIMIT=N: the first N tasks
# (smoke test, e.g. A_LIMIT=2 A_BUDGET=600 A_CONC=2).
# Writes $AOUT/runs/NAME/: status (progress + the score), vllm.log, shard_0.{json,log}, traces/, rt/ (the patched vllm).
# Launch detached:  setsid nohup $ARCAGI/scripts/local/eval.sh NAME ARM GPUS [MASK] > /dev/null 2>&1 < /dev/null &
# Stop:             $ARCAGI/scripts/local/stop.sh NAME GPUS
set -uo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
NAME=${1:?NAME} ARM=${2:?ARM} GPUS=${3:?GPUS} MASK=${4:-}
OUT=$AOUT/runs/$NAME ST=$AOUT/runs/$NAME/status
[ -e $OUT ] && { echo "$OUT exists: pick another NAME"; exit 1; }
[ -z "$MASK" ] || [ -s "$MASK" ] || { echo "mask $MASK not found"; exit 1; }
[ -z "${PRUNE:-}" ] || [ -s "$PRUNE" ] || { echo "prune mask $PRUNE not found"; exit 1; }
for f in $AMODEL/config.json $ADATA/arc-agi_evaluation_challenges.json $AVENV/bin/python; do
  [ -e $f ] || { echo "missing $f (scripts/local/setup.sh)"; exit 1; }
done
arm_config $ARM || exit 1
mkdir -p $OUT/traces
PORT=$(port_of $GPUS)
log() { echo "$*" >> $ST; }
log "start $(date +%T) $(date +%F) arm=$ARM gpus=$GPUS port=$PORT mask=${MASK:-none} prune=${PRUNE:-none} kv=${KVQ:-int} submits=${A_SUBMITS:-1} single=${ROUTE_SINGLE:-off} stats=${STATS:-0} conc=$A_CONC budget=$([ -n "$A_BUDGET_TOKENS" ] && echo ${A_BUDGET_TOKENS}tok || echo ${A_BUDGET}s) ctx=$A_CTX trim=${A_TRIM_KEEP:-0.6} pin=${A_REPLY_PIN:-arm} max_len=$A_MAX_LEN mtp=$A_MTP limit=${A_LIMIT:-all} commit=$(git -C $ARCAGI rev-parse --short HEAD 2>/dev/null)$(git -C $ARCAGI diff --quiet 2>/dev/null || echo +dirty)"
curl -sf -m 5 localhost:$PORT/v1/models > /dev/null && { log "FAILED port $PORT already served"; exit 1; }
SPID=""
cleanup() { [ -n "$SPID" ] && stop_server $GPUS; }
trap cleanup EXIT

# the runtime: a private copy of the vllm package with the arm's patches
mkdir -p $OUT/rt && cp -r --preserve=timestamps $SITE/vllm $OUT/rt/vllm || { log "FAILED runtime copy"; exit 1; }
python3 $AP $OUT/rt "${PARGS[@]}" > $OUT/patches.log 2>&1 || { log "FAILED patches: $(tail -3 $OUT/patches.log | tr '\n' ' ')"; exit 1; }
log "patches: $(tail -1 $OUT/patches.log | cut -c1-200)"

extra=()
[ -n "$MASK" ] && extra+=(ARC_EXPERT_MASK=$MASK)
[ -n "${PRUNE:-}" ] && extra+=(VLLM_ARC3_EXPERT_PRUNE=$PRUNE)
[ -n "${ROUTE_SINGLE:-}" ] && extra+=(VLLM_ARC3_ROUTE_SINGLE=$ROUTE_SINGLE VLLM_ARC3_ROUTE_SINGLE_PROTECT=${ROUTE_PROTECT:-3}
                                     VLLM_ARC3_ROUTE_SUBST=${ROUTE_SUBST:-1})
case "${KVQ:-int}" in
  int) ;;
  nvfp4) extra+=(VLLM_ARC3_QSA_KV_INT= VLLM_ARC3_QSA_KV_INT_MTP=) ;;   # (start_server: these follow ARM_ENV and win)
  *) log "FAILED KVQ=$KVQ (int | nvfp4)"; exit 1 ;;
esac
[ "${STATS:-0}" = 1 ] && extra+=(ARC_ROUTER_STATS=$OUT/rstats.pt)
[ "${PIN_DUMP:-0}" = 1 ] && extra+=(ARC_REPLY_PIN_DUMP=$OUT/pin_cases.jsonl)   # (the reply-pin cases, pin_probe.py)
SPID=$(start_server $NAME $GPUS $OUT/rt $OUT/vllm.log "${extra[@]}")
t0=$(date +%s) pat="cli.main serve .*--port $PORT"
sleep 5
until curl -sf -m 5 localhost:$PORT/v1/models > /dev/null; do
  pgrep -f "$pat" > /dev/null || { log "FAILED server died: $(grep -E 'Error|error' $OUT/vllm.log | tail -2 | cut -c1-200)"; exit 1; }
  (( $(date +%s) - t0 > 3600 )) && { log "FAILED server not up in 3600 s"; exit 1; }
  sleep 15
done
t_up=$(date +%s)
log "up $(date +%T) after $(( t_up - t0 )) s: $(grep -oE 'GPU KV cache size: [0-9,]+ tokens' $OUT/vllm.log | head -1); $(grep -oE 'Model loading took [0-9.]+ GiB' $OUT/vllm.log | head -1); $(grep -c '\[expert mask\]' $OUT/vllm.log) masked layers"
if [ "${STATS:-0}" = 1 ]; then   # the start snapshot: the first dump after the server is up (startup runs + < 60 s)
  for i in $(seq 1 150); do [ -e $OUT/rstats.pt ] && [ $(stat -c %Y $OUT/rstats.pt) -ge $t_up ] && break; sleep 2; done
  [ -e $OUT/rstats.pt ] && cp $OUT/rstats.pt $OUT/rstats.start.pt && log "stats start snapshot $(date +%T)"
fi

ids=()
[ -n "${A_LIMIT:-}" ] && ids=(--task-ids "$(python3 -c "import json; print(','.join(sorted(json.load(open('$ADATA/arc-agi_evaluation_challenges.json')))[:$A_LIMIT]))")")
(cd $ARCAGI/kaggle/src_dataset && env PYTHONUNBUFFERED=1 OPENAI_API_KEY=local-dummy OPENBLAS_NUM_THREADS=1 \
   OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:scripts $AVENV/bin/python scripts/eval_session.py \
   --tasks $ADATA/arc-agi_evaluation_challenges.json --solutions $ADATA/arc-agi_evaluation_solutions.json \
   --provider openai --base-url http://127.0.0.1:$PORT/v1 --model flashnext "${ids[@]}" \
   --concurrency $A_CONC --budget-seconds $A_BUDGET ${A_BUDGET_TOKENS:+--budget-tokens $A_BUDGET_TOKENS} ${A_SUBMITS:+--submits $A_SUBMITS} \
   --schedule fixed --gate-quantum 0 \
   --max-completion-tokens 32768 --preserve-thinking on --enable-thinking on --reasoning-effort xhigh \
   --sampling thinking --context-tokens $A_CTX --max-model-len $A_MAX_LEN --final-feedback on \
   --preview-images off --trim-keep ${A_TRIM_KEEP:-0.6} --save-traces $OUT/traces --out $OUT/shard_0.json \
   > $OUT/shard_0.log 2>&1 < /dev/null)
log "harness exit $? $(date +%T)"
log "throughput: $(grep -h 'Avg generation throughput' $OUT/vllm.log | tail -1 | cut -c1-160)"
log "mean acceptance length: $(grep -oE 'Mean acceptance length: [0-9.]+' $OUT/vllm.log | tail -30 | awk '{s+=$4; n++} END {if (n) printf "%.2f", s/n}')"
log "preemptions: $(curl -s -m 3 localhost:$PORT/metrics | grep -E '^vllm:num_preemptions' | awk '{s+=$2} END {print s+0}')"
stop_server $GPUS; SPID=""
python3 $ARCAGI/scripts/local/progress.py $NAME >> $ST 2>&1
log "DONE $(date +%T)"
