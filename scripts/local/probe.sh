#!/usr/bin/env bash
# scripts/local/probe.sh NAME ARM GPU CASES [pin_probe.py args]: the reply-pin replay (pin_probe.py) on its own server -
# the arm's patched runtime copy, no prefix cache (every prompt computed fresh), no MTP, the pin off on the server side
# (the probe sends token ids, which the pin never touches anyway), 4 sequences. Writes $AOUT/runs/NAME/: status,
# vllm.log, probe.log, probe.json. GPU2/3 on the jump host are another user's: never use them.
set -uo pipefail
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
NAME=${1:?NAME} ARM=${2:?ARM} GPUS=${3:?GPU} CASES=${4:?CASES}; shift 4
OUT=$AOUT/runs/$NAME ST=$AOUT/runs/$NAME/status
[ -e $OUT ] && { echo "$OUT exists: pick another NAME"; exit 1; }
[ -s "$CASES" ] || { echo "no cases in $CASES"; exit 1; }
A_REPLY_PIN=0 PIN_DEBUG=0 TAIL_DEBUG=0 arm_config $ARM || exit 1
ARM_ENV="$ARM_ENV ARC_DECODE_TAIL_UNIT=0 ARC_JUNCTION_PIN=0"   # (the cache paths off too: there is no prefix cache)
A_MTP=0 A_CONC=4
A_SERVER_FLAGS="--prefix-match-unit 128 --max-num-batched-tokens 2560 --no-enable-prefix-caching"
mkdir -p $OUT
PORT=$(port_of $GPUS)
log() { echo "$*" >> $ST; }
log "start $(date +%T) $(date +%F) probe arm=$ARM gpus=$GPUS port=$PORT cases=$CASES ($(wc -l < $CASES) cases)"
curl -sf -m 5 localhost:$PORT/v1/models > /dev/null && { log "FAILED port $PORT already served"; exit 1; }
SPID=""
cleanup() { [ -n "$SPID" ] && stop_server $GPUS; }
trap cleanup EXIT
mkdir -p $OUT/rt && cp -r --preserve=timestamps $SITE/vllm $OUT/rt/vllm || { log "FAILED runtime copy"; exit 1; }
python3 $AP $OUT/rt "${PARGS[@]}" > $OUT/patches.log 2>&1 || { log "FAILED patches: $(tail -3 $OUT/patches.log | tr '\n' ' ')"; exit 1; }
SPID=$(start_server $NAME $GPUS $OUT/rt $OUT/vllm.log)
t0=$(date +%s) pat="cli.main serve .*--port $PORT"
sleep 5
until curl -sf -m 5 localhost:$PORT/v1/models > /dev/null; do
  pgrep -f "$pat" > /dev/null || { log "FAILED server died: $(grep -E 'Error|error' $OUT/vllm.log | tail -2 | cut -c1-200)"; exit 1; }
  (( $(date +%s) - t0 > 3600 )) && { log "FAILED server not up in 3600 s"; exit 1; }
  sleep 15
done
log "up $(date +%T) after $(( $(date +%s) - t0 )) s"
python3 $ARCAGI/scripts/local/pin_probe.py $CASES $PORT --out $OUT/probe.json "$@" > $OUT/probe.log 2>&1
log "probe exit $? $(date +%T)"
grep -E "^(all|text-only|with image placeholders):|^failed cases" $OUT/probe.log >> $ST
log "DONE $(date +%T)"
