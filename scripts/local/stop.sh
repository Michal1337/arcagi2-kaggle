#!/usr/bin/env bash
# scripts/local/stop.sh NAME GPUS: stop an eval.sh run - the job script, its harness, its server.
source "$(cd "$(dirname "$0")" && pwd)/env.sh"
NAME=${1:?NAME} GPUS=${2:?GPUS}
job="local/eval.sh $NAME "; harness="save-traces $AOUT/runs/$NAME/traces"   # (patterns from variables: never this command)
for pat in "$job" "$harness"; do
  for pid in $(pgrep -f "$pat"); do [ "$pid" != "$$" ] && kill -TERM $pid 2>/dev/null; done
done
stop_server $GPUS
echo "$(date +%T) STOPPED by stop.sh" >> $AOUT/runs/$NAME/status
