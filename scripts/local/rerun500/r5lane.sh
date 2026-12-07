#!/usr/bin/env bash
# r5lane.sh WAIT_RUN GPU: once WAIT_RUN has ended (status DONE / FAILED) and GPU is free, run rerun500.sh jobs from
# ~/arc3/rerun500/queue (lines "JOB SRC..."; the first one whose sources all have ids - r5ids.py refreshes them before
# each pick - is taken out of the queue) one after another until the queue is empty.
D=~/arc3/rerun500 R=~/arc3/arcagi_runs/runs WAIT=$1 G=$2 HERE=$(cd "$(dirname "$0")" && pwd)
log() { echo "$(date +%T) GPU$G $*" >> $D/lanes.log; }
free() { until [ "$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 2000 ]; do sleep 10; done; }
log "lane up, waiting for $WAIT"
until grep -qE "^(DONE|FAILED)" $R/$WAIT/status 2>/dev/null; do sleep 30; done
while true; do
  free
  python3 $HERE/r5ids.py
  job=$( (flock 9
    while read -r j srcs; do
      ok=1; for s in $srcs; do [ -s $D/ids/$s.json ] || ok=0; done
      [ $ok = 1 ] || continue
      echo "$j $srcs"; grep -v "^$j " $D/queue > $D/queue.tmp; mv $D/queue.tmp $D/queue; break
    done < <(grep -vE "^\s*(#|$)" $D/queue | sed 's/#.*//')) 9> $D/queue.lock)
  if [ -z "$job" ]; then
    grep -qvE "^\s*(#|$)" $D/queue || { log "queue empty, lane done"; exit 0; }
    sleep 120; continue
  fi
  log "start $job"
  bash $HERE/rerun500.sh ${job%% *} $G ${job#* }
  log "end ${job%% *}: $(grep -E '^(DONE|FAILED)' $D/runs/${job%% *}/status | tail -1)"
done
