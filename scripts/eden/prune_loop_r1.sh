#!/bin/bash
# The pruning loop from step 2 on, with step 2's count on run 1 ALONE (user 2026-10-28: "do the count job after r1"):
# prune_loop.sh's driver (waiting on count 1933854 = both step-2 runs) is stopped and that count cancelled; here the
# routing count runs on step-2 run 1's traces with step2_u128 masked as soon as run 1 ends, and the 192 set (+ the 160
# fallback) comes from it -- a set from one run differs from a two-run one by ~2 experts per layer (prune_stability on the
# step-0 / step-1 counts: 1.1-2.0 run vs run). Step 3 = prune_loop.sh's: 2 runs on 192, 160 if 192 degrades. Step 2's
# run 2 keeps running; its anomaly scan + gate run when it ends. The functions are prune_loop.sh's. Run DETACHED on the
# Eden login node:
#   setsid nohup bash $M/prune_loop_r1.sh > $M/prune_loop_r1.out 2>&1 < /dev/null &
set -u
M=/path/to/work; A=$M/arcagi; R=$A/results/flashnext; P=$A/results/prune
SOL=$A/data/raw/arc-agi_evaluation_solutions.json
R1=${1:-1933852}; R2=${2:-1933853}   # step 2's runs
T0="fn_eval120_mtp3_nvidia512_h100x2_speedpkgx_fsvq8arq8r1_6204cea9 fn_eval120_mtp3_nvidia512_h100x2_speedpkgx_fsvq8arq8r2_6204cea9"
log() { echo "[$(date '+%m-%d %H:%M')] $*"; }
wait_jobs() { while :; do local n=0 j; for j in "$@"; do [ -n "$(squeue -h -j $j -o %T 2>/dev/null)" ] && n=1; done; [ $n = 0 ] && return; sleep 120; done; }
state() { sacct -j $1 -X -n -o State | head -1 | tr -d ' '; }
tags() { echo "fn_eval120_mtp3_$1_h100x2_speedpkgx_fsvq8arq8r1_6204cea9 fn_eval120_mtp3_$1_h100x2_speedpkgx_fsvq8arq8r2_6204cea9"; }

runs() {   # $1 = the set's name (results/prune/<name>.json) -> RUN_IDS
  RUN_IDS=""
  local s out
  for s in fsvq8arq8r1 fsvq8arq8r2; do
    out=$(env -u ARC_EXPERT_MASK MODEL=nvidia PRUNE=$1 PATCHES_ADD="online_wq_patch vision_tower_patch ar_fakequant_patch" \
      SERVER_ENV_ADD="ARC_WQ=int8 ARC_LM_HEAD_FP8=int8 ARC_DRAFT_HEAD_FP8=1 ARC_DRAFT_HEAD_SPLIT=1 VLLM_ARC3_GDN_RECOVERSSM=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 ARC_VISION_WQ=int8 ARC_VISION_DROP=1 ARC_AR_FAKEQ=int8" \
      SERVER_FLAGS="--prefix-match-unit 128 --max-num-batched-tokens 2560" bash $M/fn_eval_submitb.sh 6204cea9 $s h100x2 2>&1) \
      || { log "SUBMIT FAILED $1 $s: $out"; exit 1; }
    log "  run $out"
    RUN_IDS="$RUN_IDS $(echo "$out" | tail -1 | awk '{print $1}')"
  done
}

count() {   # $1 = mask json (absolute), $2 = "id id" of the runs, $3 = their tags -> COUNT_ID (after the runs)
  local tr="" t
  for t in $3; do tr="$tr $R/$t/traces"; done
  COUNT_ID=$(cd $A && env ARC_EXPERT_MASK=$1 MASK_FILE=$1 ARC_ROUTING_TP=2 NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1 EXPERTS=512 \
    ARMS=bf16 LIMIT=0 EVERY=64 SRC_MODEL=$M/llms/Qwen3.8-Flash-Next-NVFP4 TOOLS_HARNESS=$M/arcagi_6204cea9 TRACES="${tr# }" \
    sbatch --parsable -p hopper --gres=gpu:h100:2 --cpus-per-task=16 --mem=300G \
    --dependency=afterany:$(echo $2 | tr ' ' ':') -J count-eval -t 03:00:00 scripts/eden/routing_precision_eden.sbatch)
  log "  count $COUNT_ID (mask $(basename $1), after runs $2)"
}

counted() {   # $1 = count job: COMPLETED, and with a mask its replay must route 0% onto the masked experts
  wait_jobs $1
  [ "$(state $1)" = COMPLETED ] || { log "STOP: count $1 $(state $1)"; tail -5 $A/logs/fn_routeprec_$1.log; exit 1; }
  local line; line=$(grep -m1 "routing on the mask's experts" $A/logs/fn_routeprec_$1.log)
  log "  count $1: ${line##*experts: }"
  case "$line" in *"all 0.0000%"*) ;; *) log "STOP: count $1 routed onto masked experts (mask not applied?)"; exit 1 ;; esac
}

scan() {   # $1 = label, $2 = run tags -> appends anomaly_scan lines to prune_loop_<label>.txt
  local d dirs=""
  for d in $2; do dirs="$dirs $R/$d"; done
  (cd $A && srun -A your-account -p short -c 8 --mem 32G -t 00:45:00 python3 $M/anomaly_scan.py $SOL $dirs) >> $M/prune_loop_$1.txt 2>&1
}

gate() {   # $1 = scan file, $2 = candidate name regex -> prints the verdict; 0 OK, 2 DEGRADED, else the scan failed
  python3 $A/scripts/eden/degrade_check.py $1 --ref "^h100x2_fsvq8arq8r[12]_6204cea9" --cand $2
}

nested() {   # $1 = previous set, $2 = new set: every previous expert is in the new set, per layer
  python3 -c "
import json, sys
a, b = (json.load(open(f))['layers'] for f in sys.argv[1:3])
bad = [l for l in a if not set(a[l]) <= set(b[l])]
print('nested ok' if not bad else f'NOT NESTED in {len(bad)} layers'); sys.exit(1 if bad else 0)" $1 $2
}

# ---- step 2: the count on run 1, the 192 / 160 sets ----
count $P/step2_u128.json "$R1" "$(tags step2_u128 | cut -d' ' -f1)"
log "MILESTONE step 2 count queued on run 1 alone: $COUNT_ID"
counted $COUNT_ID
npz=$A/results/routing_precision_$COUNT_ID/bf16/routing_arm.npz
(cd $A && srun -A your-account -p short -c 8 --mem 96G -t 01:00:00 bash -c "
  python3 scripts/eden/count_masks.py $npz $P/p512_count_step2 --k 160,192 --tag step2r1_6204cea9_fsvq8arq8 | grep -v ' vs '
  python3 scripts/eden/prune_stability.py $npz --runs 1 --k 160,192 --splits 50" ) > $M/prune_loop_step2.txt 2>&1
cat $M/prune_loop_step2.txt
for k in 192 160; do
  cp $P/p512_count_step2/allmass_u$k.prune.json $P/step3_u$k.json || { log "STOP: no u$k set"; exit 1; }
  nested $P/step2_u128.json $P/step3_u$k.json || { log "STOP: step3_u$k not nested"; exit 1; }
done
log "MILESTONE step 2 analysed (run 1 only) -> step3_u192.json, step3_u160.json"

# ---- step 3: 192 now; step 2's scan once its run 2 ends; 160 if 192 degrades ----
runs step3_u192; ids=$RUN_IDS
log "MILESTONE step 3 queued: runs$ids"
wait_jobs $R2
scan step2 "$T0 $(tags step2_u128)"
grep -E "^(h100x2|step2)" $M/prune_loop_step2.txt
gate $M/prune_loop_step2.txt step2_u128_
log "MILESTONE step 2 scanned (both runs)"
wait_jobs $ids
scan step3 "$T0 $(tags step3_u192)"
cat $M/prune_loop_step3.txt
gate $M/prune_loop_step3.txt step3_u192_; rc=$?
[ $rc = 0 ] && { log "MILESTONE step 3 OK at 192 -- loop done"; exit 0; }
[ $rc = 2 ] || { log "STOP: step-3 scan / gate failed (rc $rc)"; exit 1; }
log "step 3: 192 DEGRADED -> 160"
runs step3_u160; ids=$RUN_IDS
log "MILESTONE step 3b queued (160): runs$ids"
wait_jobs $ids
scan step3b "$T0 $(tags step3_u160)"
cat $M/prune_loop_step3b.txt
gate $M/prune_loop_step3b.txt step3_u160_
log "MILESTONE step 3b done -- loop done"
