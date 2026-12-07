#!/bin/bash
# The iterative pruning loop on eval (user 2026-10-27: "continiue the prunning, next step is 2 runs with 64 pruned then 2
# runs with 128 pruned then 2 runs with 192 pruned, if 192 degrades test 160. the signs of degredation are mangled tool
# calls, looping, junk characters"). Each step = 2 eval-120 runs (harness 6204cea9, the full-stack serving + vision
# INT8 + INT8 all-reduce fake-quant, h100x2, suffixes fsvq8arq8r1/r2 = the step-0 pairing) with the step's set masked
# out of the router, then a routing count on those runs' traces WITH the set masked (ARC_EXPERT_MASK in the replay:
# the routing of the pruned model -- each pruned expert shifts the others'), and the next set = this one + the next 64
# lowest-mass experts per layer of that count (count_masks' lowest-K: the masked ones have zero mass; nesting checked).
# Per step: count_masks + prune_stability + anomaly_scan + degrade_check (vs the step-0 runs) into prune_loop_step<k>.txt.
# 192 DEGRADED -> 2 runs on 160 = 128 + the 32 lowest of the step-2 count. Run DETACHED on the Eden login node:
#   setsid nohup bash $M/prune_loop.sh <step-0 count job id> > $M/prune_loop.out 2>&1 < /dev/null &
# Every MILESTONE line marks a finished stage (a watcher can wait for them).
set -u
M=/path/to/work; A=$M/arcagi; R=$A/results/flashnext; P=$A/results/prune
SOL=$A/data/raw/arc-agi_evaluation_solutions.json
C0=${1:?step-0 count job id}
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

count() {   # $1 = mask json (absolute), $2 = "id id" of the runs, $3 = their tags -> COUNT_ID (after both runs)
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

analyze() {   # $1 = step, $2 = count job, $3 = ks, $4 = run tags to scan, $5 = extra stability args
  local npz=$A/results/routing_precision_$2/bf16/routing_arm.npz d dirs=""
  for d in $4; do dirs="$dirs $R/$d"; done
  (cd $A && srun -A your-account -p short -c 8 --mem 96G -t 01:00:00 bash -c "
    python3 scripts/eden/count_masks.py $npz $P/p512_count_step$1 --k $3 --tag step$1_6204cea9_fsvq8arq8 | grep -v ' vs '
    python3 scripts/eden/prune_stability.py $npz --runs 2 --k $3 --splits 50 $5
    python3 $M/anomaly_scan.py $SOL $dirs" ) > $M/prune_loop_step$1.txt 2>&1
  cat $M/prune_loop_step$1.txt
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

# ---- step 0 (unpruned): its count, sets, stability, scan ----
log "step 0: waiting for count $C0"
counted $C0
analyze 0 $C0 32,64,160,176 "$T0" "--compare $A/results/routing_precision_1925262/bf16/routing_arm.npz $A/results/routing_precision_1925276/bf16/routing_arm.npz"
cp $P/p512_count_step0/allmass_u64.prune.json $P/step1_u64.json || { log "STOP: no step-0 u64 set"; exit 1; }
log "MILESTONE step 0 analysed -> step1_u64"

prev=$P/step1_u64.json
for step in 1 2; do
  K=$((64 * step)); name=step${step}_u$K; next=$((K + 64))
  runs $name; ids=$RUN_IDS
  count $P/$name.json "$ids" "$(tags $name)"
  log "MILESTONE step $step queued: runs$ids, count $COUNT_ID"
  counted $COUNT_ID
  ks=$next; [ $step = 2 ] && ks=160,192
  analyze $step $COUNT_ID $ks "$T0 $(tags $name)" ""
  gate $M/prune_loop_step$step.txt ${name}_
  cp $P/p512_count_step$step/allmass_u$next.prune.json $P/step$((step + 1))_u$next.json || { log "STOP: no u$next set"; exit 1; }
  nested $prev $P/step$((step + 1))_u$next.json || { log "STOP: step $((step + 1)) set not nested"; exit 1; }
  [ $step = 2 ] && { cp $P/p512_count_step2/allmass_u160.prune.json $P/step3_u160.json; nested $prev $P/step3_u160.json || exit 1; }
  prev=$P/step$((step + 1))_u$next.json
  log "MILESTONE step $step analysed -> $(basename $prev)"
done

# ---- step 3: 192, and 160 if 192 degrades ----
runs step3_u192; ids=$RUN_IDS
log "MILESTONE step 3 queued: runs$ids"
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
