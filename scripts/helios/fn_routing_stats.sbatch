#!/bin/bash
#SBATCH -A your-gpu-account
#SBATCH -p plgrid-gpu-gh200
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem 120G
#SBATCH -t 01:30:00
#SBATCH -J fn-routing
#SBATCH --exclude=x1002c0s5b1n0,x1002c1s3b0n0,x1002c6s4b0n0
#SBATCH -o /path/to/scratch/logs/fn_routing_%j.log
# Expert routing of REAP-448 on recorded harness sessions (scripts/helios/fn_routing_stats.py, user 2026-10-06):
# one GH200, the serving runtime of fn_serve_helios.sh, a prefill-only replay of each session up to its first trim.
#   env: TRACES (a run's traces dir) OUT (results dir) CODE (dir holding fn_routing_stats.py + tools.json) LIMIT
#        SITE (vllm site, e.g. $F/rt_site_prune) EXTRA_ENV (e.g. ARC_EXPERT_MASK=...) MASK (fail unless that
#        mask's experts are never chosen: expert_mask_patch.py live)
source /etc/profile   # before set -u: the profile reads unset variables (HISTCONTROL)
set -u
S=/path/to/scratch
source $S/fn/repo/scripts/helios/fn_serve_helios.sh
CODE=${CODE:-$F/routing}
TRACES=${TRACES:-$F/results/fn_eval120_reap_2f959470/traces}
OUT=${OUT:-$F/results/routing_2f959470}
mkdir -p $OUT
echo "fn-routing: traces=$TRACES out=$OUT node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} start=$(date -Is)"
[ -f $SIF ] && [ -f $SITE/.done ] || { echo "ROUTING_FAILED run fn_setup_helios.sbatch first"; exit 1; }
EXTRA_ENV="VLLM_ALLOW_INSECURE_SERIALIZATION=1 ${EXTRA_ENV:-}" fn_exec $SITE ${CUDA_VISIBLE_DEVICES:-0} \
  python3 $CODE/fn_routing_stats.py --model $REAP --traces $TRACES --tools $CODE/tools.json --out $OUT \
  --limit ${LIMIT:-0} ${MASK:+--check-mask $MASK}
rc=$?
echo "fn-routing end=$(date -Is) rc=$rc"
exit $rc
