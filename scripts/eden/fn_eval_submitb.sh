#!/bin/bash
# eval-120 on the SUBMISSION-B serving (= Kaggle v17: mask96 + the speed package with exact scales -- Marlin W8A16
# projections, dense W8A16, BF16-grid scales; INT K5/V6 KV, balanced 96k LM head) for any harness commit, on any of
# Eden's three topologies. The env is the one of the 843554f3 speedpkgx references (jobs 1887970-73, r1/r2 h200x1,
# r3 mig4g, r4 mig3g): a new run pairs with them. Run on the Eden login node from anywhere:
#
#   bash fn_eval_submitb.sh <harness-commit> <run-suffix> <topo> [<topo> ...]     topo = mig4g | mig3g | h200x1 | h100x4 | h100x2
#   e.g. bash fn_eval_submitb.sh aafeabfe r2 mig4g mig3g h200x1
#
# PRUNE=<mask name> (default mask96; 2026-10-21, user: "prunning main experts more is also possible ... we can test like
# 112"): results/prune/<name>.json as the router mask, the name in the tag. PRUNE=none (2026-10-25, user: "lets do
# unprunned model but with all the speed hacks"): no router mask -- every expert of MODEL's checkpoint; the tag names
# the model (MODEL=nvidia -> nvidia512). TLIM: the sbatch time limit (06:00:00).
# PATCH_PROFILE=eval | kaggle (2026-10-28, user: "consolidate and keep current option and kaggle option for patches"):
# the patch set + switches from kaggle/flashnext_patches/registry.py -- eval (default) = every reference so far,
# kaggle = the v25 kernel's set (load-time pruning instead of the router mask; tag ..._kagglepx_... not _speedpkgx_).
# PATCHES_ADD="a b" / SERVER_ENV_ADD="K=V ..." (2026-10-21, user "do that" -> the INT8 projections eval pair:
# PATCHES_ADD=online_wq_patch SERVER_ENV_ADD=ARC_WQ=int8): more patches or registry groups (cache, fullstack) /
# server env after the profile's.
# The harness must be checked out at $M/arcagi_<commit> (git worktree of $M/arcagi; new commits arrive as a bundle:
# git bundle create h.bundle <base>..<branch>, scp, git -C $M/arcagi fetch h.bundle <branch>:<branch>,
# git -C $M/arcagi worktree add --detach ../arcagi_<commit> <commit>). Overrides: CONC (16), BUDGET_S (7200).
# CONC also sets the server's --max-num-seqs (fn_session_eden SEQS, overridable) since 2026-10-22: c32 runs before
# that decoded 16 with 16 queued, so a c32 run now does NOT pair with the earlier c32 references.
# Any past job's full env: sacct -j <jobid> --env-vars -P -n
set -euo pipefail
M=/path/to/work
[ $# -ge 3 ] || { sed -n 2,15p "$0"; exit 1; }
COMMIT=$1 SUFFIX=$2; shift 2
[ -d "$M/arcagi_$COMMIT" ] || { echo "no harness checkout $M/arcagi_$COMMIT"; exit 1; }
cd $M/arcagi
PATCH_PROFILE=${PATCH_PROFILE:-eval}
case $PATCH_PROFILE in eval|kaggle) ;; *) echo "PATCH_PROFILE eval | kaggle"; exit 1 ;; esac
PRUNE=${PRUNE:-mask96}
if [ "$PRUNE" = none ]; then
  MASKF=""; NAME=nvidia512
else
  MASKF=$M/arcagi/results/prune/$PRUNE.json; NAME=$PRUNE
  [ -f "$MASKF" ] || { echo "no results/prune/$PRUNE.json"; exit 1; }
fi
export MASK=$MASKF HARNESS=$M/arcagi_$COMMIT FP8_DENSE=1 KV_DTYPE=nvfp4 \
  BUDGET_S=${BUDGET_S:-7200} CONC=${CONC:-16} PATCH_PROFILE=$PATCH_PROFILE \
  EXTRA_PATCHES="${PATCHES_ADD:-}" SERVER_ENV="${SERVER_ENV_ADD:-}"
PX=speedpkgx; [ "$PATCH_PROFILE" = kaggle ] && PX=kagglepx   # (the tag says which patch set served)
for topo in "$@"; do
  case $topo in
    mig4g)  tp=2 res=(--gres=gpu:h200_4g.71gb:4 --cpus-per-task=48 --mem=400G) ;;
    mig3g)  tp=2 res=(--gres=gpu:h200_3g.71gb:4 --cpus-per-task=48 --mem=400G) ;;
    h200x1) tp=1 res=(--gres=gpu:h200:1 --cpus-per-task=32 --mem=300G) ;;
    # (2026-10-23, user: "queue the jobs correctly there are free gpus": hopper's H100s, same sm_90 as the H200s;
    # two TP2 servers like the MIG topologies, -p overrides fn_session_eden's hopper-2)
    h100x4) tp=2 res=(-p hopper --gres=gpu:h100:4 --cpus-per-task=48 --mem=400G) ;;
    # (2026-10-25, user "just use 2 h100s": the account's H100 cap is 5) one TP2 server on 2 H100s
    h100x2) tp=2 res=(-p hopper --gres=gpu:h100:2 --cpus-per-task=32 --mem=300G) ;;
    *) echo "unknown topo $topo (mig4g | mig3g | h200x1 | h100x4 | h100x2)"; exit 1 ;;
  esac
  tag=fn_eval120_mtp3_${NAME}_${topo}_${PX}_${SUFFIX}_${COMMIT}
  [ -e "$M/arcagi/results/flashnext/$tag" ] && { echo "results/flashnext/$tag exists -- pick another suffix"; exit 1; }
  id=$(TP=$tp TAG=$tag sbatch --parsable "${res[@]}" -t ${TLIM:-06:00:00} scripts/eden/fn_session_eden.sbatch)
  echo "$id $topo $tag"
done
