#!/bin/bash
# Helios twin of scripts/eden/fn_eval_submitb.sh for the FULL STACK serving on the unpruned NVIDIA checkpoint = the Eden
# runs of MODEL=nvidia PRUNE=none PATCHES_ADD=online_wq_patch + the full-stack SERVER_ENV_ADD / SERVER_FLAGS (the
# 527786d0 full-stack runs, 105.90 over 5): one TP2 server on 2 GH200s, CONC 16, all 120 tasks = Eden's h100x2 layout.
# 2026-10-26, user "queue them on helios also". Run on the Helios login node:
#   bash fn_eval_full_helios.sh <harness-commit> <run-suffix> [<job id the run waits for (afterok)>]
# Needs the harness at $F/harness_<commit> (git archive <commit> kaggle/src_dataset + a COMMIT file) and the runtime
# $SITE_RT (default $F/rt_site_v26, build_rt_helios.sh). Tag fn_eval120_mtp3_nvidia512_gh200x2_speedpkgx_<suffix>_<commit>,
# results in $F/results/<tag>. Overrides: CONC (16), BUDGET_S (7200), TLIM (06:00:00; Eden h100x2 runs took 3.7-4.3 h).
set -euo pipefail
S=/path/to/scratch
F=$S/fn
[ $# -ge 2 ] || { sed -n 2,10p "$0"; exit 1; }
COMMIT=$1 SUFFIX=$2 AFTER=${3:-}
[ -f $F/harness_$COMMIT/COMMIT ] || { echo "no harness checkout $F/harness_$COMMIT"; exit 1; }
tag=fn_eval120_mtp3_nvidia512_gh200x2_speedpkgx_${SUFFIX}_${COMMIT}
[ ! -e $F/results/$tag ] || { echo "$F/results/$tag exists -- pick another suffix"; exit 1; }
export TAG=$tag HARNESS=$F/harness_$COMMIT SITE_RT=${SITE_RT:-$F/rt_site_v26} LM=$S/llms/Qwen3.8-Flash-Next-NVFP4 MASK=none \
  KV_DTYPE=nvfp4 FP8_DENSE=1 TP=2 CONC=${CONC:-16} BUDGET_S=${BUDGET_S:-7200} \
  SERVER_ENV="VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_ARC3_QSA_KV_INT=5,6,1 VLLM_ARC3_QSA_KV_INT_MTP=7,4,1 ARC_LM_HEAD_SUBSET=$F/lm_head_subset_ours_96k.json ARC_LM_HEAD_BALANCE=1 VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel,B12xTensorFP8ScaledMMLinearKernel,PerTensorTorchFP8ScaledMMLinearKernel,ChannelWiseTorchFP8ScaledMMLinearKernel ARC_FP8_SCALE_BF16=1 ARC_WQ=int8 ARC_LM_HEAD_FP8=int8 ARC_DRAFT_HEAD_FP8=1 ARC_DRAFT_HEAD_SPLIT=1 VLLM_ARC3_GDN_RECOVERSSM=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128" \
  SERVER_FLAGS="--prefix-match-unit 128 --max-num-batched-tokens 2560"
[ -d $SITE_RT/vllm ] || [ -n "$AFTER" ] || { echo "no runtime $SITE_RT"; exit 1; }
id=$(sbatch --parsable ${AFTER:+--dependency=afterok:$AFTER} --gres=gpu:2 -c 64 --mem 300G -t ${TLIM:-06:00:00} $F/fn_session_helios_v2.sbatch)
echo "$id $tag"
