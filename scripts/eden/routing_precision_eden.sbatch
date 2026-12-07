#!/bin/bash
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH -t 02:30:00
#SBATCH -J fn-routeprec
#SBATCH -o /path/to/work/arcagi/logs/fn_routeprec_%j.log
# Routing vs projection precision with the expert mask OFF (scripts/eden/routing_precision_probe.py, user 2026-10-19:
# "the only thing i can think of are the pruned experts" -> "yes"): one H200, the eval servers' runtime (lord + the
# fn_session_eden patch set + fp8_scale_bf16_patch, inert without its switch), their engine flags minus what a prefill
# replay must not have (fn_routing_stats.build_llm: eager, no prefix caching; 2048 batched tokens as the eval servers),
# FP8 KV in every arm (one prefill per session: the KV format is the same for all arms). Arms (ARMS, in order; the
# first is the comparison's reference): w8a8 (shipped), marlin (W8A16), marlinx (W8A16 + BF16-grid scales), bf16.
#   env: TRACES (one or more runs' traces dirs; default A56nocap = the v16 base) LIMIT (60 sessions; 0 = all) EVERY (16) ARMS
#   SRC_MODEL (default REAP-448) EXPERTS (448) MASK_FILE (mask64.json; none = no mask) TOOLS_HARNESS (the harness
#   checkout whose TOOLS_SCHEMA the sessions used; default v12 843554f3) -- 2026-10-24 (user: "yes" to all-token
#   routing counts on the 360 training sessions): SRC_MODEL=the NVIDIA 512 EXPERTS=512 MASK_FILE=none ARMS=bf16 LIMIT=0
set -u
M=/path/to/work
A=$M/arcagi
TRACES=${TRACES:-$A/results/flashnext/fn_eval120_mtp3_mask64_mig4g_v16a56nocap_843554f3/traces}
MASK=${MASK_FILE:-$A/results/prune/mask64.json}
OUT=$A/results/routing_precision_${SLURM_JOB_ID}
ARMS=${ARMS:-"w8a8 marlin marlinx bf16"}
MARLIN=FlashInferFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel,B12xTensorFP8ScaledMMLinearKernel,PerTensorTorchFP8ScaledMMLinearKernel,ChannelWiseTorchFP8ScaledMMLinearKernel
mkdir -p $OUT
echo "fn-routeprec: traces=$TRACES arms=$ARMS limit=${LIMIT:-60} every=${EVERY:-16} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} commit=$(git -C $A rev-parse --short HEAD) start=$(date -Is)"
RT=$M/lord_runtime
SITE=$RT/usr/local/lib/python3.12/dist-packages
CUDA=$RT/usr/local/cuda-13.0
LM=/dev/shm/$USER-reap-$SLURM_JOB_ID
PRIV=/dev/shm/$USER-rt-$SLURM_JOB_ID
CACHE=/tmp/$USER/fn-routeprec-cache
trap 'rm -rf $LM $PRIV' EXIT
mkdir -p $CACHE/tmp
SRC=${SRC_MODEL:-$M/llms/Qwen3.8-Flash-Next-REAP-448}
rm -rf $LM && mkdir -p $LM
(cd $SRC && find . -path ./.cache -prune -o -type d -print0 | xargs -0 -I{} mkdir -p "$LM/{}")
(cd $SRC && find . -path ./.cache -prune -o -type f -print0 | xargs -0 -P 16 -I{} cp {} "$LM/{}")
echo "model -> $LM: $(du -sh $LM | cut -f1)"
rm -rf $PRIV && mkdir -p $PRIV && cp -r --preserve=timestamps $SITE/vllm $PRIV/vllm || { echo "PROBE_FAILED runtime copy"; exit 1; }
for p in pp_ple_patch pp_kv_patch online_fp8_attn_patch mtp_tp_patch recoverssm_pp_patch expert_mask_patch online_fp8_dense_patch fp8_scale_bf16_patch; do
  python3 $A/kaggle/flashnext_patches/$p.py $PRIV > /dev/null || { echo "PROBE_FAILED patch $p"; exit 1; }
done
# the harness's tool schema (vision on = all tools): the module the eval servers' sessions run (fn_session_eden's
# kaggle/src_dataset of the v12 checkout), with the harness venv
(cd ${TOOLS_HARNESS:-$M/arcagi_843554f3}/kaggle/src_dataset && PYTHONPATH=src $M/venvs/harness/bin/python -c "import json; from arc.agent.session import TOOLS_SCHEMA; json.dump(TOOLS_SCHEMA, open('$OUT/tools.json', 'w')); print(len(TOOLS_SCHEMA), 'tools')") \
  || { echo "PROBE_FAILED tools schema"; exit 1; }
libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib
for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
rt() {  # the runtime's python with the eval servers' env + the arm's switches ($1...: K=V), then the probe args
  local sw=()
  while [ $# -gt 0 ] && [[ "$1" == *=* ]]; do sw+=("$1"); shift; done
  env CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=9.0 VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
    VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
    VLLM_GDN_DECODE_KERNEL=triton VLLM_ARC3_SM120_GEMM=0 VLLM_ARC3_GDN_RECOVERSSM=0 ARC_ONLINE_FP8_DENSE=0 \
    VLLM_ALLOW_INSECURE_SERIALIZATION=1 "${sw[@]}" \
    XDG_CACHE_HOME=$CACHE VLLM_CACHE_ROOT=$CACHE/vllm TRITON_CACHE_DIR=$CACHE/triton FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer \
    TMPDIR=$CACHE/tmp HF_HOME=$CACHE/hf PYTHONNOUSERSITE=1 \
    PYTHONPATH="$PRIV:$SITE/nvidia_cutlass_dsl/dsl_packages:$SITE:$A/scripts/helios" PATH="$CUDA/bin:$RT/usr/local/bin:$PATH" \
    CUDA_HOME="$CUDA" CUDACXX="$CUDA/bin/nvcc" LD_LIBRARY_PATH="$libs:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}" \
    python3.12 -s $A/scripts/eden/routing_precision_probe.py "$@"
}
DIRS=()
for arm in $ARMS; do
  case $arm in
    w8a8) sw=(ARC_ONLINE_FP8=1) ;;
    marlin) sw=(ARC_ONLINE_FP8=1 VLLM_DISABLED_KERNELS=$MARLIN) ;;
    marlinx) sw=(ARC_ONLINE_FP8=1 VLLM_DISABLED_KERNELS=$MARLIN ARC_FP8_SCALE_BF16=1) ;;
    bf16) sw=(ARC_ONLINE_FP8=0) ;;
    *) echo "PROBE_FAILED unknown arm $arm"; exit 1 ;;
  esac
  t0=$(date +%s)
  rt "${sw[@]}" run --model $LM --traces $TRACES --tools $OUT/tools.json --mask $MASK --out $OUT/$arm --arm $arm \
    --limit ${LIMIT:-60} --every ${EVERY:-16} --experts ${EXPERTS:-448} > $OUT/$arm.log 2>&1 || { echo "PROBE_FAILED arm $arm"; grep -v -E "it/s\]" $OUT/$arm.log | tail -30; exit 1; }
  echo "arm $arm: $(( $(date +%s) - t0 )) s; $(grep -E 'ScaledMMLinearKernel|Using .*FP8|routing on the mask' $OUT/$arm.log | sort | uniq -c | head -4 | tr '\n' ' ')"
  DIRS+=($OUT/$arm)
done
[ "$MASK" = none ] || rt compare --mask $MASK "${DIRS[@]}"
echo "fn-routeprec end=$(date -Is)"
