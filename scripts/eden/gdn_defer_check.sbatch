#!/bin/bash
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -J gdn-defer-check
#SBATCH -o /path/to/work/arcagi/logs/gdn_defer_check_%j.log
# GPU check of gdn_defer_slot_patch (2026-10-28, user: "now do the deferred commit"): a private copy of the lord
# runtime's vllm package with the kaggle profile + cache + arc3x + defer groups (kaggle/flashnext_patches/registry.py),
# then tests/eden_gdn_defer_slot_check.py -- the deferred verify + slot-driven deferred commit against the per-step
# slot commit, bitwise (window outputs, boundary and decode-tail checkpoints, the PP interleaving). No model, ~1 GB.
set -u
M=/path/to/work
A=$M/arcagi
RT=$M/lord_runtime
SITE=$RT/usr/local/lib/python3.12/dist-packages
CUDA=$RT/usr/local/cuda-13.0
PRIV=/dev/shm/$USER-defer-check-$SLURM_JOB_ID
trap 'rm -rf $PRIV' EXIT
echo "gdn-defer-check: node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} start=$(date -Is)"
rm -rf $PRIV && mkdir -p $PRIV && cp -r --preserve=timestamps $SITE/vllm $PRIV/vllm || { echo "DEFER_CHECK_FAILED runtime copy"; exit 1; }
python3 $A/kaggle/flashnext_patches/apply_patches.py $PRIV --profile kaggle --add cache,arc3x,defer \
  || { echo "DEFER_CHECK_FAILED patches"; exit 1; }
libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib
for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
mkdir -p $M/cache/triton-defer-check
env VLLM_ARC3_GDN_DEFER=8 TRITON_CACHE_DIR=$M/cache/triton-defer-check PYTHONNOUSERSITE=1 \
  PYTHONPATH="$PRIV:$SITE" PATH="$CUDA/bin:$RT/usr/local/bin:$PATH" CUDA_HOME="$CUDA" \
  LD_LIBRARY_PATH="$libs:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}" \
  python3.12 -s $A/tests/eden_gdn_defer_slot_check.py
echo "DEFER_CHECK rc=$? end=$(date -Is)"
