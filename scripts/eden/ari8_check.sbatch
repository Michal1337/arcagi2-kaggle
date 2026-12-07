#!/bin/bash
#SBATCH -A your-account
#SBATCH -p hopper
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -J ari8-check
#SBATCH -o /path/to/work/arcagi/logs/ari8_check_%j.log
# GPU check of ar_int8_large_patch's kernels (2026-10-29, the v26x Kaggle probe's check failed twice: exec()'d kernels
# had no source, then 7.3e-4 quant mismatches from triton's approximate FP32 division): tests/eden_ar_int8_large_check.py
# in the lord runtime (it loads the patch's helper as a module file; no model, ~1 GB).
set -u
M=/path/to/work
A=$M/arcagi
RT=$M/lord_runtime
SITE=$RT/usr/local/lib/python3.12/dist-packages
CUDA=$RT/usr/local/cuda-13.0
echo "ari8-check: node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} start=$(date -Is)"
libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib
for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
mkdir -p $M/cache/triton-ari8-check
env TRITON_CACHE_DIR=$M/cache/triton-ari8-check PYTHONNOUSERSITE=1 PYTHONPATH="$SITE" \
  PATH="$CUDA/bin:$RT/usr/local/bin:$PATH" CUDA_HOME="$CUDA" \
  LD_LIBRARY_PATH="$libs:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}" \
  python3.12 -s $A/tests/eden_ar_int8_large_check.py "$SITE"
echo "ARI8_CHECK rc=$? end=$(date -Is)"
