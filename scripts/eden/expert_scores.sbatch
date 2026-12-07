#!/bin/bash
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -J expert-scores
#SBATCH -o /path/to/work/arcagi/logs/expert_scores_%j.log
# scripts/eden/expert_scores.py on a MoE dump (serving_probe arm dump) with the lord runtime's torch.
#   DUMP=<dir> OUTDIR=<dir> [DROPS=160,192] [SPREAD=32] sbatch scripts/eden/expert_scores.sbatch      (Eden: never pass --export)
set -eu
M=/path/to/work
A=$M/arcagi
RT=$M/lord_runtime
SITE=$RT/usr/local/lib/python3.12/dist-packages
CUDA=$RT/usr/local/cuda-13.0
libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib
for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
echo "expert-scores: dump=$DUMP out=$OUTDIR drops=${DROPS:-160,192} spread=${SPREAD:-32} node=$(hostname) start=$(date -Is)"
env PYTHONNOUSERSITE=1 PYTHONPATH="$SITE" PATH="$CUDA/bin:$RT/usr/local/bin:$PATH" CUDA_HOME="$CUDA" \
  LD_LIBRARY_PATH="$libs:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}" \
  python3.12 -s $A/scripts/eden/expert_scores.py $DUMP $M/llms/Qwen3.8-Flash-Next-NVFP4 $M/llms/Qwen3.8-Flash-Next-REAP-448 \
    $A/results/prune/mask96.json $A/results/prune/mask128.json $OUTDIR --drops ${DROPS:-160,192} --spread ${SPREAD:-32} ${CRITS:+--crits $CRITS}
