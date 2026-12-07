#!/bin/bash
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -J hf-dl
#SBATCH -o /path/to/work/arcagi/logs/hf_download_%j.log
# A Hugging Face model snapshot into $M/llms/<name> with the hf CLI (not on the login node: hundreds of GB).
#   REPO=inclusionAI/Ling-3.0-flash-Sante sbatch scripts/eden/hf_download.sbatch     (Eden: never pass --export)
#   DEST=<dir> overrides $M/llms/<repo name>; re-running resumes (hf skips complete files)
set -u
M=/path/to/work
DEST=${DEST:-$M/llms/${REPO##*/}}
HF=$M/venvs/vllm031/bin/hf
mkdir -p $DEST
echo "hf-download: $REPO -> $DEST node=$(hostname) start=$(date -Is)"
t=$(date +%s)
HF_HUB_DISABLE_PROGRESS_BARS=1 $HF download $REPO --local-dir $DEST --max-workers 8
rc=$?
echo "hf-download rc=$rc in $(( $(date +%s) - t )) s: $(du -sh $DEST | cut -f1), $(find $DEST -name '*.safetensors' | wc -l) safetensors files"
ls $DEST
echo "HF_DOWNLOAD_DONE rc=$rc $(date -Is)"
