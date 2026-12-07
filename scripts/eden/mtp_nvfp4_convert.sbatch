#!/bin/bash
#SBATCH -A your-account
#SBATCH -p short
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -J mtp-nvfp4
#SBATCH -o /path/to/work/arcagi/logs/mtp_nvfp4_%j.log
# The MTP experts FP8 -> NVFP4 copy of REAP-448 (scripts/eden/mtp_nvfp4_convert.py; CPU only): a 4-expert dry run
# first (pack/unpack + error check), then the full conversion into $OUT (hard links + the rewritten MTP/PLE file).
# env (Eden: never pass --export): SRC OUT ARGS (extra converter args, e.g. "--overlay --drop mtp_drop128.json")
set -eu
M=/path/to/work
A=$M/arcagi
SRC=${SRC:-$M/llms/Qwen3.8-Flash-Next-REAP-448}
OUT=${OUT:-$M/llms/Qwen3.8-Flash-Next-REAP-448-mtpnvfp4}
RT=$M/lord_runtime
SITE=$RT/usr/local/lib/python3.12/dist-packages
libs=$SITE/torch/lib
for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
export PYTHONPATH=$SITE PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 LD_LIBRARY_PATH="$libs:${LD_LIBRARY_PATH:-}"
export PATH="$RT/usr/local/bin:$PATH"
echo "mtp-nvfp4: src=$SRC out=$OUT node=$(hostname) commit=$(git -C $A rev-parse --short HEAD) start=$(date -Is)"
python3.12 -s $A/scripts/eden/mtp_nvfp4_convert.py $SRC $OUT ${ARGS:-} --limit 4
python3.12 -s $A/scripts/eden/mtp_nvfp4_convert.py $SRC $OUT ${ARGS:-}
ls -la $OUT | head -30
echo "MTP_NVFP4_DONE $(date -Is)"
