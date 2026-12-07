#!/bin/bash
#SBATCH -A your-gpu-account
#SBATCH -p plgrid-gpu-gh200
#SBATCH --gres=gpu:2
#SBATCH -c 32
#SBATCH --mem 300G
#SBATCH -t 02:45:00
#SBATCH -J crash-repro
#SBATCH -o /path/to/scratch/logs/crash_repro_%j.log
# Helios twin of scripts/eden/crash_repro_eden.sbatch (user 2026-10-29: Eden's hopper is full for a day -> "the check on
# helios"): Eden's sbatch + crash_repro_eden.py UNCHANGED, inside the arm64 image of the lord runtime's vLLM commit
# (e9757321), with $EM bound at Eden's group path so every hard-coded path resolves:
#   $EM/arcagi                     -> $F/repo_cr (a clone of the commit under test; results/ gets what Eden's has untracked)
#   $EM/lord_runtime               -> /  (in the container: the image's own /usr/local/... = the lord runtime's layout)
#   $EM/lord_rt                    -> $F/lord_rt (the draft vocab)
#   $EM/llms                       -> $S/llms (the NVIDIA checkpoint + the MTP overlay)
#   $EM/venvs/harness/bin/python   -> the image's python3.12 (the probes need the stdlib only)
#   $EM/cache                      -> $F/crcache (NO_SHM=1: the model's hard links go there; a SYMLINK into $S so the
#                                     links and the checkpoint resolve through one mount -- across the two binds link()
#                                     fails "Invalid cross-device link", 25373265-67)
#   $EM/patches_v26                a real dir (Eden's frozen v26 patch files)
# The vllm package copied per job (BASE_VLLM) = $F/rt_lord_base/vllm: Eden's UNPATCHED lord runtime package, every
# non-binary file verbatim (build_rt_helios.sh EXACT=1, sha256 manifest), the image's arm64 binaries.
#   sbatch [--gres=gpu:N --mem .. -t ..] crash_repro_helios.sbatch ARM ... +PATCH ...
# env as crash_repro_eden.sbatch's (SRC_MODEL / OVERLAY / PATCH_DIR / REPLAY / HARNESS in Eden's paths).
source /etc/profile   # before set -u (HISTCONTROL)
set -u
S=/path/to/scratch
F=$S/fn
SIF=$F/vllm_e9757321_arm64.sif
EM=$F/edenM
M=/path/to/work
[ -f $SIF ] && [ -d $EM/arcagi/scripts ] && [ -d $F/rt_lord_base/vllm ] && [ -L $EM/cache ] \
  || { echo "CRASH_REPRO_FAILED missing SIF / mirror $EM (cache must be a symlink) / base runtime $F/rt_lord_base"; exit 1; }
pairs=(SLURM_JOB_ID=$SLURM_JOB_ID USER=$USER CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
       BASE_VLLM=$F/rt_lord_base/vllm CRASH_CACHE=${CRASH_CACHE:-$F/cache_v22} HARNESS=${HARNESS:-$M/arcagi}
       PRIV_DIR=$M/cache NO_SHM=1 PYTHONUNBUFFERED=1)
# (PRIV_DIR: the runtime copies on scratch -- /dev/shm is noexec here; NO_SHM: the model as hard links in $EM/cache,
# not a 124 GB /dev/shm copy charged to the job's memory)
# the variables Eden's sbatch and crash_repro_eden.py read
for v in WATCHDOG SRC_MODEL NO_SHM OVERLAY RUNTIME TASKS WINDOW_S KILL_AT_S PATCH_PROFILE PATCH_DIR CHECK_ARC3 \
         CONC FORCE_TOKENS HANG_S KV_MEMORY MEMCAP_GIB QSA_TABLES REPLAY REPLAY_MAXT V15_CONC; do
  [ -n "${!v:-}" ] && pairs+=("$v=${!v}")
done
envs=()
for kv in "${pairs[@]}"; do envs+=("APPTAINERENV_$kv"); done
echo "crash-repro-helios: node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} repo=$(git -C $EM/arcagi rev-parse --short HEAD) env: ${pairs[*]}"
env "${envs[@]}" apptainer exec --nv --cleanenv --bind $S --bind $EM:$M --bind /dev/shm --bind /tmp $SIF \
  bash $M/arcagi/scripts/eden/crash_repro_eden.sbatch "$@"
