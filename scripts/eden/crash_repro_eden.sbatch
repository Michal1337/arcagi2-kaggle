#!/bin/bash
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200_4g.71gb:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=500G
#SBATCH -t 04:00:00
#SBATCH -J crash-repro
#SBATCH -o /path/to/work/arcagi/logs/crash_repro_%j.log
# The serving checks (scripts/eden/crash_repro_eden.py: its docstring lists the arms) on Eden GPUs: the patch set from
# kaggle/flashnext_patches/registry.py (PATCH_PROFILE, default kaggle = the shipped kernel's) on a private copy of the
# lord runtime, the model in /dev/shm (NO_SHM=1: hard links on Lustre), then crash_repro_eden.py with the arms given.
# (2026-10-10: started as the bisect of the Kaggle MTP crash on 4 H200 MIG slices.) Helios: crash_repro_helios.sbatch.
#   sbatch [--gres ...] scripts/eden/crash_repro_eden.sbatch ARM [ARM ...] [+PATCH | +GROUP ...]
set -u
M=/path/to/work
A=$M/arcagi
ARMS=(); EXTRA_PATCHES=()          # "+name" arguments: patches / registry groups on top of PATCH_PROFILE, every arm
for a in "$@"; do case "$a" in +*) EXTRA_PATCHES+=("${a#+}") ;; *) ARMS+=("$a") ;; esac; done
[ ${#ARMS[@]} -gt 0 ] || { echo "CRASH_REPRO_FAILED no arms given (crash_repro_eden.py lists them)"; exit 1; }
OUT=$A/results/flashnext/crash_repro_${SLURM_JOB_ID}
mkdir -p $OUT
echo "crash-repro: arms ${ARMS[*]} extra patches ${EXTRA_PATCHES[*]:-none} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} commit=$(git -C $A rev-parse --short HEAD) start=$(date -Is)"
nvidia-smi -L

HARNESS=${HARNESS:-$M/arcagi_248a9efc}
# (a missing harness worktree is made at the commit its name ends with -- it was always 248a9efc before)
[ -d $HARNESS ] || git -C $A worktree add --detach $HARNESS ${HARNESS##*arcagi_} || { echo "CRASH_REPRO_FAILED harness"; exit 1; }
# WATCHDOG=<commit>: that commit's submission kernel decides restarts (crash_repro_eden.py WATCHDOG), own worktree
if [ -n "${WATCHDOG:-}" ] && [ ! -f "$WATCHDOG" ]; then
  [ -d $M/arcagi_$WATCHDOG ] || git -C $A worktree add --detach $M/arcagi_$WATCHDOG $WATCHDOG || { echo "CRASH_REPRO_FAILED kernel"; exit 1; }
  export WATCHDOG=$M/arcagi_$WATCHDOG/kaggle/flashnext_submission/kernel.py
fi

SRC=${SRC_MODEL:-$M/llms/Qwen3.8-Flash-Next-REAP-448}   # (v20: SRC_MODEL=$M/llms/Qwen3.8-Flash-Next-NVFP4, the 512 experts)
LM=/dev/shm/$USER-crash-$SLURM_JOB_ID
# NO_SHM=1 (2026-10-28: a free H100 but ~98 GB of free RAM): the model as hard links on Lustre instead of a 124 GB
# /dev/shm copy -- no RAM for it (the weights load from Lustre); the links go with the job (cleanup)
[ -n "${NO_SHM:-}" ] && LM=$M/cache/lm-$SLURM_JOB_ID
PRIV=/dev/shm/$USER-crash-rt-$SLURM_JOB_ID   # (not /tmp: hopper-2's root fs holding /tmp was full on 2026-10-13)
# PRIV_DIR (2026-10-29): another parent dir -- Helios mounts /dev/shm noexec ("failed to map segment" loading vllm's .so)
[ -n "${PRIV_DIR:-}" ] && PRIV=$PRIV_DIR/$USER-crash-rt-$SLURM_JOB_ID
cleanup() {
  pkill -9 -u $USER -f "vllm.entrypoints.cli.main serve $LM" 2>/dev/null
  rm -rf $LM $LM-v19 $PRIV $PRIV-*   # (PATCHWORK: one runtime copy per arm)
}
trap cleanup EXIT
# (2026-10-28: 1934489's model copy filled hopper's /dev/shm and killed a running eval -- its engine and sandboxes hit
# ENOSPC) refuse to start unless the copies fit with 16 GiB to spare; a failed copy ends the job
need_k=$(( 20 * 1024 * 1024 ))   # (the ~1 GiB runtime copy + 16 GiB to spare, rounded up)
[ -n "${NO_SHM:-}" ] || need_k=$(( need_k + $(du -sk --exclude=.cache $SRC | cut -f1) ))
avail_k=$(df -k --output=avail /dev/shm | tail -1)
[ "$avail_k" -ge "$need_k" ] || { echo "CRASH_REPRO_FAILED shm space: need $((need_k >> 20)) GiB, /dev/shm has $((avail_k >> 20)) GiB free"; exit 1; }
rm -rf $LM && mkdir -p $LM
t0=$(date +%s)
(cd $SRC && find . -path ./.cache -prune -o -type d -print0 | xargs -0 -I{} mkdir -p "$LM/{}")
if [ -n "${NO_SHM:-}" ]; then
  (cd $SRC && find . -path ./.cache -prune -o -type f -print0 | xargs -0 -P 16 -I{} ln {} "$LM/{}")
else
  (cd $SRC && find . -path ./.cache -prune -o -type f -print0 | xargs -0 -P 16 -I{} cp {} "$LM/{}")
fi || { echo "CRASH_REPRO_FAILED model copy"; exit 1; }
(cd $SRC && find . -path ./.cache -prune -o -type l -print0 | xargs -0 -I{} cp -P {} "$LM/{}")
echo "model -> $LM in $(( $(date +%s) - t0 )) s: $(du -sh $LM | cut -f1)"
# OVERLAY=<dir> (2026-10-21, v19): $LM-v19 = hard links of $LM with the overlay's files on top (the MTP overlay from
# mtp_nvfp4_convert.py --overlay); arms with model_suffix "-v19" serve it (through index_filter_patch)
if [ -n "${OVERLAY:-}" ]; then
  cp -al $LM $LM-v19 || { echo "CRASH_REPRO_FAILED overlay links"; exit 1; }
  for f in "$OVERLAY"/*; do rm -f "$LM-v19/$(basename "$f")"; cp "$f" "$LM-v19/"; done
  echo "overlay $OVERLAY -> $LM-v19: $(ls $OVERLAY | tr '\n' ' ')"
fi

RT=$M/lord_runtime
SITE=$RT/usr/local/lib/python3.12/dist-packages
export PYEXE=python3.12
if [ "${RUNTIME:-lord}" = vllm031 ]; then   # vLLM v0.31.0 + the ported arc3 overlay (vllm_src branch v031-arc3)
  SITE=$M/venvs/vllm031/lib/python3.12/site-packages
  export PYEXE=$M/venvs/vllm031/bin/python
fi
echo "runtime ${RUNTIME:-lord}: $SITE ($PYEXE) harness $HARNESS tasks ${TASKS:-probe} window ${WINDOW_S:-1200}s watchdog ${WATCHDOG:-off} kill_at ${KILL_AT_S:-off}"
# BASE_VLLM (2026-10-29, scripts/helios/crash_repro_helios.sbatch): the unpatched vllm package to copy; default the runtime's
rm -rf $PRIV && mkdir -p $PRIV && cp -r --preserve=timestamps ${BASE_VLLM:-$SITE/vllm} $PRIV/vllm || { echo "CRASH_REPRO_FAILED runtime copy"; exit 1; }
# every python process of the server dumps all thread stacks to stderr (= its vLLM log) on SIGUSR1 (hang dumps)
printf 'import faulthandler, signal, sys\nfaulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)\n' > $PRIV/sitecustomize.py
# the patch set (kaggle/flashnext_patches/registry.py, 2026-10-28): PATCH_PROFILE (kaggle = the v25 kernel's set, the
# default; eval; none = only the "+" ones) + the "+name" arguments (patches or registry groups: +cache +l4cap ...);
# arcagi3 ids go per arm on a copy (crash_repro_eden.py arm_priv), the switches with each arm's env (PATCHWORK)
PP=${PATCH_PROFILE:-kaggle}; [ "$PP" = none ] && PP=""
# PATCH_DIR (2026-10-29): another copy of kaggle/flashnext_patches (e.g. a frozen older version for an A/B); default the repo's
echo "patch dir ${PATCH_DIR:-$A/kaggle/flashnext_patches}"
python3 ${PATCH_DIR:-$A/kaggle/flashnext_patches}/apply_patches.py $PRIV ${PP:+--profile $PP} --add "${EXTRA_PATCHES[*]:-}" --arc3 none \
  || { echo "CRASH_REPRO_FAILED patches"; exit 1; }

# PATCHWORK (2026-10-16): does each of arcagi3's 28 runtime patches apply to this runtime (our Kaggle patch set)?
# --check on a scratch copy, one id at a time (+ b12x-shared-workspace, which our base already has)
if [ -n "${CHECK_ARC3:-}" ]; then
  ids=$(python3 -c "import sys; sys.argv=['x']; g={'__name__':'x'}; exec(open('$A/kaggle/flashnext_patches/arc3_apply.py').read(), g); print(' '.join(p['id'] for p in g['PATCHES']))")
  for id in $ids; do
    req=$(python3 -c "import sys; sys.argv=['x']; g={'__name__':'x'}; exec(open('$A/kaggle/flashnext_patches/arc3_apply.py').read(), g); print(','.join(next(p for p in g['PATCHES'] if p['id']=='$id').get('requires', ())))")
    out=$(python3 $A/kaggle/flashnext_patches/arc3_apply.py $PRIV --check --only "b12x-shared-workspace${req:+,$req},$id" 2>&1); rc=$?
    echo "ARC3_CHECK $id (requires: ${req:-none}): rc=$rc $(echo "$out" | grep -E "^$id:|neither|requires" | tr '\n' ' ' | cut -c1-200)"
  done
fi

$PYEXE -s $A/scripts/eden/crash_repro_eden.py $OUT $LM $SITE $PRIV $HARNESS "${ARMS[@]}"
