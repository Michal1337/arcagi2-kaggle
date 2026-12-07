#!/bin/bash
#SBATCH -A your-gpu-account
#SBATCH -p plgrid-gpu-gh200
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem 300G
#SBATCH -t 03:00:00
#SBATCH -J fn-setup
#SBATCH --exclude=x1002c0s5b1n0,x1002c1s3b0n0,x1002c6s4b0n0
#SBATCH -o /path/to/scratch/logs/fn_setup_%j.log
# One-time Flash-Next setup on Helios (user 2026-10-04: "we also have access to helios, setup everything there"),
# then a smoke run. Idempotent: every step skips what exists.
#   1. the arm64 image of vLLM nightly e9757321 (the arcagi3 runtime's commit) as an apptainer SIF
#   2. two patched copies of its vllm package: rt_site (arc3 overlay + the scored patch set) and rt_site_all
#      (+ mtp_tp_patch + recoverssm_pp_patch)
#   3. the harness venv (host python 3.11: openai numpy scipy pillow matplotlib)
#   4. recoverssm_pp_unit.py on a GH200 (sm_90)
#   5. smoke (once the REAP download is done): REAP staged in /dev/shm, one server on this GH200 with the
#      submission's flags, then eval_session.py on 2 eval tasks for ~10 min -> pool, tok/s, the harness end to end.
#   sbatch scripts/helios/fn_setup_helios.sbatch        (from $S/fn/repo)
source /etc/profile   # before set -u: the profile reads unset variables (HISTCONTROL)
set -u
S=/path/to/scratch
source $S/fn/repo/scripts/helios/fn_serve_helios.sh
fail() { echo "FN_SETUP_FAILED $*"; exit 1; }
echo "fn-setup: node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} commit=$(git -C $F/repo rev-parse --short HEAD) start=$(date -Is)"
mkdir -p $F/cache $S/logs

# 1. the image
export APPTAINER_CACHEDIR=$S/.apptainer/cache APPTAINER_TMPDIR=/tmp/$USER-apptainer-$SLURM_JOB_ID
mkdir -p $APPTAINER_CACHEDIR $APPTAINER_TMPDIR
if [ ! -f $SIF ]; then
  t0=$(date +%s)
  apptainer pull $SIF.tmp docker://vllm/vllm-openai:nightly-$VLLM_COMMIT 2>&1 | tail -3 && mv $SIF.tmp $SIF \
    || fail "pull"
  echo "image pulled in $(( $(date +%s) - t0 )) s: $(du -h $SIF | cut -f1)"
fi
rm -rf $APPTAINER_TMPDIR
IMG_SITE=$(apptainer exec $SIF python3 -c "import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))") \
  || fail "image python"
echo "image: $(apptainer exec $SIF python3 -c "import vllm, torch, triton; print('vllm', vllm.__version__, 'torch', torch.__version__, 'triton', triton.__version__)" 2>&1 | tail -1); site $IMG_SITE"
apptainer exec $SIF sh -c 'env | grep -E "^(PATH|PYTHONPATH|LD_LIBRARY_PATH|CUDA_HOME)=" ; python3 -c "import scipy, PIL, openai; print(\"image has scipy/PIL/openai\")"' 2>&1 | tail -5

# 2. patched sites
build_site() {  # $1 = site dir, $2 = patches
  [ -f $1/.done ] && { echo "$(basename $1): exists"; return 0; }
  rm -rf $1 && mkdir -p $1
  apptainer exec --bind $S $SIF cp -a $IMG_SITE/vllm $1/vllm || return 1
  apptainer exec --bind $S $SIF python3 $F/lord_rt/apply_vllm_main_e975732_arc3.py $1 || return 1
  for p in $2; do
    apptainer exec --bind $S $SIF python3 $F/repo/kaggle/flashnext_patches/$p.py $1 | tail -6 || return 1
  done
  touch $1/.done
  echo "$(basename $1): overlay + $2"
}
build_site $SITE "$SCORED_PATCHES" || fail "rt_site"
build_site $SITE_ALL "$ALL_PATCHES" || fail "rt_site_all"

# 3. the harness venv (host aarch64 python)
fn_host_env
if ! $HV/bin/python -c "import openai, numpy, scipy, PIL, matplotlib" 2>/dev/null; then
  set +u; module --ignore_cache load Python/3.11.5 2>/dev/null; set -u
  rm -rf $HV && python3 -m venv $HV && $HV/bin/pip install -q --upgrade pip \
    && $HV/bin/pip install -q openai numpy scipy pillow matplotlib || fail "harness venv"
fi
$HV/bin/python -c "import openai, numpy, scipy, PIL, matplotlib; print('harness venv ok, openai', openai.__version__)" \
  || fail "harness venv import"

# 4. RecoverSSM-PP kernels on sm_90
fn_exec $SITE_ALL ${CUDA_VISIBLE_DEVICES:-0} python3 $F/repo/kaggle/flashnext_patches/recoverssm_pp_unit.py 2>&1 \
  | grep -vE "^(INFO|WARNING|DEBUG)" | tail -4

# 5. smoke
for _ in $(seq 120); do grep -q DOWNLOAD_DONE $S/logs/dl_reap.log 2>/dev/null && break; sleep 30; done
grep -q DOWNLOAD_DONE $S/logs/dl_reap.log || fail "REAP download not done after 60 min"
LM=/dev/shm/$USER-reap-$SLURM_JOB_ID
trap 'pkill -u $USER -f "vllm.entrypoints.cli.main serve" 2>/dev/null; rm -rf $LM' EXIT
fn_stage_model $REAP $LM
OUT=$S/fn/results/smoke_$SLURM_JOB_ID
mkdir -p $OUT/traces
fn_serve ${CUDA_VISIBLE_DEVICES:-0} 8501 $OUT/vllm.log $LM
fn_wait_up 8501 $SPID $OUT/vllm.log 3000 || fail "serve"
free -g | sed -n 2p
A=$S/arcagi
EVC=$A/data/raw/arc-agi_evaluation_challenges.json
EVS=$A/data/raw/arc-agi_evaluation_solutions.json
ids=$($HV/bin/python -c "import json; print(','.join(sorted(json.load(open('$EVC')))[:2]))")
(cd $F/repo/kaggle/src_dataset && PYTHONPATH=src:scripts timeout 900 $HV/bin/python scripts/eval_session.py \
   --tasks $EVC --solutions $EVS --provider openai --base-url http://127.0.0.1:8501/v1 --model flashnext \
   --task-ids "$ids" --concurrency 2 --budget-seconds 600 \
   --max-completion-tokens 32768 --preserve-thinking on --enable-thinking on \
   --reasoning-effort xhigh --sampling thinking --vision on --context-tokens 64000 --max-model-len 139264 \
   --save-traces $OUT/traces --out $OUT/smoke.json > $OUT/smoke.log 2>&1)
tail -4 $OUT/smoke.log
grep -oE "Avg generation throughput: [0-9.]+ tokens/s, Running: [0-9]+ reqs" $OUT/vllm.log | tail -3
echo "FN_SETUP_DONE end=$(date -Is) out=$OUT"
