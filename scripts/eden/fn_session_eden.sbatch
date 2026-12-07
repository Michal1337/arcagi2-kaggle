#!/bin/bash
#SBATCH -A your-account
#SBATCH -p hopper-2
#SBATCH --gres=gpu:h200:4
#SBATCH --cpus-per-task=64
#SBATCH --mem=1000G
#SBATCH -t 06:00:00
#SBATCH -J fn-eval
#SBATCH -o /path/to/work/arcagi/logs/fn_eval_%j.log
# Eval-120 of Flash-Next REAP-448 in the session harness on Eden's 4 H200s, the Eden twin of
# scripts/helios/flashnext_session_helios.sbatch (user 2026-10-06: "queue on eden, make sure to sync everything"):
# the SAME runtime (vLLM nightly e9757321 + arc3 overlay = $M/lord_runtime, host mode, with a PRIVATE copy of its
# vllm package patched like Helios' rt_site_all: pp_ple + pp_kv + online_fp8_attn + mtp_tp + recoverssm_pp, plus
# expert_mask_patch -- inert unless MASK is given), the SAME serving flags as fn_serve_helios.sh (one server per
# GPU at TP1, MTP 3 drafts + 32k draft vocab + local argmax, FP8 KV / projections, BF16 GDN state, 139,264 window,
# 16 seqs) and the SAME harness invocation (kaggle/src_dataset eval_session.py: 5400 s per task, conc 16, ctx 64k,
# 32k reply cap, effort xhigh, vision, final feedback); 4 shards = the sorted eval ids [k::4].
# H200 (4.8 TB/s) vs GH200 (H100-class, 4 TB/s): a time budget gives somewhat more tokens here -- compare tok/s.
#   sbatch scripts/eden/fn_session_eden.sbatch
#   env (Eden: never pass --export; plain env vars at submission are inherited): TAG BUDGET_S CONC EFFORT CTX
#   SEQS(the server's --max-num-seqs; default CONC)
#   MTP(3; 0 = off) MASK (an expert mask json -> ARC_EXPERT_MASK) LIMIT FEEDBACK(on)
#   PREVIEW_IMAGES(off; on = each training pair's picture inside the task message, kept all session)
#   IMAGE_STYLE(unset = color; digits = every picture draws each cell's digit, no legend -- harness fa633117+)
#   IMAGE_CELL(unset = 15; pixels per cell in every picture -- harness 6e37046b+)
#   TRIM_NOTES(on|off: off = no notes request before a trim) NOTES_EVERY_TURN(set = the every-turn notes line)
#   VISION / TRIM_NOTES / GRIDLIB / TIPS / NOTES / NOTES_EVERY_TURN are passed only when set: the harness-clean
#   harness (2026-10-16) retired them (always the measured default) and rejects them; older harnesses default
#   to the same values
#   DROP_NOTES_TURN(set = the request + a notes-only answer leave the context at the trim; default kept)
#   A/B flags of the prompt-ab branch, passed only when set (an older HARNESS does not know them):
#   TIPS(on|off|rich) NOTES(on|off) TRIM_FIXED(on|off) DROP_NOTES_TURN_ALL(set = the request + its whole answering
#   turn leave the context at the trim) TRIM_NOTE_NOTES(on|off: off = the trim note names only the files)
#   TRIM_STRIP_REASONING(set = no notes request; trims keep calls + results without old reasoning)
#   TRIM_STRIP_KEEP_LAST(N: with it, the last N turns keep their reasoning; harness default 1)
#   TRIM_NOTE_LAST(set = with it, the trim note after the kept turns, notes only when not empty)
#   VISION(on|off; off = no view_image tool, no image block in the prompt -- the text-only harness)
#   NOTES_TURN_ONLY(on|off: the notes request says compaction follows and only the notes tool runs in that turn;
#   harness default on since 2026-10-13 -- bd6a3d0c itself takes no value: leave it unset there)
#   TRIM_KEEP(0.6: a trim keeps the newest whole turns up to this fraction of CTX)
#   TEMP(unset: the thinking preset's 0.6, our fixed setting; a number overrides the sampling temperature, 0 = greedy)
#   FP8_DENSE(0; 1 = online FP8 for the hyper-connection, shared-expert and MTP-layer GEMMs, online_fp8_dense_patch)
#   MODEL(nvidia = NVIDIA's ModelOpt NVFP4 checkpoint, all 512 experts: the Kaggle model since v20; the only one)
#   PORT_BASE(server i serves on PORT_BASE + i; default 10000 + (job id % 5000) x 8, so jobs sharing a node never meet
#   on a port -- vLLM binds with SO_REUSEPORT: a second server on a taken port comes up without an error and the
#   first one gets every request, as two MIG jobs on hopper-2 did on 8501/8502, 2026-10-11).
#   BENCH(a script in scripts/: run it against the servers instead of the eval) BENCH_ARGS
#   ARC3_PATCHES(arcagi3 runtime patch ids instead of the profile's INT KV set; none = skip; lord runtime)
#   SERVER_ENV("K=V K=V": extra server env, after the profile's switches)
#   SCHEDULE(fixed | share | gate; default fixed) WINDOW_S(the share/gate window per shard, s) GATE_QUANTUM(default 0 =
#   the Kaggle kernel's --gate-quantum 0) -- 2026-10-21, user: "run those 2 jobs with gate scheduling"
#   GRID_RUNS(off: no runs list under the task grids; 91909010+ harnesses, eval_session --grid-runs) -- passed only when set
#   (2026-10-24, user: "queue 2 runs REAP mask96 with current harness - runs list")
#   MULTI_SUBMIT(on: as many submissions as the model likes, the answers by vote; harness-multisubmit+) TEST_INPUTS
#   (hide: the test inputs are never shown; harness-multisubmit+) -- passed only when set (2026-10-24, user: "2
#   variations one where we pass the test inputs and one where we dont ... let it submit as many as it wants")
#   SERVER_FLAGS(extra vllm serve arguments, word-split -- no spaces inside one; 2026-10-21, user: "lets try top-8 on the
#   eval tasks": '--hf-overrides {"text_config":{"num_experts_per_tok":8}}' -- a dict override reaches the target only,
#   the MTP draft keeps its top-10)
#   SPEC_ADD(more keys for the MTP --speculative-config JSON, e.g. '"disable_eagle_block_drop": true'; 2026-10-28, user:
#   "queue 2 runs with 160 pruned and all the new changes" -- the caching fix's EAGLE/MTP block drop off)
#   PATCH_PROFILE(eval | kaggle: the patch set from kaggle/flashnext_patches/registry.py, applied by apply_patches.py; 2026-10-28,
#   user: "consolidate and keep current option and kaggle option for patches". eval = every eval reference's set,
#   kaggle = the v25 kernel's set; given, its switches go in the server env before SERVER_ENV; unset = the eval
#   patches without the profile's switches, as a direct BENCH run had before)
#   EXTRA_PATCHES("a b": more patches or registry groups -- cache, l4cap, fullstack -- whose switches always go in the env)
#   DROP_PATCHES("a b": patches out of the profile; QSA_NULL_FIX=0 drops qsa_null_block_patch)
#   KV_DTYPE(fp8_e4m3; nvfp4 = the INT KV carrier) DRAFT_VOCAB(MTP draft vocabulary file; default lord_rt's 32k)
#   TP(1; the GPUs per server: shards = GPUs / TP). The H200 MIG slices (user 2026-10-11: "move our eden job to the
#   mig slices"; 71 GB each, REAP-448 loads 65 GiB at TP1) take TP=2, one server per slice pair over host NCCL:
#     TP=2 sbatch --gres=gpu:h200_4g.71gb:4 scripts/eden/fn_session_eden.sbatch   (or gpu:h200_3g.71gb:4)
set -u
M=/path/to/work
A=$M/arcagi
HARNESS=${HARNESS:-$A}   # the harness checkout (a git worktree of another commit; results/data stay in $A)
V=$M/venvs/harness
MTP=${MTP:-3}
TP=${TP:-1}
PORT_BASE=${PORT_BASE:-$(( 10000 + ${SLURM_JOB_ID:-0} % 5000 * 8 ))}
TAG=${TAG:-fn_eval120_eden_${SLURM_JOB_ID}}
BUDGET_S=${BUDGET_S:-5400}
CONC=${CONC:-16}
EFFORT=${EFFORT:-xhigh}
CTX=${CTX:-64000}
# the window follows CTX with the notes turn's room (session.py max_model_len): 0.95 x MAX_LEN >= CTX + the 32k
# reply that crosses it + its tool output + ~29.6k for the notes reply -> 64000: 139,264; 92000: 168,960
MAX_LEN=${MAX_LEN:-$(( ( (CTX + 68300) * 100 / 95 + 1023 ) / 1024 * 1024 ))}
# the server's --max-num-seqs follows CONC (2026-10-22, user: "make the limit follow CONC"; was a fixed 16, so every
# c32 run before 1921025/26 decoded 16 sessions with 16 queued -- KV ~24% used on an H200)
SEQS=${SEQS:-$CONC}
OUT=$A/results/flashnext/$TAG
mkdir -p $OUT/traces
cd $A
echo "fn-eval-eden: tag=$TAG budget=${BUDGET_S}s conc=$CONC seqs=$SEQS effort=$EFFORT ctx=$CTX max_len=$MAX_LEN model=${MODEL:-nvidia} mtp=$MTP tp=$TP ports=$PORT_BASE+ mask=${MASK:-none} trim_notes=${TRIM_NOTES:-on} preview_images=${PREVIEW_IMAGES:-off} image_style=${IMAGE_STYLE:-color} image_cell=${IMAGE_CELL:-15} gridlib=${GRIDLIB:-on} notes_every_turn=${NOTES_EVERY_TURN:-} drop_notes_turn=${DROP_NOTES_TURN:-} tips=${TIPS:-} notes=${NOTES:-} trim_fixed=${TRIM_FIXED:-} drop_notes_turn_all=${DROP_NOTES_TURN_ALL:-} vision=${VISION:-on} trim_note_notes=${TRIM_NOTE_NOTES:-} notes_turn_only=${NOTES_TURN_ONLY:-} trim_strip_reasoning=${TRIM_STRIP_REASONING:-} trim_strip_keep_last=${TRIM_STRIP_KEEP_LAST:-} trim_note_last=${TRIM_NOTE_LAST:-} trim_keep=${TRIM_KEEP:-0.6} temp=${TEMP:-preset} fp8_dense=${FP8_DENSE:-0} bench=${BENCH:-} arc3=${ARC3_PATCHES:-} kv=${KV_DTYPE:-fp8_e4m3} server_env="${SERVER_ENV:-}" server_flags="${SERVER_FLAGS:-}" spec_add="${SPEC_ADD:-}" schedule=${SCHEDULE:-fixed} multi_submit=${MULTI_SUBMIT:-} test_inputs=${TEST_INPUTS:-} grid_runs=${GRID_RUNS:-} window=${WINDOW_S:-} quantum=${GATE_QUANTUM:-0} draft_vocab=${DRAFT_VOCAB:-default} qsa_null_fix=${QSA_NULL_FIX:-1} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} harness=$HARNESS commit=$(git -C $HARNESS rev-parse --short HEAD) start=$(date -Is)"
export PYTHONUNBUFFERED=1 OPENAI_API_KEY=local-dummy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$V/bin/python -c "import openai, numpy, scipy, PIL, matplotlib" || { echo "FN_SESSION_FAILED harness venv"; exit 1; }
[ -z "${MASK:-}" ] || [ -f "$MASK" ] || { echo "FN_SESSION_FAILED no mask file $MASK"; exit 1; }

# the model off Lustre into /dev/shm once for all four servers (the mmap page-fault trap)
case "${MODEL:-nvidia}" in
  nvidia) SRC=$M/llms/Qwen3.8-Flash-Next-NVFP4; SUB=""; QUANT=() ;;   # NVIDIA's ModelOpt NVFP4, all 512 experts
  *) echo "FN_SESSION_FAILED unknown MODEL=$MODEL (nvidia)"; exit 1 ;;
esac
LM=/dev/shm/$USER-reap-$SLURM_JOB_ID
PRIV=/dev/shm/$USER-rt-$SLURM_JOB_ID   # (not /tmp: hopper-2's root fs holding /tmp was 100% full on 2026-10-13)
CACHE=/tmp/$USER/fn-eval-cache
PIDS=()
cleanup() {
  kill ${PIDS[*]} 2>/dev/null; sleep 10
  pkill -9 -u $USER -f "vllm.entrypoints.cli.main serve $LM" 2>/dev/null
  rm -rf $LM $PRIV
}
trap cleanup EXIT
# STALE /dev/shm SWEEP (2026-10-15: all nine night jobs died at "runtime copy" -- hopper-2's /dev/shm was full of
# 116 GB model copies left by cancelled / killed jobs whose EXIT trap never ran): remove this user's copies
# whose job is no longer in the queue, before making ours
# FAIL-SAFE (2026-10-15 06:43: a sweep deleted a RUNNING job's 116 GB copy -- squeue most likely answered empty
# inside the job): no sweep unless squeue lists this very job; only copies older than 60 min; only when sacct
# says their job reached a terminal state
live=" $(squeue -u $USER -h -o %A 2>/dev/null | tr '\n' ' ') "
case "$live" in *" $SLURM_JOB_ID "*) sweep=1 ;; *) sweep=0; echo "stale /dev/shm sweep skipped: squeue did not list this job" ;; esac
for d in /dev/shm/$USER-reap-* /dev/shm/$USER-rt-* /dev/shm/$USER-crash-* /dev/shm/$USER-crash-rt-* /dev/shm/$USER-runner-*; do
  [ "$sweep" = 1 ] && [ -e "$d" ] || continue
  id=${d##*-}
  case "$live" in *" $id "*) continue ;; esac
  [ -n "$(find "$d" -maxdepth 0 -mmin +60 2>/dev/null)" ] || continue
  st=$(sacct -j "$id" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
  case "$st" in COMPLETED*|FAILED*|CANCELLED*|TIMEOUT*|NODE_FAIL*|OUT_OF_ME*|PREEMPTED*|BOOT_FAIL*|DEADLINE*) ;; *) continue ;; esac
  echo "stale /dev/shm copy of job $id ($st) removed: $d ($(du -sh "$d" 2>/dev/null | cut -f1))"
  rm -rf "$d"
done
echo "/dev/shm: $(df -h /dev/shm | tail -1)"
rm -rf $LM && mkdir -p $LM
t0=$(date +%s)
(cd $SRC && find . -path ./.cache -prune -o -type d -print0 | xargs -0 -I{} mkdir -p "$LM/{}")
(cd $SRC && find . -path ./.cache -prune -o -type f -print0 | xargs -0 -P 16 -I{} cp {} "$LM/{}")
(cd $SRC && find . -path ./.cache -prune -o -type l -print0 | xargs -0 -I{} cp -P {} "$LM/{}")   # (full: mtpnvfp4/)
echo "model -> $LM in $(( $(date +%s) - t0 )) s: $(du -sh $LM | cut -f1)"

# the runtime: the shared host copy + a private copy of its vllm package with the Helios rt_site_all patch set
RT=$M/lord_runtime
SITE=$RT/usr/local/lib/python3.12/dist-packages
CUDA=$RT/usr/local/cuda-13.0
PY=python3.12   # (the runtime image's python, on PATH below)
# the patch set (kaggle/flashnext_patches/registry.py): PATCH_PROFILE's patches + EXTRA_PATCHES - DROP_PATCHES, then arcagi3's
# INT KV patches (ARC3_PATCHES ids instead; b12x-shared-workspace kept: the base runtime has it and --only reverts what
# it is not given). qsa_null_block_patch (vLLM PR #59528, 2026-10-25) is in the eval profile; QSA_NULL_FIX=0 drops it.
AP=$A/kaggle/flashnext_patches/apply_patches.py
DROP="${DROP_PATCHES:-}"; [ "${QSA_NULL_FIX:-1}" = 1 ] || DROP="$DROP qsa_null_block_patch"
ADD="${EXTRA_PATCHES:-}"; ARC3=${ARC3_PATCHES:+b12x-shared-workspace,$ARC3_PATCHES}; [ "${ARC3_PATCHES:-}" = none ] && ARC3=none
PARGS=(--profile "${PATCH_PROFILE:-eval}" --add "$ADD" --drop "$DROP")
PNAMES=$(python3 $AP --names "${PARGS[@]}") || { echo "FN_SESSION_FAILED patch set"; exit 1; }
if [ -n "${PATCH_PROFILE:-}" ]; then PENV=$(python3 $AP --env "${PARGS[@]}"); else PENV=$(python3 $AP --env --add "$ADD"); fi
echo "patches: profile ${PATCH_PROFILE:-eval (no profile env)} + ${ADD:-nothing} - ${DROP:-nothing}: $PNAMES; arc3 ${ARC3:-the profile ids}; env $PENV"
rm -rf $PRIV && mkdir -p $PRIV && cp -r --preserve=timestamps $SITE/vllm $PRIV/vllm || { echo "FN_SESSION_FAILED runtime copy"; exit 1; }
python3 $AP $PRIV "${PARGS[@]}" ${ARC3:+--arc3 "$ARC3"} || { echo "FN_SESSION_FAILED patches"; exit 1; }
libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib
for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
mkdir -p $CACHE/tmp

serve() {  # $1 = the server's GPU indices (comma list of TP), $2 = port, $3 = log; PID in SPID
  local spec=() menv=() cap=$SEQS
  if [ "$MTP" -gt 0 ]; then
    spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP, \"use_local_argmax_reduction\": true${SPEC_ADD:+, $SPEC_ADD}}")
    menv=(VLLM_QWEN4_EXP_DRAFT_VOCAB=${DRAFT_VOCAB:-$M/lord_rt/draft_vocab_32k.json} VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1)
    cap=$(( (SEQS * (1 + MTP) + 7) / 8 * 8 ))
  fi
  if [ -n "${MASK:-}" ] && [[ " $PNAMES " == *" expert_prune_patch "* ]]; then
    menv+=(ARC_EXPERT_PRUNE=$MASK)   # (PATCH_PROFILE=kaggle: the mask's experts never loaded; its json has the total)
  elif [ -n "${MASK:-}" ]; then
    menv+=(ARC_EXPERT_MASK=$MASK)
  fi
  env CUDA_VISIBLE_DEVICES=$1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=9.0 VLLM_ENABLE_CUDA_COMPATIBILITY=0 \
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False VLLM_GDN_DECODE_KERNEL=triton VLLM_ARC3_SM120_GEMM=0 \
    VLLM_ARC3_GDN_RECOVERSSM=0 ARC_ONLINE_FP8=1 ARC_ONLINE_FP8_DENSE=${FP8_DENSE:-0} NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1 "${menv[@]}" $PENV ${SERVER_ENV:-} \
    XDG_CACHE_HOME=$CACHE VLLM_CACHE_ROOT=$CACHE/vllm TRITON_CACHE_DIR=$CACHE/triton \
    FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer TMPDIR=$CACHE/tmp HF_HOME=$CACHE/hf PYTHONNOUSERSITE=1 \
    PYTHONPATH="$PRIV:$SITE/nvidia_cutlass_dsl/dsl_packages:$SITE" PATH="$CUDA/bin:$RT/usr/local/bin:$PATH" \
    CUDA_HOME="$CUDA" CUDACXX="$CUDA/bin/nvcc" LD_LIBRARY_PATH="$libs:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}" \
    $PY -s -m vllm.entrypoints.cli.main serve $LM$SUB --served-model-name flashnext --host 127.0.0.1 --port $2 \
      --load-format safetensors --dtype bfloat16 --tensor-parallel-size $TP --pipeline-parallel-size 1 \
      --distributed-executor-backend mp --gpu-memory-utilization 0.90 --max-model-len $MAX_LEN \
      --max-num-seqs $SEQS --enable-chunked-prefill --enable-prefix-caching \
      --mm-processor-kwargs '{"max_pixels": 1048576}' --limit-mm-per-prompt '{"image": 64, "video": 0}' \
      --kv-cache-dtype ${KV_DTYPE:-fp8_e4m3} --async-scheduling --no-enable-log-requests \
      --chat-template $LM$SUB/chat_template.jinja ${QUANT[@]+"${QUANT[@]}"} --moe-backend marlin --max-num-batched-tokens 2048 \
      --max-cudagraph-capture-size $cap --cpu-offload-params embed_tokens \
      --mamba-ssm-cache-dtype bfloat16 --prefix-cache-retention-interval 0 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --generation-config vllm \
      --engram-config '{"cpu_offload": true}' --attention-config '{"indexer_kv_dtype": "fp8"}' \
      --default-chat-template-kwargs '{"preserve_thinking": true, "reasoning_effort": "xhigh"}' \
      "${spec[@]}" ${SERVER_FLAGS:-} > $3 2>&1 &
  SPID=$!
}

IFS=, read -ra ALL_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
(( ${#ALL_GPUS[@]} % TP == 0 )) || { echo "FN_SESSION_FAILED ${#ALL_GPUS[@]} GPUs do not split into TP=$TP servers"; exit 1; }
GPUS=()   # one entry per server: its TP GPU indices, comma-joined
for (( g = 0; g < ${#ALL_GPUS[@]}; g += TP )); do GPUS+=("$(IFS=,; echo "${ALL_GPUS[*]:g:TP}")"); done
SHARDS=${#GPUS[@]}
echo "servers: ${GPUS[*]} (TP=$TP)"
for i in "${!GPUS[@]}"; do   # (a port someone already serves on would take our requests: stop here)
  ! curl -sf --noproxy '*' -m 5 http://127.0.0.1:$((PORT_BASE + i))/v1/models > /dev/null \
    || { echo "FN_SESSION_FAILED port $((PORT_BASE + i)) is already served on this node"; exit 1; }
done
for i in "${!GPUS[@]}"; do
  serve ${GPUS[$i]} $((PORT_BASE + i)) $OUT/vllm_$i.log
  PIDS+=($SPID)
  sleep 20   # (staggered: four compiles into one cache)
done
for i in "${!GPUS[@]}"; do
  t0=$(date +%s)
  until curl -sf --noproxy '*' http://127.0.0.1:$((PORT_BASE + i))/v1/models > /dev/null; do
    kill -0 ${PIDS[$i]} 2>/dev/null || { echo "FN_SESSION_FAILED server $i died"; grep -vE "it/s\]|Loading safetensors" $OUT/vllm_$i.log | tail -40; exit 1; }
    (( $(date +%s) - t0 > 3600 )) && { echo "FN_SESSION_FAILED server $i not up"; tail -20 $OUT/vllm_$i.log; exit 1; }
    sleep 15
  done
  echo "server $i up: $(grep -oE 'GPU KV cache size: [0-9,]+ tokens' $OUT/vllm_$i.log | head -1); $(grep -oE 'Model loading took [0-9.]+ GiB' $OUT/vllm_$i.log | head -1); $(grep -c '\[expert mask\]' $OUT/vllm_$i.log) masked layers"
done

# CHALLENGES / SOLUTIONS (2026-10-24, user: "select 160 and 176 experts based on a run on sample of training pairs"):
# another task set, e.g. a training sample, for routing traffic that is not eval-120's; default eval-120
EVC=${CHALLENGES:-$A/data/raw/arc-agi_evaluation_challenges.json}
EVS=${SOLUTIONS:-$A/data/raw/arc-agi_evaluation_solutions.json}
# BENCH=<script in $A/scripts> (2026-10-15 grid_text_bench.py): a client bench against these same servers instead of
# the eval -- --base-urls (every server), --out $OUT, plus BENCH_ARGS
if [ -n "${BENCH:-}" ]; then
  urls=$(for i in "${!GPUS[@]}"; do printf "http://127.0.0.1:%d/v1," $((PORT_BASE + i)); done)
  $V/bin/python $A/scripts/$BENCH --base-urls "${urls%,}" --out $OUT ${BENCH_ARGS:-} > $OUT/bench.log 2>&1 \
    || { echo "FN_SESSION_FAILED bench"; tail -30 $OUT/bench.log; exit 1; }
  tail -70 $OUT/bench.log
  for i in "${!GPUS[@]}"; do grep -h "Avg generation throughput" $OUT/vllm_$i.log | tail -1; done
  echo "FN_SESSION_DONE end=$(date -Is) out=$OUT"
  exit 0
fi
SH=()
for i in "${!GPUS[@]}"; do
  ids=$($V/bin/python -c "import json; ids=sorted(json.load(open('$EVC'))); ids=ids[:${LIMIT:-len(ids)}]; print(','.join(ids[$i::$SHARDS]))")
  (cd $HARNESS/kaggle/src_dataset && PYTHONPATH=src:scripts $V/bin/python scripts/eval_session.py \
     --tasks $EVC --solutions $EVS --provider openai --base-url http://127.0.0.1:$((PORT_BASE + i))/v1 --model flashnext \
     --task-ids "$ids" --concurrency $CONC --budget-seconds $BUDGET_S --schedule ${SCHEDULE:-fixed} \
     ${WINDOW_S:+--window-seconds $WINDOW_S} --gate-quantum ${GATE_QUANTUM:-0} \
     --max-completion-tokens 32768 --preserve-thinking on --enable-thinking on \
     --reasoning-effort $EFFORT --sampling thinking ${VISION:+--vision $VISION} --context-tokens $CTX --max-model-len $MAX_LEN \
     --final-feedback ${FEEDBACK:-on} ${TRIM_NOTES:+--trim-notes $TRIM_NOTES} --preview-images ${PREVIEW_IMAGES:-off} ${IMAGE_STYLE:+--image-style $IMAGE_STYLE} ${IMAGE_CELL:+--image-cell $IMAGE_CELL} ${GRIDLIB:+--gridlib $GRIDLIB} ${NOTES_EVERY_TURN:+--notes-every-turn} ${DROP_NOTES_TURN:+--drop-notes-turn} ${TIPS:+--tips $TIPS} ${NOTES:+--notes $NOTES} ${TRIM_FIXED:+--trim-fixed $TRIM_FIXED} ${DROP_NOTES_TURN_ALL:+--drop-notes-turn-all} ${TRIM_NOTE_NOTES:+--trim-note-notes $TRIM_NOTE_NOTES} ${NOTES_TURN_ONLY:+--notes-turn-only $NOTES_TURN_ONLY} ${TRIM_STRIP_REASONING:+--trim-strip-reasoning} ${TRIM_STRIP_KEEP_LAST:+--trim-strip-keep-last $TRIM_STRIP_KEEP_LAST} ${TRIM_NOTE_LAST:+--trim-note-last} --trim-keep ${TRIM_KEEP:-0.6} ${TEMP:+--temperature $TEMP} ${MULTI_SUBMIT:+--multi-submit $MULTI_SUBMIT} ${TEST_INPUTS:+--test-inputs $TEST_INPUTS} ${GRID_RUNS:+--grid-runs $GRID_RUNS} \
     --save-traces $OUT/traces --out $OUT/shard_$i.json > $OUT/shard_$i.log 2>&1) &
  SH+=($!)
done
wait "${SH[@]}"
for i in "${!GPUS[@]}"; do echo "== shard $i"; tail -5 $OUT/shard_$i.log; done
for i in "${!GPUS[@]}"; do
  grep -h "Avg generation throughput" $OUT/vllm_$i.log | tail -1
  grep -oE "Mean acceptance length: [0-9.]+" $OUT/vllm_$i.log | tail -30 | awk '{s+=$4; n++} END {if (n) printf "mean acceptance length %.2f\n", s/n}'
done
echo "FN_SESSION_DONE end=$(date -Is) out=$OUT"
