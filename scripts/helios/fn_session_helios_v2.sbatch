#!/bin/bash
#SBATCH -A your-gpu-account
#SBATCH -p plgrid-gpu-gh200
#SBATCH --gres=gpu:2
#SBATCH -c 64
#SBATCH --mem 200G
#SBATCH -t 06:00:00
#SBATCH -J fn-v2
#SBATCH -o /path/to/scratch/logs/fn_v2_%j.log
# Helios port of scripts/eden/fn_session_eden.sbatch (lord runtime, MODEL=reap) -- user 2026-10-24: "queue 2 more
# runs there" (REAP mask96, harness 527786d0, runs list off). The SAME serving as an Eden REAP mask96 eval:
#   runtime  $F/rt_site_v22 = the Eden launcher's patched vllm package (PATCHES + lm_head_fast / fp8_scale_bf16 /
#            online_wq + arc3 b12x-shared-workspace,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int), built on Eden
#            (build_rt_eden.sh, 2026-10-24) and laid over the arm64 image's own package of the same vLLM commit
#            e9757321: every non-binary file identical to Eden's (sha256 manifest), compiled files the image's
#   server   fn_session_eden's serve() env and flags (MTP 3, nvfp4 KV + INT K5/V6, INT8 projections, cap 128, the
#            balanced 96k head, FP8 dense, router mask), one server per TP GPUs, inside the SIF
#   harness  eval_session.py with fn_session_eden's arguments; $HARNESS = a `git archive` of the commit
# A run = several jobs sharing a TAG, each serving its own shards (ids[k::SHARDS], k = SHARD_OFFSET + server index):
#   TAG=x SHARDS=2 SHARD_OFFSET=0 sbatch fn_session_helios_v2.sbatch   +   ... SHARD_OFFSET=1 ...
# = Eden's h100x4 layout (two TP2 servers, CONC sessions each) as two 2-GPU jobs (whole 4-GPU nodes are rarely free).
#   env: TAG SHARDS(servers in this job) SHARD_OFFSET(0) TP(2) CONC(32) SEQS(=CONC) BUDGET_S(7200) EFFORT(xhigh)
#        CTX(64000) MAX_LEN(from CTX, as Eden) MTP(3) MASK($F/prune/mask96.json; none = no router mask) KV_DTYPE(nvfp4)
#        FP8_DENSE(1) LM(the checkpoint dir; default REAP-448)
# The PURE recipe (no quantization of ours, Eden 1925261's): LM=<NVIDIA dir> MASK=none KV_DTYPE=auto FP8_DENSE=0
#        SERVER_ENV=ARC_ONLINE_FP8=0
#        SERVER_ENV(Eden's REAP v20q8 set) SERVER_FLAGS GRID_RUNS MULTI_SUBMIT TEST_INPUTS FEEDBACK(on) LIMIT
#        HARNESS($F/harness_527786d0) SITE_RT($F/rt_site_v22) PORT_BASE
source /etc/profile   # before set -u: the profile reads unset variables (HISTCONTROL)
set -u
S=/path/to/scratch
F=$S/fn
SIF=$F/vllm_e9757321_arm64.sif
SITE_RT=${SITE_RT:-$F/rt_site_v22}
HARNESS=${HARNESS:-$F/harness_527786d0}
HV=$S/venvs/fn_harness
LM=${LM:-$S/llms/Qwen3.8-Flash-Next-REAP-448}   # (LM=$S/llms/Qwen3.8-Flash-Next-NVFP4: the NVIDIA 512 checkpoint)
MTP=${MTP:-3}
TP=${TP:-2}
PORT_BASE=${PORT_BASE:-$(( 9000 + ${SLURM_JOB_ID:-0} % 2000 * 8 ))}
TAG=${TAG:-fn_eval120_helios_${SLURM_JOB_ID}}
BUDGET_S=${BUDGET_S:-7200}
CONC=${CONC:-32}
SEQS=${SEQS:-$CONC}
EFFORT=${EFFORT:-xhigh}
CTX=${CTX:-64000}
MAX_LEN=${MAX_LEN:-$(( ( (CTX + 68300) * 100 / 95 + 1023 ) / 1024 * 1024 ))}
MASK=${MASK:-$F/prune/mask96.json}
KV_DTYPE=${KV_DTYPE:-nvfp4}
FP8_DENSE=${FP8_DENSE:-1}
SERVER_ENV=${SERVER_ENV:-"VLLM_KV_CACHE_LAYOUT=BLHNC VLLM_ARC3_QSA_KV_INT=5,6,1 VLLM_ARC3_QSA_KV_INT_MTP=7,4,1 ARC_LM_HEAD_SUBSET=$F/lm_head_subset_ours_96k.json ARC_LM_HEAD_BALANCE=1 VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel,B12xTensorFP8ScaledMMLinearKernel,PerTensorTorchFP8ScaledMMLinearKernel,ChannelWiseTorchFP8ScaledMMLinearKernel ARC_FP8_SCALE_BF16=1 ARC_WQ=int8 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128"}
IFS=, read -ra ALL_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1}"
(( ${#ALL_GPUS[@]} % TP == 0 )) || { echo "FN_SESSION_FAILED ${#ALL_GPUS[@]} GPUs do not split into TP=$TP servers"; exit 1; }
GPUS=()
for (( g = 0; g < ${#ALL_GPUS[@]}; g += TP )); do GPUS+=("$(IFS=,; echo "${ALL_GPUS[*]:g:TP}")"); done
SHARDS=${SHARDS:-${#GPUS[@]}}
OFF=${SHARD_OFFSET:-0}
OUT=$F/results/$TAG
mkdir -p $OUT/traces
CACHE=$F/cache_v22
mkdir -p $CACHE/tmp
echo "fn-eval-helios: tag=$TAG shards $OFF..$(( OFF + ${#GPUS[@]} - 1 )) of $SHARDS budget=${BUDGET_S}s conc=$CONC seqs=$SEQS effort=$EFFORT ctx=$CTX max_len=$MAX_LEN model=$(basename $LM) mtp=$MTP tp=$TP ports=$PORT_BASE+ mask=$MASK runtime=$SITE_RT trim_keep=${TRIM_KEEP:-0.6} fp8_dense=$FP8_DENSE kv=$KV_DTYPE server_env=\"$SERVER_ENV\" server_flags=\"${SERVER_FLAGS:-}\" schedule=${SCHEDULE:-fixed} multi_submit=${MULTI_SUBMIT:-} test_inputs=${TEST_INPUTS:-} grid_runs=${GRID_RUNS:-} feedback=${FEEDBACK:-on} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-?} harness=$HARNESS commit=$(cat $HARNESS/COMMIT 2>/dev/null) start=$(date -Is)"
[ -f $SIF ] && [ -d $SITE_RT/vllm ] && [ -f $LM/config.json ] && { [ "$MASK" = none ] || [ -f $MASK ]; } \
  || { echo "FN_SESSION_FAILED missing SIF / runtime / model / mask"; exit 1; }
# the host side (harness client, curl): libbz2 symlink dir, no proxies for 127.0.0.1
export LD_LIBRARY_PATH=$S/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ftp_proxy all_proxy ALL_PROXY
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
export PYTHONUNBUFFERED=1 OPENAI_API_KEY=local-dummy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
$HV/bin/python -c "import openai, numpy, scipy, PIL, matplotlib" || { echo "FN_SESSION_FAILED harness venv"; exit 1; }
PIDS=()
cleanup() {  # only THIS job's servers (by their ports)
  kill ${PIDS[*]} 2>/dev/null
  for i in "${!GPUS[@]}"; do pkill -u $USER -f -- "--port $(( PORT_BASE + OFF + i )) " 2>/dev/null; done
  sleep 5
}
trap cleanup EXIT
DP=/usr/local/lib/python3.12/dist-packages
CUDA=/usr/local/cuda-13.0
serve() {  # $1 = the server's GPU indices (comma list of TP), $2 = port, $3 = log; PID in SPID
  local spec=() menv=() cap=$SEQS
  if [ "$MTP" -gt 0 ]; then
    spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP, \"use_local_argmax_reduction\": true}")
    menv=(VLLM_QWEN4_EXP_DRAFT_VOCAB=$F/lord_rt/draft_vocab_32k.json VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1)
    cap=$(( (SEQS * (1 + MTP) + 7) / 8 * 8 ))
  fi
  [ "$MASK" = none ] || menv+=(ARC_EXPERT_MASK=$MASK)
  # fn_session_eden's server env, in the container (APPTAINERENV_*); later pairs win, as with env(1)
  local pairs=(CUDA_VISIBLE_DEVICES=$1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
    TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=9.0 VLLM_ENABLE_CUDA_COMPATIBILITY=0
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=4
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False VLLM_GDN_DECODE_KERNEL=triton VLLM_ARC3_SM120_GEMM=0
    VLLM_ARC3_GDN_RECOVERSSM=0 ARC_ONLINE_FP8=1 ARC_ONLINE_FP8_DENSE=$FP8_DENSE NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1
    "${menv[@]}" $SERVER_ENV
    XDG_CACHE_HOME=$CACHE VLLM_CACHE_ROOT=$CACHE/vllm TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor
    FLASHINFER_WORKSPACE_BASE=$CACHE/flashinfer TMPDIR=$CACHE/tmp HF_HOME=$CACHE/hf PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
    PYTHONPATH=$SITE_RT:$DP/nvidia_cutlass_dsl/dsl_packages:$DP CUDA_HOME=$CUDA CUDACXX=$CUDA/bin/nvcc)
  local envs=()
  for kv in "${pairs[@]}"; do envs+=("APPTAINERENV_$kv"); done
  env "${envs[@]}" apptainer exec --nv --cleanenv --bind $S --bind /dev/shm --bind /tmp $SIF \
    python3 -s -m vllm.entrypoints.cli.main serve $LM --served-model-name flashnext --host 127.0.0.1 --port $2 \
      --load-format safetensors --dtype bfloat16 --tensor-parallel-size $TP --pipeline-parallel-size 1 \
      --distributed-executor-backend mp --gpu-memory-utilization 0.90 --max-model-len $MAX_LEN \
      --max-num-seqs $SEQS --enable-chunked-prefill --enable-prefix-caching \
      --mm-processor-kwargs '{"max_pixels": 1048576}' --limit-mm-per-prompt '{"image": 64, "video": 0}' \
      --kv-cache-dtype $KV_DTYPE --async-scheduling --no-enable-log-requests \
      --chat-template $LM/chat_template.jinja --moe-backend marlin --max-num-batched-tokens 2048 \
      --max-cudagraph-capture-size $cap --cpu-offload-params embed_tokens \
      --mamba-ssm-cache-dtype bfloat16 --prefix-cache-retention-interval 0 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --generation-config vllm \
      --engram-config '{"cpu_offload": true}' --attention-config '{"indexer_kv_dtype": "fp8"}' \
      --default-chat-template-kwargs '{"preserve_thinking": true, "reasoning_effort": "xhigh"}' \
      "${spec[@]}" ${SERVER_FLAGS:-} > $3 2>&1 &
  SPID=$!
}
echo "servers: ${GPUS[*]} (TP=$TP); in the image: $(env APPTAINERENV_PYTHONPATH=$SITE_RT apptainer exec --cleanenv --bind $S $SIF bash -c "ls -d $CUDA >/dev/null && echo cuda ok; python3 -c 'import vllm, os; print(vllm.__file__)'" 2>&1 | tr '\n' ' ')"
for i in "${!GPUS[@]}"; do
  k=$(( OFF + i ))
  ! curl -sf --noproxy '*' -m 5 http://127.0.0.1:$((PORT_BASE + k))/v1/models > /dev/null \
    || { echo "FN_SESSION_FAILED port $((PORT_BASE + k)) is already served on this node"; exit 1; }
  serve ${GPUS[$i]} $((PORT_BASE + k)) $OUT/vllm_$k.log
  PIDS+=($SPID)
  sleep 20
done
for i in "${!GPUS[@]}"; do
  k=$(( OFF + i ))
  t0=$(date +%s)
  until curl -sf --noproxy '*' http://127.0.0.1:$((PORT_BASE + k))/v1/models > /dev/null; do
    kill -0 ${PIDS[$i]} 2>/dev/null || { echo "FN_SESSION_FAILED server $k died"; grep -vE "it/s\]|Loading safetensors" $OUT/vllm_$k.log | tail -40; exit 1; }
    (( $(date +%s) - t0 > 3600 )) && { echo "FN_SESSION_FAILED server $k not up"; tail -20 $OUT/vllm_$k.log; exit 1; }
    sleep 15
  done
  echo "server $k up: $(grep -oE 'GPU KV cache size: [0-9,]+ tokens' $OUT/vllm_$k.log | head -1); $(grep -oE 'Model loading took [0-9.]+ GiB' $OUT/vllm_$k.log | head -1); $(grep -c '\[expert mask\]' $OUT/vllm_$k.log) masked layers"
done
EVC=$S/arcagi/data/raw/arc-agi_evaluation_challenges.json
EVS=$S/arcagi/data/raw/arc-agi_evaluation_solutions.json
SH=()
for i in "${!GPUS[@]}"; do
  k=$(( OFF + i ))
  ids=$($HV/bin/python -c "import json; ids=sorted(json.load(open('$EVC'))); ids=ids[:${LIMIT:-len(ids)}]; print(','.join(ids[$k::$SHARDS]))")
  (cd $HARNESS/kaggle/src_dataset && PYTHONPATH=src:scripts $HV/bin/python scripts/eval_session.py \
     --tasks $EVC --solutions $EVS --provider openai --base-url http://127.0.0.1:$((PORT_BASE + k))/v1 --model flashnext \
     --task-ids "$ids" --concurrency $CONC --budget-seconds $BUDGET_S --schedule ${SCHEDULE:-fixed} \
     ${WINDOW_S:+--window-seconds $WINDOW_S} --gate-quantum ${GATE_QUANTUM:-0} \
     --max-completion-tokens 32768 --preserve-thinking on --enable-thinking on \
     --reasoning-effort $EFFORT --sampling thinking ${VISION:+--vision $VISION} --context-tokens $CTX --max-model-len $MAX_LEN \
     --final-feedback ${FEEDBACK:-on} --preview-images ${PREVIEW_IMAGES:-off} --trim-keep ${TRIM_KEEP:-0.6} \
     ${TEMP:+--temperature $TEMP} ${MULTI_SUBMIT:+--multi-submit $MULTI_SUBMIT} ${TEST_INPUTS:+--test-inputs $TEST_INPUTS} \
     ${GRID_RUNS:+--grid-runs $GRID_RUNS} \
     --save-traces $OUT/traces --out $OUT/shard_$k.json > $OUT/shard_$k.log 2>&1) &
  SH+=($!)
done
wait "${SH[@]}"
for i in "${!GPUS[@]}"; do k=$(( OFF + i )); echo "== shard $k"; tail -5 $OUT/shard_$k.log; done
for i in "${!GPUS[@]}"; do grep -h "Avg generation throughput" $OUT/vllm_$(( OFF + i )).log | tail -2; done
echo "FN_SESSION_DONE end=$(date -Is) out=$OUT"
