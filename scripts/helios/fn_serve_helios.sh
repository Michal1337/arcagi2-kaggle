# Flash-Next serving on Helios GH200 (aarch64), sourced by the fn_*.sbatch jobs.
# Runtime = the Kaggle submission's: vLLM nightly e9757321 (its arm64 image, as an apptainer SIF) + the arcagi3
# overlay ($F/lord_rt, 32 Python files) + our patches, applied to a writable copy of the image's vllm package
# ($F/rt_site: the scored set; $F/rt_site_all: + MTP / RecoverSSM-PP). Serving flags = the submission kernel's,
# except the layout: one server per GH200 (TP1; 96 GB holds REAP-448 whole), which the Kaggle TP2 x PP2 cannot,
# and MTP: ON by default since 2026-10-06 (user: "turn on mtp on helios permanently") -- MTP=3 draft tokens with
# the 32k draft vocab and local argmax (the Eden H200 test's arm, job 1820458: +38% burst, acceptance ~2.5), served
# from rt_site_all (mtp_tp_patch); MTP=0 = the scored no-MTP serving (then SITE=$F/rt_site).
S=/path/to/scratch
F=$S/fn
VLLM_COMMIT=e9757321527ca1ecd514c07c1418dd2c53da3d19
SIF=$F/vllm_e9757321_arm64.sif
MTP=${MTP:-3}
SITE=${SITE:-$F/rt_site_all}
SITE_ALL=$F/rt_site_all
# the served checkpoint (MODEL_DIR overrides): REAP-448 by default; the full 512-expert mixed NVFP4/FP8 checkpoint is
# $S/arcagi3/models/hf-mixed-mtp-nvfp4 (with SERVE_EXTRA="--quantization compressed-tensors"; its BF16 PLE pins
# ~102 GB of host memory per server -> --mem 300G for two servers)
REAP=${MODEL_DIR:-$S/llms/Qwen3.8-Flash-Next-REAP-448}
HV=$S/venvs/fn_harness                      # host python for the harness client (openai numpy scipy pillow matplotlib)
SCORED_PATCHES="pp_ple_patch pp_kv_patch online_fp8_attn_patch"
ALL_PATCHES="$SCORED_PATCHES mtp_tp_patch recoverssm_pp_patch"
EXTRA_ENV=${EXTRA_ENV:-}                    # space-separated KEY=VALUE pairs added to the container env

fn_exec() {  # $1 = site dir, $2 = CUDA_VISIBLE_DEVICES, rest = command run in the container
  local site=$1 gpus=$2
  shift 2
  local pairs=(FN_SITE=$site CUDA_VISIBLE_DEVICES=$gpus PYTHONUNBUFFERED=1
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False VLLM_GDN_DECODE_KERNEL=triton
    VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_ENABLE_CUDA_COMPATIBILITY=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
    VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_CUDA_ARCH_LIST=9.0
    OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_ARC3_SM120_GEMM=0 VLLM_ARC3_GDN_RECOVERSSM=0
    ARC_ONLINE_FP8=${FP8_PROJ:-1}
    HF_HOME=$F/cache/hf XDG_CACHE_HOME=$F/cache TORCHINDUCTOR_CACHE_DIR=$F/cache/inductor
    TRITON_CACHE_DIR=$F/cache/triton FLASHINFER_WORKSPACE_BASE=$F/cache/flashinfer VLLM_CACHE_ROOT=$F/cache/vllm
    $EXTRA_ENV)
  local envs=()
  for kv in "${pairs[@]}"; do envs+=("APPTAINERENV_$kv"); done
  env "${envs[@]}" apptainer exec --nv --cleanenv --bind $S --bind /dev/shm --bind /tmp $SIF \
    bash $F/repo/scripts/helios/fn_in.sh "$@"
}

fn_serve() {  # $1 = gpu, $2 = port, $3 = log, $4 = model dir; env: MAX_LEN SEQS UTIL MAX_PIXELS SERVE_EXTRA MTP; PID in SPID
  local gpu=$1 port=$2 log=$3 model=$4 spec=() menv="" cap=${SEQS:-16}
  if [ "${MTP:-0}" -gt 0 ]; then  # (CUDA graphs up to a decode step's tokens: seqs x (1 + drafts), a multiple of 8)
    spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $MTP, \"use_local_argmax_reduction\": true}")
    menv="VLLM_QWEN4_EXP_DRAFT_VOCAB=$F/lord_rt/draft_vocab_32k.json VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1"
    cap=$(( (${SEQS:-16} * (1 + MTP) + 7) / 8 * 8 ))
  fi
  EXTRA_ENV="$menv $EXTRA_ENV" fn_exec $SITE $gpu python3 -m vllm.entrypoints.cli.main serve $model --served-model-name flashnext \
    --host 127.0.0.1 --port $port --load-format safetensors --dtype bfloat16 \
    --tensor-parallel-size 1 --pipeline-parallel-size 1 --distributed-executor-backend mp \
    --gpu-memory-utilization ${UTIL:-0.90} --max-model-len ${MAX_LEN:-139264} --max-num-seqs ${SEQS:-16} \
    --enable-chunked-prefill --enable-prefix-caching \
    --mm-processor-kwargs "{\"max_pixels\": ${MAX_PIXELS:-1048576}}" --limit-mm-per-prompt '{"image": 64, "video": 0}' \
    --kv-cache-dtype fp8_e4m3 --async-scheduling --no-enable-log-requests \
    --chat-template $model/chat_template.jinja --moe-backend marlin --max-num-batched-tokens 2048 \
    --max-cudagraph-capture-size $cap --cpu-offload-params embed_tokens \
    --mamba-ssm-cache-dtype bfloat16 --prefix-cache-retention-interval 0 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --generation-config vllm \
    --engram-config '{"cpu_offload": true}' --attention-config '{"indexer_kv_dtype": "fp8"}' \
    --default-chat-template-kwargs '{"preserve_thinking": true, "reasoning_effort": "xhigh"}' \
    "${spec[@]}" ${SERVE_EXTRA:-} > $log 2>&1 &
  SPID=$!
}

fn_wait_up() {  # $1 = port, $2 = pid, $3 = log, $4 = timeout s; returns 1 if the server died / timed out
  local t0=$(date +%s)
  until curl -sf --noproxy '*' http://127.0.0.1:$1/v1/models > /dev/null; do
    kill -0 $2 2>/dev/null || { echo "server on $1 DIED"; grep -vE "it/s\]|Loading safetensors" $3 | tail -40; return 1; }
    (( $(date +%s) - t0 > $4 )) && { echo "server on $1 not up after $4 s"; tail -20 $3; return 1; }
    sleep 15
  done
  echo "server on $1 up in $(( $(date +%s) - t0 )) s: $(grep -oE 'GPU KV cache size: [0-9,]+ tokens' $3 | head -1); $(grep -oE 'Model loading took [0-9.]+ GiB' $3 | head -1)"
}

fn_stage_model() {  # $1 = source dir, $2 = /dev/shm target: Lustre mmap page faults are slow (Eden 1818852)
  rm -rf $2 && mkdir -p $2
  local t0=$(date +%s)
  (cd $1 && find . -maxdepth 1 -type f ! -name ".*" -print0 | xargs -0 -P 16 -I{} cp {} "$2/{}")
  echo "model -> $2 in $(( $(date +%s) - t0 )) s: $(du -sh $2 | cut -f1)"
}

fn_host_env() {  # the host side (harness client, curl): libbz2 symlink dir, no proxies for 127.0.0.1
  export LD_LIBRARY_PATH=$S/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ftp_proxy all_proxy ALL_PROXY
  export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost
  export PYTHONUNBUFFERED=1 OPENAI_API_KEY=local-dummy OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
}
