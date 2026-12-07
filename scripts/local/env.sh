# scripts/local/env.sh: paths, defaults and the server for arcagi eval runs on the RTX PRO 6000 server (4 x 96 GB,
# SM120, no slurm) - the Eden eval (scripts/eden/fn_session_eden.sbatch) on one machine: one TP2 server per GPU pair
# (Eden's h100x2 layout, the latest references' topology), eval-120, 16 sessions, 7200 s per task.
# Source it: source ~/arc3/arcagi/scripts/local/env.sh
export ARCAGI=${ARCAGI:-$HOME/arc3/arcagi}                            # this repo's checkout
export AOUT=${AOUT:-$HOME/arc3/arcagi_runs}                           # runs/<name>/ (traces, logs, stats, status)
export AMODEL=${AMODEL:-$HOME/arc3/models/qwen3-8-flash-next-nvfp4}   # NVIDIA's ModelOpt NVFP4, 512 experts (setup.sh model)
export ADATA=${ADATA:-$ARCAGI/data/raw}                               # arc-agi_evaluation_{challenges,solutions}.json
export AVENV=${AVENV:-$HOME/arc3/venvs/arcagi-harness}                # the harness venv (setup.sh venv)
export ART_BASE=${ART_BASE:-$HOME/arc3/lord_runtime_fi071}            # a pristine lord runtime: vLLM e9757321 + overlay
SITE=$ART_BASE/usr/local/lib/python3.12/dist-packages
CUDA=$ART_BASE/usr/local/cuda-13.0
ACACHE=${ACACHE:-/tmp/$USER/arcagi-cache}
AP=$ARCAGI/kaggle/flashnext_patches/apply_patches.py
# the eval (fn_eval_submitb.sh's defaults): sessions = server sequences, per-task budget, context, MTP drafts
A_CONC=${A_CONC:-16} A_BUDGET=${A_BUDGET:-7200} A_CTX=${A_CTX:-64000} A_MTP=${A_MTP:-3}
# A_BUDGET_TOKENS=N: a per-task budget of N generated tokens instead of A_BUDGET seconds (no time limit then)
A_MAX_LEN=$(( ( (A_CTX + 68300) * 100 / 95 + 1023 ) / 1024 * 1024 ))   # 139264 at 64k (session.py's notes-turn room)
# the latest references' server flags (prune_loop.sh / fn_eval_full_helios.sh)
A_SERVER_FLAGS=${A_SERVER_FLAGS:---prefix-match-unit 128 --max-num-batched-tokens 2560}

port_of() { echo $(( 18300 + ${1%%,*} )); }   # GPUs "2,3" -> 18302 (arcagi3's servers use 18123-18126)

# apy SCRIPT ARGS: the runtime's python (torch) on the CPU - for the prune tools (absolute paths)
apy() {
  local libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib d
  for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
  env CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONPATH="$SITE" LD_LIBRARY_PATH="$libs" python3.12 "$@"
}

# arm_config ARM: PARGS (apply_patches.py arguments), ARM_ENV (server switches), KV (--kv-cache-dtype)
#   noq  only what the checkpoint has: NVFP4 experts on Marlin W4A16 (activations BF16), everything else BF16, BF16
#        KV (the eval patches applied but switched off; the repo's "PURE recipe", fn_session_helios_v2.sbatch:25)
#   q    the eval references' stack (eval profile + fullstack = "fsvq8arq8"): INT8 g128 Marlin W8A16 projections /
#        dense / 96k LM head, FP8 draft head, INT8 vision, INT K5/V6 KV, INT8 all-reduce numerics (TP2)
#   clean  the checkpoint's weights untouched (as noq: NVFP4 experts on Marlin W4A16, projections / dense / LM head /
#        vision BF16) with every eval-profile patch and its switches except the weight quantization, and the INT
#        K5/V6 KV cache (+ the eval profile's 96k LM-head id subset, BF16 rows): fits one GPU (TP1, GPUS "0"), where
#        BF16 KV leaves too few tokens for 16 sessions x 64k (user 10-31); A_GPU_UTIL 0.95 by default; a per-task
#        budget of 200k generated tokens instead of time by default (A_BUDGET_TOKENS, user 10-31); the v27
#        submission's non-quantizing stack on top: the cache group (decode-tail checkpoints, the system prompt's
#        junction pin, the reply token pin applied with ARC_REPLY_PIN=${A_REPLY_PIN:-1}), arc3x, and the speculative
#        config's disable_eagle_block_drop, and the pin's ARC3PINDBG checks (group pindebug; PIN_DEBUG=0 off) (user 10-31: "we need to run with them"; reply pin: "Pin on")
#   cleanq the clean arm + v27's weight quantization only (user 10-31: "v27 weight quant"): INT8 W8A16 g128
#        projections / dense, INT8 96k LM head, FP8 draft-vocab head, INT8 vision tower; not fullstack's TP / PP
#        pieces (draft-head split, INT8 all-reduce numerics, RecoverSSM, indexer cap, vision drop)
# Both add kernel_report_patch (ARC_KERNEL_REPORT=1: the log names the GEMM / MoE kernel of every quantized layer -
# SM120 never ran this stack). STATS=1 adds the router statistics patch (group stats); the file is set per run.
# PRUNE=<mask json> adds arcagi3's load-time expert pruning (group prune; eval.sh passes the mask).
arm_config() {
  local add="kernel_report_patch"
  [ "${STATS:-0}" = 1 ] && add="$add stats"
  [ -n "${PRUNE:-}" ] && add="$add prune"
  [ -n "${ROUTE_SINGLE:-}" ] && add="$add single"
  case "$1" in
    noq) KV=auto
         ARM_ENV="ARC_ONLINE_FP8=0 ARC_ONLINE_FP8_DENSE=0" ;;
    q)   add="$add fullstack"; KV=nvfp4
         ARM_ENV="ARC_ONLINE_FP8=1 ARC_ONLINE_FP8_DENSE=1 $(python3 $AP --env --profile eval --add fullstack)" ;;
    clean) add="$add cache arc3x pindebug"; KV=nvfp4 A_GPU_UTIL=${A_GPU_UTIL:-0.95} A_BUDGET_TOKENS=${A_BUDGET_TOKENS:-200000}
         A_EAGLE_BLOCK_DROP_OFF=1
         ARM_ENV="ARC_ONLINE_FP8=0 ARC_ONLINE_FP8_DENSE=0 $(python3 $AP --env --profile eval --add "cache arc3x")
                  ARC_REPLY_PIN=${A_REPLY_PIN:-1} ARC_REPLY_PIN_DEBUG=${PIN_DEBUG:-1}" ;;
    cleanq) add="$add cache arc3x pindebug online_wq_patch vision_tower_patch"; KV=nvfp4 A_GPU_UTIL=${A_GPU_UTIL:-0.95}
         A_BUDGET_TOKENS=${A_BUDGET_TOKENS:-200000} A_EAGLE_BLOCK_DROP_OFF=1
         ARM_ENV="ARC_ONLINE_FP8=1 ARC_ONLINE_FP8_DENSE=1 $(python3 $AP --env --profile eval --add "cache arc3x")
                  ARC_WQ=int8 ARC_LM_HEAD_FP8=int8 ARC_DRAFT_HEAD_FP8=1 ARC_VISION_WQ=int8
                  ARC_REPLY_PIN=${A_REPLY_PIN:-1} ARC_REPLY_PIN_DEBUG=${PIN_DEBUG:-1}" ;;
    *) echo "unknown arm $1 (noq | q | clean | cleanq)" >&2; return 1 ;;
  esac
  # the cache group's miss log (ARC_DECODE_TAIL_DEBUG: long requests with a hit under half their prompt; TAIL_DEBUG=0 off)
  [[ " $add " == *" cache "* ]] && ARM_ENV="$ARM_ENV ARC_DECODE_TAIL_DEBUG=${TAIL_DEBUG:-1}"
  PARGS=(--profile eval --add "$add")
}

# start_server NAME GPUS PRIV LOG [ENV...]: the Eden serve() on GPUS (TP = their count) with the patched vllm copy
# PRIV first on PYTHONPATH; detached in its own session (stop_server kills the group). Echoes the PID.
start_server() {
  local name=$1 gpus=$2 priv=$3 log=$4; shift 4
  local tp=$(( $(tr -cd , <<< "$gpus" | wc -c) + 1 )) port spec=() menv=() cap=$A_CONC libs d sx=""
  [ "${A_EAGLE_BLOCK_DROP_OFF:-0}" = 1 ] && sx=', "disable_eagle_block_drop": true'   # (the submission's cache fix)
  port=$(port_of $gpus)
  if [ "$A_MTP" -gt 0 ]; then
    spec=(--speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": $A_MTP, \"use_local_argmax_reduction\": true$sx}")
    menv=(VLLM_QWEN4_EXP_DRAFT_VOCAB=$ARCAGI/kaggle/flashnext_patches/draft_vocab_32k.json
          VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1)
    cap=$(( (A_CONC * (1 + A_MTP) + 7) / 8 * 8 ))
  fi
  libs=$CUDA/targets/x86_64-linux/lib:$CUDA/lib64:$SITE/torch/lib
  for d in "$SITE"/nvidia/*/lib; do libs=$libs:$d; done
  mkdir -p $ACACHE/tmp
  setsid env CUDA_VISIBLE_DEVICES=$gpus CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false TORCH_CUDA_ARCH_LIST=12.0 \
    VLLM_ENABLE_CUDA_COMPATIBILITY=0 VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0 VLLM_WORKER_MULTIPROC_METHOD=spawn \
    OMP_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False VLLM_GDN_DECODE_KERNEL=triton \
    VLLM_ARC3_SM120_GEMM=0 VLLM_ARC3_GDN_RECOVERSSM=0 NCCL_NVLS_ENABLE=0 NCCL_IB_DISABLE=1 "${menv[@]}" \
    $ARM_ENV ARC_KERNEL_REPORT=1 "$@" \
    XDG_CACHE_HOME=$ACACHE VLLM_CACHE_ROOT=$ACACHE/vllm TRITON_CACHE_DIR=$ACACHE/triton \
    FLASHINFER_WORKSPACE_BASE=$ACACHE/flashinfer TMPDIR=$ACACHE/tmp HF_HOME=$ACACHE/hf PYTHONNOUSERSITE=1 \
    PYTHONPATH="$priv:$SITE/nvidia_cutlass_dsl/dsl_packages:$SITE" PATH="$CUDA/bin:$ART_BASE/usr/local/bin:$PATH" \
    CUDA_HOME="$CUDA" CUDACXX="$CUDA/bin/nvcc" LD_LIBRARY_PATH="$libs:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}" \
    python3.12 -s -m vllm.entrypoints.cli.main serve $AMODEL --served-model-name flashnext --host 127.0.0.1 \
      --port $port --load-format safetensors --dtype bfloat16 --tensor-parallel-size $tp --pipeline-parallel-size 1 \
      --distributed-executor-backend mp --gpu-memory-utilization ${A_GPU_UTIL:-0.90} --max-model-len $A_MAX_LEN \
      --max-num-seqs $A_CONC --enable-chunked-prefill --enable-prefix-caching \
      --mm-processor-kwargs '{"max_pixels": 1048576}' --limit-mm-per-prompt '{"image": 64, "video": 0}' \
      --kv-cache-dtype $KV --async-scheduling --no-enable-log-requests --chat-template $AMODEL/chat_template.jinja \
      --moe-backend marlin --max-num-batched-tokens 2048 --max-cudagraph-capture-size $cap \
      --cpu-offload-params embed_tokens --mamba-ssm-cache-dtype bfloat16 --prefix-cache-retention-interval 0 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --generation-config vllm \
      --engram-config '{"cpu_offload": true}' --attention-config '{"indexer_kv_dtype": "fp8"}' \
      --default-chat-template-kwargs '{"preserve_thinking": true, "reasoning_effort": "xhigh"}' \
      "${spec[@]}" $A_SERVER_FLAGS > $log 2>&1 < /dev/null &
  echo $!
}

# stop_server GPUS: kill the server on GPUS' port (its whole process group: API server, engine, workers)
stop_server() {
  local port pat pid
  port=$(port_of $1); pat="cli.main serve .*--port $port"
  for pid in $(pgrep -f "$pat"); do kill -TERM -- -$(ps -o pgid= -p $pid | tr -d ' ') 2>/dev/null; done
  sleep 10
  for pid in $(pgrep -f "$pat"); do kill -KILL -- -$(ps -o pgid= -p $pid | tr -d ' ') 2>/dev/null; done
}
