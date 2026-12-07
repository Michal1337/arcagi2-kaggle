"""Assemble kaggle/flashnext_submission/kernel.py: the probe's TESTED helpers copied verbatim (ast source
segments of probe.py), the prebuilt runtime's helpers (ast source segments of ../flashnext_runtime/runtime_parts.py,
the runtime kernel's own code) + the submission logic."""
import ast
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _segments(path, funcs, assigns):
    src = path.read_text(encoding="utf-8")
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef) and node.name in funcs:
            out[node.name] = ast.get_source_segment(src, node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in assigns:
            seg = ast.get_source_segment(src, node)
            line = src.splitlines()[node.lineno - 1]
            out[node.targets[0].id] = line if line.startswith(seg) else seg
    missing = [n for n in funcs + assigns if n not in out]
    assert not missing, (path.name, missing)
    return out


WANT_FUNCS = ["sh", "stop", "faults", "tail"]
WANT_ASSIGN = ["RUNTIME"]
# v30: the runtime is prebuilt (kaggle/flashnext_runtime: the layers, the overlay and every patch applied once, the
# .pyc compiled) -- unpacked here, never patched; the shard window and the caches are runtime_parts.py's
RT_FUNCS = ["warm", "drop_cache", "find", "cuda_driver_dir", "unpack_runtime", "runtime_env", "model_shards",
            "mem_available", "shard_window", "_window", "cache_counts", "cache_new", "restore_caches"]
RT_ASSIGN = ["RT", "SITE_REL", "RUNTIME_MANIFEST", "CACHE", "CACHE_TGZ", "SHARD_WINDOW", "WINDOW_SPARE",
             "SHARD_READERS", "SHARD_STREAMS", "PROGRESS", "WINDOW_STATS"]
parts = _segments(ROOT / "flashnext_probe" / "probe.py", WANT_FUNCS, WANT_ASSIGN)
rt_parts = _segments(ROOT / "flashnext_runtime" / "runtime_parts.py", RT_FUNCS, RT_ASSIGN)
_spec = importlib.util.spec_from_file_location("flashnext_build_runtime", ROOT / "flashnext_runtime" / "build_runtime.py")
_BR = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_BR)
RUNTIME_IDENTITY, RUNTIME_SHA = _BR.identity()
# v7 (user 2026-10-10: "submit with mtp, but without the unconfirmed vllm patches"): the E2E probe on 16 eval
# tasks (45658482) reproduced v6's 0.00 -- the MTP server (RecoverSSM under PP + load-time pruning + the 32k
# draft vocabulary) died ~4.5 min into real sessions with "CUDA error: an illegal memory access", every session
# then failed. Kept: the patches of the full LB runs (v2-v4: pp_ple, pp_kv, online_fp8_attn) + mtp_tp (MTP
# cannot run under TP without it; probe v11's MTP arms without the rest were healthy). Not applied any more:
# recoverssm_pp, expert_prune.
# v8 (2026-10-10, root cause found on Eden's MIG slices): the crash was the deferred spec-decode mamba align
# postprocess of PP non-last ranks indexing the live batch-order block table with an older step's rows ->
# pp_align_snapshot_patch (after recoverssm_pp: both edit mamba_hybrid.py); qsa_pos_guard_patch bounds the QSA
# pre-indexer's RoPE positions as a safety net (0 events with the fix in Eden's 20-min runs). v6's stack is back.
# v9 (2026-10-12): pp_cohort_patch (decode groups balanced across the 2 PP stages: +4.6% session tok/s on L4,
# Kaggle cohort probe), switched on by VLLM_PP_COHORT_BALANCE=1 in serve(); pp_align_snapshot's pointer copy no
# longer blocks (8e2893a3: stage 1 waited ~10 ms of every ~51 ms step on L4; Eden 1827043: +9.4% decode, 16/16 easy).
# v10 (2026-10-12): topk_logits_patch with ARC_TOPK_LOGITS=1 in serve(): the last stage samples from the vocab-parallel
# global top K+32 instead of all-gathering the [tokens, vocab] logits (Eden 1827153: 80,188 rows verified against the
# gathered logits, 0 mismatched; Kaggle speed probe v3: decode +8.7% / pure +8.2% vs v9, 0 fallbacks).
# v19 (2026-10-21): + index_filter_patch AFTER expert_prune_patch (its anchor includes the line this one rewrites).
# v30 (2026-11-01): the patch set is registry.py's kaggle profile, applied once in the prebuilt runtime (RUNTIME_IDENTITY).

HEADER = '''"""ARC Prize 2026 submission kernel: Qwen3.8-Flash-Next (NVIDIA NVFP4, 256-448 routed experts per layer) in the session
harness, on Kaggle L4x4.

v31 (2026-11-02; user: "okay lets submit, with cap") = v30 (kernel version 31) with (a) the experts =
  prune_t7680_s25_q2chain_bal.json: branch l4-tests-1031 a824b7b4's prune_t7680_s25_q2chain.json (the 2-submit pruning
  chain's s2.5 = its s2 + 1536 from the s2 runs' router stats, inside v30's s3; 7680 dropped = v27's count, 256-448
  kept per layer) in prune_balance.py's EP order (M=64 on v29's routing sample): +400 / +368 experts per stage-1 /
  stage-2 GPU vs v30 (+1.07 / +1.00 GiB); (b) KV_CACHE_MEMORY 8.25e9 -> 7.551e9 = 1,125 blocks of 6,709,248 B on stage
  2 = 2,304,000 tokens = 72.0k per session at 32 (v27: 28 sessions at 71.6k with the same 7680 pruned -- 32 fit now by
  the 24/24 split's narrower stage-1 KV block, 5.75 vs 6.19 MB = -475 MiB at 1,125 blocks, and the PLE pack). The
  indexer's prefill logits cap stays at 128 MB. Real-L4 probes of exactly this kernel (kernel v31 + these two lines):
  flashnext-l4-s25-probe v1 (1 h: 668.6 tok/s, peak allocated 20,825 / 20,816 MiB, retries 2 / 4, 0 OOMs, 0
  preemptions, KV peak 79.5%) and flashnext-l4-s25-3h-probe v1 (3 h: 637.5 tok/s -- 681.6 / 625.5 / 615.8 per hour --
  peak allocated 20,843 / 20,835 MiB flat from t+65 to the end, min free 24 / 68, retries 3 / 2, 0 OOMs, 0 preemptions,
  KV peak 86.7%, 0 tail evictions); without the cap (flashnext-l4-s25-nocap-probe v1, 1 h): decode identical, retries
  4 / 8, min free 8 / 18, no gain. Everything else = v30's.

v30 (2026-11-01; user: "consolidate kaggle, look how arcagi3 did it our own dataset with runtime with patches already
  applied, also look at the improved model loading ... look what caches can we precompute and put into a dataset use
  all the patches including marlin and ple") = v29's serving with (a) the PREBUILT RUNTIME: the output of the CPU kernel
  RUNTIME_KERNEL (kaggle/flashnext_runtime/build_runtime.py: the vLLM image's layers + their overlay + registry.py's
  kaggle profile with the diag group applied by apply_patches.py + every module's .pyc, in 12 tar.gz parts) is
  unpacked in parallel instead of building the runtime on every start (v29: the layers ~115 s, 23 patches from three
  places, a copy of the vllm package for the INT KV patches; then every server process compiled the bytecode of what
  it imported) -- one site: the INT copy of v15-v29 had exactly these files, the v4 rung's patches are inert without
  their switches; the kernel refuses a runtime of another identity (RUNTIME_SHA); (b) ple_pack_patch (ARC_PLE_PACK=1:
  the replicated PLE state in a GDN KV group at its real page; Eden A/B 1936205/06 at v29's shape: pool 2,383,403 ->
  2,453,504, 64 fewer blocks held at 32 sessions, KV peak 82.1 -> 75.9%, hit-vs-cold KL at the noise floor, speed /
  acceptance within noise) and marlin_mpad_patch (ARC_MARLIN_MPAD_MAX=127: dense Marlin GEMMs of 65-127 rows in one
  launch; L4 bench 10.13 -> 9.45 ms per stage-1 step at 72 rows; ~1 BF16 step on some rows, no eval yet); (c) the shard
  window of arcagi3 4241b00: from the server's start (v8-v29: from vLLM's first progress line), 4 readers x 12 streams
  (2 x 8), 28 GB ahead bounded by MemAvailable (10 GB), the reads repeated at the first progress line, LOAD lines per
  shard (v29 probe: 80 GB in 284 s); (d) every compile / tuning cache under /tmp/fn-cache -- Triton's autotune winners
  (TRITON_CACHE_AUTOTUNING=1) and the driver's PTX JIT cache (CUDA_CACHE_PATH) too -- restored from dataset
  majkel1337/flashnext-cache-v30 = the L4 cache probe flashnext-cache-r1's fn-cache.tgz alone (this kernel's serving on
  runtime r2 after a 30-min window: 2,471 Triton + 48 Inductor + 1 FlashInfer + 2 vLLM files; the v20 cache's 2,039
  Triton files left 400 built at that probe's boot and 11 kernels JIT'd while serving; its rewarm boot on them built
  none, engine init 40.2 -> 28.6 s; the driver's PTX cache stays empty: nothing JIT'd from PTX); the probe's output
  itself is not attached (its harness copy, submission.json and session files would meet this kernel's globs); then
  (user: "okay check new commit, this is final, need to add --submits 2 --budget-tokens 300000") (e) the experts =
  prune_t9216_s3_q2chain_bal.json: branch l4-tests-1031 cc6c49ae's prune_t9216_s3_q2chain.json (the 2-submit pruning
  chain's s3: 3072 per step, each step from the previous step's three 2-submit runs' router stats; 9216 dropped,
  224-416 kept per layer, 97.6% of v29's dropped ids) in prune_balance.py's EP order (M=64 on v29's routing sample);
  local 2-submit runs 106.50 / 102.50 / 100.67 (v29's mask 100.00 / 105.83 / 99.00, unpruned 111.00 / 106.17 /
  101.33); at 24/24 a stage-1 GPU holds 32 experts fewer than in v29 (-88.5 MB), a stage-2 GPU 32 more (+88.5 MB: the
  v29 probe's stage-2 peak allocated 20,228 MiB -> ~20,312, under its stage-1 20,332); (f) HARNESS = dataset
  majkel1337/arcagi-harness-src-v27 (kaggle/src_dataset at cc6c49ae = v26's harness + NOTES KEPT 4397d6cb, one trim
  line with arcagi3's TRIM_NOTE ee9e86a3, the state summary without its header 160cf785, the 2-submit switch and the
  tail repeats single submit with the most tokens first within TAIL_ORDER's bands 28a21ff3, the per-session token cap
  cc6c49ae) run with --submits 2 --budget-tokens 300000: the first pass two submissions (v18's two-slot protocol), the
  tail repeats single submit; at most 300k generated tokens per session in both passes (checked at a turn's start), a
  capped session keeps its answers and gets no repeat (scripts/local/README.md 2026-11-01: the Kaggle plan, 13.85M
  tokens per 120 tasks: 2-submit pass 1 + single-submit repeats +2.0 to +4.6 over two single-submit passes, the 300k
  cap +0.2 / +0.7 / +0.4 over none; 2-submit local runs +9-10% tokens). The expert mask (PRUNE, embedded) and the
  harness dataset are this kernel's, not the runtime's; (g) KV_CACHE_MEMORY 8.04e9 -> 8.25e9 (user: "okay lets submit at
  32 session, but you can keep the larger kv pool since it works"): 1,229 blocks = 2,516,992 tokens = 78.7k per session
  at 32 (8.04e9 with the PLE pack: 2,453,504). Real-L4 probes on this kernel: flashnext-cache-r1 v1 (32 sessions,
  8.04e9, 30 min: 710.6 tok/s, setup 8.5 min vs v29's 12.5, peak allocated 20,168 / 20,261 MiB, 0 OOMs) and
  flashnext-l4-s34-probe v1 (34 sessions on this pin, 1 h: 660.0 tok/s -- 68 rows per micro-batch cross dense Marlin's
  64; peak allocated 20,381 / 20,487 MiB, min free 12 / 88, retries 1 / 2, 0 OOMs, 0 preemptions, KV peak 82.8%).
  Sessions (32), split, schedule and the dry run = v29's (the dry run also checks that the attached harness's runner
  takes --submits and --budget-tokens).

v29 (2026-11-01; user: "okay get new mask from gibhub and we are submiting") = v28 with (a) the experts =
  prune_t9216_s3eq_qc_bal.json: branch l4-tests-1031 e710eaad's prune_t9216_s3eq_qc.json (the s3-sized mask from the
  full router stats of the current config with v27's weight quant: 9216 dropped, 224-416 kept per layer, a different
  count per layer) in prune_balance.py's EP order (M=64), loaded by expert_prune_patch's per-layer path (0793ced5);
  (b) VLLM_PP_LAYER_PARTITION 25,23 -> 24,24 (layer 24, a GDN layer, on stage 2: the mask keeps 401 MiB more per
  stage-1 GPU than v28 at 25/23); (c) KV_CACHE_MEMORY 7.268e9 -> 8.04e9 (+772 MB): 2,383,403 tokens = 74k per
  session at 32; (d) the reply token pin ON (ARC_REPLY_PIN=1; user: "also we are turning the retokenization pin on,
  it doesnt cost anything"; v26-v28: applied, off). Eden L4-cap fit (1936149/50, v28's pin, 20-min windows): 24/24
  vs v28 -410 / -939 MiB peak allocated on stage 1 / 2. Real-L4 probe flashnext-l4-s3eq-probe v1 (this kernel's shape
  with l4-tests-1031 7ed99249's s3eq mask -- the same kept count in every PP stage, 96.7% of the pruned ids shared;
  all 120 eval tasks, 1 h): 699.3 tok/s (706.6 after 5 min; s32 669.8), KV peak 82.9%, 0 preemptions, hit share
  0.948, history mismatches 0 (s32 12), peak allocated 20,332 / 20,228 MiB (s32 20,125 / 20,395), min free 92 / 200
  MiB, 1 allocator retry per GPU, 0 OOMs; host RAM min available 96.1 GiB, anonymous max 16.8 GiB. MAX_SEQS 32 and
  everything else = v28's.

v28 (2026-10-31; user: "today submission will be the same as yesterday but iter176 experts so we have larger kv pool,
  by how much? and more sessions? 32?" -> "okay you can do the commit to kaggle for submission with this, but dont
  submit yet") = v27 with (a) the experts = prune176_iter64_bal.json (512 -> 336; v25's mask, its M=48 EP order):
  176 dropped in every layer = 8 fewer experts per GPU per layer than the 160 -> 508.7 MB freed on stage 2 (23
  layers), 553.0 MB on stage 1; (b) KV_CACHE_MEMORY 6.760e9 -> 7.268e9 (+508 MB = the stage-2 amount): ~2.154M
  tokens = 67k per session; (c) MAX_SEQS 28 -> 32 = 64 rows per micro-batch (MTP-3, PP2), the dense Marlin
  kernel's single-pass limit. Real-L4 probe flashnext-l4-s32-probe v1 (this shape on v27, all 120 eval tasks,
  1 h): t+5-30 719 tok/s (v27 2h probe 667, s36 723), KV 80.9% at t+35, 0 preemptions, peak allocated
  20,070 / 20,356 MiB at t+1 (v27 20,134 / 20,358), allocator retries 1 / 2, 0 OOMs. s36 (36 sessions on 2.16M)
  hit a re-prefill cliff at a full pool; a session's mature context is ~57.5k. Everything else = v27's.

v27 (2026-10-30; user: "pack everything new the arc3x ari8 and T1 t2 and do the probe, 30min solve time" -> "okay
  lets submit without the retokenization you can push to kaggle") = v26 with (a) the T1/T2-fixed decode_tail /
  junction_pin (v27-dev 86146187 = be8ebf4b: the prompt-tail key kept when a re-tokenized reply drifts -- v26 resumed
  below the prompt tail on 10/16 Helios probes, ~416 tokens; a tail reached in a request's last step registered only
  once every PP stage has written it; superseded tails evicted first; the system pin holds the attention blocks before
  it; Helios 25373324 + the l4-tests-1029 RTX PRO runs: hits at the recompute floor in TP2, PP2 and TP2 x PP2);
  (b) arc3x: the INT runtime copy also gets arcagi3 a4af5cd's mrope-headroom, qsa-shared-topk, pr-62841,
  router-topk-triton, router-topk-any (arc3_apply.py embedded: the dataset's lacks four of them; KL vs the control
  0.0177 = the 0.0176 floor); (c) ari8: ar_int8_large_patch with ARC_AR_INT8_MIN_BYTES=8388609 -- the all-reduces the
  custom all-reduce refuses (>= 8 MiB: prefill chunks) as INT8 all-gathers, half the PCIe bytes (KL 0.0186; L4 GPU
  check 0 elements > 1 BF16 ulp). The reply token pin stays applied and OFF (ARC_REPLY_PIN=0). Real-L4 cold probe
  flashnext-l4-v27-probe v1 (this serving, 28 sessions, 2.00M, 30 min): 664.7 tok/s (v26's serving over minutes 2-11:
  758.3 vs 759.6 here), 0 crash / preemption, KV peak 84.9%, peak allocated 20,136 / 20,346 MiB (v26's 20,317 /
  20,524), min free [134, 134, 72, 72]. Harness, sessions, pool, experts, split, quantization, vision, indexer cap and
  the dry run = v26's.

v26 (2026-10-29; user: "todays submission is v25 with 28 session 2m kv pool" + "gate quantum -1" + "we are doing
  160pruned" + "okay push it at 25/23") = v25 with (a) the experts = prune160_step3_bal.json (512 -> 352): the iterative
  eval loop's step-3 160 set in a load-balanced EP order (prune_balance.py M=48 on routing_precision_1933936: -2.7%
  distinct experts per step on the slower EP rank); (b) VLLM_PP_LAYER_PARTITION=25,23 (v20-v25: 26,22): one linear-
  attention layer off the binding stage 1, the pool unchanged (2,003,412); real-L4 cold probes flashnext-l4-split160-
  probe v1 / v2 (160 + 25/23 + the caching fix, 28 sessions, 2.00M): peak allocated 20,333 / 20,542 MiB = 1.33 / 1.12
  GB under the 21,658 usable, 0 preemptions, 665-673 tok/s (v25 + the caching fix at 176 / 26/22: 659.0; v25 as
  submitted: 599.1); at 26/22 the 160 set leaves stage 1 0.48 GB (Eden 1933933, L4 cap, 92 min); (c) the prefix-cache
  fix -- every agent turn re-prefilled the whole previous reply (GDN states only where a prefill chunk ended):
  decode_tail_patch (ARC_DECODE_TAIL_UNIT=128: reply-tail GDN / PLE state checkpoints, the next turn resumes at the
  reply's end), junction_pin_patch (ARC_JUNCTION_PIN=1, ARC_JUNCTION_PIN_TASK=0: the system prompt's pin only -- the
  task pins held ~16 KV points by minute 20 for ~2k tokens per trim), the speculative config's
  disable_eagle_block_drop (the hit lands on the newest reply tail), reply_token_pin_patch applied with ARC_REPLY_PIN=0
  (the model's own token split in its earlier replies: pin-on eval-120 runs 99.00 / 93.83 / 99.17 with 9-12 garbled
  tool names per 100 sessions vs pin-off 101.00 / 4.2; refs mean 101.05) -- the patch files byte-identical to probe v2;
  KV at 20 min 72.6% (task pins on 89.0%, no fix 67.8%); (d) HARNESS = dataset majkel1337/arcagi-harness-src-v26
  (branch harness-single-tail a13b640d = v25's 8f9d06c4 + 42aa21d8's gate.py + its --gate-quantum help text; the other
  84 files byte-identical) with --gate-quantum -1: no breaks, a session
  keeps its slot to its own end (v12-v25: 0 = offered back at every context trim); start order and tail repeats
  unchanged; the eval-120 runs (--schedule fixed) never yield either. Sessions, pool, quantization, vision, indexer
  cap and the dry run = v25's.

v25 (2026-10-28; user: "prepare todays submission, single submit run twice, the 2nd pass on the most effective tasks
  first without handoff, with the new quantizations" + "i need the 176 selection now, run it on that we have")
  = v24 with (a) HARNESS = dataset majkel1337/arcagi-harness-src-v25 (branch harness-single-tail 8f9d06c4 = 6204cea9 --
  527786d0 + the train / preload wording fixes 1a048257 + single submit a98df7c5 -- + tail repeats re-ordered): every
  session single-submit (the first accepted program is the answer and ends it); once the queue drains, the idle slots
  run a FRESH second session per finished task (its own workdir, nothing of the first in its prompt), best points per
  token first -- by the first session's tokens 50-250k, then 0-25k, 25-50k, >250k (Eden 2026-10-28: 1440 task pairs
  of the 4 single-submit 6204cea9 eval-120 runs; 50-250k = 79% of a full second pass's gain for 64% of its tokens);
  a repeat whose first session took longer than the time left is not started; its answer takes attempt 2 where it
  differs from attempt 1 (= 1st+1st, the best two-run aggregation on Eden). (b) The experts = prune176_iter64_bal.json
  (512 -> 336): the iterative eval loop's 176 -- the lowest routing mass per layer over both step-1 eval-120 runs with
  64 already pruned (Eden count 1933646, 240 sessions), EP-balanced; it contains the loop's 64 and 128 sets and differs
  from the unpruned runs' one-shot 176 by 1.7 experts per layer. Eval-120 on harness 6204cea9 (full stack + vision
  INT8): unpruned 99.50 / 102.00, 64 pruned 100.00 / 101.50 (no mangled tool calls / junk; loops at noise level).
  (c) The vision tower INT8 (vision_tower_patch ARC_VISION_WQ=int8: its linears weight-only Marlin W8A16 g128, KL-free
  on Eden, -0.19 GiB per stage-1 GPU) and freed on stage 2 (ARC_VISION_DROP=1: -0.42 GiB there; the served runner
  encodes on the first stage only; the freed weights are empty CPU tensors, so the ViT warm-up skips them, 33a1ff96).
  (d) v20's memory shape: 28 sessions on its 2.00M pin with its 128 MB indexer prefill logits cap -- the real-L4 cold
  probe's min free 78 MiB on stage 1, and the v20 LB run completed on it; Eden memory job 1933567 (L4 cap): + vision
  INT8 / drop at 176 = +110 MiB on the binding stage-1 GPU -> max ~2.04M = 28.3 sessions at 72k, kept as margin. The
  cap is back because that fit was measured with it (v19p28k died on the 2.00M pin at 80 min, stage 1's indexer temp);
  v24's uncapped server ran 24 sessions on 1.85M. Not shipped: the eval runs' INT8 all-reduce (ARC_AR_FAKEQ: a
  numerics-only fake quantization, no kernel, so no speed or memory on L4). (e) The dry run (the saved version) writes
  the fallback and checks that every input is attached (globs only), nothing installed, loaded or served (user
  2026-10-28: "change the dry run to take 2 min max, no loading at all"); the rerun is unchanged.

v24 (2026-10-26; user: "todays submission, current harness, full speed stack - the cap with tail repeats")
  = v21's today160 variant (branch submission-v21-today aa326aa6: harness 527786d0 + tail repeats, INT8 projections +
  INT8 head, FP8 split draft head, MTP NVFP4 overlay, 24 sessions / 1.85M pool) with (a) the experts = train160
  (prune160_t1000.json; user 2026-10-26: "train 160"): 160 drops per layer by routing mass over ALL tokens of the 1000
  ARC-AGI-2 TRAINING sessions on the unpruned 512 (no eval traffic in the choice), EP-balanced -- the best full-coverage
  set by KL on eval240 (0.0480 vs bal160 0.0495 / today160 0.0514), one eval-120 run 100.33 (harness 96e13b36); and
  (b) WITHOUT the indexer's prefill logits cap: no VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (vLLM's default 512 MB, as in
  v16-v19 and v22). Why: Eden eval-120 2026-10-25 on harness 527786d0 -- every arm with the 128 MB cap sat ~1-2 below
  the uncapped v17 speed stack (105.78 over 3 runs; full stack 104.94, minus INT8 projections and minus both INT8
  changes lower still), INT8 projections cleared (full ~= minus INT8 projections), prefix-match 128 cleared by an exact
  probe; the 32 MB cap cost -5..-8 in 7 of 7 runs (2026-10-18, mechanism never found); the capped LB runs v20 / v21 =
  73.06 / 72.64 vs uncapped v17 / v18 / v22 = 75.56 / 74.31 / 76.81. The cap was added in v20 for 28 sessions' L4
  headroom; at v17's 24 sessions / 1.85M pool the uncapped server ran clean in v17 / v18 / v22.

v21 (2026-10-23; user: "the plan for today stays unchanged, some 2submit config into single submit on spare time")
  = v20 with (a) 352 routed experts = v17 / v18's expert set: today160_bal.json (REAP-448's 64 general-calibration
  drops + our mask96, as 512-checkpoint ids, + the balanced EP order) instead of v20's 336 (user 2026-10-24: "i feel
  like the 176 prunning is too much or to overfit to our eval": every ARC-routing drop was scored on eval-120 replays
  and checked on the same tasks; v17 / v18 = the only expert set with a good LB, 75.56 / 74.31; mass160 = 160 ARC drops)
  (user 2026-10-23: "looks like v19, but mass160"; Eden eval-120 by experts kept on REAP: 352 106.75 / 336 101.92 /
  320 97.50; v20's mass176 103.62. Direct test on harness 527786d0, 4 mass160 runs vs the mass176 pair: -1.58 over 344
  tasks = a wash -- 352 is kept for the memory-safe v17 / v18 shape below, not for a measured gain),
  (b) 24 sessions on the 1.85M-token pool, v17 / v18's ("lets just keep the 24 and 1.85 pool that was save"):
  +16 experts per layer cost ~0.53 GB per GPU, the pool -0.515 GB, and the INT8 head / NVFP4 MTP keep the weights
  under v18's at the same 352 experts; (c) HARNESS = dataset majkel1337/arcagi-harness-src-v21 (branch
  harness-typed-nosweep-tail 901c6996 = 527786d0 -- v18's harness 3d51aa0a + typed gridlib, sweep removed, pictures inside
  the tool results (user 2026-10-23: "okay that harness with B and go") -- + tail repeats) and the runner's
  --tail-repeats: once every
  task has started and none waits, free slots run a second, single-submit session on finished tasks (first-session
  tokens 150-250k, then 100-150k, >250k, 50-100k; never < 50k; none with < 30 min left) whose accepted answer
  replaces attempt 2 where it differs from attempt 1. v20 = LB 73.06, COMPLETE at +12.85 h vs v17's +14.74 h: the
  sessions end ~2 h early, so the tail is free capacity; a waiting original task always takes its slot back first.
v20 (2026-10-22; user: "you can prepare the kaggle code, also include the torch.cuda.empty_cache()") = v19's serving
  (28 sessions on the 1.90M-token pool, the MTP overlay, the FP8 draft head, gate q0, harness v18) with:
  (1) the checkpoint = NVIDIA's ModelOpt NVFP4 with all 512 routed experts (model nvidia/qwen3-8-flash-next-nvfp4/
  pyTorch/v1/1, REAP-448's parent: every REAP tensor is byte-identical in it), pruned at load to 336 by ARC routing
  mass (prune176_bal.json = scripts/eden/expert_scores.py mass_u176 on the 512 model + prune_balance.py's EP order):
  KL vs the full 512 BF16 reference 0.0510 = v19's mask96 0.0508 (mass beat EAN / freq / REAP at every budget; 192+
  degrades) -- 16 fewer experts per layer than v19: ~0.57 GB more free on each stage-1 GPU, ~0.48 GB on each stage-2
  GPU, kept as headroom (the pool stays 1.90M); (2) INT8 attention/GDN projections and dense layers (online_wq_patch,
  ARC_WQ=int8: group 128, Marlin W8A16 uint8b128, the same bytes as FP8 + 1.6% scales; KL 0.0200 vs FP8's 0.0355);
  (3) the indexer's prefill logits split at 128 MB (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128: KL identical to uncapped,
  peak temp 512 -> 128 MB; v15's 32 MB cap was the loss); (4) torch.cuda.empty_cache() after warm-up
  (empty_cache_patch, ARC_EMPTY_CACHE_AFTER_WARMUP=1; v19 = LB 0.00: 28 sessions were only probed after a warm boot, a
  cold boot leaves stage 2 ~380 MiB less free); (5) one KERNEL_REPORT line per worker and layer group
  (kernel_report_patch, ARC_KERNEL_REPORT=1), repeated in this log after the boot. The overlay dataset (cut from
  REAP-448; the MTP layer is byte-identical in both checkpoints) is reused: overlay_files() rebuilds its index /
  config.json / hf_quant_config.json against the attached checkpoint at boot. (6) The 96k target head INT8 g128 on
  Marlin W8A16 (lm_head_fast_patch ARC_LM_HEAD_FP8=int8, embedded; user "yes" to a fast weight-only head): half its
  bytes on each stage-2 GPU (246 -> 123 MB per rank), KL vs the full 512 BF16 reference 0.03852 vs the BF16 head's
  0.03837 (se 0.0016; Eden 1919679), load-time GEMM check 0.17%. (The FP8 head's w8a16 mode was a reference path that
  dequantized every call -- never shipped.) (7) restore_caches(): a compiled-cache tarball (fn_cache_v20.tgz, from the v20
  probe's cold first arm) unpacked into /tmp/fn-cache before the boot when attached as a dataset; inert otherwise.
  (8) the MTP draft-vocab head split over the stage-2 TP ranks (mtp_tp_patch ARC_DRAFT_HEAD_SPLIT=1; user "Split the
  MTP draft head"): 16,000 of the 32,000 FP8 rows per GPU, local best + one all-gather of (logit, row) = the replicated
  head's argmax (CPU-tested incl. ties); Eden 1920372 at TP2 x PP2: 30 min clean, acceptance 2.81.
  The no-MTP fallback = v4's server on the same checkpoint and prune.

v19 (2026-10-21) = v18 + the MTP drafter's speed package (user: "okay get the patches ready"); every change is draft-
  only, so answers keep the target's distribution (each draft is verified): (1) the MTP experts NVFP4 instead of FP8 and
  pruned 512 -> 384 (the 128 least routed on ARC traffic: 1.6% of the routings) -- dataset majkel1337/flashnext-mtp-
  overlay-p128 (scripts/eden/mtp_nvfp4_convert.py --overlay --drop): the overlay's safetensors / index / config.json /
  hf_quant_config.json on top of links to the checkpoint (overlay_model), index_filter_patch (ARC_INDEX_FILTER=1)
  skipping the checkpoint's old MTP experts and router; (2) the 32k draft-vocab head FP8 W8A16 (mtp_tp_patch,
  ARC_DRAFT_HEAD_FP8=1). Eden acceptance (H200 TP1, 107 recorded requests): NVFP4 2.808 / FP8 draft head 2.800 /
  prune 128 2.822 vs 2.822 (noise ~0.5-0.8%); GCP L4 virtual rank: MTP MoE 5.04 -> 2.79 ms per stage-2 step, draft
  head 660 -> 327 us per draft -> ~+5-6% tok/s, ~0.75 GB freed per stage-2 GPU. (3) prune96
  in a load-balanced EP order (prune96_bal.json from scripts/eden/prune_balance.py; expert_prune_patch "order": the
  same experts and routing, placed so each stage's two GPUs read equally many experts per step -- linear placement
  gave rank 0 52.6% of the routing; -2.8% expert reads on the slower rank). (4) 28 sessions on a 1.90M-token pool
  (6,400,000,000 B per GPU; user: "i am leaning toward submiting the 28 and limit testing"): the real-L4 probe
  (flashnext-l4-v19-probe, 30 min per arm) gave v19 at 24 sessions = v17's speed (stage 1 binds) and at 28 +6-8%
  (573.5 vs 540.6 window tok/s; KV peak 83.8%, 0 preemptions; stage-2 min free 6-8 MiB once, recovered). The no-MTP
  fallback rung keeps the plain checkpoint. Harness = v18's.

v18 (2026-10-20) = v17's serving unchanged + HARNESS = dataset majkel1337/arcagi-harness-src-v18 (user: "lets do 3db12d95
  plus the slot-2 fill"): kaggle/src_dataset at 3d51aa0a = harness-consistent-v17 3db12d95 (Eden eval-120 on this
  serving: 107.50 / 109.00 / 105.67, mean 107.39 vs v12's 105.08, -7% generated tokens per task) + 7ba5e9c3 (a second
  answer slot the train-verified programs leave empty takes the best partially passing program; offline replay +0.5
  over 11 runs, no losses). Same runner arguments; its SessionConfig = the Eden evals' (checked field by field).

v17 (2026-10-19) = v16 + submission B (user: "todays submission is v12 with those speed ups ... submission B"):
  24 sessions on a 1.85M-token KV pin (6,245,000,000 B per GPU); 96 pruned experts (prune96 -> 352 routed; Eden
  eval-120 mask96 + this speed package 105.1, with the mask64 runs); the speed package with exact scales: Marlin W8A16
  attention/GDN projections (VLLM_DISABLED_KERNELS = the 5 FP8 kernels ahead of Marlin), dense W8A16 for the
  hyper-connections / shared experts / MTP linears (online_fp8_dense_patch, ARC_ONLINE_FP8_DENSE=1), FP8 scales
  rounded up onto the BF16 grid for Marlin layers (fp8_scale_bf16_patch, ARC_FP8_SCALE_BF16=1) -- both patches
  and prune96.json embedded below (the patches dataset predates them). Kaggle L4 probe flashnext-l4-v17-probe
  (20 min per arm, 81 long tasks): this config 580.9 tok/s vs v16 494.0 / 498.1 (+17.1%), 0 preemptions, min
  free 18 MiB (first minute) / 510+ after. Harness = v16's (arcagi-harness-src-v12, 843554f3). The fallback rung
  (v4's server) is unchanged.

v16 (2026-10-18) = v15's serving with: 22 sessions on a 1.60M-token KV pin (5,404,000,000 B per GPU); the 96k LM head's
  kept rows balanced over the last stage's TP ranks (ARC_LM_HEAD_BALANCE=1, lm_head_fast_patch 579423b8+, embedded below:
  the patches dataset predates it); NO indexer logits cap (Eden eval-120: every capped run lost 4-8 points, A56cap 96.33
  vs its no-cap twin 104.50 -- the cap itself is not what crashed PP runs); HARNESS = dataset majkel1337/arcagi-harness-
  src-v12 (843554f3: Eden eval-120 with this serving 104.50 / 103.17; v12 vs clean harness tied in the budget replay).
  INT K5/V6 (MTP K7/V4), MTP-3, the 32k draft vocabulary, 64 pruned experts, gate q0, temperature 0.6 = v15.

SERVING (v10, v11) = v9 + exact top-k sampling (topk_logits_patch, ARC_TOPK_LOGITS=1): the last pipeline stage takes the
  global top K+32 tokens from each GPU's vocabulary half instead of all-gathering every token's logits (~2.5 ms of a
  ~46 ms step on L4), into a -inf tensor for the unchanged sampler -- the same sampled distribution (Eden: 80,188
  rows checked against the gathered logits, 0 mismatched); Kaggle speed probe v3: +8.7% decode vs v9.
  v9 = v8's MTP stack, faster: pp_align_snapshot copies its row pointers without blocking (v8's copy
  synchronized the stream every step, so PP stage 1 idled ~10 ms of each ~51 ms decode step on L4; Eden: +9.4%
  decode) + pp_cohort_patch with VLLM_PP_COHORT_BALANCE=1 (a step takes at most ceil(decodes / 2) decode requests,
  so the two PP decode groups stay even: +4.6% session tok/s in the Kaggle cohort probe).
  v8 = v6's MTP stack with the PP crash fixed: the arcagi3 runtime (dataset lordhansolo/vllm-main-e975732-arc3:
  vLLM nightly e9757321 + the 2nd-place overlay) + our patches (dataset majkel1337/flashnext-serving-patches-v10:
  pp_ple, pp_kv, online_fp8_attn, mtp_tp, recoverssm_pp, expert_prune, pp_align_snapshot, qsa_pos_guard,
  pp_cohort, topk_logits). The v6 / v7 MTP
  servers died minutes into real sessions ("illegal memory access", Kaggle + Eden repro): on PP non-last ranks the
  spec-decode mamba align postprocess ran pp_size steps late against the live batch-order block table, writing
  GDN state into other requests' / other cache groups' blocks (a QSA ring then fed the pre-indexer a garbage
  RoPE position). pp_align_snapshot runs it on its own step's rows (Eden: 0 bad ring reads, 0 crashes);
  qsa_pos_guard bounds those positions as a safety net. REAP-448 (boristown/qwen3-8-flash-next-nvfp4-reap-448e)
  pruned at load to 384 routed experts, MTP-3 (RecoverSSM under PP, 32k draft vocabulary, local argmax),
  pipeline split 26/22, TP2 x PP2, EP + Marlin
  MoE, FP8 KV, BF16 GDN state, FP8 attention/GDN projections, 139,264 max len, 16 sequences, prefix caching, the
  arcagi3 weight loading (10 GB shard window). Measured (v13): boot 631 s, pool 1,185,990 tokens, 476 tok/s at 16
  short streams (no MTP: 285), a 16 x 62.7k fill prefilled and decoded with 0 faults (18 allocator OOM warnings
  on the stage-2 GPUs at 95% KV). Long-context decode speed with MTP is NOT measured cleanly (user 2026-10-06:
  assume it is faster).
  Fallback rung (only if that boot or its gate fails): v4's server (LB 48.33) = no MTP, no pruning, the default
  24/24 split (pool 1,081,344, 285 tok/s at 16 streams).
v15 = v14 with the WATCHDOG OFF (user 2026-10-17: a vLLM crash must show as a lower score; WATCHDOG = False,
  the code kept). Serving / harness / schedule = v14 until the serving rulings (probe v2) land.
v14 = v13 + a server WATCHDOG (v12's 1st try and v13 scored 10.00: the run stopped banking ~2 h in and ended ~4 h
  in -- once vLLM died or stuck, nothing restarted it and every session ended task_error within seconds; v12's resubmit
  scored 68.19 on the same kernel). From arcagi3's notebook (its nr16: a CUDA OOM under mass preemption + re-prefill
  killed the engine while the API server kept answering HTTP 500): every 30 s, the server exited, 4 failed /health in
  a row, or requests running with no token for 600 s -> the server group is stopped and booted again (MTP stack, else
  v4's), at most 3 times, never within 20 min of the deadline. HARNESS (v14) = dataset majkel1337/arcagi-harness-src-v14
  (repo kaggle/src_dataset at 5f97d000 = harness-clean, user 2026-10-16: "todays submission to lb which is clean
  harness with the vllm watcher") = 473e67c2 + the clean rewrite: the system prompt and tool descriptions rewritten
  (order, nothing stated twice) and the prompt A/B flags retired at their measured defaults (Eden MIG pair at the L4
  topology 211.17 vs v12's 208.17 and v9's 208.33 on the same slices; its runner builds the same SessionConfig as
  those evals). 473e67c2 = d83bc673 + the client waits out a server outage -- refused connection or HTTP 5xx retried
  for up to 30 min (--outage-s 1800), sleeps <= 30 s, never past the deadline -- instead of 3 retries in ~7 s.
  Serving, schedule (gate, quantum 0) and every other setting = v13.
HARNESS (v13) = dataset majkel1337/arcagi-harness-src-v13 (repo kaggle/src_dataset at d83bc673 = v12's harness
  843554f3 + (1) the runs list (user 2026-10-15): under every task-message grid that is at least 75% one colour, every
  row's runs of the other colours ("r10: 6-9:4"), one prompt sentence about it -- grid-reading bench 100% exact vs
  97.0%, -73% reasoning tokens; eval-120 trio 104.39 vs v12 104.06 at -3% tokens/task, Kaggle-budget replay +3.4 LB;
  (2) test_program / submit / run_programs timeouts stop the program 2 s before the deadline and report the examples
  already checked, where it was stuck and what it printed (was: "did not finish", nothing else). Serving, schedule
  and every other setting = v12 (LB 68.19).)
HARNESS (v12) = dataset majkel1337/arcagi-harness-src-v12 (repo kaggle/src_dataset at 843554f3 = v11's harness
  897f0596 + the notes defaults, user 2026-10-13: the pre-trim notes request says the conversation is compacted
  after this turn and only the notes tool runs in it (other calls answered "not run"; base runs: 39% of the requests
  got no notes, now 2-5%), and the trim note leaves out notes.md when a kept turn's notes(text=...) wrote exactly it
  -- the notes were in the context twice (fallback: an append, no notes call or a cut keep them in the note;
  removed in 94-96% of trims). Eden eval-120 MIG 4g + 3g: 105.50 / 102.67 vs 102.67 / 105.67 on the same tasks
  (208.17 vs 208.34 over 237), -7% tokens/task. The other A/B flags stay at their measured defaults.)
HARNESS (v11) = dataset majkel1337/arcagi-harness-src-v11 (repo kaggle/src_dataset at 897f0596 = a5377572's
  prompts and tools byte-identical -- the columns in groups of five were tried and reverted (Eden -3), the A/B flags
  gridlib / preview_images stay at their measured defaults -- plus the challenge file's start order; a new dataset
  so v9's pending rerun, which reads the latest version of what it attached, is untouched; v9/v10: a5377572, v8:
  248a9efc). a5377572 =
  temperature 0.6 (top_p 0.95, top_k 20; Eden eval-120: 103.83 at 80k tokens/task vs 1.0's 101.17 / 97.00 at
  84-89k), the system prompt in arcagi3 v30's layout (nothing-is-explained opening, Examples, Answers with the two
  submissions, Tips, a 5-step Method; Eden eval-120 102.67 / 105.67), the gridlib reference cut to 25 helpers, the
  model's code confined to its task directory (pyrun -> sandbox.confine; a smoke call runs before the boot), a soft
  deadline 2 s before the hard kill (partial output + where it was), digit text with every column's units digit,
  the d847b4d8 audit fixes. Before (248a9efc = the harness of Eden eval-120
  97/120 with MTP-3 + the same 64 experts masked; the Helios run 8 without them: 101/120) -- since v4 (5eec1474):
  the notes tool before every trim (32k reply cap, 139,264 window), notes as you go, sweep for rival readings, the
  task grids' columns in groups of five under each group's first column number, gridlib trap fixes, describe()
  without the off-centre mirror line, run_python code saved as prev.py, what checked programs print + no-op
  outputs flagged, a colour legend in the images, cells(): one freeform tool
  session per task, a fresh process per python call, context trims at 64k, effort xhigh, two-slot submit;
  scripts/kaggle_session_run.py: 16 sessions at once; TIME (user 2026-10-04): setup is
  assumed to take 10 min and solving gets 11h50m, so the deadline is T0 + 12 h. SCHEDULE (v11, user 2026-10-12:
  "--gate is much better"): arcagi3's priority gate (--schedule gate, arc/agent/gate.py) -- every task's session is
  open from the start, no per-task budgets, only the deadline; a session holds one of the 16 model slots while it
  works and offers it back at a context trim (v26: never -- --gate-quantum -1, a session keeps its slot to its own
  end; v12, user 2026-10-13: --gate-quantum 0 -- no 40k quantum: a trim
  rebuilds the prompt anyway, a mid-conversation yield can lose the cached prefix; Kaggle-budget replay of the
  a5377572 pair: trims only 85.56% vs 40k 85.83%) (v11: or at a turn ending past 40k generated tokens since it got
  the slot);
  a free slot goes to a task not started yet (the challenge file's order; smallest-first dropped, user
  2026-10-12), else to the waiting task that has generated the
  fewest tokens (Helios A/B at Kaggle's budget: gate 67 vs share 64 of 120; replay: 130 vs 112 tasks solved).
  (v4-v10: share -- a task starting got (16 x (deadline - now) - held) / tasks not started.) Every banked answer
  is overlaid atomically onto the fallback written first, so running into Kaggle's limit loses nothing.
Defenses (each from a past failure): the fallback submission.json is written before anything heavy; the
  serve gate is a 16-request burst + a log fault grep, not one completion; the server runs in its own
  process group and is killed as a group; outside the competition rerun only 4 small tasks run (plumbing); a dead,
  unhealthy or stalled server is restarted (v14).
"""
import concurrent.futures as cf
import glob
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.request

T0 = time.time()
SETUP_S = 10 * 60                 # assumed setup (no-MTP dry runs: 12.4-18.8 min; the deadline stays T0 + 12 h)
SOLVE_S = 11 * 3600 + 50 * 60     # solving; deadline = T0 + SETUP_S + SOLVE_S = 12 h
# The DRY RUN (a saved version outside the competition rerun) ends by T0 + DRY_CAP_S: the server gets until
# T0 + DRY_BOOT_S to come up, then a 4-request gate and 2 small tasks until the cap; a slower boot ends the
# dry run with the fallback. User 2026-10-06 (v6, after cancelling v5's 31-min dry run at ~63 min from the
# push): 15 min -- probe v13's MTP server was up 764 s after T0 (133 s setup + 631 s boot), so the boot gets
# 14 of them (v4's 12.5 would cut it) and the 2 tasks about a minute (plumbing only, no answers expected).
# (v7: 22 / 20 min -- the 2026-10-09 E2E probe's MTP server was up only 937 s after T0: 136 s setup + 801 s boot)
DRY_CAP_S = 22 * 60
DRY_BOOT_S = 20 * 60
WORK = "/kaggle/working"
SUB_PATH = os.path.join(WORK, "submission.json")
RUN_LOG = os.path.join(WORK, "session_run.log")
PORT = 8017
NAME = "flashnext"
MAX_LEN = 139264                  # the harness: 64k context + the 32k reply crossing it + tool output + the notes turn
MAX_SEQS = 32                     # = the runner's concurrency (v28: 32 = 64 rows per micro-batch, Marlin's single pass; v26 / v27: 28; v25: 28 again, v20's, with 336 experts + the vision INT8 / drop; v21-v24: 24 with 352 experts; v19 / v20: 28 -- user 2026-10-21 "i am leaning toward submiting
                                  # the 28 and limit testing"; L4 probe v19p28m: +6-8% tok/s vs 24, 30 min clean;
                                  # v17/v18: 24; v16: 22; v15: 20 with INT KV)
KV_DTYPE = "fp8_e4m3"             # (the v4 fallback rung's; the MTP server runs INT KV, served as nvfp4)
RUNTIME_KERNEL = "@@RUNTIME_KERNEL@@"   # (v30: the prebuilt runtime, a kernel source; its arc3 ids incl. the INT set + arc3x)
RUNTIME_SHA = "@@RUNTIME_SHA@@"
RUNTIME_IDENTITY = @@RUNTIME_IDENTITY@@
INT_ENV = {"VLLM_KV_CACHE_LAYOUT": "BLHNC", "VLLM_ARC3_QSA_KV_INT": "5,6,1", "VLLM_ARC3_QSA_KV_INT_MTP": "7,4,1"}
MAX_BATCHED = 2560                # one 2,304-token INT block + the decode tokens per step (2,048: 2,048 + 256 chunks)
KV_CACHE_MEMORY = 7_551_000_000   # v31: 1,125 blocks of 6,709,248 B (stage 2's; stage 1's 5,750,784) = 2,304,000 tokens = 72.0k per session at 32 with the s2.5 mask (+1.07 / +1.00 GiB weights vs v30; L4 probes s25 1 h / s25_3h 3 h: peak allocated 20,843 / 20,835 MiB, 0 OOMs, 0 preemptions). v30: 8.25e9+ 210 MB = 1,229 blocks of 2,048 tokens with the PLE pack = 2,516,992 tokens, 78.7k per session at 32 (L4 probe flashnext-l4-s34-probe v1 at 34 sessions on this pin, 1 h: peak allocated 20,381 / 20,487 MiB, min free 12 / 88, retries 1 / 2, 0 OOMs, 0 preemptions; KV peak 82.8%). v29: + 772 MB at 24/24 with the per-layer mask (Eden fit 1936149/50; real-L4 probe flashnext-l4-s3eq-probe v1: peak allocated 20,332 / 20,228 MiB, 0 OOMs) -> 2,383,403 tokens, 74k per session at 32. v28: 7.268e9, + 508 MB = what iter176 frees per stage-2 GPU vs the 160 -> ~2.154M tokens, 67k per session at 32. v26 / v27: 6.76e9 = 2,003,412 tokens. v25: v20's pin again (Eden 1933567: + vision INT8 / drop at 176 = +110 MiB on stage 1 -> ~2.04M max, kept as margin). v21: v17 / v18's 1.85M tokens for 24 sessions (352 experts). v20: 2.00M tokens (2,003,412) for 28 sessions (user 2026-10-22: "we caant risk
                                  # preemptions"): Eden cold L4-cap runs -- 1.90M filled at ~94 min (71 preemptions,
                                  # ~10 min at 170-660 tok/s; 1920339), 2.00M 120 min clean, KV peak 94.0%, 0 preemptions
                                  # (1920369; v19 died on this pin at 80 min). Real-L4 stage-2 margin is thin -> the
                                  # probe's cold first arm runs exactly this. v19: 1.90M tokens (1,895,979) for 28 sessions = 67.7k each; L4 probe v19p28m: KV peak
                                  # 83.8% at 30 min, stage-2 min free 6-8 MiB once (cache flush recovered), no crash;
                                  # Eden v19p28k on 2.00M died at 80 min (stage 1 indexer temp) -> "a little smaller pool".
                                  # v17: 1.85M tokens for 24 sessions (prune96 frees 0.973 GB per stage-2 GPU; pin
                                  # trimmed from Eden v17p26's 6.376e9 so stage-2 free memory = v16's).
                                  # v16: 1.60M tokens for 22 sessions (the 4 h 20-session peak 1.42M x 22/20 = 1.56M;
                                  # Eden L4-scaled margins 0.44 / 0.36 GiB with the balanced head). v15: 5,100,000,000 B
                                  # -> 1.51M tokens (user 2026-10-17: "isnt 1.36m too low" -> "yes";
                                  # 20-session peaks 1.18-1.31M in 4 runs, 15% margin). The pin is per GPU and the stage
                                  # with the most KV bytes per token sets the pool: stage 2 at 3,377 B/token (Eden 1857765:
                                  # 4,703,000,000 B -> 1,392,640 tokens), stage 1 at 3,115 is re-planned to the same pool.
                                  # L4 margins (Eden trace scaled): stage 1 ~0.70 GiB (head dropped), stage 2 ~0.39 GiB
                                  # (None: util 0.96)
# (v25: VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 in serve() again, v20's for 28 sessions; v24: none, like v16-v19 / v22; v20 / v21: 128 MB; v15's 32 MB cap cost 4-8 points per eval-120 run)
MODEL_ID = "nvidia/qwen3-8-flash-next-nvfp4/"   # (v20; v13-v19: boristown/qwen3-8-flash-next-nvfp4-reap-448e)
PRUNE = "prune_t7680_s25_q2chain_bal.json"   # (v31: l4-tests-1031 a824b7b4, the 2-submit chain's s2.5, 7680 dropped, 256-448 kept per layer, EP order M=64; v30: prune_t9216_s3_q2chain_bal.json, l4-tests-1031 cc6c49ae, the 2-submit chain's s3, 9216 dropped, 224-416 kept per layer, EP order M=64; v29: prune_t9216_s3eq_qc_bal.json, e710eaad; v28: prune176_iter64_bal.json, v25's 512 -> 336 again; v26 / v27: 512 -> 352 = the iterative eval loop's step-3 160, EP-balanced; v25: prune176_iter64_bal.json, 512 -> 336 = the iterative eval loop's 176, EP-balanced; v24: 512 -> 352 = train160, T1000 allmass_u160 balanced; v21-today: today160_bal.json = v17 / v18's experts; v20: prune176_bal.json, 512 -> 336; v19: prune96_bal.json, 448 -> 352)
BURST_N, BURST_TOKENS = 16, 1024
RUNNER_FLAGS = ('"--submits"', '"--budget-tokens"')   # (v30: the runner arguments an older harness dataset lacks)


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)

'''

BODY = '''

# the expert mask, zlib + base64 (v30: every patch is in the prebuilt runtime; the mask is the kernel's own)
EMBEDDED = @@EMB@@
# the FP8 linear kernels ahead of Marlin on CUDA (vLLM's priority: FlashInfer, Cutlass, B12x, PerTensorTorch,
# ChannelWiseTorch, Marlin): disabling them selects Marlin W8A16 for the online-FP8 layers
MARLIN = ("FlashInferFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel,B12xTensorFP8ScaledMMLinearKernel,"
          "PerTensorTorchFP8ScaledMMLinearKernel,ChannelWiseTorchFP8ScaledMMLinearKernel")


def embedded(name):
    """An embedded file written to WORK; its path."""
    import base64
    import zlib
    path = os.path.join(WORK, name)
    with open(path, "wb") as f:
        f.write(zlib.decompress(base64.b64decode(EMBEDDED[name])))
    return path


def write_submission(sub):
    tmp = SUB_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(sub, f)
    os.replace(tmp, SUB_PATH)


def find_model():
    for cfg in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(cfg)
        if MODEL_ID in d.lower() + "/" and glob.glob(os.path.join(d, "*.safetensors")):
            return d
    return None


def chat(max_tokens, prompt):
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps({"model": NAME, "max_tokens": max_tokens, "temperature": 0.6, "ignore_eos": True,
                         "chat_template_kwargs": {"enable_thinking": False},
                         "messages": [{"role": "user", "content": prompt}]}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def gate(proc, logf, n=None, tokens=None):
    """16 concurrent 1024-token generations (the batched path that faults) + the log fault grep
    (dry run: n=4 x 256 tokens)."""
    n, tokens = n or BURST_N, tokens or BURST_TOKENS
    prompt = ("Write a complete, well-commented Python module that parses ARC grids from JSON, finds "
              "4-connected objects of each colour, and prints a table of object sizes, bounding boxes "
              "and colours. Then explain the algorithm step by step.")
    t = time.time()
    try:
        with cf.ThreadPoolExecutor(BURST_N) as ex:
            got = list(ex.map(lambda _: chat(tokens, prompt), range(n)))
    except Exception as e:  # noqa: BLE001
        log(f"gate: burst raised {e!r}")
        return False
    ok = sum(1 for r in got if r.get("choices"))
    gen = sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in got)
    n_faults = faults(logf)
    alive = proc.poll() is None
    log(f"gate: {ok}/{n} ok, {gen} tokens in {time.time() - t:.0f}s "
        f"({gen / max(1e-9, time.time() - t):.0f} tok/s), faults {n_faults}, alive {alive}")
    return ok == n and n_faults == 0 and alive


MTP_OVERLAY = "model-mtp-nvfp4-overlay.safetensors"
MTP_EXPERTS = "mtp.layers.0.mlp.experts."
MTP_GATE = "mtp.layers.0.mlp.gate.weight"
REBUILT = ("model.safetensors.index.json", "config.json", "hf_quant_config.json")
_OVERLAY_DIRS = {}


def overlay_files(model_dir, ov, dst):
    """v20: the overlay's index / config.json / hf_quant_config.json rebuilt against THIS checkpoint (the overlay dataset
    was cut from REAP-448 -- its index names REAP's shards, its config REAP's 448 experts; the MTP layer is byte-
    identical in NVIDIA's 512 checkpoint): the checkpoint's index without its MTP experts and MTP router + every tensor
    of the overlay file; its configs with the MTP experts' quantization entry taken from the overlay's (NVFP4 group 16).
    = scripts/eden/mtp_nvfp4_convert.py --overlay's write_configs on another base."""
    with open(os.path.join(ov, MTP_OVERLAY), "rb") as f:
        names = [k for k in json.loads(f.read(struct.unpack("<Q", f.read(8))[0])) if k != "__metadata__"]
    index = json.load(open(os.path.join(model_dir, REBUILT[0])))
    wm = index["weight_map"]
    old = [k for k in wm if k.startswith(MTP_EXPERTS) or k == MTP_GATE]
    for k in old:
        del wm[k]
    for k in names:
        wm[k] = MTP_OVERLAY
    json.dump(index, open(os.path.join(dst, REBUILT[0]), "w"), indent=2)
    key = MTP_EXPERTS[:-1]
    cfg, cfg_ov = (json.load(open(os.path.join(d, REBUILT[1]))) for d in (model_dir, ov))
    qc, qc_ov = (c.get("quantization_config") or c["text_config"]["quantization_config"] for c in (cfg, cfg_ov))
    was = qc["quantized_layers"].get(key)
    qc["quantized_layers"][key] = qc_ov["quantized_layers"][key]
    json.dump(cfg, open(os.path.join(dst, REBUILT[1]), "w"), indent=2)
    hq, hq_ov = (json.load(open(os.path.join(d, REBUILT[2]))) for d in (model_dir, ov))
    hq["quantization"]["quantized_layers"][key] = hq_ov["quantization"]["quantized_layers"][key]
    json.dump(hq, open(os.path.join(dst, REBUILT[2]), "w"), indent=2)
    n_exp = len({k[len(MTP_EXPERTS):].split(".")[0] for k in names if k.startswith(MTP_EXPERTS)})
    log(f"MTP overlay files rebuilt for {model_dir}: index -{len(old)} +{len(names)} tensors ({n_exp} MTP experts); "
        f"{key} {was} -> {qc['quantized_layers'][key]}")


def overlay_model(model_dir):
    """v19: the MTP server's model directory = links to the checkpoint + the MTP overlay's safetensors on top (v20: its
    index / configs rebuilt for the attached checkpoint, overlay_files); the checkpoint itself when the overlay is not
    attached."""
    if model_dir not in _OVERLAY_DIRS:
        hits = glob.glob(f"/kaggle/input/**/{MTP_OVERLAY}", recursive=True)
        if not hits:
            log("MTP overlay not attached -> the checkpoint's own FP8 MTP experts")
            _OVERLAY_DIRS[model_dir] = model_dir
        else:
            ov, dst = os.path.dirname(hits[0]), os.path.join(WORK, "model_v20")
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst)
            for n in os.listdir(model_dir):
                if n not in REBUILT and n != MTP_OVERLAY:
                    os.symlink(os.path.join(model_dir, n), os.path.join(dst, n))
            os.symlink(os.path.join(ov, MTP_OVERLAY), os.path.join(dst, MTP_OVERLAY))
            overlay_files(model_dir, ov, dst)
            log(f"MTP overlay {ov} over {model_dir} -> {dst}")
            _OVERLAY_DIRS[model_dir] = dst
    return _OVERLAY_DIRS[model_dir]


def serve(model_dir, mtp, boot_deadline=None):
    """mtp=True: v6's stack -- MTP-3 + RecoverSSM under PP + 256-448 routed experts per layer (v31; v29 / v30: 224-416; v28, v25, v20: 336; v26 / v27, v21-v24: 352) + the 32k draft vocabulary,
    24/24 (v26-v28: 25/23; v20-v25: 26/22) -- with the PP align-postprocess fix (v8), the decode-group balance (v9), the prefix-cache fix
    (v26; T1/T2-fixed v27), arc3x and the INT8 prefill all-reduce (v27); mtp=False: v4's server (LB 48.33).
    In its own process group; None if it dies (or, in the dry run, is not up by boot_deadline)."""
    rt = RUNTIME["arc3"]
    # v31: both rungs prune per layer (prune_t7680_s25_q2chain_bal: 256-448 kept, 7680 dropped; v30: prune_t9216_s3_q2chain_bal, v29: prune_t9216_s3eq_qc_bal). v28: to 336 (prune176_iter64_bal; v26 / v27: 352, prune160_step3_bal). v20: to 336 (prune176 + the load-balanced EP order; v19: prune96_bal on
    # REAP-448, MTP rung only; v17: prune96; v16: the dataset's prune64), split the indexer's prefill logits at 128 MB,
    # empty the allocator cache after warm-up and report every layer's kernel (v24: the 128 MB indexer cap dropped;
    # v25: back, with v20's 28 sessions on its 2.00M pin)
    env = dict(rt["env"], ARC_ONLINE_FP8="1", ARC_EXPERT_PRUNE=embedded(PRUNE), VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128",
               ARC_EMPTY_CACHE_AFTER_WARMUP="1", ARC_KERNEL_REPORT="1")
    if mtp:
        env.update(VLLM_QWEN4_EXP_DRAFT_VOCAB=find("/kaggle/input/**/draft_vocab_32k.json"),
                   VLLM_ARC3_GDN_RECOVERSSM="1", VLLM_PP_LAYER_PARTITION="24,24",   # (v26-v28: 25,23; v20-v25: 26,22)
                   VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1", VLLM_PP_COHORT_BALANCE="1",
                   ARC_TOPK_LOGITS="1")
        # v15: INT KV (arcagi3 qsa-kv-int; v15-v29 on a private copy of the vllm package, v30 in the prebuilt runtime),
        # the L4 read tables, the 96k LM-head subset (BF16, top K of the kept rows); v16: its rows balanced over the TP
        # ranks, no indexer logits cap
        env.update(INT_ENV, ARC_QSA_TABLES=find("/kaggle/input/**/qsa_tables_l4.json"),
                   ARC_LM_HEAD_SUBSET=find("/kaggle/input/**/lm_head_subset_ours_96k.json"),
                   ARC_LM_HEAD_BALANCE="1", ARC_LM_HEAD_FP8="int8")   # (v20: the kept rows INT8 g128 on Marlin)
        # v17: the speed package with exact scales (Marlin W8A16 projections + dense W8A16, BF16-grid scales)
        env.update(VLLM_DISABLED_KERNELS=MARLIN, ARC_ONLINE_FP8_DENSE="1", ARC_FP8_SCALE_BF16="1")
        # v19: the MTP overlay (384 NVFP4 experts) through the index filter, the FP8 draft-vocab head
        env.update(ARC_INDEX_FILTER="1", ARC_DRAFT_HEAD_FP8="1")
        # v20: INT8 g128 (Marlin W8A16) instead of FP8 for every layer the online FP8 patches quantize; the draft-vocab
        # head split over the stage-2 TP ranks (16,000 rows each + one all-gather; Eden 1920372: acceptance 2.81, 30 min
        # clean, -0.16 GiB on stage 2)
        env.update(ARC_WQ="int8", ARC_DRAFT_HEAD_SPLIT="1")
        # v25: the vision tower's linears INT8 g128 (Marlin W8A16) and its weights freed on stage 2, which never runs it
        env.update(ARC_VISION_WQ="int8", ARC_VISION_DROP="1")
        # v26: the prefix-cache fix -- reply-tail GDN / PLE checkpoints every 128 tokens, the system prompt's junction
        # pin only (+ the speculative config's disable_eagle_block_drop below); the reply token pin ON since 2026-10-31
        # (user: "also we are turning the retokenization pin on, it doesnt cost anything"; v26-v28: applied but off)
        env.update(ARC_DECODE_TAIL_UNIT="128", ARC_JUNCTION_PIN="1", ARC_JUNCTION_PIN_TASK="0", ARC_REPLY_PIN="1")
        # v27: the all-reduces of >= 8 MiB (prefill; the custom all-reduce takes the smaller ones) as INT8 all-gathers
        env.update(ARC_AR_INT8_MIN_BYTES="8388609")
        # v30: the replicated PLE state in a GDN KV group (one group fewer: 2 blocks per request) and the dense Marlin
        # GEMMs of 65-127 rows in one launch
        env.update(ARC_PLE_PACK="1", ARC_MARLIN_MPAD_MAX="127")
        model_dir = overlay_model(model_dir)
    k = 3 if mtp else 0
    cmd = rt["python"] + [
        model_dir, "--served-model-name", NAME, "--host", "127.0.0.1", "--port", str(PORT),
        "--load-format", "safetensors", "--dtype", "bfloat16",
        "--tensor-parallel-size", "2", "--pipeline-parallel-size", "2", "--distributed-executor-backend", "mp",
        "--gpu-memory-utilization", "0.96", "--max-model-len", str(MAX_LEN), "--max-num-seqs", str(MAX_SEQS),
        "--enable-chunked-prefill", "--enable-prefix-caching",
        "--mm-processor-kwargs", json.dumps({"max_pixels": 1048576}),   # (15 px pairs: up to 1120 x 544)
        "--limit-mm-per-prompt", json.dumps({"image": 64, "video": 0}),
        "--kv-cache-dtype", "nvfp4" if mtp else KV_DTYPE, "--async-scheduling", "--no-enable-log-requests",
        "--chat-template", os.path.join(model_dir, "chat_template.jinja"),
        "--enable-expert-parallel", "--moe-backend", "marlin",
        "--max-num-batched-tokens", str(MAX_BATCHED if mtp else 2048),
        "--max-cudagraph-capture-size", str(-(-MAX_SEQS * (1 + k) // 8) * 8), "--cpu-offload-params", "embed_tokens",
        "--mamba-ssm-cache-dtype", "bfloat16", "--prefix-cache-retention-interval", "0",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3", "--generation-config", "vllm",
        "--engram-config", json.dumps({"cpu_offload": True}),
        "--attention-config", json.dumps({"indexer_kv_dtype": "fp8"}),
        "--default-chat-template-kwargs", json.dumps({"preserve_thinking": True, "reasoning_effort": "xhigh"})]
    if mtp:
        cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": k,
                                                    "use_local_argmax_reduction": True,
                                                    "disable_eagle_block_drop": True}),   # (v26: the cache fix)
                "--prefix-match-unit", "128"]
        if KV_CACHE_MEMORY:
            cmd += ["--kv-cache-memory", str(int(KV_CACHE_MEMORY))]
    logf = os.path.join(WORK, f"vllm_{'mtp3' if mtp else 'v4'}.log")
    shown = {key: env[key] for key in sorted(env) if key.startswith(("VLLM_", "ARC_"))}
    log(f"serve ({'256-448 experts per layer + MTP-3 + RecoverSSM, 24/24, PP align fix, cohort balance, top-k sampling, INT8, vision INT8 / drop, prefix-cache fix, arc3x, INT8 prefill all-reduce, PLE pack, Marlin row padding' if mtp else 'v4: 224-416 experts per layer, no MTP'}): "
        f"{' '.join(cmd[len(rt['python']):])}; env {shown}")
    proc = subprocess.Popen(cmd, stdout=open(logf, "w"), stderr=subprocess.STDOUT, env=env,
                            start_new_session=True)
    threading.Thread(target=shard_window, args=(model_dir, logf), daemon=True).start()
    t = time.time()
    for _ in range(270):                     # 45 min
        time.sleep(10)
        if boot_deadline is not None and time.time() > boot_deadline:
            log(f"dry run: the server was not up by T0 + {DRY_BOOT_S / 60:.1f} min -- ending the dry run "
                "(the fallback submission stands; the rerun waits for it)")
            stop(proc)
            return None, logf
        if proc.poll() is not None:
            log(f"server EXITED during boot (rc={proc.returncode})")
            print(tail(logf, 40), flush=True)
            return None, logf
        if NAME in (sh(f"curl -s -m 5 http://127.0.0.1:{PORT}/v1/models").stdout or ""):
            text = open(logf, errors="replace").read()
            pool = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text)
            log(f"server up in {time.time() - t:.0f}s, pool {pool[:1]}, window {WINDOW_STATS[-1:]}")
            for line in sorted(set(re.findall(r"(?:KERNEL_REPORT|EMPTY_CACHE|EXPERT_PRUNE_PATCH).*", text))):
                log(f"  {line[:300]}")      # (v20: which kernel every layer runs; what the cache flush freed)
            if gate(proc, logf, *((4, 256) if boot_deadline is not None else ())):
                return proc, logf
            log("gate FAILED")
            print(tail(logf, 30), flush=True)
            stop(proc)
            return None, logf
    log("boot TIMEOUT")
    print(tail(logf, 30), flush=True)
    stop(proc)
    return None, logf


# WATCHDOG (v14; v12's 1st try and v13 = LB 10.00: the run stopped banking ~2 h in and ended ~4 h in, and nothing
# restarts a dead or stuck server -- once it was gone the runner burned every session out in minutes). arcagi3's
# (scripts/build_notebook.py, after its nr16: a CUDA OOM during mass preemption + re-prefill killed the engine while
# the API server stayed up, every request HTTP 500): every WATCHDOG_PERIOD_S -- the server exited, 4 failed /health
# in a row, or requests running and no token (prompt or generated) for WATCHDOG_STALL_S -> the whole server group is
# stopped and booted again (the MTP stack, else v4's), ~12 min; the runner's sessions wait it out (harness v14:
# kaggle_session_run --outage-s 1800) and re-prefill their conversations.
# v15 (user 2026-10-17: "from the lb submission, remove the watchdog, if vllm crashes i want to see the lower
# score"): the watchdog code stays, but nothing starts it -- a dead or stuck server ends the run's banking, as
# in v12 / v13 (the client still waits out an outage up to --outage-s, then its sessions end task_error).
WATCHDOG = False
WATCHDOG_PERIOD_S = 30
WATCHDOG_STALL_S = 600
WATCHDOG_MAX_RESTARTS = 3
WATCHDOG_MIN_LEFT_S = 20 * 60     # a restart this close to the deadline cannot pay back its boot


class Watchdog:
    """The restart decision, from what one check saw (kept free of I/O for the tests)."""

    def __init__(self, now, stall_s=WATCHDOG_STALL_S):
        self.stall_s = stall_s
        self.reset(now)

    def reset(self, now):
        self.progress, self.moved, self.fails = None, now, 0

    def check(self, now, exit_code, health_ok, metrics):
        """exit_code: the server's (None = running); health_ok: /health answered 200; metrics: (requests running,
        prompt + generated tokens so far) or None when /metrics failed. Returns why to restart, or None."""
        if exit_code is not None:
            return f"exited ({exit_code})"
        self.fails = 0 if health_ok and metrics is not None else self.fails + 1
        if metrics is not None:
            running, progress = metrics
            if progress != self.progress or running == 0:
                self.progress, self.moved = progress, now
            elif now - self.moved > self.stall_s:
                return f"stalled ({running:.0f} requests running, no token for {self.stall_s}s)"
        if self.fails >= 4:
            return "unhealthy (4 failed health checks in a row)"
        return None


def server_probe():
    """(/health ok, (requests running, prompt + generated tokens) or None)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=10) as r:
            ok = r.status == 200
    except Exception:  # noqa: BLE001 (refused, 500, timeout)
        ok = False
    try:
        running = progress = 0.0
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=10) as r:
            for line in r.read().decode("utf-8", "replace").splitlines():
                if line.startswith("vllm:num_requests_running"):
                    running += float(line.rsplit(" ", 1)[1])
                elif line.startswith(("vllm:generation_tokens_total", "vllm:prompt_tokens_total")):
                    progress += float(line.rsplit(" ", 1)[1])
        return ok, (running, progress)
    except Exception:  # noqa: BLE001
        return ok, None


def watchdog(srv, model_dir, deadline, done):
    """srv: {"proc", "log", "restarts", "down_s"} -- the live server, replaced on a restart."""
    wd = Watchdog(time.time())
    while not done.wait(WATCHDOG_PERIOD_S):
        proc = srv["proc"]
        if proc is None:
            return
        rc = proc.poll()
        ok, metrics = server_probe() if rc is None else (False, None)
        reason = wd.check(time.time(), rc, ok, metrics)
        if reason is None:
            continue
        left = deadline - time.time()
        if done.is_set():
            return
        if srv["restarts"] >= WATCHDOG_MAX_RESTARTS or left < WATCHDOG_MIN_LEFT_S:
            log(f"WATCHDOG: vLLM {reason} -- NOT restarting ({srv['restarts']} restarts, {left / 60:.0f} min left)")
            return
        t = time.time()
        log(f"WATCHDOG: vLLM {reason} -- restarting ({left / 60:.0f} min left); the log's last lines:")
        print(tail(srv["log"], 40), flush=True)
        stop(proc)
        if os.path.exists(srv["log"]):   # (serve() rewrites it)
            os.replace(srv["log"], srv["log"].replace(".log", f".crash{srv['restarts'] + 1}.log"))
        new, vlog = serve(model_dir, mtp=True)
        if done.is_set():          # (the runner ended meanwhile: main() stops whatever runs; boot nothing more)
            stop(new)
            return
        if new is None:
            log("WATCHDOG: the MTP server did not come back -> v4's server")
            stop(None)
            new, vlog = serve(model_dir, mtp=False)
        srv.update(proc=new, log=vlog, restarts=srv["restarts"] + 1, down_s=srv["down_s"] + time.time() - t)
        log(f"WATCHDOG: vLLM {'back' if new is not None else 'NOT back'} after {time.time() - t:.0f}s")
        wd.reset(time.time())


SMOKE = """
import json, os, sys
sys.path.insert(0, "src")
from arc.agent import pyrun
wd = os.path.join(sys.argv[1], "sandbox_smoke")
os.makedirs(wd, exist_ok=True)
code = ("g = np.array([[0, 1], [1, 0]])\\\\n"
        "print('label', ndimage.label(g)[1], 'gridlib', hasattr(gridlib, 'show'))\\\\n"
        "open('probe.txt', 'w').write('ok')\\\\n"
        "print('own file', open('probe.txt').read())\\\\n"
        "try:\\\\n    open('/kaggle/input/x')\\\\nexcept PermissionError:\\\\n    print('outside refused')\\\\n")
r = pyrun.run(code, {}, wd, 60)
want = ("label 2", "gridlib True", "own file ok", "outside refused")
ok = r.get("error") is None and all(w in (r.get("stdout") or "") for w in want)
print(("SANDBOX_SMOKE_OK " if ok else "SANDBOX_SMOKE_FAIL ") + json.dumps(r)[:1500])
"""


def sandbox_smoke(harness):
    """One python call through the harness's own path (pyrun.run: a new process, the pre-imported names,
    sandbox.confine to its directory) on this image's Python, before the boot: v9's harness is the first on
    Kaggle with the confinement. Logged, never fatal (a session whose calls failed could still submit)."""
    p = subprocess.run([sys.executable, "-c", SMOKE, WORK], cwd=harness, capture_output=True, text=True,
                       timeout=300)
    log(f"sandbox smoke rc={p.returncode}: {(p.stdout + p.stderr).strip()[-1500:]}")


def main():
    is_rerun = os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None
    test_path = glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True)[0]
    challenges = json.load(open(test_path))
    log(f"rerun={is_rerun} tasks={len(challenges)} from {test_path}")
    # 1. the fallback submission before anything heavy
    write_submission({tid: [{"attempt_1": p["input"], "attempt_2": p["input"]} for p in t["test"]]
                      for tid, t in challenges.items()})
    log("fallback submission written")
    if not is_rerun:   # (v25, user 2026-10-28: "change the dry run to take 2 min max, no loading at all")
        need = {"harness": "/kaggle/input/**/src/arc/agent/session.py",
                "runtime": f"/kaggle/input/**/{RUNTIME_MANIFEST}", "draft vocab": "/kaggle/input/**/draft_vocab_32k.json",
                "qsa tables": "/kaggle/input/**/qsa_tables_l4.json",
                "head subset": "/kaggle/input/**/lm_head_subset_ours_96k.json",
                "mtp overlay": f"/kaggle/input/**/{MTP_OVERLAY}"}
        missing = [n for n, pat in need.items() if not glob.glob(pat, recursive=True)]
        if not find_model():
            missing.append(MODEL_ID)
        runners = glob.glob("/kaggle/input/**/scripts/kaggle_session_run.py", recursive=True)
        if runners and not all(f in open(runners[0]).read() for f in RUNNER_FLAGS):
            missing.append(f"a harness whose runner takes {RUNNER_FLAGS} (attached: {runners[0]})")
        man = glob.glob(f"/kaggle/input/**/{RUNTIME_MANIFEST}", recursive=True)
        got = json.load(open(man[0])).get("identity_sha") if man else None
        if man and got != RUNTIME_SHA:
            missing.append(f"the runtime of identity {RUNTIME_SHA[:12]} (attached: {str(got)[:12]})")
        caches = [h for name in CACHE_TGZ for h in glob.glob(f"/kaggle/input/**/{name}", recursive=True)]
        log(f"dry run: the fallback only, nothing loaded; inputs missing: {missing or 'none'}; runtime "
            f"{str(got)[:12]}; caches {caches[:1] or 'none (a cold boot)'}")
        return
    # 2. the harness
    src_root = None
    for cand in glob.glob("/kaggle/input/**/src/arc/agent/session.py", recursive=True):
        src_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(cand))))
        break
    assert src_root, "harness src dataset not attached"
    dst = os.path.join(WORK, "harness")
    shutil.copytree(src_root, dst, dirs_exist_ok=True)
    runner = os.path.join(dst, "scripts", "kaggle_session_run.py")
    assert os.path.exists(runner), "kaggle_session_run.py missing from the harness dataset"
    assert all(f in open(runner).read() for f in RUNNER_FLAGS), f"the harness's runner without {RUNNER_FLAGS}"
    temperature = re.findall(r'"temperature": ([0-9.]+)', open(runner).read())[:1]
    log(f"harness copied from {src_root}; runner temperature {temperature}")
    sandbox_smoke(dst)
    # 3. the model, the runtime, the server (+ one proven fallback rung)
    model_dir = find_model()
    assert model_dir, f"{MODEL_ID} checkpoint not attached"
    log(f"model {model_dir}; gpus {sh('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader').stdout.split(chr(10))[:4]}")
    # (v30: the prebuilt runtime -- every patch applied, the .pyc compiled -- unpacked, never patched here)
    RUNTIME["manifest"] = unpack_runtime(RUNTIME_SHA)
    RUNTIME["arc3"] = runtime_env()
    restore_caches()
    cache0 = cache_counts()
    boot_deadline = None if is_rerun else T0 + DRY_BOOT_S
    server, vlog = serve(model_dir, mtp=True, boot_deadline=boot_deadline)
    log(f"compile caches: {sum(cache0.values())} files restored, built during the boot: {cache_new(cache0)}")
    if server is None and not is_rerun:
        log("dry run over (no server smoke)")
        return
    if server is None:
        log("MTP server failed -> v4's server (no MTP; 256-448 experts per layer)")
        stop(None)
        server, vlog = serve(model_dir, mtp=False)
    if server is None:
        log("SERVER FAILED -- the fallback submission stands")
        return
    # 4. the session run (a child process; it owns the submission.json overlays)
    deadline = T0 + SETUP_S + SOLVE_S
    if not is_rerun:  # dry run: 2 small tasks until the cap (the leftover-time budget would hand them the window)
        deadline = T0 + DRY_CAP_S - 30
    log(f"solving window {(deadline - time.time()) / 3600:.2f}h (setup took {(time.time() - T0) / 60:.1f} min)")
    cmd = [sys.executable, runner, "--challenges", test_path, "--sub", SUB_PATH,
           "--base-url", f"http://127.0.0.1:{PORT}/v1", "--model", NAME, "--deadline-ts", str(deadline),
           "--concurrency", str(MAX_SEQS),
           "--context-tokens", "64000", "--max-model-len", str(MAX_LEN),
           "--schedule", "gate", "--gate-quantum", "-1",  # (v26: no breaks; v12-v25: 0 = slots change hands at trims)
           "--tail-repeats",                              # (v21: single-submit second sessions in idle slots)
           "--submits", "2",               # (v30: the first pass two submissions; the tail repeats single submit)
           "--budget-tokens", "300000"]    # (v30: 300k generated tokens per session, both passes; capped -> no repeat)
    if not is_rerun:
        cmd += ["--limit", "2"]        # plumbing only: sessions start, tools work, attempts overlay
    log(f"runner: {' '.join(cmd[2:])}")
    # Nothing may outlive the script (v5's dry run sat in RUNNING ~63 min until cancelled, no log): the runner
    # runs in its own process group, killed as a group 300 s past its deadline, and the server is stopped
    # whatever happens (before: a runner overrunning its wait raised past stop(server), both left running).
    srv = {"proc": server, "log": vlog, "restarts": 0, "down_s": 0.0}
    done = threading.Event()
    try:
        with open(RUN_LOG, "w") as lf:
            child = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
            if WATCHDOG:
                threading.Thread(target=watchdog, args=(srv, model_dir, deadline, done), daemon=True).start()
            try:
                child.wait(timeout=max(60, deadline - time.time() + 300))
            except subprocess.TimeoutExpired:
                log("runner still running 300 s past its deadline -- killed (finished tasks are already "
                    "in submission.json)")
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    child.kill()
                child.wait(timeout=60)
            done.set()
        log(f"runner rc={child.returncode}; watchdog restarts {srv['restarts']}, vLLM down {srv['down_s']:.0f}s")
        print(tail(RUN_LOG, 30), flush=True)
        # 5. final sanity
        sub = json.load(open(SUB_PATH))
        assert set(sub) == set(challenges), "submission/task mismatch"
        changed = sum(any(a["attempt_1"] != p["input"] for a, p in zip(sub[t], challenges[t]["test"])) for t in sub)
        log(f"final submission covers {len(sub)} tasks; {changed} carry model answers")
    finally:
        done.set()
        stop(srv["proc"])


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001 - the fallback submission must stand
        import traceback
        traceback.print_exc()
        log(f"TOP-LEVEL FAILURE (fallback stands): {e!r}")
    log("KERNEL_DONE")
'''

helpers = "\n".join([rt_parts[n] for n in RT_ASSIGN] + [parts["RUNTIME"]])
funcs = "\n\n\n".join([parts[n] for n in WANT_FUNCS] + [rt_parts[n] for n in RT_FUNCS])
import base64 as _b64
import zlib as _zlib
import json as _json
PRUNE = re.search(r'^PRUNE = "([^"]+)"', HEADER, re.M).group(1)   # (v24: the expert file the kernel's PRUNE names)
_emb = {PRUNE: _b64.b64encode(_zlib.compress(
    (ROOT / "flashnext_patches" / PRUNE).read_bytes().replace(b"\r\n", b"\n"), 9)).decode()}
# the patch versions this kernel's switches need, in the files the prebuilt runtime is built from (RUNTIME_IDENTITY)
_rf = _BR.files()
assert set(_rf) >= {n + ".py" for n in RUNTIME_IDENTITY["patches"]} and "ple_pack_patch" in RUNTIME_IDENTITY["patches"] \
    and "marlin_mpad_patch" in RUNTIME_IDENTITY["patches"]
assert b"ARC_LM_HEAD_BALANCE" in _rf["lm_head_fast_patch.py"], "lm_head_fast_patch.py without the balanced layout"
assert b"def _arc_int8_marlin" in _rf["lm_head_fast_patch.py"], "lm_head_fast_patch.py without the INT8 head (v20)"
assert b"(Marlin layers only)" in _rf["fp8_scale_bf16_patch.py"]
assert b"ARC_DRAFT_HEAD_FP8" in _rf["mtp_tp_patch.py"]
assert b"ARC_INDEX_FILTER" in _rf["index_filter_patch.py"]
_ep = _rf["expert_prune_patch.py"]
assert b'orders = spec.get("order")' in _ep and b"_arc_prune_moe_init" in _ep, "expert_prune_patch.py without 0793ced5"
_bal = _json.loads(_zlib.decompress(_b64.b64decode(_emb[PRUNE])))
assert _bal["total"] == 512 and len(_bal["layers"]) == 48 == len(_bal["order"])   # (v29: a count per layer; v28, v25: 176)
assert sum(len(set(v)) for v in _bal["layers"].values()) == 7680, f"{PRUNE}: 7680 dropped"   # (v31; v29 / v30: 9216)
assert all(len(set(v)) == len(v) and sorted(_bal["order"][li]) == sorted(set(range(512)) - set(v))
           and len(_bal["order"][li]) % 2 == 0 and len(_bal["order"][li]) >= 10
           for li, v in _bal["layers"].items()), f"{PRUNE}: the order must be exactly the kept experts, even counts"
assert b"ARC_WQ" in _rf["online_wq_patch.py"]
assert b"ARC_EMPTY_CACHE_AFTER_WARMUP" in _rf["empty_cache_patch.py"]
assert b"ARC_KERNEL_REPORT" in _rf["kernel_report_patch.py"]
_vt = _rf["vision_tower_patch.py"]
assert b"ARC_VISION_WQ" in _vt and b"ARC_VISION_DROP" in _vt
assert b"torch.empty(0, dtype=p.dtype)" in _vt, "vision_tower_patch.py without 33a1ff96 (freed weights as CPU tensors)"
assert b"_arc_tail_held" in _rf["decode_tail_patch.py"]
assert b"REPLY_TOKEN_PIN_PATCH" in _rf["reply_token_pin_patch.py"]
_jp = _rf["junction_pin_patch.py"]
assert b"_arc_jpin_failed" in _jp and b'"ARC_JUNCTION_PIN_TASK", "0"' in _jp, "junction_pin_patch.py without afe29cc7"
assert b"a // m.block_size]" in _jp, "junction_pin_patch.py without 86146187 (the pin's attention blocks)"
assert b"pp_size" in _rf["decode_tail_patch.py"], "decode_tail_patch.py without 86146187"
_ai8 = _rf["ar_int8_large_patch.py"]
assert b"ARC_AR_INT8_MIN_BYTES" in _ai8 and b"div_rn" in _ai8 and b"enable_fp_fusion" in _ai8, "ar_int8_large_patch.py without the e3d7577e.. fixes"
assert RUNTIME_IDENTITY["arc3"] == ("b12x-shared-workspace,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int,mrope-headroom,"
                                    "qsa-shared-topk,pr-62841,router-topk-triton,router-topk-any"), "the INT / arc3x ids"
assert b"PLE_PACK_PATCH" in _rf["ple_pack_patch.py"] and b"ARC_MARLIN_MPAD_MAX" in _rf["marlin_mpad_patch.py"]
_runner = (ROOT / "src_dataset" / "scripts" / "kaggle_session_run.py").read_text(encoding="utf-8")
assert all(f in _runner for f in ('"--submits"', '"--budget-tokens"', '"submits": 1})')),     "the repo's runner without --submits / --budget-tokens / single-submit tail repeats (cc6c49ae)"
BODY = BODY.replace("EMBEDDED = @@EMB@@", "EMBEDDED = " + _json.dumps(_emb), 1)
HEADER = (HEADER.replace("@@RUNTIME_KERNEL@@", _BR.RUNTIME_KERNEL).replace("@@RUNTIME_SHA@@", RUNTIME_SHA)
          .replace("@@RUNTIME_IDENTITY@@", repr(RUNTIME_IDENTITY)))
src = HEADER + "\n" + helpers + "\n\n\n" + funcs + "\n" + BODY
ast.parse(src)
out = ROOT / "flashnext_submission"
out.mkdir(exist_ok=True)
(out / "kernel.py").write_text(src, encoding="utf-8", newline="\n")
meta = {
    "id": "majkel1337/arc-flashnext-submission",
    "title": "arc flashnext submission",
    "code_file": "kernel.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": False,
    "machine_shape": "NvidiaL4",
    "enable_tpu": False,
    # new harness / patches datasets per version -- a pending rerun reads the LATEST version of the datasets it
    # attached, so v9 (pending) keeps majkel1337/arcagi-harness-src-v9 as it is (v12: v11 is pending on -v11; v13: -v13; v14: -v14;
    # v18: -v18; v19: + the MTP overlay; v20: the NVIDIA 512-expert checkpoint instead of REAP-448, + the compiled
    # caches of the v20 probe's cold first arm for restore_caches(); v21: -v21, the harness with tail repeats; v25: -v25,
    # the single-submit harness with best-first tail repeats; v26: -v26, its gate with --gate-quantum < 0 = no breaks;
    # v30: the prebuilt runtime (a kernel source, -rN per build) replaces the layers dataset + the patches dataset;
    # -v27, the 2-submit harness with the token cap; flashnext-cache-v30 = the cache probe's fn-cache.tgz, not v20's)
    "dataset_sources": ["majkel1337/arcagi-harness-src-v27", "majkel1337/flashnext-mtp-overlay-p128",
                        "majkel1337/flashnext-cache-v30"],
    "kernel_sources": [_BR.RUNTIME_KERNEL],
    "model_sources": ["nvidia/qwen3-8-flash-next-nvfp4/pyTorch/v1/1"],
    "competition_sources": ["arc-prize-2026-arc-agi-2"],
    # the image the flashnext-l4-probe runs used (Python 3.12, which the arcagi3 runtime is built for); a
    # new kernel gets the latest image (Python 3.13 on 2026-10-03: torch C extensions fail to import)
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "docker_image_pinning_type": "original",
}
import json
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("written", len(src.splitlines()), "lines")
