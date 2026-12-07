"""ARC Prize 2026 submission kernel: Qwen3.8-Flash-Next (NVIDIA NVFP4, 256-448 routed experts per layer) in the session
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
RUNTIME_KERNEL = "majkel1337/flashnext-runtime-r2"   # (v30: the prebuilt runtime, a kernel source; its arc3 ids incl. the INT set + arc3x)
RUNTIME_SHA = "82df12f3fbffebec6a31030a0a5e92f1536089bd42bc12b9422afd2db5a6b080"
RUNTIME_IDENTITY = {'format': 1, 'layers': 'lordhansolo/vllm-main-e975732-arc3', 'image': 'gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461', 'profile': 'kaggle', 'add': ['diag'], 'patches': ['pp_ple_patch', 'pp_kv_patch', 'online_fp8_attn_patch', 'mtp_tp_patch', 'recoverssm_pp_patch', 'expert_prune_patch', 'index_filter_patch', 'pp_align_snapshot_patch', 'qsa_pos_guard_patch', 'pp_cohort_patch', 'topk_logits_patch', 'qsa_tables_patch', 'lm_head_fast_patch', 'online_fp8_dense_patch', 'fp8_scale_bf16_patch', 'online_wq_patch', 'empty_cache_patch', 'kernel_report_patch', 'vision_tower_patch', 'ple_pack_patch', 'marlin_mpad_patch', 'l4_memcap_patch', 'kv_layout_dump_patch', 'decode_tail_patch', 'reply_token_pin_patch', 'junction_pin_patch', 'ar_int8_large_patch'], 'arc3': 'b12x-shared-workspace,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int,mrope-headroom,qsa-shared-topk,pr-62841,router-topk-triton,router-topk-any', 'after_arc3': ['qsa_tables_patch'], 'files': {'apply_patches.py': '2ad0c5759a6b3cebc6e0b54c5543ccc6e45179fb110c173a57c4984aae207fb9', 'registry.py': 'f62f98e3207a2db64562823b2e8e9593cdefe1f08fec02804d923d453f35c7a6', 'arc3_apply.py': 'ace2d4935cabee94ba7f02571d3415e51041531e92b96f0e4ceb32849aa95754', 'pp_ple_patch.py': '528fe5b5a44ddb76b4e6ca1a88017d00e1bbb4f707cb2cd4e7591f02238cdb28', 'pp_kv_patch.py': 'f7c9e1fdd51de3908a76f8d0222daad78e8eef15f758abf2974a3729bd81eb5b', 'online_fp8_attn_patch.py': '4a7e481e57ecce118016c01e213ce062785f196f69ef3b7a776ebf50ab86d4bb', 'mtp_tp_patch.py': '9dfb1fe77d6b3dd1e08bc4c218142d641b2ca29627a99bc745881d2bd98a4083', 'recoverssm_pp_patch.py': '20bafa5ddb4698e4687a1aab2464ef669c27e42fe145e9dc18332d0ee0160731', 'expert_prune_patch.py': '9e0fd3394b50a027a56b521adaddf3d29d16eeabf47fdb2d92b55ca35497f791', 'index_filter_patch.py': '9d9b008d292409709c67820abd0f96c471985b3b7e0b67fc5a9ee0f95c1679f6', 'pp_align_snapshot_patch.py': 'f4c6c46c832ff12970e712a09b27ee0c8068893cffc9516ae6966fdb76f4e6ec', 'qsa_pos_guard_patch.py': '9f797ad03a2e38f3dd98c8440664a7f4447ee331fb1891f3b4f7c8d3f4f43f53', 'pp_cohort_patch.py': 'dad8cc7a85c3e015308d66f3ac21b239d2594ed53bd2393c0067c65ee7d31d84', 'topk_logits_patch.py': '6c7017f7ddfd65d98ddb7ff9915e904ba69126e16a9e1646f31985e698aa3e5a', 'qsa_tables_patch.py': '56a941cb8cdd7480cf428b34e79b773947bd8eca8437a9a9b7e42bc2d470f7bb', 'lm_head_fast_patch.py': 'e9e1c2b75d9682c571a545051ea2323d25d6ecd1cc92c7372aa54b77791cf4b7', 'online_fp8_dense_patch.py': 'fe9e0d59e4d7e503d798bd97230d42d15d716da469733656983b738b0eec2889', 'fp8_scale_bf16_patch.py': '0ed1c3e84e785818b1c16c56ec7e5a749f313713df07eba28e154687c5fffdbd', 'online_wq_patch.py': '0bfbe48370edb8d112d17f693b0ddd2ffbe9bcfa539e6397ff39097fa8239cfb', 'empty_cache_patch.py': 'b56a201f9455c6417da425e69e6fae1bcffa55baa2543fafec11774e135411d5', 'kernel_report_patch.py': '88bebc91d1895f73819c85ba022c0ddc14069dc659318e4587c689130cc5ed62', 'vision_tower_patch.py': '04736a8b6fd6db19eb048861ed1a1ec6f913ad05a4ea9da4e1e030ca54039b6e', 'ple_pack_patch.py': 'eebc920e4e0a2fd4174a4ef091e7f5dd23668e833849559f6e3d693424dd8b7e', 'marlin_mpad_patch.py': '9277db3a27727ba42358eb1f7631a86be7831c4c80eeb050bc0059dbf3490734', 'l4_memcap_patch.py': 'f883b3fd9b47847eb64ad58d16e2e894c8b4e311aebe2e1cf949ec09dd052781', 'kv_layout_dump_patch.py': '168a9acd8640f47b7a50e21e978f31a206155242995fbc77b39b16c37c121175', 'decode_tail_patch.py': '1b34eaf0cb9208db641c25fdb18dccf82d452d4c9107df46645b8b1e2297ac25', 'reply_token_pin_patch.py': 'e22257172e8dd04441f020204a4204a572853f5eb0a2eb254a006f041b8d97a2', 'junction_pin_patch.py': '403c29cb7f24f82490b50a71b43c3428d84b207a983e1caf9014771ae4ece5a8', 'ar_int8_large_patch.py': '593c7b3922a6b69725c8bb3d39aa66b2033f4cc91722c27f8a1dd0695a862a3f', 'draft_vocab_32k.json': '55176ffc7ae9545d174118477354fe660adfeed9530430a639eda1633f18f4a3', 'qsa_tables_l4.json': '187e272bc643124ae3de35d28725779230be7837d108b592f348e07d5a40e7ec', 'lm_head_subset_ours_96k.json': '52c5dd7fbb1fddcb96593955d38c1cd164dcb33651c81c8d5c6d7316df1868b7'}, 'data': ['draft_vocab_32k.json', 'qsa_tables_l4.json', 'lm_head_subset_ours_96k.json'], 'pyc': True}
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


RT = "/tmp/fn-runtime"                       # the runtime, unpacked
SITE_REL = "usr/local/lib/python3.12/dist-packages"
RUNTIME_MANIFEST = "flashnext-runtime.json"  # (the runtime kernel's output: parts + identity)
CACHE = "/tmp/fn-cache"                      # every compile / tuning cache of the server
CACHE_TGZ = ("fn-cache.tgz", "fn_cache_v20.tgz")   # (an L4 cache probe's output; v20-v29: the v20 probe's first arm)
SHARD_WINDOW = 28 << 30
WINDOW_SPARE = 8 << 30                       # MemAvailable left free (it counts the window's own clean pages)
SHARD_READERS = 4
SHARD_STREAMS = 12
PROGRESS = re.compile(r"Loading safetensors checkpoint shards:\s+\d+% Completed \| (\d+)/(\d+)")
WINDOW_STATS = []  # per server start: (log, shards read, shards, GB read, s from vLLM's first progress line, min room GB)
RUNTIME = {}                        # "arc3" -> {"python": [...], "env": {...}, "site": path}


def sh(cmd, timeout=None):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def stop(proc):
    """Stop the server and everything it started: its process group (the arcagi3 notebook's way),
    then any straggler by name -- v4's pkill -f 'vllm' missed the workers ("VLLM::Worker_TP0_EP0"),
    their pinned host RAM and GPU memory survived, and the next boot timed out with 5.4 GiB of host
    RAM left. Then /dev/shm is freed and the GPUs must be empty."""
    if proc is not None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError):
                break
            try:
                proc.wait(timeout=60)
                break
            except Exception:  # noqa: BLE001
                continue
    time.sleep(5)
    sh("pkill -9 -i -f 'vllm|enginecore' || true")
    sh("rm -f /dev/shm/psm_* /dev/shm/sem.mp-* /dev/shm/torch_* 2>/dev/null || true")
    used = []
    for _ in range(30):                      # the GPUs must be empty before the next boot
        used = [int(x) for x in sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits")
                .stdout.split() if x.strip().isdigit()]
        if used and max(used) < 1500:
            break
        time.sleep(10)
    left = sh("ps -eo pid,args | grep -i vllm | grep -v grep | head -5").stdout.strip()
    log(f"stopped; gpu used {used} MiB; host {sh('free -g | sed -n 2p').stdout.strip()}"
        + (f"; still running: {left}" if left else ""))


def faults(logf):
    pat = "illegal memory access|EngineDeadError|Engine core proc|Traceback|CUDA out of memory|OutOfMemoryError"
    return int(sh(f"grep -c -E '{pat}' {logf}").stdout.strip() or 0)


def tail(logf, n):
    lines = [ln for ln in open(logf, errors="replace").read().splitlines() if "it/s]" not in ln]
    return "\n".join(lines[-n:])


def warm(path, streams=16, block=8 << 20):
    """Read a file into the page cache with parallel streams, each over its own byte range."""
    size = os.path.getsize(path)
    part = -(-size // streams)

    def read_range(i):
        buf = memoryview(bytearray(block))
        with open(path, "rb", buffering=0) as f:
            f.seek(i * part)
            left = max(0, min(part, size - i * part))
            while left > 0:
                n = f.readinto(buf[:min(block, left)])
                if not n:
                    break
                left -= n

    with cf.ThreadPoolExecutor(streams) as pool:
        list(pool.map(read_range, range(streams)))


def drop_cache(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def cuda_driver_dir():
    """The real (non-stub) libcuda.so.1: on Kaggle it is not in the ld cache but in the container's
    LD_LIBRARY_PATH / /usr/local/nvidia/lib64."""
    ld_cache = sh("ldconfig -p").stdout
    hits = [ln.split("=>", 1)[1].strip() for ln in ld_cache.splitlines() if "libcuda.so.1" in ln and "=>" in ln]
    dirs = [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]
    hits += [f"{d}/libcuda.so.1" for d in dirs + ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu"]]
    hits = [h for h in hits if os.path.isfile(h) and "stubs" not in os.path.realpath(h)]
    if not hits:
        raise RuntimeError("no libcuda.so.1 found")
    return os.path.dirname(max(hits, key=lambda h: os.path.getsize(os.path.realpath(h))))


def unpack_runtime(want_sha, rt=RT):
    """The prebuilt runtime's parts (the runtime kernel's output, attached): each read with parallel streams, all
    unpacked at once. Refuses a runtime built from anything but the identity this kernel was built for."""
    t0 = time.time()
    path = find(f"/kaggle/input/**/{RUNTIME_MANIFEST}")
    man = json.load(open(path))
    if man.get("identity_sha") != want_sha:
        raise RuntimeError(f"the prebuilt runtime {path} is {man.get('identity_sha')}, built from "
                           f"{man.get('identity')}; this kernel needs {want_sha}: rebuild the runtime "
                           f"(kaggle/flashnext_runtime/build_runtime.py), push it, then this kernel")
    os.makedirs(rt, exist_ok=True)
    unzip = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]

    def one(part):
        p = os.path.join(os.path.dirname(path), part["file"])
        warm(p, 8)
        subprocess.run(["tar", *unzip, "-xf", p, "-C", rt, "--no-same-owner"], check=True)

    with cf.ThreadPoolExecutor(len(man["parts"])) as pool:
        list(pool.map(one, man["parts"]))
    log(f"prebuilt runtime {man['identity_sha'][:12]} unpacked in {time.time() - t0:.0f}s: {len(man['parts'])} parts, "
        f"{sum(p['bytes'] for p in man['parts']) / 1e9:.1f} -> {man['unpacked_bytes'] / 1e9:.1f} GB, "
        f"{man['patches_applied']} patches + arc3 {man['identity']['arc3']}, {man.get('pyc', 0)} .pyc, pigz "
        f"{unzip[0] == '-I'}")
    return man


def runtime_env(rt=RT):
    """The server's python + environment on the unpacked runtime (install_arc3's, v8-v29) + every compile / tuning cache
    under CACHE (Triton's autotune winners too: off by default; the driver's PTX JIT cache)."""
    site = f"{rt}/{SITE_REL}"
    cuda = f"{rt}/usr/local/cuda-13.0"
    lib_dirs = [f"{cuda}/targets/x86_64-linux/lib", f"{cuda}/lib64", f"{site}/torch/lib",
                *glob.glob(f"{site}/nvidia/*/lib"), cuda_driver_dir(), "/usr/local/nvidia/lib64",
                "/usr/lib/x86_64-linux-gnu"]
    env = {**os.environ,
           "PYTHONPATH": f"{site}/nvidia_cutlass_dsl/dsl_packages:{site}", "PYTHONNOUSERSITE": "1",
           "PATH": f"{cuda}/bin:{rt}/usr/local/bin:{os.environ['PATH']}",
           "CUDA_HOME": cuda, "CUDACXX": f"{cuda}/bin/nvcc", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "LD_LIBRARY_PATH": ":".join([d for d in lib_dirs if os.path.isdir(d)]
                                       + [d for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d]),
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
           "VLLM_GDN_DECODE_KERNEL": "triton",
           "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "0",   # (v3/v4: estimated 0.48 GiB, used 0.15)
           "VLLM_ENABLE_CUDA_COMPATIBILITY": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
           "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "TORCH_CUDA_ARCH_LIST": "8.9", "OMP_NUM_THREADS": "4",
           "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1",
           "HF_HOME": f"{CACHE}/hf", "XDG_CACHE_HOME": CACHE, "TORCHINDUCTOR_CACHE_DIR": f"{CACHE}/inductor",
           "TRITON_CACHE_DIR": f"{CACHE}/triton", "FLASHINFER_WORKSPACE_BASE": f"{CACHE}/flashinfer",
           "VLLM_CACHE_ROOT": f"{CACHE}/vllm", "TRITON_CACHE_AUTOTUNING": "1",
           "CUDA_CACHE_PATH": f"{CACHE}/nv", "CUDA_CACHE_MAXSIZE": str(4 << 30)}
    # (the PLE offload is --engram-config; MTP / RecoverSSM are set per server)
    for k in ("PYTORCH_ALLOC_CONF", "VLLM_PLE_CPU_OFFLOAD", "VLLM_PLE_OFFLOAD_READY_TIMEOUT",
              "VLLM_ARC3_GDN_RECOVERSSM", "VLLM_QWEN4_EXP_DRAFT_VOCAB", "CUDA_VISIBLE_DEVICES"):
        env.pop(k, None)
    return {"python": [sys.executable, "-s", "-m", "vllm.entrypoints.cli.main", "serve"], "env": env, "site": site}


def model_shards(model_dir):
    """The checkpoint's shards in vLLM's load order (sorted: the names are zero-padded)."""
    try:
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        return [os.path.join(model_dir, f) for f in sorted(set(idx["weight_map"].values()))]
    except (OSError, ValueError, KeyError):
        return sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))


def mem_available():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) << 10
    except OSError:
        pass
    return SHARD_WINDOW + WINDOW_SPARE


def shard_window(model_dir, logf, timeout=2700):
    """Run alongside one server start (only a speed-up: vLLM loads without it)."""
    try:
        _window(model_dir, logf, timeout)
    except Exception as e:  # noqa: BLE001
        WINDOW_STATS.append((os.path.basename(logf), f"window failed: {e!r}"))


def _window(model_dir, logf, timeout):
    """From the server's start on, the next shards in vLLM's load order are read with SHARD_READERS x SHARD_STREAMS --
    at most SHARD_WINDOW bytes ahead of the shard vLLM reads, leaving WINDOW_SPARE of MemAvailable; at vLLM's first
    progress line (its pinned PLE / embedding buffers are allocated by then and may have evicted them) what the window
    read so far is read again; the shards vLLM has passed (one shard of slack: its 4 workers read every shard) are
    dropped from the page cache. LOAD lines per shard at the end: [read start, read end, vLLM done] s from the server's
    start, MemAvailable GB then -- a read ending after vLLM was done means vLLM read it itself, through one stream."""
    every = model_shards(model_dir)
    gpu = [p for p in every if not os.path.basename(p).startswith("ple-")]
    shards = list(every)
    t_start = time.time()
    t_end, passed, first, tail_txt, low = t_start + timeout, -1, None, "", SHARD_WINDOW
    reads, dropped, times = {}, set(), {}
    pool = cf.ThreadPoolExecutor(SHARD_READERS)

    def read_one(p):
        times.setdefault(p, [None] * 4)[0] = round(time.time() - t_start, 1)
        warm(p, SHARD_STREAMS)
        times[p][1] = round(time.time() - t_start, 1)

    def read(p):
        reads[p] = pool.submit(read_one, p)

    with open(logf, "rb") as lg:
        while time.time() < t_end and passed < len(shards):
            tail_txt = (tail_txt + lg.read().decode("utf-8", "replace"))[-4000:]
            before = passed
            for m in PROGRESS.finditer(tail_txt):
                total = int(m.group(2))
                if first is None and total == len(gpu) != len(shards):
                    shards = gpu            # (the PLE shards are not in vLLM's progress count)
                if total == len(shards):
                    passed = max(passed, int(m.group(1)))   # vLLM reads shards[passed]
            if passed >= 0 and first is None:
                first = time.time()
                for p in [p for p in reads if p in shards[passed:]]:
                    read(p)
            for p in shards[max(before, 0):max(passed, 0)]:
                times.setdefault(p, [None] * 4)[2:] = [round(time.time() - t_start, 1),
                                                       round(mem_available() / 1e9, 1)]
            for p in shards[:max(passed - 1, 0)]:
                if p in reads and reads[p].done() and p not in dropped:
                    drop_cache(p)
                    dropped.add(p)
            at = max(passed, 0)
            ahead = sum(os.path.getsize(p) for p in reads if p in shards[at:])
            room = min(SHARD_WINDOW, mem_available() - WINDOW_SPARE)
            low = min(low, room)
            for p in shards[at:]:
                if p in reads:
                    continue
                if ahead and ahead + os.path.getsize(p) > room:
                    break
                read(p)
                ahead += os.path.getsize(p)
            time.sleep(0.5)
    pool.shutdown(wait=False, cancel_futures=True)
    WINDOW_STATS.append((os.path.basename(logf), len(reads), len(shards),
                         round(sum(os.path.getsize(p) for p in reads) / 1e9, 1),
                         round(time.time() - (first or time.time())), round(low / 1e9, 1)))
    log(f"LOAD shard GB [read start, read end, vLLM done, MemAvailable GB] (s from the server's start); vLLM's first "
        f"progress line at {round((first or t_start) - t_start)}s")
    for p in shards:
        log(f"LOAD {os.path.basename(p)} {os.path.getsize(p) / 1e9:.2f} {times.get(p)}")


def cache_counts():
    """Files per compile / tuning cache under CACHE."""
    if not os.path.isdir(CACHE):
        return {}
    return {d: sum(len(f) for _, _, f in os.walk(os.path.join(CACHE, d))) for d in sorted(os.listdir(CACHE))
            if os.path.isdir(os.path.join(CACHE, d))}


def cache_new(since):
    """What had to be built since `since` (a cache_counts()): {cache: new files}."""
    now = cache_counts()
    return {k: v - since.get(k, 0) for k, v in now.items() if v != since.get(k, 0)}


def restore_caches(path=None):
    """The compile / autotune caches of an L4 run of this server (an L4 cache probe's fn-cache.tgz, else the v20 probe's
    fn_cache_v20.tgz) unpacked into CACHE before the boot; Triton / Inductor / FlashInfer key their entries by source and
    options, so a stale entry is a miss, never a wrong kernel. Not attached: a cold boot."""
    if path is None:
        hits = [h for name in CACHE_TGZ for h in sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))]
        if not hits:
            log("compiled caches not attached -> cold boot")
            return None
        path = hits[0]
    t = time.time()
    warm(path, 8)
    p = sh(f"tar -xzf {path} -C {os.path.dirname(CACHE)}")
    log(f"compiled caches {path} -> {CACHE}: rc={p.returncode}, {cache_counts()} files in {time.time() - t:.0f}s")
    return path


# the expert mask, zlib + base64 (v30: every patch is in the prebuilt runtime; the mask is the kernel's own)
EMBEDDED = {"prune_t7680_s25_q2chain_bal.json": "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"}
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
code = ("g = np.array([[0, 1], [1, 0]])\\n"
        "print('label', ndimage.label(g)[1], 'gridlib', hasattr(gridlib, 'show'))\\n"
        "open('probe.txt', 'w').write('ok')\\n"
        "print('own file', open('probe.txt').read())\\n"
        "try:\\n    open('/kaggle/input/x')\\nexcept PermissionError:\\n    print('outside refused')\\n")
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
