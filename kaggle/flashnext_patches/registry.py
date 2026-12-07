"""The serving patches of kaggle/flashnext_patches: one entry per patch file, and the patch sets we deploy.

Each patch is a script `python3 <name>.py SITE_PACKAGES` that edits a copy of the vLLM runtime (idempotent, keeps
*.orig backups); most do nothing at serve time unless their switch is set in the server's environment. This file is
the one list of what exists, what each patch is for and how it is switched; apply_patches.py applies a profile from
it. (2026-10-28, user: "consolidate and keep current option and kaggle option for patches".)

PATCHES   name -> what (one line), kind, answers, switch, after, test. Docstrings in the patch files have the detail.
  kind     fix (needed for our model / layout) | speed | memory | feature | numerics (emulates a format, measures)
           | diagnostic (logs only) | experiment (not in a profile; kept for a measured or parked lever)
  answers  "same" (bit-exact or no effect on tokens) | "changes" (different numerics: needs an eval) | "when on"
           (the switch's value decides: e.g. FP8 / INT8 weights)
  switch   {ENV: what it does}; {} = always on once applied (fixes)
  after    patches that must be applied before this one (anchor or subclass dependencies), checked by apply_patches
  last     applied after every other patch of the set (decode_tail_patch: its anchors include the others' edits)
  after_arc3  applied after the arcagi3 step (it edits code arcagi3 patches add); arc3_needs = the ids it requires
PROFILES  name -> patches (in this order), arc3 (arcagi3 patch ids for arc3_apply.py --only), after_arc3 (patches
          applied again once arc3 is on: their INT edits need it), env (the switches the profile serves with;
          {patches} = this directory), notes
  eval    the Eden eval runs since 2026-10-21 (fn_eval_submitb.sh -> fn_session_eden.sbatch): every eval reference.
  kaggle  what the submission kernel serves with (kaggle/flashnext_submission): since v30 applied once, with the diag
          group, into the prebuilt runtime (kaggle/flashnext_runtime: its identity in the kernel lists the set);
          tests/test_patch_registry.py reads the set and the switches from its kernel.py.
GROUPS    add-ons for either profile: patches + env (+ arc3 ids appended to the profile's) (--add <group>)
"""
from __future__ import annotations

PATCHES = {
    # --- fixes the model needs on our runtime and layout (TP x PP, MTP) ---
    "pp_ple_patch": dict(
        what="Flash-Next under pipeline parallelism: the PLE (n-gram) embedding runs on the first stage only",
        kind="fix", answers="same", switch={}),
    "pp_kv_patch": dict(
        what="KV cache allocation under PP (the hybrid model's per-stage cache groups)",
        kind="fix", answers="same", switch={}),
    "online_fp8_attn_patch": dict(
        what="attention + GDN projections FP8, quantized while the weights load (the checkpoint leaves them BF16)",
        kind="speed", answers="when on", switch={"ARC_ONLINE_FP8": "1 = quantize"}),
    "mtp_tp_patch": dict(
        what="the MTP draft under TP / PP: expert count, sharded draft-vocab head, FP8 head (drafts only)",
        kind="fix", answers="same",
        switch={"ARC_DRAFT_HEAD_FP8": "1 = the draft-vocab head FP8 W8A16", "ARC_DRAFT_HEAD_SPLIT": "1 = the head split "
                "over the last stage's TP ranks", "ARC_MTP_NUM_EXPERTS": "the draft's routed experts (from the "
                "checkpoint by default)", "ARC_MTP_TOPK": "the draft's top-k"}),
    "recoverssm_pp_patch": dict(
        what="RecoverSSM (VLLM_ARC3_GDN_RECOVERSSM=1) under PP / TP: records and commit keyed by request slot",
        kind="fix", answers="same", switch={}, test="recoverssm_pp_unit.py (on a GPU)"),
    "expert_prune_patch": dict(
        what="load-time expert pruning: the dropped routed experts are never loaded (frees their memory); the count "
             "may differ per layer (each MoE layer built with its own, the EP weight filter per layer)",
        kind="memory", answers="when on",
        switch={"ARC_EXPERT_PRUNE": "json {total, layers, [order]} or arcagi3's {layer: [ids]}: experts to drop"},
        test="tests/test_expert_prune_patch.py"),
    "expert_mask_patch": dict(
        what="router mask: the same pruning simulated (logit -1e4), all weights still loaded",
        kind="numerics", answers="when on",
        switch={"ARC_EXPERT_MASK": "json {layers} or arcagi3's {layer: [ids]}: experts to mask"}),
    "index_filter_patch": dict(
        what="load only what model.safetensors.index.json maps to each file (the MTP overlay without a 54 GB rewrite)",
        kind="feature", answers="same", switch={"ARC_INDEX_FILTER": "1 = filter (needs the overlay model dir)"},
        after=["expert_prune_patch"]),
    "pp_align_snapshot_patch": dict(
        what="PP non-last ranks run the deferred mamba align postprocess against their own step's block table "
             "(the MTP + PP crash fix; +9.4% Eden / +3-7% L4 from the pinned snapshot)",
        kind="fix", answers="same", switch={}),
    "qsa_pos_guard_patch": dict(
        what="bound the RoPE positions the fused QSA pre-indexer reads as cos/sin rows (MTP + PP crash)",
        kind="fix", answers="same", switch={}),
    "pp_cohort_patch": dict(
        what="PP + async scheduling: balance the decode groups (a step takes at most ceil(decodes / 2))",
        kind="speed", answers="same", switch={"VLLM_PP_COHORT_BALANCE": "1 = balance"}),
    "topk_logits_patch": dict(
        what="exact top-k sampling without the full-vocabulary logits all-gather (TP > 1, last stage)",
        kind="speed", answers="same", switch={"ARC_TOPK_LOGITS": "1 = on", "ARC_TOPK_LOGITS_VERIFY": "1 = check vs "
                                                                                                    "the full path"}),
    "qsa_null_block_patch": dict(
        what="vLLM PR #59528: the QSA ring never writes the null block (padding rows map to PAD)",
        kind="fix", answers="same", switch={}, test="tests/test_qsa_null_block_patch.py"),
    "qsa_tables_patch": dict(
        what="QSA sparse-attention read configs from a tuned table (the L4 tables); its INT edit needs arc3 qsa-kv-int",
        kind="speed", answers="same", switch={"ARC_QSA_TABLES": "json table"}),
    "lm_head_fast_patch": dict(
        what="LM head under TP x PP: a 96k id subset, FP8 / INT8 rows, top-k reads the kept rows",
        kind="speed", answers="when on",
        switch={"ARC_LM_HEAD_SUBSET": "json id list", "ARC_LM_HEAD_FP8": "1 = FP8 | int8 = INT8 g128 (Marlin)",
                "ARC_LM_HEAD_BALANCE": "1 = kept rows balanced over the TP ranks"}),
    "online_fp8_dense_patch": dict(
        what="the dense BF16 GEMMs (hyper-connections, shared experts, MTP linears) FP8 while the weights load",
        kind="speed", answers="when on", switch={"ARC_ONLINE_FP8_DENSE": "1 = all | mtp = the MTP drafter's only",
                                                 "ARC_ONLINE_FP8_DENSE_MARLIN": "Marlin W8A16 for them"}),
    "fp8_scale_bf16_patch": dict(
        what="online FP8 scales rounded up onto the BF16 grid for the Marlin W8A16 layers (exact BF16 cast)",
        kind="speed", answers="when on", switch={"ARC_FP8_SCALE_BF16": "1 = round"},
        after=["online_fp8_dense_patch"], test="tests/test_fp8_scale_bf16_patch.py"),
    "online_wq_patch": dict(
        what="weight-only INT8 / INT4 / NVFP4 (Marlin) instead of online FP8 for the layers the online FP8 patches cover",
        kind="speed", answers="when on", switch={"ARC_WQ": "int8 | int4 | nvfp4", "ARC_WQ_SCOPE": "which layers",
                                                 "ARC_WQ_GROUP": "group size (128)"},
        after=["online_fp8_attn_patch", "online_fp8_dense_patch"]),
    "empty_cache_patch": dict(
        what="torch.cuda.empty_cache() once after warm-up (memory the allocator held from the profile run)",
        kind="memory", answers="same", switch={"ARC_EMPTY_CACHE_AFTER_WARMUP": "1 = empty"}),
    "kernel_report_patch": dict(
        what="log which GEMM / MoE kernel every quantized layer runs, once per worker after warm-up",
        kind="diagnostic", answers="same", switch={"ARC_KERNEL_REPORT": "1 = report"}),
    "vision_tower_patch": dict(
        what="the vision tower smaller: INT8 / INT4 weights on Marlin and / or freed on stages that never run it",
        kind="memory", answers="when on", switch={"ARC_VISION_WQ": "int8 | int4", "ARC_VISION_DROP": "1 = free on "
                                                                                                       "non-first stages"},
        test="tests/test_vision_tower_patch.py"),
    # --- measurement / emulation tools (Eden), add-ons ---
    "ar_fakequant_patch": dict(
        what="INT8 / FP8 all-reduce NUMERICS on every TP all-reduce (quantize-dequantize, no kernel): the eval stack's "
             "arq8",
        kind="numerics", answers="when on", switch={"ARC_AR_FAKEQ": "int8 | fp8", "ARC_AR_FAKEQ_GROUP": "128"}),
    "l4_memcap_patch": dict(
        what="an L4's memory ceiling for PyTorch on a bigger GPU + a log of the QSA indexer's large prefill temporaries",
        kind="diagnostic", answers="same", switch={"ARC_TORCH_MEM_CAP_GIB": "the cap (21.15 = an L4)",
                                                   "ARC_MEM_TRACE_S": "free / peak memory every N s",
                                                   "ARC_QSA_IDX_LOG_MB": "log indexer temporaries above N MB"}),
    "router_stats_patch": dict(
        what="per layer and routed expert: routings, router mass, top-1 picks, a pick-weight histogram, from the "
             "served traffic (in-graph index_add_, rank 0 writes every N s; arcagi3's dev-router-stats format): the "
             "data for expert-pruning masks (scripts/local/prune)",
        kind="diagnostic", answers="same", switch={"ARC_ROUTER_STATS": "the stats file", "ARC_ROUTER_STATS_EVERY":
                                                   "seconds between dumps (60)"},
        after_arc3=True),
    "kv_layout_dump_patch": dict(
        what="the KV cache plan of every worker as vLLM builds it (groups, layers, page bytes, block stride, blocks per "
             "request) + the KV specs as a pickle: where the packed BLHNC layout wastes memory",
        kind="diagnostic", answers="same", switch={"ARC_KV_LAYOUT_DUMP": "the JSON file (+ .specs.pkl)"}),
    "ple_pack_patch": dict(
        what="the replicated PLE short-conv state inside a GDN KV cache group at TP > 1, at its real page size: one "
             "KV group fewer (Kaggle v29: 2 of the 70 blocks per request at max length, 64 of 1,198 blocks at 32 "
             "sessions), the per-worker block widths unchanged (checked at plan time)",
        kind="memory", answers="same", switch={"ARC_PLE_PACK": "1 = on"}, test="tests/test_ple_pack_patch.py"),
    "gdn_defer_slot_patch": dict(
        what="arcagi3's deferred GDN commit (race-fixed a4af5cd) on our request-slot RecoverSSM: PP-safe commit from "
             "the slot descriptors, decode-tail checkpoints in the flush; GDN state traffic per step about halves",
        kind="speed", answers="same", switch={"VLLM_ARC3_GDN_DEFER": "history entries (8; 0 / unset = off)"},
        after_arc3=True, arc3_needs=["gdn-verify-v2", "gdn-copy-free", "gdn-deferred-commit"],
        test="tests/eden_gdn_defer_slot_check.py (on a GPU)"),
    # --- the reply / prompt caching fix (2026-10-28) ---
    "decode_tail_patch": dict(
        what="reply-tail GDN checkpoints every 128 tokens: a session's next turn resumes at the end of its previous "
             "reply, not its prompt (2026-10-29: the prompt-tail fallback kept, PP-safe registration, one-step "
             "targets, superseded tails evicted first)",
        kind="speed", answers="same", switch={"ARC_DECODE_TAIL_UNIT": "128 = on (0 = off)",
                                              "ARC_DECODE_TAIL_LEAD": "tokens before T a target is assigned at "
                                                                      "(0 = the step that can reach it)",
                                              "ARC_DECODE_TAIL_DEBUG": "1 = log long requests with short hits"},
        after=["recoverssm_pp_patch", "pp_align_snapshot_patch"], last=True, test="tests/test_decode_tail_cpu.py (CPU, on a patched runtime)"),
    "reply_token_pin_patch": dict(
        what="the next prompt carries the model's own token ids for its earlier replies (re-tokenized history splits "
             "~4% of replies differently: the cache hit would stop there)",
        kind="speed", answers="changes", switch={"ARC_REPLY_PIN": "1 = on"}, after=["decode_tail_patch"], last=True),
    "junction_pin_patch": dict(
        what="first calls resume at the shared system prompt's end (task-message pins only with ARC_JUNCTION_PIN_TASK=1; "
             "the pin also holds the full attention blocks before it)",
        kind="speed", answers="same", switch={"ARC_JUNCTION_PIN": "1 = on", "ARC_JUNCTION_PIN_TASK": "1 = also per-task pins (default 0: the system prompt's pin only)"}, after=["decode_tail_patch"], last=True),
    # --- v27: the INT8 prefill all-reduce (after the cache fix, as the kernel applies it) ---
    "ar_int8_large_patch": dict(
        what="a real INT8 all-reduce for prefill-sized messages (NCCL all-gather + Triton dequant-sum; v27)",
        kind="speed", answers="when on", switch={"ARC_AR_INT8_MIN_BYTES": "messages above this size go INT8 "
                                                                          "(8388609 = what the custom AR refuses)"},
        last=True, test="tests/eden_ar_int8_large_check.py (on a GPU)"),
    # --- 2026-10-31: Marlin above 64 rows (kaggle profile since v30) ---
    "marlin_mpad_patch": dict(
        what="dense Marlin GEMMs of 64 < M rows padded to a multiple of 64: one launch, not a 64-row launch + a "
             "remainder launch that reads the weights again (L4 stage-1 dense mix 10.13 -> 9.45 ms at 72 rows; ~1 BF16 "
             "step on some rows)",
        kind="speed", answers="changes", switch={"ARC_MARLIN_MPAD_MAX": "pad 64 < M <= this (127; 0 / unset = off)"},
        test="tests/test_marlin_mpad_patch.py"),
    # --- 2026-10-31: the reply pin's runtime checks (v27 shipped the pin off: it scored slightly lower) ---
    "reply_pin_debug_patch": dict(
        what="ARC3PINDBG lines for the reply token pin: each kept reply (where its split differs), each splice (source "
             "request, own session or foreign, whole reply or a prefix) and a text-identity check of every spliced "
             "prompt; stats every 60 s. The splices are unchanged",
        kind="diagnostic", answers="same", switch={"ARC_REPLY_PIN_DEBUG": "1 = on (with ARC_REPLY_PIN=1)",
                                                   "ARC_REPLY_PIN_DUMP": "file: the first spliced request of each kept reply (canonical prompt, splices, reply) for scripts/local/pin_probe.py"},
        after=["reply_token_pin_patch"], last=True, test="tests/test_reply_pin_debug.py"),
}

# arcagi3's patches (arc3_apply.py --only): the INT QSA KV cache; b12x-shared-workspace is listed because --only
# reverts every arcagi3 patch it is not given and the base runtime already carries that one
ARC3_INT = "b12x-shared-workspace,kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int"
INT_ENV = {"VLLM_KV_CACHE_LAYOUT": "BLHNC", "VLLM_ARC3_QSA_KV_INT": "5,6,1", "VLLM_ARC3_QSA_KV_INT_MTP": "7,4,1"}
MARLIN_FIRST = ("FlashInferFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel,B12xTensorFP8ScaledMMLinearKernel,"
                "PerTensorTorchFP8ScaledMMLinearKernel,ChannelWiseTorchFP8ScaledMMLinearKernel")

PROFILES = {
    "eval": dict(
        patches=["pp_ple_patch", "pp_kv_patch", "online_fp8_attn_patch", "mtp_tp_patch", "recoverssm_pp_patch",
                 "expert_mask_patch", "online_fp8_dense_patch", "qsa_null_block_patch", "lm_head_fast_patch",
                 "fp8_scale_bf16_patch"],
        arc3=ARC3_INT, after_arc3=[],
        env=dict(INT_ENV, ARC_LM_HEAD_SUBSET="{patches}/lm_head_subset_ours_96k.json", ARC_LM_HEAD_BALANCE="1",
                 VLLM_DISABLED_KERNELS=MARLIN_FIRST, ARC_FP8_SCALE_BF16="1"),
        notes="fn_session_eden.sbatch sets ARC_ONLINE_FP8=1, ARC_ONLINE_FP8_DENSE=$FP8_DENSE (1 from fn_eval_submitb.sh), "
              "VLLM_ARC3_GDN_RECOVERSSM=0 and ARC_EXPERT_MASK=$MASK itself; the full-stack runs (fsvq8arq8) add "
              "online_wq / vision_tower / ar_fakequant + ARC_WQ=int8 ARC_LM_HEAD_FP8=int8 ARC_DRAFT_HEAD_FP8=1 "
              "ARC_DRAFT_HEAD_SPLIT=1 VLLM_ARC3_GDN_RECOVERSSM=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 ARC_VISION_WQ=int8 "
              "ARC_VISION_DROP=1 ARC_AR_FAKEQ=int8 per run (PATCHES_ADD / SERVER_ENV_ADD). Not the Kaggle set: router mask "
              "instead of load-time pruning, qsa_null_block (no kernel ships it), no topk_logits / pp_cohort / "
              "qsa_pos_guard / pp_align_snapshot / qsa_tables / index_filter / empty_cache / kernel_report."),
    "kaggle": dict(
        patches=["pp_ple_patch", "pp_kv_patch", "online_fp8_attn_patch", "mtp_tp_patch", "recoverssm_pp_patch",
                 "expert_prune_patch", "index_filter_patch", "pp_align_snapshot_patch", "qsa_pos_guard_patch",
                 "pp_cohort_patch", "topk_logits_patch", "qsa_tables_patch", "lm_head_fast_patch",
                 "online_fp8_dense_patch", "fp8_scale_bf16_patch", "online_wq_patch", "empty_cache_patch",
                 "kernel_report_patch", "vision_tower_patch", "ple_pack_patch", "marlin_mpad_patch",
                 "decode_tail_patch", "reply_token_pin_patch", "junction_pin_patch", "ar_int8_large_patch"],
        arc3=ARC3_INT + ",mrope-headroom,qsa-shared-topk,pr-62841,router-topk-triton,router-topk-any",
        after_arc3=["qsa_tables_patch"],
        env=dict(INT_ENV, ARC_ONLINE_FP8="1", VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128",
                 ARC_EMPTY_CACHE_AFTER_WARMUP="1", ARC_KERNEL_REPORT="1",
                 VLLM_QWEN4_EXP_DRAFT_VOCAB="{patches}/draft_vocab_32k.json", VLLM_ARC3_GDN_RECOVERSSM="1",
                 VLLM_PP_COHORT_BALANCE="1", ARC_TOPK_LOGITS="1", ARC_QSA_TABLES="{patches}/qsa_tables_l4.json",
                 ARC_LM_HEAD_SUBSET="{patches}/lm_head_subset_ours_96k.json", ARC_LM_HEAD_BALANCE="1",
                 ARC_LM_HEAD_FP8="int8", VLLM_DISABLED_KERNELS=MARLIN_FIRST, ARC_ONLINE_FP8_DENSE="1",
                 ARC_FP8_SCALE_BF16="1", ARC_DRAFT_HEAD_FP8="1", ARC_WQ="int8", ARC_DRAFT_HEAD_SPLIT="1",
                 ARC_VISION_WQ="int8", ARC_VISION_DROP="1", ARC_DECODE_TAIL_UNIT="128", ARC_JUNCTION_PIN="1",
                 ARC_JUNCTION_PIN_TASK="0", ARC_REPLY_PIN="1", ARC_AR_INT8_MIN_BYTES="8388609",
                 ARC_PLE_PACK="1", ARC_MARLIN_MPAD_MAX="127"),
        notes="v27 = v26 + arc3x (its arcagi3 ids after the INT set) + ari8 + the T1/T2-fixed decode_tail / "
              "junction_pin; the reply token pin applied and OFF; v28 = the same set; v29 = the same set with the "
              "reply token pin ON; v30 = v29's + ple_pack (ARC_PLE_PACK=1) + marlin_mpad (ARC_MARLIN_MPAD_MAX=127), "
              "applied into the prebuilt runtime with the diag group (one site: the INT copy and the v4 rung's "
              "site of v15-v29 are the same files now). Not here (the launcher's: model "
              "and layout): ARC_EXPERT_PRUNE (v29: prune_t9216_s3eq_qc_bal.json, a count per layer; v28: "
              "prune176_iter64_bal.json; v27: prune160_step3_bal.json), "
              "ARC_INDEX_FILTER=1 with the MTP overlay model dir (only "
              "then), VLLM_PP_LAYER_PARTITION=24,24 (v26-v28: 25,23), VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=1, --kv-cache-memory, "
              "the speculative config's disable_eagle_block_drop, the server flags."),
}

GROUPS = {
    "cache": dict(patches=["pp_align_snapshot_patch", "decode_tail_patch", "reply_token_pin_patch",
                           "junction_pin_patch"],
                  env={"ARC_DECODE_TAIL_UNIT": "128", "ARC_REPLY_PIN": "0", "ARC_JUNCTION_PIN": "1",
                       "ARC_JUNCTION_PIN_TASK": "0"},
                  notes="the caching fix as v26 / v27 ship it (the reply pin applied and off, the system prompt's pin "
                        "only), for the eval profile; with the speculative config's disable_eagle_block_drop: true "
                        "(SPEC_ADD / the kernel's spec json)"),
    "arc3x": dict(patches=[], arc3="mrope-headroom,qsa-shared-topk,pr-62841,router-topk-triton,router-topk-any",
                  env={},
                  notes="arcagi3 a4af5cd (perf/qsa-kv-int), answer-neutral: the rotary cos/sin cache for 1x instead of "
                        "4x max positions (-96 MiB per GPU), one top-k buffer for the target QSA layers (~-105 MB per PP "
                        "stage at 2560 tokens), vllm#62841 (siblings at a keyed partial tail -- the junction pins -- no "
                        "longer admitted one per step), the MoE router top-k in Triton for any expert count up to 128 "
                        "rows (identical expert ids, weights within 1e-7; a pruned router fell back to the CUDA op's "
                        "generic path: +1-1.6% per decode step on SM120); dry run on kaggle + cache: every anchor applies"),
    "prune": dict(patches=[], arc3="expert-prune", env={},
                  notes="arcagi3's load-time expert pruning with per-layer counts (VLLM_ARC3_EXPERT_PRUNE = a "
                        "{layer: [pruned ids]} json, e.g. prune_t9216_s3eq.json; scripts/local/eval.sh PRUNE=<mask>): "
                        "each MoE layer built with its kept experts only, the router over them, the MTP layer untouched; "
                        "with arc3x (router-topk-any keeps the Triton top-k for the pruned counts). Not with "
                        "ARC_EXPERT_PRUNE (one count for every layer)"),
    "single": dict(patches=[], arc3="route-core", env={},
                   notes="arcagi3's singleton routing for decode-size batches (route-core, perf/dev version with "
                         "VLLM_ARC3_ROUTE_SUBST; <= 128 rows): a pick below the token's protected top m whose renormalized "
                         "weight is < tau and whose expert no other pick of the batch loads is substituted by the token's "
                         "best expert the batch already loads (SUBST=1) or dropped -- fewer experts read per step. "
                         "scripts/local/eval.sh ROUTE_SINGLE=tau [ROUTE_PROTECT=3 ROUTE_SUBST=1]. Changes outputs; "
                         "arcagi3 on its s3: substitution -3.5 for +7% gen tok/s (off there)"),
    "defer": dict(patches=["gdn_defer_slot_patch"], arc3="gdn-verify-v2,gdn-copy-free,gdn-deferred-commit",
                  env={"VLLM_ARC3_GDN_DEFER": "8"},
                  notes="the deferred GDN commit: arcagi3's verify-v2 (bit-identical, state load first), copy-free "
                        "(no input / output copies around the verify) and deferred verify + history, our slot commit"),
    "l4cap": dict(patches=["l4_memcap_patch"], env={"ARC_TORCH_MEM_CAP_GIB": "21.15"},
                  notes="crash_repro memory-fit runs: an L4's ceiling on a bigger GPU"),
    "diag": dict(patches=["l4_memcap_patch", "kv_layout_dump_patch"], env={},
                 notes="the diagnostics, inert without their switches: in the prebuilt runtime (kaggle/flashnext_runtime) "
                       "so the L4 probes switch on MEM_TRACE / the KV plan dump on the submission's own files"),
    "fullstack": dict(patches=["online_wq_patch", "vision_tower_patch", "ar_fakequant_patch"],
                      env={"ARC_WQ": "int8", "ARC_LM_HEAD_FP8": "int8", "ARC_DRAFT_HEAD_FP8": "1",
                           "ARC_DRAFT_HEAD_SPLIT": "1", "VLLM_ARC3_GDN_RECOVERSSM": "1",
                           "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB": "128", "ARC_VISION_WQ": "int8", "ARC_VISION_DROP": "1",
                           "ARC_AR_FAKEQ": "int8"},
                      notes="the eval references' fsvq8arq8 stack (eval profile + this = the 160-pruned references)"),
    "pindebug": dict(patches=["reply_pin_debug_patch"], env={"ARC_REPLY_PIN_DEBUG": "1"},
                     notes="the reply pin's runtime checks (with the cache group and ARC_REPLY_PIN=1)"),
    "stats": dict(patches=["router_stats_patch"], env={},
                  notes="router statistics for expert pruning (ARC_ROUTER_STATS=<file> per run: "
                        "scripts/local/eval.sh STATS=1)"),
}


def resolve(profile: str | None, add: list[str] = (), drop: list[str] = ()) -> dict:
    """The patch set to apply: profile patches (their order), then added patches / groups in registry order, LAST
    patches at the end; drops removed. Raises ValueError on an unknown name or an unmet `after`."""
    base = PROFILES[profile] if profile else dict(patches=[], arc3="", after_arc3=[], env={})
    names, env = list(base["patches"]), dict(base["env"])
    extra, arc3 = [], [x for x in base["arc3"].split(",") if x]
    for a in add:
        if a in GROUPS:
            extra += GROUPS[a]["patches"]
            env.update(GROUPS[a]["env"])
            arc3 += [x for x in GROUPS[a].get("arc3", "").split(",") if x and x not in arc3]
        elif a in PATCHES:
            extra.append(a)
        else:
            raise ValueError(f"unknown patch or group {a!r}")
    order = list(PATCHES)
    for n in sorted(set(extra), key=order.index):
        if n not in names:
            names.append(n)
    for d in drop:
        if d not in PATCHES:
            raise ValueError(f"unknown patch {d!r}")
    names = [n for n in names if n not in drop]
    names = [n for n in names if not PATCHES[n].get("last")] + [n for n in order if n in names and PATCHES[n].get("last")]
    for i, n in enumerate(names):
        missing = [b for b in PATCHES[n].get("after", ()) if b not in names[:i]]
        if missing:
            raise ValueError(f"{n} needs {', '.join(missing)} applied before it")
    post = [n for n in names if PATCHES[n].get("after_arc3")]
    names = [n for n in names if not PATCHES[n].get("after_arc3")]
    for n in post:
        missing = [x for x in PATCHES[n].get("arc3_needs", ()) if x not in arc3]
        if missing:
            raise ValueError(f"{n} needs the arc3 ids {', '.join(missing)}")
    if arc3 and arc3[0] != "b12x-shared-workspace":   # (--only reverts what it is not given; the base runtime has it)
        arc3 = ["b12x-shared-workspace"] + [x for x in arc3 if x != "b12x-shared-workspace"]
    return dict(patches=names, arc3=",".join(arc3), after_arc3=[n for n in base["after_arc3"] if n in names] + post,
                env=env)
