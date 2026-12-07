"""Serving checks on Eden (and Helios: scripts/helios/crash_repro_helios.sbatch): each arm boots our server with the
arm's patches / env / layout, GPU memory capped to an L4's unless the arm says otherwise, then runs the arm's check --
the harness runner (kaggle_session_run.py) for WINDOW_S with the vLLM log watched for crashes, a replay of recorded
requests (REPLAY), or a check-only probe. Started 2026-10-10 as the bisect of the Kaggle MTP crash; since the
2026-10-30 consolidation only the current checks are left (older arms: git tag archive/v27-dev):
  KL vs a control (teacher-forced top-20 logprobs, scripts/kv_probe.py kl): x_ctl / x_ctl2 (the floor), x_arc3x,
    x2_ctl / x2_ari8 (TP2)
  cache exactness (decode_ckpt_probe / cache_hit_check): v25h1_tailx, v25h1_bndx, v25h1_jpinx, dc2_tails,
    dc2_jpinx (TP1 x PP2), dct2_tails (TP2)
  replay acceptance / tok/s: v25h1_mtpw0 (control), v25h1_arc3x, v25h2_ari8
  harness windows: v25h1_jpin, v25h2pp_full (PP2); at the L4 layout + memory cap: v25e, v25e_s25, v25e_s25_ari8,
    v28e (the v28 server), v28e_s3eq / v28e_s3eq24 (a per-layer expert count, 25/23 / 24/24)
  the KV plan per worker (boot only, +kv_layout_dump_patch): v29kv (the v29 server), v29kv_tp1 (one slice, TP1)
  ple_pack_patch A/B (+ple_pack_patch): exact_off / exact_on (token-identical texts), v29w / v29pk (harness
    windows), dcx_off / dcx_on (reply-tail checkpoint hits vs cold)
The arms before v25 that are still here are building blocks of these (their expert files are gone).

    python crash_repro_eden.py OUT_DIR MODEL_DIR RUNTIME_SITE PRIV_VLLM HARNESS_DIR ARM [ARM ...]
"""
import concurrent.futures as cf
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

OUT, MODEL, SITE, PRIV, HARNESS = sys.argv[1:6]
ARMS = sys.argv[6:]
M = "/path/to/work"
PATCHES = os.path.join(M, "arcagi/kaggle/flashnext_patches")
RT = os.path.join(M, "lord_runtime")
CUDA = os.path.join(RT, "usr/local/cuda-13.0")
# one port per job (2026-10-13: two repro jobs on one node both bound the fixed 8641 -- SO_REUSEPORT, so neither got
# its requests; see the vllm-reuseport-port-clash note), refused at start if already taken
PORT = 20000 + int(os.environ.get("SLURM_JOB_ID", "0")) % 20000


def _port_free(port):
    import socket
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


if not _port_free(PORT):
    sys.exit(f"crash repro: port {PORT} is already in use on this node")
WINDOW_S = int(os.environ.get("WINDOW_S", 20 * 60))
L4_MIB = 0.96 * 23034
# (not "CUDA error": MIG slices log "Failed to initialize FlashInfer All Reduce workspace: CUDA error code=101" at
# every boot; the watch also reads only what the log gained after the load started)
CRASH = re.compile(r"illegal memory access|EngineDeadError|died unexpectedly|EngineCore encountered a fatal error"
                   r"|OutOfMemoryError|CUDA out of memory")
# progress under load: a stats line with non-zero prompt or generation throughput (the last 20k chars of the log)
PROGRESS = re.compile(r"Avg prompt throughput: (?!0\.0 )[\d.]+ tokens/s|Avg generation throughput: (?!0\.0 )[\d.]+ tokens/s")
HANG_S = int(os.environ.get("HANG_S", 150))
# FIT PROBE (2026-10-13, user: "run a probe 16/18/20 with real harness traffic"): CONC sessions (the server's
# max-num-seqs and the runner's concurrency), TASKS=all = the 120 eval tasks in file order (Kaggle's start order)
CONC = int(os.environ.get("CONC", 16))
TASKS = os.environ.get("TASKS", "probe")
EASY = ["1818057f", "2ba387bc", "45a5af55", "58490d8a", "aa4ec2a5", "38007db0", "981571dc", "8f215267",
        "bf45cf4b", "31f7f899", "a395ee82", "7c66cb00", "9aaea919", "97d7923e", "1ae2feb7", "db695cfb"]
LONG = ["136b0064", "142ca369", "16b78196", "195c6913", "20a9e565", "21897d95", "2c181942", "3dc255db",
        "446ef5d2", "4c7dc4dd", "581f7754", "6e453dd6", "71e489b6", "7b80bb43", "88bcf3b4", "8b7bacbf"]
# TASKS=hard (2026-10-16, v13 = 10.00 after ~4 h, the 2nd gate-q0 failure): the hidden set's stand-in for KV stress --
# the 81 eval tasks whose sessions reached a context trim in either v12 (843554f3) MIG run, twice ("<id>_2" = the
# second copy, after the first 81), so most sessions grow to the 64k trim as the harder hidden tasks would
HARD = ["0934a4d8", "135a2760", "136b0064", "13e47133", "142ca369", "16b78196", "195c6913", "20270e3b", "20a9e565",
        "21897d95", "221dfab4", "269e22fb", "271d71e2", "28a6681f", "291dc1e1", "2b83f449", "2c181942", "2d0172a1",
        "35ab12c3", "3a25b0d8", "3dc255db", "409aa875", "446ef5d2", "4a21e3da", "4c3d4a41", "4c416de3", "4c7dc4dd",
        "4e34c42c", "5545f144", "581f7754", "5dbc8537", "62593bfd", "64efde09", "65b59efc", "6e453dd6", "6e4f6532",
        "6ffbe589", "71e489b6", "7491f3cf", "7666fa5d", "78332cb0", "7b0280bc", "7b3084d4", "7b80bb43", "800d221b",
        "80a900e0", "88bcf3b4", "88e364bc", "89565ca0", "898e7135", "8b7bacbf", "8b9c3697", "8e5c0c38", "8f3a5a89",
        "9385bd28", "9bbf930d", "a25697e4", "a32d8b75", "a47bf94d", "a6f40cea", "abc82100", "b0039139", "b10624e5",
        "b6f77b65", "b9e38dc0", "c7f57c3e", "cb2d8a2c", "cbebaa4b", "d35bdbdc", "d8e07eb2", "da515329", "db0c5428",
        "de809cff", "e12f9a14", "e3721c99", "e87109e9", "edb79dae", "eee78d87", "f560132c", "faa9f03d", "fc7cae8d"]
T0 = time.time()
# RUNTIME=vllm031 (2026-10-13, the v0.31.0 port): the venv's python runs the server (the .sbatch picks SITE/PRIV)
PYEXE = os.environ.get("PYEXE", "python3.12")

V6 = {"VLLM_ARC3_GDN_RECOVERSSM": "1", "ARC_EXPERT_PRUNE": os.path.join(PATCHES, "prune64.json"),
      "VLLM_QWEN4_EXP_DRAFT_VOCAB": os.path.join(M, "lord_rt/draft_vocab_32k.json")}
V9 = dict(V6, VLLM_PP_COHORT_BALANCE="1")    # the v9 submission's server (+ the non-blocking snapshot copy)
# arm -> (env changes (None unsets), extra server flags, tp, pp, memory: "l4" or a gpu-memory-utilization)
ARM_DEFS = {
    # 2026-10-14 (v12 scored 10.00 vs v11's 58.33; user: "find out what happened with the 10 LB run, the difference is
    # in the quantum param"): the v11/v12 server with the v12 kernel's runner flags (RUNNER_ARGS) -- gate schedule,
    # quantum 0 (slots change hands at trims only) vs v11's 40k; run with HARNESS=arcagi_843554f3, TASKS=all
    "v12": (dict(V9, ARC_TOPK_LOGITS="1"), [], 2, 2, "l4"),
}
# 2026-10-16 PATCHWORK (user: "start the patchwork at l4 topology all migs, check each patch if its applicable to
# us"): arcagi3's runtime patches (kaggle/flashnext_patches/arc3_apply.py, pinned) one set per arm on the v12 server
# (the v12 env, gate quantum 0 traffic, harness d83bc673 via HARNESS) at the L4 memory cap, each arm in its own runtime
# copy (PRIV + the arm's ids); options per arm: conc (max-num-seqs + the runner's concurrency), kv (cache dtype),
# spec (keys merged into the speculative config). REPLAY=<records dir>: before the harness window every arm also
# generates for the same recorded requests (scripts/replay_gen.py) -- one fixed workload for the tok/s comparison.
V12 = dict(V9, ARC_TOPK_LOGITS="1")
QSA_TABLES = os.environ.get("QSA_TABLES", "")
MEMCAP_ENV = {"ARC_TORCH_MEM_CAP_GIB": os.environ.get("MEMCAP_GIB", "21.3"), "ARC_QSA_IDX_LOG_MB": "64"}
FORCE = {"tokens": int(os.environ.get("FORCE_TOKENS", 130000)), "n": 3, "pair": 2}
HEAD_SUB = os.path.join(PATCHES, "lm_head_subset_ours_96k.json")
INT_ENV = {"VLLM_KV_CACHE_LAYOUT": "BLHNC", "VLLM_ARC3_QSA_KV_INT": "5,6,1", "VLLM_ARC3_QSA_KV_INT_MTP": "7,4,1"}
INT_IDS = "kv-copy-chunked,qsa-kv-nvfp4,qsa-kv-int"
PATCHWORK = {   # arm -> (arc3 patch ids, env changes, options)
    # 2026-10-17 THE v15 SERVER as submitted (user: "we are doing int cache and smaller cut lm head today, for sure and clean
    # harness"; run with +qsa_tables_patch +lm_head_fast_patch +l4_memcap_patch): INT K5/V6 on the arcagi3 copy, pmu 128,
    # the L4 read tables, the 96k subset head (BF16, top K of the kept rows), the indexer cap 32 MB, step 2,560, 20
    # sessions; the memory trace on (KV_MEMORY env: --kv-cache-memory bytes, else the L4 cap's utilization)
    "v15": (INT_IDS, dict(INT_ENV, ARC_QSA_TABLES=os.path.join(PATCHES, "qsa_tables_l4.json"), ARC_LM_HEAD_SUBSET=HEAD_SUB,
                          VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="32", ARC_MEM_TRACE_S="30", ARC_QSA_IDX_LOG_MB="16"),
            {"kv": "nvfp4", "conc": int(os.environ.get("V15_CONC", 20)), "mbt": 2560,
             "flags": ["--prefix-match-unit", "128"] + (["--kv-cache-memory", os.environ["KV_MEMORY"]]
                                                        if os.environ.get("KV_MEMORY") else [])}),
}
# 2026-10-17 night (user: "2 runs with the exact kaggle setup on eden, so we can compare how hard are the hidden set is
# and how much more tok/s would buy us"): THE SUBMITTED v15 (ref 57324572) -- v15's server (run with KV_MEMORY=5100000000
# and +lm_head_fast_patch at 7c2e56b0+: the 1.51M pin, the stage-1 head dropped) without the indexer temp log, and the
# kernel's runner flags (gate q0 below); TASKS=all2 = Kaggle's 240 (eval-120 twice), WINDOW_S = Kaggle's ~11.7 h solving
# window x (L4 tok/s / this slice's tok/s)
PATCHWORK["v15k"] = (PATCHWORK["v15"][0], {k: v for k, v in PATCHWORK["v15"][1].items() if k != "ARC_QSA_IDX_LOG_MB"},
                     PATCHWORK["v15"][2])
# (user 2026-10-17 night: "try to get KV cache for concurency 22 or maybe even more, lm head balancing"): v15k + the 96k
# head's kept rows split evenly over the stage-2 TP ranks (ARC_LM_HEAD_BALANCE, lm_head_fast_patch 579423b8: ~0.23 GiB
# off stage-2 TP0, the GPU that binds) at 22 / 24 sessions; the pin = 1.60M / 1.75M tokens at stage 2's 3,377 B/token
# (the 20-session peak 1.31M x 22/20 = 1.44M +11%; x 24/20 = 1.57M +11%)
for _n, _kv in ((22, 5_404_000_000), (24, 5_910_000_000)):
    PATCHWORK[f"v15b{_n}"] = (PATCHWORK["v15"][0], dict(PATCHWORK["v15k"][1], ARC_LM_HEAD_BALANCE="1"),
                              {"kv": "nvfp4", "conc": _n, "mbt": 2560,
                               "flags": ["--prefix-match-unit", "128", "--kv-cache-memory", str(_kv)]})
# (user 2026-10-18: "run our v16 config, to check for kv pressure") THE v16 KERNEL'S SERVER: v15b22 (22 sessions, the
# 1.60M pin, the balanced 96k head, INT K5/V6 + MTP K7/V4, L4 tables, pmu 128, mbt 2560) WITHOUT the indexer cap (every
# eval-120 run with VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32 lost ~5 points; the no-cap twins scored at v12). Run with
# HARNESS=arcagi_843554f3 (v12), TASKS=all2 and a long WINDOW_S: the KV peak of a long run (v15k: 1.42M at 20 sessions
# after 4 h; 22 x 71k = 1.56M of 1.60M projected) and the memory peaks against the L4 cap.
PATCHWORK["v16"] = (PATCHWORK["v15b22"][0],
                    {k: v for k, v in PATCHWORK["v15b22"][1].items() if k != "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB"},
                    PATCHWORK["v15b22"][2])

# THE v17 SERVER (v16 + prune96, 24 sessions, the 6.245e9 pin, the speed package: Marlin projections via
# VLLM_DISABLED_KERNELS, dense W8A16, BF16-grid scales): the base of the v19 arms below.
_V17_MARLIN = ("FlashInferFP8ScaledMMLinearKernel,CutlassFP8ScaledMMLinearKernel,B12xTensorFP8ScaledMMLinearKernel,"
               "PerTensorTorchFP8ScaledMMLinearKernel,ChannelWiseTorchFP8ScaledMMLinearKernel")   # = the v17 kernel's
_V17_ENV = dict(PATCHWORK["v16"][1], ARC_EXPERT_PRUNE=os.path.join(PATCHES, "prune96.json"),
                VLLM_DISABLED_KERNELS=_V17_MARLIN, ARC_ONLINE_FP8_DENSE="1", ARC_FP8_SCALE_BF16="1")
_V17_OPT = {"kv": "nvfp4", "conc": 24, "mbt": 2560,
            "flags": ["--prefix-match-unit", "128", "--kv-cache-memory", "6245000000"]}
# (user 2026-10-21: "prepare also those patches, we need l4 topology run on migs, we can for sure increase session to 26
# with those changes, maybe even 28") THE v19 SERVER = v17's + the MTP overlay (384 of 512 MTP experts, NVFP4; the
# launcher's OVERLAY= -> MODEL-v19, loaded through index_filter_patch), the FP8 draft-vocab head, and prune96 in
# prune_balance.py's load-balanced EP order -- at 24 sessions on v17's pin and at 26 / 28 with the pool grown to v18's
# ~77k tokens per session (1.85M / 24 at stage 2's 3,377 B/token): 2.00M = 6.76e9 B, 2.16M = 7.30e9 B. Run with the
# Kaggle patch set + online_fp8_dense_patch + fp8_scale_bf16_patch + index_filter_patch, TASKS=hard, v18's harness.
_V19_ENV = dict(_V17_ENV, ARC_EXPERT_PRUNE=os.path.join(M, "arcagi/results/prune/prune96_bal.json"),
                ARC_INDEX_FILTER="1", ARC_DRAFT_HEAD_FP8="1")
for _n, _kv in ((24, 6_245_000_000), (26, 6_760_000_000), (28, 7_300_000_000)):
    PATCHWORK[f"v19p{_n}"] = (PATCHWORK["v16"][0], _V19_ENV,
                              dict(_V17_OPT, conc=_n, model_suffix="-v19",
                                   flags=["--prefix-match-unit", "128", "--kv-cache-memory", str(_kv)]))
# (1918408: v19p28k died at 80.5 min, stage 1 TP0, 674 MiB under the cap, a 270 MiB indexer prefill temp; KV peak 89.2%
# = 1.79M tokens, 0 preemptions -> user: "if it had a little smaller pool, we would still not prefill and probably not
# crush") 28 sessions on smaller pins: v19p28m 6.40e9 = 1.90M (67.7k / session, ~94% at that peak, ~+340 MiB on stage 1)
# and v19p28q 6.245e9 = v17's 1.85M (66k / session, ~97%, ~+490 MiB)
for _arm, _kv in (("v19p28m", 6_400_000_000), ("v19p28q", 6_245_000_000)):
    PATCHWORK[_arm] = (PATCHWORK["v16"][0], _V19_ENV,
                       dict(PATCHWORK["v19p28"][2], flags=["--prefix-match-unit", "128", "--kv-cache-memory", str(_kv)]))
# (user 2026-10-22: "you can prepare the kaggle code, also include the torch.cuda.empty_cache()", "also ensure we are
# using correct kernels everywhere") THE v20 SERVER = v19p28m's (28 sessions, 1.90M pool) on the NVIDIA 512-expert
# checkpoint (the launcher's SRC_MODEL, OVERLAY = the MTP overlay with its index / configs rebuilt for that checkpoint,
# the v20 kernel's overlay_files) pruned at load to 336 (prune176_bal.json), INT8 projections (+online_wq_patch), the
# indexer logits split at 128 MB, torch.cuda.empty_cache() after warm-up (+empty_cache_patch), KERNEL_REPORT lines
# (+kernel_report_patch). CRASH_CACHE=<new dir> boots it cold (empty compile / autotune caches), as Kaggle does.
_V20_ENV = dict(_V19_ENV, ARC_EXPERT_PRUNE=os.path.join(M, "arcagi/kaggle/flashnext_patches/prune176_bal.json"),
                ARC_WQ="int8", VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128", ARC_EMPTY_CACHE_AFTER_WARMUP="1",
                ARC_KERNEL_REPORT="1", ARC_LM_HEAD_FP8="int8",   # (the INT8 head since 90459219; 1920339 ran BF16)
                ARC_DRAFT_HEAD_SPLIT="1")   # (the split draft head since the v20 kernel after 1920372; earlier v20* runs: off)
# (user 2026-10-27: "we need to know max concurrency of our current setup with 64,128,192 prunned experts at leats
# approximetly") memory arms, 26/22, 28 sessions, all on ONE small pin (0.70M = 2.36e9 B, so 448 experts fit under the
# cap) with the PyTorch cap itself on (ARC_TORCH_MEM_CAP_GIB: 1925268 had only MEMCAP_GIB, which no v20-era arm reads,
# and reserved 23.2 GB): mc176 = THE v20 SERVER (prune176_bal; its 2.00M pin ran clean on the real L4 = the anchor);
# mv176 / mv64 / mv128 / mv192 = + the vision tower INT8 and dropped on stage 2 (+vision_tower_patch), on T1000's
# lowest-mass K per layer (which experts does not matter for memory: EP2 splits the kept ones evenly). Max pool at K ~
# 2.00M + min over ranks of (mc176's peak allocated - the arm's, + stage 2's 206 MiB more real-L4 slack) / 3,375 B.
_MEM_OPT = dict(PATCHWORK["v19p28m"][2], conc=28, flags=["--prefix-match-unit", "128", "--kv-cache-memory", "2360000000"])
_MEM_ENV = dict(_V20_ENV, ARC_TORCH_MEM_CAP_GIB=os.environ.get("MEMCAP_GIB", "21.15"), ARC_MEM_TRACE_S="30")
for _k in (176, 64, 128, 192):
    PATCHWORK[f"mv{_k}"] = (PATCHWORK["v16"][0], dict(
        _MEM_ENV, ARC_VISION_WQ="int8", ARC_VISION_DROP="1",
        ARC_EXPERT_PRUNE=_V20_ENV["ARC_EXPERT_PRUNE"] if _k == 176 else
        os.path.join(M, f"arcagi/results/prune/p512_count_train1000/allmass_u{_k}.prune.json")), _MEM_OPT)
# (user 2026-10-28: "for now, everything we can measure on eden, do it") THE v25 SERVER at the L4 cap: 28 sessions on the
# 2.00M pin, the loop's 176 (results/prune/iter176_s1_bal.json = prune176_iter64_bal.json), vision INT8 / stage-2 drop,
# the 128 MB indexer cap; 20-min windows. v25e = the control (run first and cold: the v25 LB run's own memory fit);
# v25e_s25 = layers 25/23 (stage 1 binds at 28 sessions on the real L4, ~+4% if it balances: its memory fit);
# v25e_mtp4 = MTP-4 (acceptance per draft position vs MTP-3; capture size 28 x 5); v25e_mpc = + vLLM's
# --enable-mamba-shared-prefix-checkpoint (prompt tokens computed per request / prefix hits vs the control).
_V25_ENV = dict(_MEM_ENV, ARC_VISION_WQ="int8", ARC_VISION_DROP="1",
                ARC_EXPERT_PRUNE=os.path.join(M, "arcagi/results/prune/iter176_s1_bal.json"))
_V25_OPT = dict(_MEM_OPT, flags=["--prefix-match-unit", "128", "--kv-cache-memory", "6760000000"])
PATCHWORK["v25e"] = (PATCHWORK["v16"][0], _V25_ENV, _V25_OPT)
PATCHWORK["v25e_s25"] = (PATCHWORK["v16"][0], dict(_V25_ENV, VLLM_PP_LAYER_PARTITION="25,23"), _V25_OPT)
# (2026-10-28 05:30: another user's 23-h jobs took every hopper-2 slice) the same per-call cache-hit measurement on 2
# H100s, TP2 x PP1 (prefix caching does not depend on the layout; memory here is not the L4's): the pin doubles to
# 13.5e9 B (all 12 attention layers on each GPU) so the pool stays ~2.0M and nothing is evicted. v25h_usage = the
# control, v25h_mall = --mamba-cache-mode all, v25h_mb1152 = --mamba-block-size 1152; all with the per-request details.
_V25H_OPT = dict(_V25_OPT, tp=2, pp=1, mem=0.92,
                 flags=["--prefix-match-unit", "128", "--kv-cache-memory", "13500000000", "--enable-prompt-tokens-details"])
_V25H_ENV = dict(_V25_ENV, ARC_TORCH_MEM_CAP_GIB=None, VLLM_PP_LAYER_PARTITION=None)   # (no L4 cap, one stage)
# (user: "make sure this is the next job that runs" -- 1 H100 is free under the account's cap now) the same on ONE H100:
# TP1 x PP1, ~50 GB of weights + a 19e9 B pin (~1.4M tokens at 4x the bytes per token) for 20 sessions
_V25H1_OPT = dict(_V25H_OPT, tp=1, conc=20,
                  flags=["--prefix-match-unit", "128", "--kv-cache-memory", "19000000000", "--enable-prompt-tokens-details"])
# v25h1_pin = the tail patch (two newest reply tails held, targets assigned 32 tokens ahead, no prompt-tail fallback)
# + reply_token_pin_patch (ARC_REPLY_PIN=1: the next prompt carries the model's own ids for its earlier replies --
# 1934072: 8 of 192 replies split a word differently than the tokenizer; a CPU replay of that dump: 192 of 192 exact).
# Run with +decode_tail_patch +reply_token_pin_patch and ARC_DUMP_TOKENS for the harness (the engine-side prompt ids).
PATCHWORK["v25h1_pin"] = (PATCHWORK["v16"][0], dict(_V25H_ENV, ARC_DECODE_TAIL_UNIT="128", ARC_DECODE_TAIL_DEBUG="1",
                                                    ARC_REPLY_PIN="1"), _V25H1_OPT)
# (user 2026-10-28: "yes, make sure it wont crush when 2 sessions of the same task are going") v25h1_jpin = v25h1_nodrop
# + junction_pin_patch (ARC_JUNCTION_PIN=1: first calls resume at the shared system prompt's end, post-trim prompts at
# the task message's end) with the harness's never-yield gate (--gate-quantum -1) and a 20k trim limit (trims inside
# the 20-min window); v25h1_jpinx = cache_hit_check --cross-exact (B resuming at A's pin vs B from scratch)
_JPIN_ENV = dict(PATCHWORK["v25h1_pin"][1], ARC_JUNCTION_PIN="1")
PATCHWORK["v25h1_jpin"] = (PATCHWORK["v16"][0], _JPIN_ENV, dict(_V25H1_OPT, spec={"disable_eagle_block_drop": True}))
PATCHWORK["v25h1_jpinx"] = (PATCHWORK["v16"][0], _JPIN_ENV,
                            dict(_V25H1_OPT, spec={"disable_eagle_block_drop": True}, crossx=True, check_only=True))
# (user 2026-10-28 "yes" to the boundary check) v25h1_bndx = v25h1_jpin's server (the shipped caching config) +
# decode_ckpt_probe --boundary: hits ON the GDN checkpoint decode writes at a 2,304 block boundary (kept only when a
# step ends exactly there) vs cold / cold2. vLLM PR #58863's boundary-column bug sits in the KDA postprocess kernel,
# which our GDN path skips; this tests the GDN commit's own boundary write.
PATCHWORK["v25h1_bndx"] = (PATCHWORK["v16"][0], dict(_JPIN_ENV, VLLM_SERVER_DEV_MODE="1"),
                           dict(_V25H1_OPT, spec={"disable_eagle_block_drop": True}, dcprobe=True, dcprobe_boundary=True,
                                dcprobe_n=64, dcprobe_gen=2600, check_only=True))
# v25h1_mtpw0 = v25h1_jpin's server on a fixed replay, REPLAY=results/serving_probe/records_eval240 (216 eval requests,
# contexts p50 ~32k): its acceptance and replay tok/s, then stop (no harness window). The control of the arms below (the
# 2026-10-28 MTP-window arms it was first the control of: git tag archive/v27-dev)
_MTPW_OPT = dict(_V25H1_OPT, spec={"disable_eagle_block_drop": True}, stop_after_replay=True)
PATCHWORK["v25h1_mtpw0"] = (PATCHWORK["v16"][0], dict(_JPIN_ENV), _MTPW_OPT)
# (user 2026-10-28: "do 2 and 3" -- arcagi3 a4af5cd's answer-neutral patches, registry group arc3x) x_ctl / x_arc3x =
# teacher-forced top-20 logprobs (kv_probe run --top 20; then kv_probe.py kl x_ctl x_arc3x) on 60 records_eval240
# requests, no MTP / prefix caching (as the probe needs), MEM_TRACE for the peak-allocated difference (run with
# +l4cap); v25h1_arc3x = the serving config (v25h1_jpin + arc3x) on mtpw0's replay: boot, acceptance, replay tok/s
_ARC3X = ",mrope-headroom,qsa-shared-topk,pr-62841,router-topk-triton,router-topk-any"
_XOPT = dict(_V25H1_OPT, flags=["NO_MTP", "--no-enable-prefix-caching", "--kv-cache-memory", "19000000000"],
             kvprobe=True, kvprobe_top=20, check_only=True)
# (no MTP: VLLM_ARC3_GDN_RECOVERSSM unset, as kvq_ctl -- 1934531's x arms died at config validation, "requires
# speculative decoding")
PATCHWORK["x_ctl"] = (PATCHWORK["v16"][0], dict(_V25H_ENV, ARC_MEM_TRACE_S="30", VLLM_ARC3_GDN_RECOVERSSM=None), _XOPT)
PATCHWORK["x_arc3x"] = (PATCHWORK["v16"][0] + _ARC3X, dict(_V25H_ENV, ARC_MEM_TRACE_S="30", VLLM_ARC3_GDN_RECOVERSSM=None),
                        _XOPT)
PATCHWORK["v25h1_arc3x"] = (PATCHWORK["v16"][0] + _ARC3X, dict(_JPIN_ENV, ARC_MEM_TRACE_S="30"), _MTPW_OPT)
# (2026-10-29, the floor on Helios) x_ctl2 = x_ctl again in the same job: control vs control on one machine
PATCHWORK["x_ctl2"] = PATCHWORK["x_ctl"]
# (user 2026-10-29: "there are 2 free h100s can we use them") the real INT8 all-reduce inside the server, TP2 x PP1 on 2
# H100s (it only acts between TP ranks; its kernels passed the GPU check 1934717): x2_ctl / x2_ari8 = x_ctl's
# teacher-forced top-20 logprobs at TP2 without / with ARC_AR_INT8_MIN_BYTES=8388609 (then kv_probe.py kl x2_ctl x2_ari8;
# the eval runs' fake-quant measured KL +0.3%); v25h2_ari8 = the serving config + ari8 on mtpw0's replay: boot,
# acceptance, how often the INT8 path fires (its log line). Run with +cache +l4cap +ar_int8_large_patch
_ARI8 = {"ARC_AR_INT8_MIN_BYTES": "8388609"}
PATCHWORK["x2_ctl"] = (PATCHWORK["v16"][0], PATCHWORK["x_ctl"][1], dict(_XOPT, tp=2))
PATCHWORK["x2_ari8"] = (PATCHWORK["v16"][0], dict(PATCHWORK["x_ctl"][1], **_ARI8), dict(_XOPT, tp=2))
PATCHWORK["v25h2_ari8"] = (PATCHWORK["v16"][0], dict(_JPIN_ENV, ARC_MEM_TRACE_S="30", **_ARI8), dict(_MTPW_OPT, tp=2))
# (user 2026-10-29: "runs with everything + T1 and T2" -> "first correctness checks") dc2_tails = the v26 caching
# config (reply pin off, system pin only) at TP1 x PP2 25/23 on 2 H100s + decode_ckpt_probe --tails: replies whose LAST
# decode steps reach a 128 boundary T (T2: a non-last stage writes that tail after the request is gone) and a one-token
# drift halfway into the reply (T1: does the resume land at the prompt tail). Run once with the v26 patch files
# (PATCH_DIR = a frozen copy) and once with the fixed decode_tail / junction_pin (be8ebf4b): the A/B is the check.
PATCHWORK["dc2_tails"] = (PATCHWORK["v16"][0],
                          dict(_JPIN_ENV, ARC_REPLY_PIN="0", VLLM_SERVER_DEV_MODE="1", VLLM_PP_LAYER_PARTITION="25,23"),
                          dict(_V25H1_OPT, pp=2, spec={"disable_eagle_block_drop": True}, dcprobe=True, dcprobe_tails=True,
                               dcprobe_n=16, dcprobe_gen=1200, check_only=True))
# (user 2026-10-29: "ensure that they run only when we know our whole stack is correct" -- the reply-pin eval A/B
# waits on these) dc2_jpinx = the same server + cache_hit_check --cross-exact (task B's first call resuming at task A's
# system-prompt junction pin vs B from scratch: the pin's attention-chain change in be8ebf4b); dct2_tails = dc2_tails
# at TP2 x PP1, the eval runs' own layout
PATCHWORK["dc2_jpinx"] = (PATCHWORK["v16"][0], PATCHWORK["dc2_tails"][1],
                          dict(_V25H1_OPT, pp=2, spec={"disable_eagle_block_drop": True}, crossx=True, check_only=True))
PATCHWORK["dct2_tails"] = (PATCHWORK["v16"][0], dict(PATCHWORK["dc2_tails"][1], VLLM_PP_LAYER_PARTITION=None),
                           dict(PATCHWORK["dc2_tails"][2], tp=2, pp=1))
# (user 2026-10-28: "do that" -- before the Kaggle probe) v25h2pp_full = v25h1_jpin at TP1 x PP2 on 2 H100s: the
# caching patches' pipeline-parallel paths (RecoverSSM's deferred slot commit, pp_align_snapshot's deferred postprocess
# with the tail copy, junction-pin copies per stage) under the same harness load
PATCHWORK["v25h2pp_full"] = (PATCHWORK["v16"][0], _JPIN_ENV,
                             dict(_V25H1_OPT, pp=2, spec={"disable_eagle_block_drop": True}))
# v25h1_tailx = its exactness check, no harness: decode_ckpt_probe (reset, P -> 1,200 greedy tokens G, then P + G warm
# = a hit at a reply-tail checkpoint, vs cold and cold2 = the run-to-run floor; KL of the top-20 up to divergence)
PATCHWORK["v25h1_tailx"] = (PATCHWORK["v16"][0], dict(_V25H_ENV, ARC_DECODE_TAIL_UNIT="128", VLLM_SERVER_DEV_MODE="1"),
                            dict(_V25H1_OPT, dcprobe=True, check_only=True))
PATCHWORK["v25e_s25_ari8"] = (PATCHWORK["v16"][0], dict(_V25_ENV, ARC_AR_INT8_MIN_BYTES="8388609",
                                                         VLLM_PP_LAYER_PARTITION="25,23"), _V25_OPT)
# (user 2026-10-31: "check branch l4-tests-1031, it has example of mask on our data, we need to know it loads on kaggle"
# -> "yes, test what you need, we can move one layer or sth") THE v28 SERVER at the L4 cap: v25e + the cache fix
# (reply-tail GDN checkpoints, the system prompt's junction pin, the reply pin off) + arc3x + the INT8 prefill
# all-reduce, 25/23, 32 sessions on the 7.268e9 pin (2.154M), prune176_iter64_bal. v28e = the control; v28e_s3eq = a
# different count per layer (l4-tests-1031 7ed99249 prune_t9216_s3eq.json from our router stats: 9216 dropped, 224-416
# kept, EP order by prune_balance.py M=64 -> results/prune/prune_t9216_s3eq_bal.json; ~401 MiB more per stage-1 GPU than
# v28, ~1,413 less on stage 2); v28e_s3eq24 = the same at 24/24 (layer 24, a GDN layer, moves to stage 2). Run with
# PATCH_PROFILE=kaggle +l4cap (expert_prune_patch per layer since 0793ced5), OVERLAY / SRC_MODEL, the v28 harness
# (a13b640d), TASKS=hard.
# (user 2026-10-31: "also we are turning the retokenization pin on, it doesnt cost anything": ARC_REPLY_PIN=1 in all
# three -- the next kernel's setting; v28 shipped it off. Its store is host memory in the API server, no GPU memory.)
_V28_ENV = dict(_V25_ENV, ARC_DECODE_TAIL_UNIT="128", ARC_JUNCTION_PIN="1", ARC_JUNCTION_PIN_TASK="0", ARC_REPLY_PIN="1",
                ARC_AR_INT8_MIN_BYTES="8388609", VLLM_PP_LAYER_PARTITION="25,23",
                ARC_EXPERT_PRUNE=os.path.join(PATCHES, "prune176_iter64_bal.json"))
_V28_OPT = dict(_V25_OPT, conc=32, spec={"disable_eagle_block_drop": True},
                flags=["--prefix-match-unit", "128", "--kv-cache-memory", "7268000000"])
_S3EQ = os.path.join(M, "arcagi/results/prune/prune_t9216_s3eq_bal.json")
PATCHWORK["v28e"] = (PATCHWORK["v16"][0] + _ARC3X, _V28_ENV, _V28_OPT)
PATCHWORK["v28e_s3eq"] = (PATCHWORK["v16"][0] + _ARC3X, dict(_V28_ENV, ARC_EXPERT_PRUNE=_S3EQ), _V28_OPT)
PATCHWORK["v28e_s3eq24"] = (PATCHWORK["v16"][0] + _ARC3X,
                            dict(_V28_ENV, ARC_EXPERT_PRUNE=_S3EQ, VLLM_PP_LAYER_PARTITION="24,24"), _V28_OPT)
# (user 2026-11-01: "can you do some more research on this, maybe we can free up some more, there are free migs") the
# KV plan per worker, boot only: v29kv = THE v29 SERVER (prune_t9216_s3eq_qc_bal, 24/24, the 8.04e9 pin, the reply pin
# on, 32 sessions) at the L4 cap; v29kv_tp1 = the same model on one slice (TP1, no cap, a 12e9 pin) for the TP1 groups.
# Run with +kv_layout_dump_patch (ARC_KV_LAYOUT_DUMP = OUT/kv_layout_<arm>.json).
_V29_ENV = dict(_V28_ENV, ARC_EXPERT_PRUNE=os.path.join(PATCHES, "prune_t9216_s3eq_qc_bal.json"),
                VLLM_PP_LAYER_PARTITION="24,24")
_V29_OPT = dict(_V28_OPT, flags=["--prefix-match-unit", "128", "--kv-cache-memory", "8040000000"])
PATCHWORK["v29kv"] = (PATCHWORK["v16"][0] + _ARC3X,
                      dict(_V29_ENV, ARC_KV_LAYOUT_DUMP=os.path.join(OUT, "kv_layout_v29kv.json")),
                      dict(_V29_OPT, check_only=True))
PATCHWORK["v29kv_tp1"] = (PATCHWORK["v16"][0] + _ARC3X,
                          dict(_V29_ENV, ARC_KV_LAYOUT_DUMP=os.path.join(OUT, "kv_layout_v29kv_tp1.json"),
                               ARC_TORCH_MEM_CAP_GIB=None, VLLM_PP_LAYER_PARTITION=None),
                          dict(_V29_OPT, tp=1, pp=1, mem=0.92, check_only=True,
                               flags=["--prefix-match-unit", "128", "--kv-cache-memory", "12000000000"]))
# (user 2026-11-01: "do that, we have lots of time") ple_pack_patch A/B on the v29 server at the L4 cap, run with
# +ple_pack_patch +kv_layout_dump_patch +l4cap (the patch is applied in every arm, ARC_PLE_PACK switches it):
# exact_off / exact_on = seeded prompts twice + a 16-request burst, texts compared token for token (run_exact);
# v29pk / v29w = 20-min harness windows with / without it (the KV plan dumped; memory, KV usage, hits, acceptance);
# dcx_off / dcx_on = decode_ckpt_probe --tails (a hit on a reply-tail GDN / PLE checkpoint vs cold and cold2)
_PK = {"ARC_PLE_PACK": "1"}
PATCHWORK["exact_off"] = (PATCHWORK["v16"][0] + _ARC3X, _V29_ENV, _V29_OPT)
PATCHWORK["exact_on"] = (PATCHWORK["v16"][0] + _ARC3X, dict(_V29_ENV, **_PK), _V29_OPT)
PATCHWORK["v29pk"] = (PATCHWORK["v16"][0] + _ARC3X,
                      dict(_V29_ENV, ARC_KV_LAYOUT_DUMP=os.path.join(OUT, "kv_layout_v29pk.json"), **_PK), _V29_OPT)
PATCHWORK["v29w"] = (PATCHWORK["v16"][0] + _ARC3X, _V29_ENV, _V29_OPT)
# (the probe reads where a hit resumed from usage.prompt_tokens_details.cached_tokens: without
# --enable-prompt-tokens-details every T1 drift row reads as cached 0 -- 1936206's "16 of 16 below the prompt tail")
_DCX_OPT = dict(_V29_OPT, dcprobe=True, dcprobe_tails=True, dcprobe_n=16, dcprobe_gen=1200, check_only=True,
                flags=_V29_OPT["flags"] + ["--enable-prompt-tokens-details"])
PATCHWORK["dcx_off"] = (PATCHWORK["v16"][0] + _ARC3X, dict(_V29_ENV, VLLM_SERVER_DEV_MODE="1"), _DCX_OPT)
PATCHWORK["dcx_on"] = (PATCHWORK["v16"][0] + _ARC3X, dict(_V29_ENV, VLLM_SERVER_DEV_MODE="1", **_PK), _DCX_OPT)
for _arm, (_ids, _env, _opt) in PATCHWORK.items():   # (opt tp / pp / mem: another layout, e.g. full H200s)
    ARM_DEFS[_arm] = (dict(V12, **_env), list(_opt.get("flags", [])), _opt.get("tp", 2), _opt.get("pp", 2),
                      _opt.get("mem", "l4"))
REPLAY = os.environ.get("REPLAY", "")
# 2026-10-16 v14 test: WATCHDOG=<kernel.py> -- restart decisions by that submission kernel's Watchdog class (its
# rules, period and restart cap) instead of ending the arm on a crash, the restart = this driver's stop + serve;
# KILL_AT_S = arcagi3's crash test: that far into the window, every process of the server's group but the API
# server is killed (the engine dies, the API server stays: nr16's state). Run with the v14 harness (HARNESS), whose
# client waits out the outage: sessions must continue, none may end task_error.
WATCHDOG = os.environ.get("WATCHDOG", "")
KILL_AT_S = float(os.environ.get("KILL_AT_S", 0))


def _load_kernel(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("submission_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.PORT = PORT          # (its probes read the kernel's port)
    return mod


def arm_opt(name):
    return PATCHWORK.get(name, ("", {}, {}))[2]


def arm_conc(name):
    return int(arm_opt(name).get("conc", CONC))


def arm_priv(name):
    """The arm's runtime: PRIV itself, or a copy of it with the arm's arcagi3 patches (b12x-shared-workspace kept --
    our base runtime has it and --only reverts what it is not given)."""
    ids = PATCHWORK.get(name, ("",))[0]
    if not ids:
        return PRIV
    dst = f"{PRIV}-{name}"
    if not os.path.exists(dst):
        shutil.copytree(PRIV, dst, symlinks=True)
        r = subprocess.run(["python3", os.path.join(PATCHES, "arc3_apply.py"), dst, "--only",
                            "b12x-shared-workspace," + ids], capture_output=True, text=True)
        log(f"[{name}] arc3 patches: " + "; ".join(x for x in r.stdout.splitlines() if "already reverted" not in x))
        if r.returncode != 0:
            raise RuntimeError(f"arc3_apply failed: {r.stdout[-500:]} {r.stderr[-500:]}")
        # +qsa_tables_patch on PRIV: again on the copy, after arc3_apply (its INT edit needs qsa-kv-int)
        if "# QSA_TABLES" in open(os.path.join(PRIV, "vllm/models/qwen4_exp/nvidia/ops/qsa.py")).read():
            r = subprocess.run(["python3", os.path.join(PATCHES, "qsa_tables_patch.py"), dst], capture_output=True,
                               text=True)
            log(f"[{name}] qsa_tables_patch: {(r.stdout + r.stderr).strip()[-200:]}")
            if r.returncode != 0:
                raise RuntimeError(f"qsa_tables_patch failed: {r.stdout[-500:]} {r.stderr[-500:]}")
    return dst


# arm -> extra kaggle_session_run.py flags (the share schedule otherwise)
RUNNER_ARGS = {"v12": ["--schedule", "gate", "--gate-quantum", "0"],
               "v15k": ["--schedule", "gate", "--gate-quantum", "0"],   # (= the v15 kernel's runner command)
               "v16": ["--schedule", "gate", "--gate-quantum", "0"],
}
RUNNER_ARGS.update({a: RUNNER_ARGS["v12"] for a in PATCHWORK})
# (the junction-pin probe: no slot hand-off at trims, and trims inside a 20-min window)
RUNNER_ARGS["v25h1_jpin"] = ["--schedule", "gate", "--gate-quantum", "-1", "--context-tokens", "20000"]
RUNNER_ARGS["v25h2pp_full"] = RUNNER_ARGS["v25h1_jpin"]
for _arm in ("v28e", "v28e_s3eq", "v28e_s3eq24", "v29pk", "v29w"):   # (= the v28 / v29 kernel's runner flags)
    RUNNER_ARGS[_arm] = ["--schedule", "gate", "--gate-quantum", "-1", "--tail-repeats"]


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def mig_total_mib():
    """The slice's memory as CUDA sees it (nvidia-smi's memory.total is the whole H200's, 143,771 MiB)."""
    out = subprocess.run([PYEXE, "-s", "-c", "import torch; print(torch.cuda.mem_get_info()[1] >> 20)"],
                         capture_output=True, text=True, env=server_env({})).stdout.split()
    return int(out[-1]) if out and out[-1].isdigit() else 0


def server_env(changes, priv=None):
    libs = [f"{CUDA}/targets/x86_64-linux/lib", f"{CUDA}/lib64", f"{SITE}/torch/lib"]
    libs += [os.path.join(SITE, "nvidia", d, "lib") for d in sorted(os.listdir(os.path.join(SITE, "nvidia")))]
    cache = os.environ.get("CRASH_CACHE") or os.path.join(M, "cache/crash-repro")   # (not /tmp: hopper-2's root fs
    # was full on 2026-10-13; CRASH_CACHE=<new dir>: a cold boot -- no compile / autotune caches, as on Kaggle)
    if len(f"{cache}/tmp/") + 36 > 107:   # (vLLM's ZMQ IPC sockets live in TMPDIR = <cache>/tmp/<uuid>; 1919664 died on it)
        sys.exit(f"crash repro: CRASH_CACHE {cache} too long -- {cache}/tmp/<uuid> must fit a 107-char unix socket path")
    env = dict(os.environ,
               CUDA_DEVICE_ORDER="PCI_BUS_ID", VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", TORCH_CUDA_ARCH_LIST="9.0",
               VLLM_ENABLE_CUDA_COMPATIBILITY="0", VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="4",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False", VLLM_GDN_DECODE_KERNEL="triton",
               VLLM_ARC3_SM120_GEMM="0", ARC_ONLINE_FP8="1", NCCL_NVLS_ENABLE="0", NCCL_IB_DISABLE="1",
               VLLM_PP_LAYER_PARTITION="26,22", VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS="1",
               XDG_CACHE_HOME=cache, VLLM_CACHE_ROOT=f"{cache}/vllm", TRITON_CACHE_DIR=f"{cache}/triton",
               FLASHINFER_WORKSPACE_BASE=f"{cache}/flashinfer", TMPDIR=f"{cache}/tmp", HF_HOME=f"{cache}/hf",
               PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1",
               PYTHONPATH=f"{priv or PRIV}:{SITE}/nvidia_cutlass_dsl/dsl_packages:{SITE}",
               PATH=f"{CUDA}/bin:{RT}/usr/local/bin:{os.environ['PATH']}", CUDA_HOME=CUDA,
               CUDACXX=f"{CUDA}/bin/nvcc",
               LD_LIBRARY_PATH=":".join(libs + ["/usr/local/nvidia/lib64", os.environ.get("LD_LIBRARY_PATH", "")]))
    for k in ("VLLM_ARC3_GDN_RECOVERSSM", "ARC_EXPERT_PRUNE", "VLLM_QWEN4_EXP_DRAFT_VOCAB", "ARC_EXPERT_MASK"):
        env.pop(k, None)
    os.makedirs(f"{cache}/tmp", exist_ok=True)
    for k, v in changes.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return env


def serve(name, changes, extra, tp, pp, mem):
    mtp = "NO_MTP" not in extra
    no_async = "NO_ASYNC" in extra
    no_ep = "NO_EP" in extra
    extra = [a for a in extra if a not in ("NO_MTP", "NO_ASYNC", "NO_EP")]
    conc, opt = arm_conc(name), arm_opt(name)
    model = MODEL + opt.get("model_suffix", "")   # (v19: the launcher's MODEL-v19 = MODEL + the MTP overlay, OVERLAY=)
    env = server_env(changes, arm_priv(name))
    if not mtp:
        env["VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS"] = "0"
        env.pop("VLLM_PP_LAYER_PARTITION", None)
    util = round(L4_MIB / (mig_total_mib() or 71 * 1024), 4) if mem == "l4" else mem
    k = opt.get("spec", {}).get("num_speculative_tokens", 3) if mtp else 0   # (the graph capture size follows it)
    cmd = [PYEXE, "-s", "-m", "vllm.entrypoints.cli.main", "serve", model, "--served-model-name",
           "flashnext", "--host", "127.0.0.1", "--port", str(PORT), "--load-format", "safetensors",
           "--dtype", "bfloat16", "--tensor-parallel-size", str(tp), "--pipeline-parallel-size", str(pp),
           "--distributed-executor-backend", "mp", "--gpu-memory-utilization", str(util),
           "--max-model-len", "139264", "--max-num-seqs", str(conc), "--enable-chunked-prefill",
           "--enable-prefix-caching", "--mm-processor-kwargs", json.dumps({"max_pixels": 1048576}),
           "--limit-mm-per-prompt", json.dumps({"image": 64, "video": 0}), "--kv-cache-dtype", opt.get("kv", "fp8_e4m3"),
           "--async-scheduling", "--no-enable-log-requests",
           "--chat-template", os.path.join(model, "chat_template.jinja"),
           "--enable-expert-parallel", "--moe-backend", "marlin", "--max-num-batched-tokens", str(opt.get("mbt", 2048)),
           "--max-cudagraph-capture-size", str(-(-conc * (1 + k) // 8) * 8), "--cpu-offload-params", "embed_tokens",
           "--mamba-ssm-cache-dtype", "bfloat16", "--prefix-cache-retention-interval", "0",
           "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3",
           "--generation-config", "vllm", "--engram-config", json.dumps({"cpu_offload": True}),
           "--attention-config", json.dumps({"indexer_kv_dtype": "fp8"}),
           "--default-chat-template-kwargs", json.dumps({"preserve_thinking": True, "reasoning_effort": "xhigh"})]
    if mtp:
        cmd += ["--speculative-config", json.dumps({"method": "mtp", "num_speculative_tokens": k,
                                                    "use_local_argmax_reduction": True, **opt.get("spec", {})})]
    if "--no-enable-prefix-caching" in extra:
        cmd.remove("--enable-prefix-caching")
    if no_async:
        cmd[cmd.index("--async-scheduling")] = "--no-async-scheduling"
    if no_ep:
        cmd.remove("--enable-expert-parallel")
    cmd += extra
    vlog = os.path.join(OUT, f"vllm_{name}.log")
    shown = {key: env[key] for key in sorted(env) if key.startswith(("VLLM_", "ARC_", "CUDA_LAUNCH", "CUDA_ENABLE", "CUDA_COREDUMP"))}
    log(f"[{name}] serve tp{tp} pp{pp} util {util} mtp {mtp} extra {extra}; env {shown}")
    proc = subprocess.Popen(cmd, stdout=open(vlog, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t = time.time()
    while time.time() - t < 3600:
        time.sleep(10)
        if proc.poll() is not None:
            log(f"[{name}] server EXITED during boot rc={proc.returncode}")
            return None, vlog
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
                if b"flashnext" in r.read():
                    pool = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", open(vlog, errors="replace").read())
                    log(f"[{name}] server up in {time.time() - t:.0f}s, pool {pool[:1]}")
                    return proc, vlog
        except Exception:  # noqa: BLE001
            pass
    log(f"[{name}] boot TIMEOUT")
    return proc, vlog


def _group_pids(pid):
    """Every live process in the process group led by pid, with its executable's basename."""
    pgid, out = os.getpgid(pid), []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.getpgid(int(d)) == pgid:
                    out.append((int(d), os.path.basename(os.readlink(f"/proc/{d}/exe"))))
            except OSError:
                continue
    return out


def _rss_gib(pid):
    """Resident memory of the process group led by pid (pinned host buffers count), GiB."""
    kb = 0
    for p, _ in _group_pids(pid):
        try:
            with open(f"/proc/{p}/status") as f:
                kb += next((int(ln.split()[1]) for ln in f if ln.startswith("VmRSS:")), 0)
        except OSError:
            continue
    return round(kb / 2 ** 20, 1)


def _kill_engine(pid):
    """arcagi3's crash test: everything in the server's process group but the API server itself."""
    n = 0
    for p, _ in _group_pids(pid):
        if p != pid:
            try:
                os.kill(p, signal.SIGKILL)
                n += 1
            except OSError:
                pass
    return n


def _compilers(pid):
    try:
        return sorted({exe for _, exe in _group_pids(pid) if exe in ("ninja", "nvcc", "cicc", "ptxas", "cc1plus")})
    except OSError:
        return []


def _dump_stacks(pid):
    """SIGUSR1 to the group's python processes only (their faulthandler prints all thread stacks): the JIT compilers in
    the same group terminate on SIGUSR1."""
    try:
        for p, exe in _group_pids(pid):
            if exe.startswith("python"):
                os.kill(p, signal.SIGUSR1)
    except OSError as e:
        log(f"SIGUSR1 failed: {e!r}")


def stop(proc):
    if proc is not None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
                proc.wait(timeout=60)
                break
            except Exception:  # noqa: BLE001
                continue
    time.sleep(5)
    subprocess.run(f"pkill -9 -u {os.environ['USER']} -f 'vllm.entrypoints.cli.main serve {MODEL}'", shell=True)
    time.sleep(10)


def mem_summary(text):
    """l4_memcap_patch's MEM_TRACE lines (ARC_MEM_TRACE_S) per rank: PyTorch's reserved memory when the server came up
    (the last trace before "Application startup complete") vs its peak afterwards, the peak allocated, the lowest free;
    plus the largest QSA indexer prefill temp logged (ARC_QSA_IDX_LOG_MB)."""
    pat = re.compile(r"MEM_TRACE rank=(\d+) reserved_mb=(\d+) max_reserved_mb=(\d+) allocated_mb=(\d+) "
                     r"max_allocated_mb=(\d+) free_mb=(\d+)")
    cut = text.find("Application startup complete")
    if cut < 0 or "MEM_TRACE" not in text:
        return None
    before, after = pat.findall(text[:cut]), pat.findall(text[cut:])
    out = {}
    for rank in sorted({m[0] for m in before + after}, key=int):
        b = [m for m in before if m[0] == rank]
        a = [m for m in after if m[0] == rank]
        if b and a:
            base, peak = int(b[-1][1]), max(int(m[1]) for m in a)
            out[f"rank{rank}"] = {"boot_reserved_mb": base, "peak_reserved_mb": peak, "growth_mb": peak - base,
                                  "peak_allocated_mb": max(int(m[3]) for m in a), "min_free_mb": min(int(m[5]) for m in a)}
    temps = [int(x) for x in re.findall(r"QSA_IDX_TEMP rows=\d+ width=\d+ chunk_mb=(\d+)", text[cut:])]
    out["idx_temps"] = len(temps)
    out["idx_max_chunk_mb"] = max(temps or [0])
    return out


def stats(text, conc=None):
    conc = conc or CONC
    pairs = re.findall(r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs", text)
    gen = [float(g) for g, r in pairs if int(r) >= 8]
    full = [float(g) for g, r in pairs if int(r) >= conc][3:]   # (all sessions running; the ramp's first 3 left out)
    run = [int(r) for r in re.findall(r"Running: (\d+) reqs", text)]
    acc = [float(a) for a in re.findall(r"Mean acceptance length: ([\d.]+)", text)]
    kv = [float(x) for x in re.findall(r"GPU KV cache usage: ([\d.]+)%", text)]
    waiting = [int(w) for w in re.findall(r"Waiting: (\d+) reqs", text)]
    hits = re.findall(r"Prefix cache hit rate: ([\d.]+)%", text)
    q = sorted(kv) or [0]
    return {"pool": (re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text) or ["?"])[0],
            "decode_med": sorted(gen)[len(gen) // 2] if gen else 0, "at16": f"{sum(r >= 16 for r in run)}/{len(run)}",
            "decode_mean_full": round(sum(full) / len(full), 1) if full else 0, "n_full": len(full),
            "accept": round(sum(acc) / max(1, len(acc)), 2), "kv_peak": max(kv or [0]),
            "kv_p50": q[len(q) // 2], "kv_p90": q[int(0.9 * (len(q) - 1))],
            "kv_by_10min": [max(kv[i:i + 60]) for i in range(0, len(kv), 60)],
            "waiting_intervals": f"{sum(w > 0 for w in waiting)}/{len(waiting)}", "waiting_max": max(waiting or [0]),
            "at_conc": f"{sum(r >= conc for r in run)}/{len(run)}", "prefix_hit_last": hits[-1] if hits else "?",
            "ok_200": text.count('" 200 OK'), "err_500": text.count('" 500 Internal'),
            "weights_gib": re.findall(r"Model loading took ([\d.]+) GiB", text)[:4],
            "topk": re.findall(r"TOPK_LOGITS (?:first sparse step.*|sparse=.*)", text)[-2:],
            "mem": mem_summary(text)}


def crash_context(text):
    lines = text.splitlines()
    i = next((k for k, ln in enumerate(lines) if CRASH.search(ln)), None)
    if i is None:
        return ""
    keep = [ln for ln in lines[max(0, i - 30): i + 400] if "loggers.py" not in ln and "metrics.py" not in ln
            and "POST /v1/chat" not in ln and "frame #" not in ln and "^^^^" not in ln]
    return "\n".join(ln[:300] for ln in keep[:220])


def force_long(name, vlog, proc, cfg):
    """2026-10-17 (the L4 OOM in the QSA indexer's prefill logits, Kaggle probe v2): after the replay's traffic has
    fragmented the allocator, send prompts of cfg["tokens"] tokens -- random text, no shared prefix, max_tokens 16 -- one
    at a time cfg["n"] times, then cfg["pair"] at once; after each, the log is checked for a crash. The indexer temp of a
    full prefill chunk at that context is rows x context / compress ratio x 4 bytes (~275-345 MB near 130k tokens).
    Returns what each send did + the QSA_IDX_TEMP lines (l4_memcap_patch with ARC_QSA_IDX_LOG_MB)."""
    import random
    import threading

    def post(body, timeout=1800):
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}{body.pop('_path')}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    rng = random.Random(7)
    words = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 9))) for _ in range(5000)]

    def prompt(n_tok, cpt):
        out, size, target = [f"Request {rng.getrandbits(64):016x}. Summarize these notes."], 0, int(n_tok * cpt)
        while size < target:
            w = rng.choice(words)
            out.append(w)
            size += len(w) + 1
        return " ".join(out)

    try:
        probe = prompt(4000, 4.0)
        cpt = len(probe) / max(1, post({"_path": "/tokenize", "model": "flashnext", "prompt": probe})["count"])
    except Exception as e:  # noqa: BLE001
        cpt = 3.0
        log(f"[{name}] force: tokenize failed {e!r}")
    start, sends, crash = os.path.getsize(vlog), [], None

    def one(tag):
        t = time.time()
        body = {"_path": "/v1/chat/completions", "model": "flashnext", "max_tokens": 16, "temperature": 0.6,
                "messages": [{"role": "user", "content": prompt(cfg["tokens"], cpt)}],
                "chat_template_kwargs": {"enable_thinking": False}}
        try:
            r = post(body)
            sends.append({"tag": tag, "ok": True, "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                          "s": round(time.time() - t, 1)})
        except Exception as e:  # noqa: BLE001
            sends.append({"tag": tag, "ok": False, "error": repr(e)[:200], "s": round(time.time() - t, 1)})

    def crashed():
        with open(vlog, errors="replace") as f:
            f.seek(start)
            seg = f.read()
        m = CRASH.search(seg)
        return (m.group(0) if m else None) or ("server exited" if proc.poll() is not None else None), seg

    for i in range(cfg.get("n", 3)):
        one(f"single{i}")
        crash, seg = crashed()
        if crash:
            break
    if not crash and cfg.get("pair", 2):
        ths = [threading.Thread(target=one, args=(f"pair{k}",)) for k in range(cfg.get("pair", 2))]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        crash, seg = crashed()
    temps = [dict(kv.split("=") for kv in ln.split("QSA_IDX_TEMP ", 1)[1].split()) for ln in seg.splitlines()
             if "QSA_IDX_TEMP " in ln]
    out = {"chars_per_token": round(cpt, 2), "sends": sends, "crash": crash, "idx_temps": len(temps)}
    if temps:
        out.update(max_chunk_mb=max(int(t["chunk_mb"]) for t in temps), min_free_mb=min(int(t["free_mb"]) for t in temps),
                   min_reserved_free_mb=min(int(t["reserved_free_mb"]) for t in temps))
    oom = [ln[:300] for ln in seg.splitlines() if "OutOfMemoryError" in ln][:2]
    if oom:
        out["oom"] = oom
    return out


def run_arm(name, challenges_path):
    changes, extra, tp, pp, mem = ARM_DEFS[name]
    conc = arm_conc(name)
    t_boot = time.time()
    try:
        proc, vlog = serve(name, changes, list(extra), tp, pp, mem)
    except RuntimeError as e:   # (the arm's arcagi3 patches did not apply)
        return {"arm": name, "result": "PATCH FAILED", "context": str(e)[:1500]}
    res = {"arm": name, "boot_s": round(time.time() - t_boot), "conc": conc}
    if arm_opt(name).get("check") and REPLAY and proc is not None and proc.poll() is None:
        cout = os.path.join(OUT, f"cache_check_{name}.json")
        cr = subprocess.run([os.path.join(M, "venvs/harness/bin/python"), os.path.join(M, "arcagi/scripts/cache_hit_check.py"),
                             "--url", f"http://127.0.0.1:{PORT}", "--requests", REPLAY, "--out", cout],
                            capture_output=True, text=True)
        try:
            res["cache_check"] = json.load(open(cout))["summary"]
        except Exception as e:  # noqa: BLE001
            res["cache_check"] = f"failed: {e!r} {cr.stderr[-300:]}"[:400]
        log(f"[{name}] cache check {res['cache_check']}")
    if arm_opt(name).get("pairs") and REPLAY and proc is not None and proc.poll() is None:
        pout = os.path.join(OUT, f"cache_pairs_{name}.json")
        pr = subprocess.run([os.path.join(M, "venvs/harness/bin/python"), os.path.join(M, "arcagi/scripts/cache_hit_check.py"),
                             "--url", f"http://127.0.0.1:{PORT}", "--requests", REPLAY, "--out", pout, "--pairs",
                             "--max-ctx", "60000"], capture_output=True, text=True)
        try:
            res["cache_pairs"] = json.load(open(pout))["summary"]
        except Exception as e:  # noqa: BLE001
            res["cache_pairs"] = f"failed: {e!r} {pr.stderr[-300:]}"[:400]
        log(f"[{name}] cache pairs {res['cache_pairs']}")
    if arm_opt(name).get("kvprobe") and REPLAY and proc is not None and proc.poll() is None:
        kout = os.path.join(OUT, f"kvprobe_{name}.jsonl")
        kr = subprocess.run([os.path.join(M, "venvs/harness/bin/python"), os.path.join(M, "arcagi/scripts/kv_probe.py"),
                             "run", "--url", f"http://127.0.0.1:{PORT}", "--requests", REPLAY, "--out", kout,
                             "--max", str(arm_opt(name).get("kvprobe_max", 60))]
                            + (["--top", str(arm_opt(name)["kvprobe_top"])] if arm_opt(name).get("kvprobe_top") else []),
                            capture_output=True, text=True)
        res["kvprobe"] = {"out": kout, "rc": kr.returncode, "tail": (kr.stdout + kr.stderr)[-400:]}
        log(f"[{name}] kv probe rc={kr.returncode} -> {kout}")
    if arm_opt(name).get("dcprobe") and proc is not None and proc.poll() is None:   # (needs VLLM_SERVER_DEV_MODE=1)
        dout = os.path.join(OUT, f"dcprobe_{name}")
        dr = subprocess.run([os.path.join(M, "venvs/harness/bin/python"), os.path.join(M, "arcagi/scripts/decode_ckpt_probe.py"),
                             "--base-urls", f"http://127.0.0.1:{PORT}", "--out", dout,
                             "--n", str(arm_opt(name).get("dcprobe_n", 24)),
                             "--gen", str(arm_opt(name).get("dcprobe_gen", 1200)), "--drift-max-prompt", "0"]
                            + (["--boundary"] if arm_opt(name).get("dcprobe_boundary") else [])
                            + (["--tails"] if arm_opt(name).get("dcprobe_tails") else []),
                            capture_output=True, text=True)
        res["dcprobe"] = [x for x in dr.stdout.splitlines() if not x.endswith(" done")][-20:]
        log(f"[{name}] decode ckpt probe rc={dr.returncode}: " + " | ".join(res["dcprobe"])[-2500:])
    if arm_opt(name).get("crossx") and proc is not None and proc.poll() is None:   # (junction pins: cross-request)
        xout = os.path.join(OUT, f"crossx_{name}.json")
        xr = subprocess.run([os.path.join(M, "venvs/harness/bin/python"), os.path.join(M, "arcagi/scripts/cache_hit_check.py"),
                             "--url", f"http://127.0.0.1:{PORT}", "--out", xout, "--cross-exact", "--max", "12",
                             "--max-ctx", "40000", "--requests",
                             REPLAY or os.path.join(M, "arcagi/results/serving_probe/records_eval240")],
                            capture_output=True, text=True)
        res["crossx"] = (xr.stdout + xr.stderr)[-1500:]
        log(f"[{name}] cross-request exactness rc={xr.returncode}: {(xr.stdout or xr.stderr)[-1500:]}")
    if arm_opt(name).get("check_only") and proc is not None and proc.poll() is None:
        res["result"] = "checks only"
        stop(proc)
        return res
    if REPLAY and proc is not None and proc.poll() is None:   # one fixed workload first (PATCHWORK)
        r0 = os.path.getsize(vlog)
        rout = os.path.join(OUT, f"replay_{name}.json")
        subprocess.run([os.path.join(M, "venvs/harness/bin/python"), os.path.join(M, "arcagi/scripts/replay_gen.py"),
                        "--url", f"http://127.0.0.1:{PORT}", "--requests", REPLAY, "--out", rout,
                        "--concurrency", str(conc), "--max-tokens", os.environ.get("REPLAY_MAXT", "1024")],
                       capture_output=True, text=True)
        try:
            rj = json.load(open(rout))
            with open(vlog, errors="replace") as f:
                f.seek(r0)
                seg = f.read()
            racc = [float(a) for a in re.findall(r"Mean acceptance length: ([\d.]+)", seg)]
            res["replay"] = {"gen_tok_s": rj["gen_tok_s"], "tokens": rj["completion_tokens"], "ok": rj["ok"],
                             "n": rj["requests"], "wall_s": rj["wall_s"],
                             "accept": round(sum(racc) / max(1, len(racc)), 3), "accept_n": len(racc)}
        except Exception as e:  # noqa: BLE001
            res["replay"] = f"failed: {e!r}"[:200]
        log(f"[{name}] replay {res['replay']}")
        if arm_opt(name).get("stop_after_replay") and proc.poll() is None:
            res["result"] = "replay only"
            stop(proc)
            return res
    if arm_opt(name).get("force") and proc is not None and proc.poll() is None:
        res["force"] = force_long(name, vlog, proc, arm_opt(name)["force"])
        log(f"[{name}] force {json.dumps(res['force'])[:1500]}")
        if res["force"].get("crash") or arm_opt(name).get("stop_after_force"):
            res["result"] = "CRASH (force)" if res["force"].get("crash") else "forced, survived"
            stop(proc)
            return res
    if proc is None or proc.poll() is not None:
        res["result"] = "BOOT FAILED"
        res["context"] = crash_context(open(vlog, errors="replace").read()) or \
            "\n".join(open(vlog, errors="replace").read().splitlines()[-40:])
        stop(proc)
        return res
    adir = os.path.join(OUT, f"arm_{name}")
    os.makedirs(adir, exist_ok=True)
    sub = os.path.join(adir, "submission.json")
    ch = json.load(open(challenges_path))
    json.dump({t: [{"attempt_1": p["input"], "attempt_2": p["input"]} for p in v["test"]] for t, v in ch.items()},
              open(sub, "w"))
    t0 = time.time()
    deadline = t0 + WINDOW_S
    cmd = [os.path.join(M, "venvs/harness/bin/python"), os.path.join(HARNESS, "kaggle/src_dataset/scripts/kaggle_session_run.py"),
           "--challenges", challenges_path, "--sub", sub, "--base-url", f"http://127.0.0.1:{PORT}/v1",
           "--model", "flashnext", "--deadline-ts", str(deadline), "--concurrency", str(conc),
           "--context-tokens", "64000", "--max-model-len", "139264"] + RUNNER_ARGS.get(name, [])
    log(f"[{name}] runner flags {cmd[cmd.index('--concurrency'):]}")
    crash_at = None
    t_status = time.time()
    start = os.path.getsize(vlog)                    # only what the log gains under load
    kmod = _load_kernel(WATCHDOG) if WATCHDOG else None
    wd = kmod.Watchdog(time.time()) if kmod else None
    t_wd, killed, restarts, down_s, crashes = time.time(), False, 0, 0.0, []
    with open(os.path.join(adir, "session_run.log"), "w") as lf:
        # (hopper-2's /tmp was full and Lustre takes no unix sockets: the runner hung before its first request)
        renv = dict(os.environ, TMPDIR=f"/dev/shm/{os.environ['USER']}-runner-{os.environ.get('SLURM_JOB_ID', '0')}")
        os.makedirs(renv["TMPDIR"], exist_ok=True)
        child = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, env=renv,
                                 cwd=os.path.join(HARNESS, "kaggle/src_dataset"))
        last_progress, dumped = time.time(), False
        while child.poll() is None and time.time() < deadline + 300:
            time.sleep(10)
            with open(vlog, errors="replace") as f:
                f.seek(start)
                gained = f.read()
            if PROGRESS.search(gained[-20000:]):
                last_progress = time.time()
            if not dumped and time.time() - last_progress > HANG_S and proc.poll() is None:
                dumped = True
                log(f"[{name}] HANG: no progress for {HANG_S}s -- SIGUSR1 to the server's python processes "
                    f"(stacks -> log); compilers running: {', '.join(_compilers(proc.pid)) or 'none'}")
                _dump_stacks(proc.pid)
            if KILL_AT_S and not killed and time.time() - t0 > KILL_AT_S:
                killed = True
                log(f"[{name}] CRASH TEST: killed {_kill_engine(proc.pid)} engine processes "
                    f"{(time.time() - t0) / 60:.1f} min into the window")
            if wd is not None:
                if CRASH.search(gained) and (not crashes or crashes[-1][1] != restarts):
                    crashes.append((round((time.time() - t0) / 60, 1), restarts))
                    log(f"[{name}] crash in the log after {(time.time() - t0) / 60:.1f} min (watchdog decides)")
                if time.time() - t_wd >= kmod.WATCHDOG_PERIOD_S:
                    t_wd = time.time()
                    rc = proc.poll()
                    ok, met = kmod.server_probe() if rc is None else (False, None)
                    reason = wd.check(time.time(), rc, ok, met)
                    if reason and restarts < kmod.WATCHDOG_MAX_RESTARTS and deadline - time.time() > 600:
                        tr = time.time()
                        log(f"[{name}] WATCHDOG: vLLM {reason} -- restarting")
                        stop(proc)
                        os.replace(vlog, vlog.replace(".log", f".crash{restarts + 1}.log"))
                        proc, vlog = serve(name, changes, list(extra), tp, pp, mem)
                        restarts, down_s = restarts + 1, down_s + time.time() - tr
                        up = proc is not None and proc.poll() is None
                        log(f"[{name}] WATCHDOG: vLLM {'back' if up else 'NOT back'} after {time.time() - tr:.0f}s")
                        if not up:
                            crash_at = time.time() - t0
                            break
                        start, last_progress = 0, time.time()
                        wd.reset(time.time())
                    elif reason:
                        log(f"[{name}] WATCHDOG: vLLM {reason} -- not restarting ({restarts} restarts)")
                        crash_at = time.time() - t0
                        break
            elif CRASH.search(gained) or proc.poll() is not None:
                crash_at = time.time() - t0
                log(f"[{name}] CRASH after {crash_at / 60:.1f} min of load")
                break
            if time.time() - t_status >= 60:   # the live timeline: server state + the runner's finished tasks
                t_status = time.time()
                last = re.findall(r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: "
                                  r"(\d+) reqs, GPU KV cache usage: ([\d.]+)%", gained[-5000:])
                ends = re.findall(r"end=(\w+)", open(os.path.join(adir, "session_run.log"), errors="replace").read())
                try:
                    met = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=5).read().decode()
                    pre = sum(float(v) for v in re.findall(r"^vllm:num_preemptions_total(?:\{[^}]*\})? ([\d.e+]+)$",
                                                           met, re.M))
                except Exception:  # noqa: BLE001
                    pre = "?"
                g, r, w, kv = last[-1] if last else ("?", "?", "?", "?")
                try:
                    rss = f"RSS server {_rss_gib(proc.pid)} / runner+sandboxes {_rss_gib(child.pid)} GiB"
                except OSError:
                    rss = "RSS ?"
                log(f"[{name}] {(time.time() - t0) / 60:5.1f} min: gen {g} tok/s, running {r}, waiting {w}, KV {kv}%, "
                    f"preemptions {pre}, {rss}, tasks done {len(ends)} "
                    f"({', '.join(f'{k} {ends.count(k)}' for k in sorted(set(ends)))})")
        if child.poll() is None:
            time.sleep(20 if crash_at is None else 5)
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                child.kill()
            child.wait(timeout=60)
    text = open(vlog, errors="replace").read()
    res.update(stats(text, conc))
    if wd is not None:
        res.update(watchdog_restarts=restarts, down_s=round(down_s), crashes_in_log=crashes,
                   crash_test_at_min=round(KILL_AT_S / 60, 1) if KILL_AT_S else None)
    try:   # (fit probe) vLLM's own counters, read before the server stops
        met = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=20).read().decode()
        for key in ("vllm:num_preemptions_total", "vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
            vals = [float(v) for v in re.findall(r"^" + re.escape(key) + r"(?:\{[^}]*\})? ([\d.e+]+)$", met, re.M)]
            res[key.split(":")[1]] = sum(vals) if vals else "?"
    except Exception as e:  # noqa: BLE001
        res["metrics_error"] = repr(e)[:120]
    try:   # correctness: the always-solved EASY tasks fully right in this window's submission
        got, sol = json.load(open(sub)), json.load(open(os.path.join(M, "arcagi/data/raw/arc-agi_evaluation_solutions.json")))
        res["easy_solved"] = sum(1 for t in EASY if t in got and all(
            any(att.get(k) == g for k in ("attempt_1", "attempt_2")) for att, g in zip(got[t], sol[t])))
    except Exception as e:  # noqa: BLE001
        res["easy_solved"] = f"? {e!r}"[:80]
    try:   # the runner's per-task lines: how sessions ended, solved, gate hand-overs and waits
        runs = re.findall(r"\[run\] (\w+): end=(\w+) .*?yields=(\d+) wait=(\d+)s", open(os.path.join(
            adir, "session_run.log"), errors="replace").read())
        got = json.load(open(sub))
        sol = json.load(open(os.path.join(M, "arcagi/data/raw/arc-agi_evaluation_solutions.json")))
        ends = [e for _, e, _, _ in runs]
        res["tasks_done"] = len(runs)
        res["ends"] = {k: ends.count(k) for k in sorted(set(ends))}
        res["solved_done"] = sum(sum(any(att.get(k) == g for k in ("attempt_1", "attempt_2"))
                                     for att, g in zip(got[t], sol[t.split("_")[0]])) / len(sol[t.split("_")[0]])
                                 for t, *_ in runs if t in got)   # ("<id>_2": TASKS=hard's second copy)
        res["yields_total"] = sum(int(y) for *_, y, _ in runs)
        res["wait_s_total"] = sum(int(w) for *_, w in runs)
    except Exception as e:  # noqa: BLE001
        res["runner_summary_error"] = repr(e)[:120]
    res["result"] = (f"CRASH at {crash_at / 60:.1f} min" if crash_at is not None
                     else f"STALLED (no token generated in {WINDOW_S / 60:.0f} min)" if not res.get("decode_med")
                     else f"survived {WINDOW_S / 60:.0f} min")
    res["context"] = crash_context(text)
    stop(proc)
    return res


EXACT_PROMPTS = [
    "Write a Python function that rotates a 2D grid of integers by 90 degrees clockwise, then explain it.",
    "An ARC puzzle maps each blue object to its bounding box filled with red. Describe an algorithm for it.",
    "List five common transformations in abstract reasoning grid puzzles and give one example of each.",
    "Explain flood fill on a grid with 4-connectivity and write it iteratively in Python.",
    "Given the grid [[0,1,0],[1,1,1],[0,1,0]], describe its symmetries and how to detect them in code.",
    "Write a function that finds all connected components of non-zero cells in a numpy array without scipy.",
    "A puzzle repeats a 3x3 tile to fill a 9x9 output. How would you detect the tile and the tiling rule?",
    "Explain the difference between a mirror and a rotation of a grid, with code that tests each one.",
]


def chat_req(prompt, seed, max_tokens, ignore_eos=False):
    body = {"model": "flashnext", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": seed, "ignore_eos": ignore_eos,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.loads(r.read().decode("utf-8", "replace"))
    return (d["choices"][0]["message"].get("content") or ""), int(d["usage"]["completion_tokens"])


def run_exact(name):
    """Seeded prompts one at a time, twice (the server must repeat itself bit for bit), then a 16-request burst."""
    changes, extra, tp, pp, mem = ARM_DEFS[name]
    t_boot = time.time()
    proc, vlog = serve(name, changes, list(extra), tp, pp, mem)
    res = {"arm": name, "boot_s": round(time.time() - t_boot)}
    if proc is None or proc.poll() is not None:
        text = open(vlog, errors="replace").read()
        res["result"] = "BOOT FAILED"
        res["context"] = crash_context(text) or "\n".join(text.splitlines()[-40:])
        stop(proc)
        return res
    try:
        t0 = time.time()
        outs = [chat_req(p, 1000 + i, 384) for _ in range(2) for i, p in enumerate(EXACT_PROMPTS)]
        n = len(EXACT_PROMPTS)
        texts = [o[0] for o in outs]
        res["repeat_identical"] = f"{sum(texts[i] == texts[i + n] for i in range(n))}/{n}"
        res["seq_tok_s"] = round(sum(o[1] for o in outs) / (time.time() - t0), 1)
        json.dump(texts[:n], open(os.path.join(OUT, f"texts_{name}.json"), "w"))
        t0 = time.time()
        with cf.ThreadPoolExecutor(16) as ex:
            burst = list(ex.map(lambda i: chat_req(EXACT_PROMPTS[i % n] + f" (variant {i})", 5000 + i, 1024, True),
                                range(16)))
        res["burst_tok_s"] = round(sum(b[1] for b in burst) / (time.time() - t0), 1)
        res["result"] = "ok"
    except Exception as e:  # noqa: BLE001
        res["result"] = f"REQUEST FAILED {e!r}"[:200]
    time.sleep(65)                                   # one more TOPK_LOGITS / PP_COHORT minute line
    text = open(vlog, errors="replace").read()
    acc = [float(a) for a in re.findall(r"Mean acceptance length: ([\d.]+)", text)]
    res.update(accept=round(sum(acc) / max(1, len(acc)), 2),
               pool=(re.findall(r"GPU KV cache size: ([0-9,]+) tokens", text) or ["?"])[0],
               weights_gib=re.findall(r"Model loading took ([\d.]+) GiB", text)[:4],
               topk_lines=re.findall(r"TOPK_LOGITS sparse=\d+ full=\d+", text)[-3:],
               crash=bool(CRASH.search(text)), context=crash_context(text))
    stop(proc)
    return res

def main():
    os.makedirs(OUT, exist_ok=True)
    allc = json.load(open(os.path.join(M, "arcagi/data/raw/arc-agi_evaluation_challenges.json")))
    path = os.path.join(OUT, "probe_challenges.json")
    chosen = (allc if TASKS == "all" else
              {**allc, **{f"{t}_2": v for t, v in allc.items()}} if TASKS == "all2" else   # Kaggle's 240
              {**{t: allc[t] for t in HARD}, **{f"{t}_2": allc[t] for t in HARD}} if TASKS == "hard" else
              {t: allc[t] for t in EASY + LONG})
    json.dump(chosen, open(path, "w"))
    log(f"crash repro on Eden: arms {ARMS}, tasks {TASKS} ({len(chosen)}), {WINDOW_S / 60:.0f}-min windows, MIG total {mig_total_mib()} MiB "
        f"-> L4 util {L4_MIB / max(1, mig_total_mib()):.4f}")
    results = []
    for name in ARMS:
        r = run_exact(name) if name.startswith("exact_") else run_arm(name, path)
        results.append(r)
        json.dump(results, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
        log(f"[{name}] " + json.dumps({k: v for k, v in r.items() if k != "context"}))
        if r.get("context"):
            print(f"----- [{name}] log around the crash -----\n{r['context']}\n-----", flush=True)
    log("SUMMARY")
    texts = {r["arm"]: os.path.join(OUT, f"texts_{r['arm']}.json") for r in results if r["arm"].startswith("exact_")}
    if all(os.path.exists(texts.get(a, "")) for a in ("exact_off", "exact_on")):
        a, b = (json.load(open(texts[x])) for x in ("exact_off", "exact_on"))
        print(f"  EXACTNESS exact_off vs exact_on: {sum(x == y for x, y in zip(a, b))}/{len(a)} prompts "
              "token-identical", flush=True)
    for r in results:
        if r["arm"].startswith("exact_"):
            print("  " + json.dumps({k: v for k, v in r.items() if k != "context"}), flush=True)
            continue
        print(f"  {r['arm']:20s} {r['result']:20s} pool {r.get('pool')}  boot {r.get('boot_s')}s  decode "
              f"{r.get('decode_med', 0):.0f} tok/s  at16 {r.get('at16')}  accept {r.get('accept')}  KV peak "
              f"{r.get('kv_peak')}%  200 OK {r.get('ok_200')} / 500 {r.get('err_500')}  easy solved "
              f"{r.get('easy_solved')}/{len(EASY)}  weights GiB {r.get('weights_gib')}"
              + (f"  | conc {r.get('conc')} full-conc decode {r.get('decode_mean_full')} | replay {r.get('replay')}"
                 if r["arm"] in PATCHWORK else ""), flush=True)
    log("CRASH_REPRO_DONE")


if __name__ == "__main__":
    main()
