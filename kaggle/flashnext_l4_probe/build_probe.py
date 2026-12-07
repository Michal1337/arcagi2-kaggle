"""Build kernel.py = the shipped submission kernel (../flashnext_submission/kernel.py; v27 = Kaggle kernel version 28,
e487d438, when written -- the s36 / s32 variants below were built from v27) run as the competition rerun would, on 40 eval tasks for a 2-hour solving window, with a sampler around it
(user 2026-10-30: "make like 2h probe with the exact submission settings, make sure it logs tok/s premptions all the
standard stuff + let it log if the pins work + kv cache").

What is the submission's, unchanged: every line above main() (serve(): the server flags, its env, the KV pin, the
sessions, the MTP overlay, the shard window, the caches) and main()'s steps (fallback, harness copy, sandbox smoke, the
prebuilt runtime -- v30: every patch incl. the diag group applied in it, RUNTIME_SHA -- restore_caches, serve + the v4
rung, the runner command: gate, quantum -1, tail repeats, 64k context; v30: --submits 2 --budget-tokens 300000).
What the probe changes, each edit asserted on its anchor:
  - the tasks: every 3rd eval-120 id (sorted) = 40 tasks, scored against the eval solutions at the end. 40 tasks in
    2 h on 28 slots = 1.40 slot-hours per task ~ the submission's 240 in 11.83 h (1.38): the same per-task budget, so
    sessions grow the same contexts and the tail repeats start the same way -- the run at 1/6 scale;
  - is_rerun = True (no dry-run caps) and the solving deadline = server up + PROBE_SOLVE_S;
  - diagnostics only (answers unchanged): ARC_MEM_TRACE_S=30 alone (l4_memcap_patch's MEM_TRACE: PyTorch's peak
    allocated per worker; no cap; v30: the patch is in the prebuilt runtime, before v30 the probe applied it before the
    cache fix) and ARC_DECODE_TAIL_DEBUG=1 (one line per long prompt whose hit is under half of it: where its task's last
    reply tail was, whether the prompt still has it, which cache groups still hold it -- the pins' miss diagnosis; on in
    every Eden jpin / arc3x / ari8 arm);
  - the runner's wait samples the server every SAMPLE_S (PROBE lines) and probe_report() runs before the server stops;
  - --cache: after the window, probe_cache() saves the compile / autotune caches as WORK/fn-cache.tgz and boots the
    server again on exactly those (its new cache files and gate JIT events = what the saved caches miss); the
    submission's restore_caches() takes fn-cache.tgz from this kernel's output once it is attached (kernel_sources).

    python build_probe.py      (writes kernel.py + kernel-metadata.json next to this file: the v27 2h probe, v1)

Server-shape variants (runtime stats only; each constant read from the kernel and replaced on its line, the rest as
above; a flag left out keeps the kernel's value):
    python build_probe.py --max-seqs 36 --kv-cache-memory 7291000000 --prune prune192_step3_bal.json --every 1 \\
        --out s36 --id majkel1337/flashnext-l4-s36-probe --title "flashnext l4 s36 probe"
        (user 2026-10-30: "36 sessions, 2.16M kv cache and prune some more experts if need, can be random we only
        care about runtime stats": 36 x 60k = 2.16M tokens = 7.291e9 B per GPU (1,086-1,087 blocks of ~1,990 tokens;
        +506 MiB vs v27's pin); prune192_step3_bal = the iterative loop's step3_u192 mask (192 dropped, a superset
        of the shipped 160 in every layer) in a balanced EP order for 72-row steps (prune_balance.py M=72) -> ~970 MiB
        per stage-2 GPU freed (23 layers x 16 x 2.637 MiB) against the +506 MiB pin and the 144-row CUDA graphs;
        all 120 eval tasks so the 36 slots never run out of work in the window (the 2h probe drained from t+73))
    python build_probe.py --max-seqs 32 --kv-cache-memory 7268000000 --prune prune176_iter64_bal.json --every 1 \\
        --solve-h 1.0 --out s32 --id majkel1337/flashnext-l4-s32-probe --title "flashnext l4 s32 probe"
        (user 2026-10-30: "today submission will be the same as yesterday but iter176 experts ... more sessions? 32?" +
        "do the probe, can take like 1h": v25's iter176 mask (176 dropped in every layer) frees 8 experts per GPU per
        layer vs the 160 = 508.7 MB on stage 2 (23 layers; stage 1 553.0 MB) -> the pin + 508 MB = ~2.154M tokens =
        67k per session at 32; 32 sessions = 64 rows per micro-batch, Marlin's single-pass limit)
    python build_probe.py --kv-cache-memory 8040000000 --prune prune_t9216_s3eq_bal.json --pp-split 24,24 \\
        --reply-pin 1 --every 1 --solve-h 1.0 --out s3eq --id majkel1337/flashnext-l4-s3eq-probe \\
        --title "flashnext l4 s3eq probe"
        (user 2026-10-31: "we need to know it loads on kaggle" ... "you can test directly on kaggle"; built on v28:
        l4-tests-1031's s3-sized mask from our router stats, a different count per layer (224-416 kept, 9216
        dropped; EP order prune_balance.py M=64), so the kernel's embedded expert_prune_patch.py is replaced by the
        repo's per-layer one (0793ced5); layers 24/24 (Eden L4-cap fit 1936149/50: vs v28 -410 MiB stage 1, -939
        stage 2 peak allocated at v28's pin -> ~+782 MiB at v28's margin); the pin 8.04e9 = +772 MB (~2.38M tokens,
        74k per session at 32); the reply token pin on, user: "also we are turning the retokenization pin on")
    python build_probe.py --cache --every 1 --solve-h 0.5 --out cache_r1 --id majkel1337/flashnext-cache-r1 \\
        --title "flashnext cache r1"
        (user 2026-11-01: "look what caches can we precompute and put into a dataset": the v30 submission as is, a
        30-min window, then the caches saved and the rewarm boot; ~50 min of L4 x 4; all 120 eval tasks -- user:
        "do 1, 2 and cache probe, we still need to determine number of sessions": the 32 slots busy for the whole
        window, the final kernel's memory / pool / KV under full load)
    python build_probe.py --max-seqs 34 --kv-cache-memory 8250000000 --every 1 --solve-h 1.0 --out s34 \\
        --id majkel1337/flashnext-l4-s34-probe --title "flashnext l4 s34 probe"
        (user 2026-11-01: "can we fit more kv cache, maybe l4 test?" -> "idk how much is safe, you have the data" +
        "need about 74k per session": the final v30 at 34 sessions on +210 MB = 1,229-1,230 blocks of 2,048 tokens
        (~6.71 MB each with the PLE pack) = ~2.517M = 74.0k per session; cache_r1 at t+4 vs the v29 probe: peak
        allocated stage 1 -88 / stage 2 +90 MiB -> stage 2 ~20,318 at the hour's end at 8.04e9, + 200 MiB = ~20,518
        under the v26 probes' clean 20,542; CUDA graphs to 136 rows (s36: 144 ran))
    python build_probe.py --kv-cache-memory 7551000000 --prune prune_t7680_s25_q2chain_bal.json --every 1 \\
        --solve-h 1.0 --out s25 --id majkel1337/flashnext-l4-s25-probe --title "flashnext l4 s25 probe"
        (user 2026-11-01: "lest try a probe pin kv cache to 72k per session and 32 session lets see if it crushes": the
        submitted v30 (kernel v31) with a824b7b4's s2.5 mask (7680 dropped, 256-448 kept, prune_balance.py M=64) --
        +400 / +368 experts per stage-1 / stage-2 GPU vs the s3 (+1.07 / +1.00 GiB: s36 -> v27 2h measured the same
        counts) -- on 1,125 blocks = 2,304,000 tokens = 72.0k per session at 32; projected peak allocated ~20,800 /
        ~20,820 MiB, ~270 above anything that ran clean)
    python build_probe.py --kv-cache-memory 7551000000 --prune prune_t7680_s25_q2chain_bal.json --every 1 \\
        --solve-h 3.0 --out s25_3h --id majkel1337/flashnext-l4-s25-3h-probe --title "flashnext l4 s25 3h probe"
        (user 2026-11-02: "just do a 2or3h probe, we have time": s25 ran 1 h clean -- peak allocated 20,825 / 20,816
        MiB, still +57 / +36 over the hour, min free 60 / 28, retries 2 / 4, 0 OOMs; the same kernel for 3 h: does the
        creep stop once sessions sit at the 64k context cap; the queue drains ~t+2 h, then tail repeats)
    python build_probe.py --kv-cache-memory 7551000000 --prune prune_t7680_s25_q2chain_bal.json --indexer-cap none         --every 1 --solve-h 1.0 --out s25_nocap --id majkel1337/flashnext-l4-s25-nocap-probe         --title "flashnext l4 s25 nocap probe"
        (user 2026-11-02: "lest see queue a 1h probe without the cap": s25 without VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
        -- the indexer's FP32 prefill logits [rows, context / 4] in one piece up to vLLM's 512 MB (128 MB: ~58k+
        contexts split into 2-3 row chunks); ~147 MB at 64k, ~320 MB at 139k vs s25's stage-2 min free 28-192 MiB;
        v24 ran uncapped (LB 74.72), the 10-17 L4 OOM was this temporary)
"""
import argparse
import base64
import json
import os
import re
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "..", "flashnext_submission")
PATCHES = os.path.join(HERE, "..", "flashnext_patches")
ap = argparse.ArgumentParser()
ap.add_argument("--max-seqs", type=int, default=None, help="default: the kernel's")
ap.add_argument("--kv-cache-memory", type=int, default=None, help="default: the kernel's")
ap.add_argument("--prune", default="", help="an expert-prune json in ../flashnext_patches (default: the kernel's)")
ap.add_argument("--pp-split", default="", help="VLLM_PP_LAYER_PARTITION, e.g. 24,24 (default: the kernel's)")
ap.add_argument("--reply-pin", choices=["0", "1"], default=None, help="ARC_REPLY_PIN (default: the kernel's)")
ap.add_argument("--indexer-cap", default=None,
                help="VLLM_SPARSE_INDEXER_MAX_LOGITS_MB: MB, or none = unset (vLLM's 512) (default: the kernel's 128)")
ap.add_argument("--every", type=int, default=3, help="every Nth sorted eval-120 id")
ap.add_argument("--solve-h", type=float, default=2.0)
ap.add_argument("--cache", action="store_true", help="save the caches after the window and boot again on them")
ap.add_argument("--out", default=".", help="the kernel directory, relative to this file")
ap.add_argument("--id", default="majkel1337/flashnext-l4-v27-2h-probe")
ap.add_argument("--title", default="flashnext l4 v27 2h probe")
args = ap.parse_args()
OUT = os.path.abspath(os.path.join(HERE, args.out))
KERNEL_ID = args.id

src = open(os.path.join(SUB, "kernel.py"), encoding="utf-8").read()
for need in ('MODEL_ID = "nvidia/qwen3-8-flash-next-nvfp4/"', 'env.update(ARC_AR_INT8_MIN_BYTES="8388609")',
             'ARC_JUNCTION_PIN="1", ARC_JUNCTION_PIN_TASK="0", ARC_REPLY_PIN="', '"--gate-quantum", "-1"',
             '"--tail-repeats"'):
    assert need in src, f"not a v27-line kernel: {need}"
SEQS_LINE = re.search(r"\nMAX_SEQS = \d+ ", src).group(0)
KV_LINE = re.search(r"\nKV_CACHE_MEMORY = [\d_]+ ", src).group(0)
PRUNE_LINE = re.search(r'\nPRUNE = "[^"]+"', src).group(0)


def edit(text, old, new):
    assert text.count(old) == 1, f"anchor found {text.count(old)} times: {old[:100]!r}"
    return text.replace(old, new)


memcap = open(os.path.join(PATCHES, "l4_memcap_patch.py"), "rb").read()
assert b"MEM_TRACE rank=" in memcap and b"ARC_MEM_TRACE_S" in memcap and b"retries=" in memcap
ident = eval(re.search(r"^RUNTIME_IDENTITY = (\{.*\})$", src, re.M).group(1))
assert "l4_memcap_patch" in ident["patches"], "the prebuilt runtime without l4_memcap_patch (the diag group)"
extra = {}
# the server shape (defaults = the shipped kernel's)
if args.max_seqs is not None:
    src = edit(src, SEQS_LINE, f"\nMAX_SEQS = {args.max_seqs} ")
if args.kv_cache_memory is not None:
    src = edit(src, KV_LINE, f"\nKV_CACHE_MEMORY = {args.kv_cache_memory:_} ")
if args.prune:
    spec = json.load(open(os.path.join(PATCHES, args.prune), encoding="utf-8"))
    kept = {li: len(v) for li, v in spec["order"].items()}
    assert len(spec["layers"]) == 48 == len(kept) and all(n % 2 == 0 for n in kept.values()), "48 layers, even counts"
    assert all(sorted(spec["order"][li]) == sorted(set(range(spec["total"])) - set(spec["layers"][li])) for li in kept), \
        "the order must be exactly the kept experts"
    extra[args.prune] = open(os.path.join(PATCHES, args.prune), "rb").read()
    src = edit(src, PRUNE_LINE, f'\nPRUNE = "{args.prune}"')
    # (a different count per layer needs the per-layer expert_prune_patch, 0793ced5: the runtime's since v30)
    assert "expert_prune_patch.py" in ident["files"]
if args.pp_split:
    old = re.search(r'VLLM_PP_LAYER_PARTITION="\d+,\d+"', src).group(0)
    assert sum(map(int, args.pp_split.split(","))) == 48, "the split must cover the 48 main layers"
    src = edit(src, old, f'VLLM_PP_LAYER_PARTITION="{args.pp_split}"')
if args.indexer_cap is not None:   # (both rungs: serve()'s one env line)
    old = ' VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="128",'
    src = edit(src, old, "" if args.indexer_cap == "none" else f' VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="{int(args.indexer_cap)}",')
if args.reply_pin is not None:
    old = re.search(r'ARC_REPLY_PIN="[01]"\)', src).group(0)
    src = edit(src, old, f'ARC_REPLY_PIN="{args.reply_pin}")')
src = edit(src, "\nEMBEDDED = {", "\nEMBEDDED = {" + "".join(
    f'"{name}": "{base64.b64encode(zlib.compress(data, 9)).decode()}", ' for name, data in extra.items()))
# serve(): the probe's diagnostic env after the submission's (both rungs)
src = edit(src, "\n    k = 3 if mtp else 0\n",
           "\n    env.update(PROBE_ENV)   # (probe: diagnostics only -- MEM_TRACE, the tail-debug lines)\n"
           "    k = 3 if mtp else 0\n")
# main()
src = edit(src, '    is_rerun = os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None\n'
                '    test_path = glob.glob("/kaggle/input/**/arc-agi_test_challenges.json", recursive=True)[0]\n'
                '    challenges = json.load(open(test_path))\n',
           "    is_rerun = True   # (probe: the rerun's path -- full boot, no dry-run caps)\n"
           "    test_path, challenges = probe_tasks()   # (probe: eval tasks)\n")
src = edit(src, "    # 4. the session run (a child process; it owns the submission.json overlays)\n",
           "    probe_boot(vlog)\n    # 4. the session run (a child process; it owns the submission.json overlays)\n")
src = edit(src, "    deadline = T0 + SETUP_S + SOLVE_S\n",
           "    deadline = time.time() + PROBE_SOLVE_S   # (probe: the solving window from server up)\n")
src = edit(src, "                child.wait(timeout=max(60, deadline - time.time() + 300))\n",
           "                probe_wait(child, max(60, deadline - time.time() + 300), srv)   # (probe: + the sampler)\n")
src = edit(src, "    finally:\n        done.set()\n        stop(srv[\"proc\"])\n",
           "    finally:\n        done.set()\n        probe_report(srv)   # (probe: before the server stops -- its /metrics)\n"
           "        stop(srv[\"proc\"])\n        probe_cache(model_dir)   # (probe --cache: save the caches, boot on them)\n")
probe = open(os.path.join(HERE, "probe_parts.py"), encoding="utf-8").read()
probe = edit(probe, "\nPROBE_SOLVE_S = 2 * 3600\n", f"\nPROBE_SOLVE_S = {round(args.solve_h * 3600)}\n")
probe = edit(probe, "\nPROBE_EVERY = 3 ", f"\nPROBE_EVERY = {args.every} ")
probe = edit(probe, "\nPROBE_CACHE = False ", f"\nPROBE_CACHE = {args.cache} ")
src = edit(src, "\ndef main():\n", "\n" + probe.strip("\n") + "\n\n\ndef main():\n")
compile(src, "kernel.py", "exec")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "kernel.py"), "w", encoding="utf-8", newline="\n") as f:
    f.write(src)
meta = json.load(open(os.path.join(SUB, "kernel-metadata.json"), encoding="utf-8"))
meta.update(id=KERNEL_ID, title=args.title)
with open(os.path.join(OUT, "kernel-metadata.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(meta, f, indent=2)
    f.write("\n")
print(f"kernel.py: {len(src):,} chars, {src.count(chr(10)):,} lines; {KERNEL_ID}; datasets {meta['dataset_sources']}")
