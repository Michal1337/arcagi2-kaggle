"""INT vs FP8 QSA sparse-attention read at OUR serving geometry, on whatever GPU runs it -- the diagnostic for the INT
KV cache's slowdown on the L4 topology (2026-10-16: MIG TP2 x PP2, 16 sessions: decode -20%, prefill-heavy replay
+22% wall vs FP8) and the tuner for the L4 (user: "shouldnt we tune it on kaggle?").

arcagi3's runtime_patches/dev/tune_intkv.py, adapted: TP2 geometry (12 query heads, 1 KV head per rank), decode / MTP
verify rows 8-128 (16-24 sessions x 4 rows, split over the PP micro-batches; the MTP layer's draft steps 1 row per
session) and prefill chunks of 256 / 1024 / 2048 rows, 2048 selected tokens per row (QSA's top-k: the read does not
grow with the context), the serving page sizes (the hybrid planner's attention block: 1,664 tokens FP8, 2,304 INT),
CUDA-graph timing. Per row count and kind:
  fp8:   the kernel's own config on this GPU (sm_120 / sm_90 tables, else the GB300 default -- the L4 gets that one)
         and a sweep of (block_n, splits, warps);
  int56 (K5/V6 rotated = the main layers) / int74 (K7/V4 rotated = the MTP layer): the shipped config (tuned on an
         RTX PRO 6000) and a two-stage sweep: (block_n, warps, splits, compact) at 1 stage, then 2 / 3 stages for
         the best three.
Every swept config's output is compared with the default config's (same cache); one that differs (> 2% of the
output's scale, or NaN) is dropped. With kaggle/flashnext_patches/qsa_tables_patch.py in the runtime the sweep goes
through its table hook -- the code path the server takes with ARC_QSA_TABLES -- else through the sm_120 hook / the
ARC3_INTKV_CFG override. Needs a runtime with arcagi3's qsa-kv-nvfp4 + qsa-kv-int patches for the INT kinds.

    python intkv_bench.py OUT.json [--kinds fp8,int56,int74] [--phase decode|prefill|all] [--quick]
    python intkv_bench.py --tables TABLES.json OUT.json [OUT.json ...]     (merge shards -> ARC_QSA_TABLES file)

The probe runs one shard per GPU (CUDA_VISIBLE_DEVICES) and merges them; a case's table row is its fastest valid
config, kept only when it beats the default by more than 1% (else the default's own config).
"""
import itertools
import json
import os
import sys
import time

QUICK = "--quick" in sys.argv
HQ, HKV, D, TOPK, CTX = 12, 1, 256, 2048, 16384
DECODE_ROWS = [8, 16, 32, 48, 64, 96, 128]
PREFILL_ROWS = [256, 1024, 2048]
PAGE = {"fp8": int(os.environ.get("PAGE_FP8", 1664)), "int": int(os.environ.get("PAGE_INT", 2304))}
FORMATS = {"int56": (5, 6, True), "int74": (7, 4, True),
           "int65": (6, 5, True)}   # (2026-10-18: K6/V5, the perplexity probe's winner at the same 384 B slot)
TOL = 0.02
GAIN = 0.01


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def merge_tables(out_path, shard_paths):
    """{kind: {phase: [[max_bp, *cfg], ...]}} from the shards' cases (bp = rows x 1 KV head per rank)."""
    tables, report = {}, []
    for p in shard_paths:
        res = json.load(open(p))
        for e in res["rows"]:
            phase = "prefill" if e["prefill"] else "decode"
            for kind in ("fp8", *FORMATS):
                if f"{kind}_default_us" not in e:
                    continue
                default_us, default_cfg = e[f"{kind}_default_us"], e.get(f"{kind}_default_cfg")
                best = [b for b in e.get(f"{kind}_best", []) if b[0] != float("inf")]
                use = best[0][1:] if best and best[0][0] < default_us * (1 - GAIN) else default_cfg
                if use is None:
                    continue
                key = "fp8" if kind == "fp8" else f"int_k{FORMATS[kind][0]}v{FORMATS[kind][1]}"
                tables.setdefault(key, {}).setdefault(phase, []).append([e["rows"] * HKV, *use])
                report.append(f"{kind:5s} {phase:7s} rows {e['rows']:5d}: default {default_us} us "
                              f"{default_cfg} -> {use} ({best[0][0] if best else '-'} us)")
    for kind in tables.values():
        for phase in kind:
            kind[phase].sort(key=lambda r: r[0])
    json.dump(tables, open(out_path, "w"), indent=1)
    print("\n".join(report))
    print(f"QSA_TABLES written: {out_path} " + json.dumps({k: {p: len(v) for p, v in t.items()}
                                                           for k, t in tables.items()}))


if "--tables" in sys.argv:
    i = sys.argv.index("--tables")
    merge_tables(sys.argv[i + 1], [a for a in sys.argv[i + 2:] if not a.startswith("--")])
    sys.exit(0)

import torch  # noqa: E402
import vllm.models.qwen4_exp.nvidia.ops.qsa as ops  # noqa: E402

OUT = sys.argv[1]
KINDS = arg("--kinds", "fp8,int56,int74").split(",")
PHASE = arg("--phase", "all")
HOOK = hasattr(ops, "_arc_qsa_table")
dev = "cuda"
if QUICK:
    DECODE_ROWS, PREFILL_ROWS = [16, 32], [2048]


def gt(fn, it=20):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10):
            fn()
    g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(it):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) * 1000 / (it * 10)


def setup(rows, prefill, page):
    R = max(1, rows // 4) if not prefill else 1
    ppr = (CTX + page - 1) // page
    nblocks = R * ppr + 4
    bt = (torch.randperm(nblocks - 1, device=dev)[: R * ppr].view(R, ppr) + 1).to(torch.int32)
    pos = torch.arange(CTX, device=dev)
    slots = torch.stack([bt[r, pos // page].long() * page + pos % page for r in range(R)])
    idx = torch.full((rows, TOPK + 1), -1, dtype=torch.int32, device=dev)
    for i in range(rows):
        idx[i, :TOPK] = torch.sort(torch.randperm(CTX, device=dev)[:TOPK]).values.to(torch.int32)
        idx[i, TOPK] = TOPK
    t2r = (torch.arange(rows, device=dev, dtype=torch.int32) // max(1, rows // R)).clamp(max=R - 1)
    q = torch.randn(rows, HQ, D, device=dev, dtype=torch.bfloat16)
    gate = torch.randn(rows, HQ * D, device=dev, dtype=torch.bfloat16)
    K = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    V = torch.randn(R, CTX, HKV, D, device=dev, dtype=torch.bfloat16)
    return R, nblocks, bt, slots, idx, t2r, q, gate, K, V


def force(kind, cfg):
    """Route the next calls to cfg (None = the stock choice)."""
    if HOOK:
        ops._ARC_QSA_TABLES = {} if cfg is None else {kind: {"decode": [[1 << 30, *cfg]], "prefill": [[1 << 30, *cfg]]}}
        os.environ.pop("ARC3_INTKV_CFG", None)
        return
    if kind == "fp8":   # (a runtime without the table patch: the sm_120 hook)
        ops._is_sm120 = (lambda: True) if cfg else ORIG[0]
        ops._select_sm120_config = (lambda bp, pf, f8, c=tuple(cfg): c) if cfg else ORIG[1]
    elif cfg is None:
        os.environ.pop("ARC3_INTKV_CFG", None)
    else:
        os.environ["ARC3_INTKV_CFG"] = ",".join(map(str, cfg))


def sweep(kind, run, out, configs, ref):
    """[(us, *cfg)] fastest first; a config whose output differs from ref (or fails) is dropped."""
    timed = []
    scale = ref.float().abs().max().item() or 1.0
    for cfg in configs:
        force(kind, cfg)
        try:
            out.zero_()
            run()
            torch.cuda.synchronize()
            diff = (out.float() - ref.float()).abs().max().item()
            if not diff <= TOL * scale:   # (NaN fails too)
                BAD.append([kind, list(cfg), round(diff / scale, 4)])
                continue
            timed.append((gt(run), *cfg))
        except Exception as e:  # noqa: BLE001 (shared memory, registers)
            BAD.append([kind, list(cfg), repr(e)[:80]])
    force(kind, None)
    timed.sort()
    return timed


def stock_cfg(kind, rows, prefill):
    """The config the stock code picks (for the table when no sweep config wins)."""
    if kind == "fp8":
        bn, w, _, s = ops._select_config(rows, HKV, prefill, TOPK, True)
        return [bn, s, w]
    bp = rows * HKV
    if not prefill and bp <= 128:
        return [32, 4, 8, 1, 0]
    if not prefill and bp <= 192:
        return [64, 4, 8, 1, 0]
    if not prefill and bp <= 512:
        return [32, 2, 4, 2, 1]
    return [32, 4, 1 if bp >= 1024 else 2 if bp >= 256 else 4, 1, 0]


BAD = []
ORIG = (ops._is_sm120, ops._select_sm120_config)


def main():
    torch.manual_seed(0)
    os.environ.pop("ARC_QSA_TABLES", None)
    force("fp8", None)
    cap = torch.cuda.get_device_capability()
    res = {"gpu": torch.cuda.get_device_name(), "capability": list(cap),
           "sms": torch.cuda.get_device_properties(0).multi_processor_count, "hook": HOOK, "pages": PAGE,
           "geometry": {"HQ": HQ, "HKV": HKV, "D": D, "TOPK": TOPK}, "kinds": KINDS, "phase": PHASE, "rows": []}
    print(f"{res['gpu']} sm_{cap[0]}{cap[1]} {res['sms']} SMs; kinds {KINDS} phase {PHASE}; "
          f"{'table hook' if HOOK else 'legacy hooks'}", flush=True)
    cases = ([(r, False) for r in DECODE_ROWS] if PHASE in ("all", "decode") else []) + \
            ([(r, True) for r in PREFILL_ROWS] if PHASE in ("all", "prefill") else [])
    for rows, prefill in cases:
        entry = {"rows": rows, "prefill": prefill}
        if "fp8" in KINDS:
            R, nblocks, bt, slots, idx, t2r, q, gate, K, V = setup(rows, prefill, PAGE["fp8"])
            out = torch.empty_like(q)
            kc = torch.zeros(nblocks, PAGE["fp8"], HKV, D, dtype=torch.float8_e4m3fn, device=dev)
            vc = torch.zeros_like(kc)
            for r in range(R):
                kc.view(-1, HKV, D)[slots[r]] = K[r].to(torch.float8_e4m3fn)
                vc.view(-1, HKV, D)[slots[r]] = V[r].to(torch.float8_e4m3fn)
            run8 = lambda: ops.qsa_sparse_paged_attention(q, kc, vc, idx, bt, t2r, prefill, out, 1.0, 1.0,
                                                          output_gate=gate)
            run8()
            ref = out.clone()
            entry["fp8_default_us"] = round(gt(run8), 1)
            entry["fp8_default_cfg"] = stock_cfg("fp8", rows, prefill)
            splits = (1, 2, 4) if prefill else (1, 2, 4, 8, 16, 32, 64)
            grid = list(itertools.product((32, 64, 128), splits, (1, 2, 4, 8))) if not QUICK else \
                list(itertools.product((32, 64), (4, 8, 16), (1, 4)))
            best = sweep("fp8", run8, out, grid, ref)
            entry["fp8_best"] = [[round(t, 1), *c] for t, *c in best[:5]]
        for kind in (k for k in KINDS if k in FORMATS):
            kb, vb, rot = FORMATS[kind]
            R, nblocks, bt, slots, idx, t2r, q, gate, K, V = setup(rows, prefill, PAGE["int"])
            out = torch.empty_like(q)
            C = ops.intkv_part_bytes(kb) + ops.intkv_part_bytes(vb)
            cache = torch.zeros(nblocks, HKV, PAGE["int"], C, dtype=torch.uint8, device=dev)
            for r in range(R):
                ops.qsa_write_cache_int(K[r], V[r], cache, slots[r], 1.0, 1.0, kb, vb, rot)
            run = lambda: ops.qsa_sparse_paged_attention_int(
                q, cache, idx, bt, t2r, prefill, out, 1.0, 1.0, kb, vb, rot, output_gate=gate)
            run()
            ref = out.clone()
            entry[kind + "_default_us"] = round(gt(run), 1)
            entry[kind + "_default_cfg"] = stock_cfg(kind, rows, prefill)
            splits = (1, 2, 4) if prefill else (1, 2, 4, 8, 16, 32)
            grid = [(bn, w, s, 1, c) for bn, w, s, c in itertools.product((16, 32, 64), (2, 4, 8), splits, (0, 1))] \
                if not QUICK else [(bn, w, s, 1, c) for bn, w, s, c in itertools.product((32, 64), (4,), (4, 8), (0, 1))]
            best = sweep(kind, run, out, grid, ref)
            stage2 = [(bn, w, s, st, c) for _, bn, w, s, _, c in best[:3] for st in (2, 3)]
            best = sorted(best + sweep(kind, run, out, stage2, ref))
            entry[kind + "_best"] = [[round(t, 1), *c] for t, *c in best[:5]]
            toks = min(rows, 128)
            kk, vv, sl = K[0, :toks].contiguous(), V[0, :toks].contiguous(), slots[0, :toks].contiguous()
            entry[kind + "_write_us"] = round(gt(lambda: ops.qsa_write_cache_int(kk, vv, cache, sl, 1.0, 1.0, kb, vb,
                                                                                 rot)), 1)
        res["rows"].append(entry)
        res["rejected"] = BAD
        line = [f"rows {rows:5d}{' prefill' if prefill else ''}:"]
        for kind in KINDS:
            if f"{kind}_default_us" in entry:
                b = entry[f"{kind}_best"][0] if entry[f"{kind}_best"] else ["-"]
                line.append(f"{kind} default {entry[f'{kind}_default_us']} us best {b}")
        if "fp8_default_us" in entry and "int56_default_us" in entry:
            f8 = min([entry["fp8_default_us"]] + [b[0] for b in entry["fp8_best"][:1]])
            i56 = min([entry["int56_default_us"]] + [b[0] for b in entry["int56_best"][:1]])
            line.append(f"tuned int56/fp8 x{i56 / f8:.2f}")
        print(" | ".join(line), flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
        torch.cuda.empty_cache()
    print(f"rejected configs: {len(BAD)}", flush=True)
    print("INTKV_BENCH_DONE", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{time.time() - t0:.0f} s", flush=True)
