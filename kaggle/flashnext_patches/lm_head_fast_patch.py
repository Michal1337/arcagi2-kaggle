"""LM head under TP x PP, smaller and faster: a fixed id subset and/or FP8 weights, and the top-k sampling path reads
the kept rows directly (no full-vocabulary logits). Replaces lm_head_subset_tp_patch (apply one or the other).

2026-10-17 (user: "what about the fp8 lm head, we need it and we need to fix the slower decode"): lm_head_subset_tp_patch
cut the head to our 96k ids but decoded ~5% slower on Eden's L4 topology (1,181 vs 1,239-1,244 tok/s): every step its
_apply_head built a -inf [tokens, ~124k] tensor per rank and scattered the kept columns into it (index_copy_ along dim 1),
eagerly, outside the CUDA graph, just so the top-K sampling patch could take each rank's top K of it. Here:
  * load (Qwen4ExpForConditionalGeneration.load_weights, after the weights are in; the last PP stage only): each TP rank
    keeps the rows of its shard [org_vocab_start, org_vocab_end) -- the ids of ARC_LM_HEAD_SUBSET if set, else all of
    the shard's real (non-padding) rows -- padded to a multiple of 16; with ARC_LM_HEAD_FP8=1 they are stored FP8 e4m3
    with one scale per row (per-row amax / 448) and multiplied by vLLM's cutlass_scaled_mm with dynamic per-token
    activation scales (scaled_fp8_quant) -- the kernels vLLM's online FP8 uses for our attention projections on the L4;
    else BF16 (torch.mm). The full shard is freed before the KV cache is sized.
  * LogitsProcessor.get_top_k_tokens (the top-K sampling path, every decode step): the kept rows' logits -> top K ->
    the kept ids, mapped back to global ids; the TP merge after it is unchanged.
  * LogitsProcessor._apply_head (the other paths: the full gather for logprobs requests, the local argmax): the kept
    rows' logits placed into a -inf [tokens, shard width] tensor (rare paths only).
  * a non-last PP stage: the model builds the target head on every stage (Qwen4ExpForConditionalGeneration has no
    is_last_rank check), but only the last stage computes logits and runs the drafter (the V2 runner creates the
    speculator and the profile's sampler run only there) -- the head is dropped outright. 2026-10-17 (user: "yes"):
    with the 96k subset, stage 1's TP0 still held 95,139 rows (0.45 GiB) on the GPU that sizes the KV pool.
The MTP draft head is untouched (built from the drafter's own copy of the checkpoint head, our mtp_tp_patch). A head
tied to the input embeddings is left alone.
Head bytes per last-stage GPU: 635 MB BF16 -> 318 MB (FP8) / 246 MB (96k subset) / 123 MB (both); 0 on the others.

    ARC_LM_HEAD_SUBSET=<json with "token_ranges": [[start, stop), ...]>    ARC_LM_HEAD_FP8=1
    (2026-10-22) ARC_LM_HEAD_FP8=int8: the kept rows INT8 with a BF16 scale per 128 inputs on Marlin W8A16 (BF16
    activations; online_wq_patch's INT8 projection path) -- half the BF16 head bytes, ~1% weight error, a real kernel
    (w8a16 / w8a16g / w8a8g / tier are reference numerics: they dequantize to BF16 on every call)
    (both unset: the stock head, nothing changes)
    python3 lm_head_fast_patch.py SITE_PACKAGES   (idempotent; *.orig_lmfast backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ARC_LM_HEAD_FAST_PATCH"
OTHER = "# ARC_LM_HEAD_SUBSET_PATCH"

LP = "vllm/model_executor/layers/logits_processor.py"
LP_EDITS = [
    ('''        """Project hidden states through the lm_head, honoring head_dtype."""
''',
     '''        """Project hidden states through the lm_head, honoring head_dtype."""
        _arc_h = getattr(lm_head, "_arc_head", None)  ''' + MARK + ''': the kept rows, -inf elsewhere
        if _arc_h is not None:
            return _arc_h.full(hidden_states, embedding_bias)
'''),
    ('''        logits = self._apply_head(lm_head, hidden_states, embedding_bias)

        # Mask out padding entries beyond org_vocab_size on this shard.
        num_pad = lm_head.shard_indices.num_org_vocab_padding
        if num_pad > 0:
            logits[..., -num_pad:] = -float("inf")

        values, ids = _topk(logits, k)
        # Convert shard-local indices to global vocab indices.
        ids = ids.to(torch.int64) + lm_head.shard_indices.org_vocab_start_index
''',
     '''        _arc_h = getattr(lm_head, "_arc_head", None)  ''' + MARK + ''': top K of the kept rows
        if _arc_h is not None and embedding_bias is None:
            values, ids = _arc_h.topk(hidden_states, k)
        else:
            logits = self._apply_head(lm_head, hidden_states, embedding_bias)

            # Mask out padding entries beyond org_vocab_size on this shard.
            num_pad = lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")

            values, ids = _topk(logits, k)
            # Convert shard-local indices to global vocab indices.
            ids = ids.to(torch.int64) + lm_head.shard_indices.org_vocab_start_index
'''),
]

MODEL = "vllm/models/qwen4_exp/nvidia/model.py"
MODEL_OLD = ('''    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)
''')
MODEL_NEW = ('''    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={"mtp.": None}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _lm = getattr(self, "language_model", self)
        _arc_lm_head_fast(getattr(_lm, "lm_head", None),  ''' + MARK + '''
                          getattr(getattr(_lm, "model", None), "embed_tokens", None))
        return loaded
''')
MODEL_HELPER = ('''

''' + MARK + ''': a smaller / FP8 target LM head per TP rank (kaggle/flashnext_patches/lm_head_fast_patch.py)
class _ArcHead:
    """The kept rows of one TP rank: mm(x) -> [tokens, n_pad] logits; gids = the rows' global ids. Own-shard layout: rows
    = shard-local ids. Balanced layout (all_gids set): the rank holds any slice of the kept ids, full() all-gathers every
    rank's logits and places the ones of its own shard."""

    def __init__(self, mm, rows, n, width, start, gids=None, all_gids=None):
        self.mm, self.rows, self.n, self.width, self.start = mm, rows, n, width, start
        self.gids = gids if gids is not None else rows + start
        self.all_gids = all_gids
        self.prefix = all_gids is None and bool(n == int(rows[-1]) + 1)   # rows = 0..n-1: a column slice, no scatter
        if all_gids is not None:
            mine = ((all_gids >= start) & (all_gids < start + width)).nonzero().flatten()
            self.mine_idx, self.mine_cols = mine, all_gids[mine] - start

    def sub(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        return self.mm(flat)[:, : self.n]

    def topk(self, hidden_states, k):
        values, idx = torch.topk(self.sub(hidden_states), min(k, self.n), dim=-1)
        return values, self.gids[idx]

    def full(self, hidden_states, bias=None):
        if self.all_gids is not None:   # (rare paths: full logits / local argmax) every rank's kept logits, own shard placed
            from vllm.distributed import tensor_model_parallel_all_gather

            flat = hidden_states.reshape(-1, hidden_states.shape[-1])
            allsub = tensor_model_parallel_all_gather(self.mm(flat).contiguous(), dim=-1)
            out = torch.full((flat.shape[0], self.width), float("-inf"), dtype=allsub.dtype, device=allsub.device)
            out.index_copy_(1, self.mine_cols, allsub.index_select(1, self.mine_idx))
            if bias is not None:
                out = out + bias
            return out.reshape(*hidden_states.shape[:-1], self.width)
        sub = self.sub(hidden_states)
        out = torch.full((sub.shape[0], self.width), float("-inf"), dtype=sub.dtype, device=sub.device)
        if self.prefix:
            out[:, : self.n] = sub
        else:
            out.index_copy_(1, self.rows, sub)
        if bias is not None:
            out = out + bias
        return out.reshape(*hidden_states.shape[:-1], self.width)


def _arc_fp8_ref(keep, mode, row_gids):
    """FP8 kept rows -> (mm, bytes). Reference numerics of candidate kernels: w8a16 = weight-only FP8 with one scale per
    row (amax / 448), BF16 activations (= arcagi3's lm-head-fp8 W8A16 Triton GEMM); w8a16g = the same with one scale per
    row and 128-column group; w8a8g = per-row weights, activations fake-quantized to FP8 per 128-channel group (block-FP8
    GEMM's math); tier = rows whose id is in ARC_LM_HEAD_BF16_IDS stay BF16, the rest w8a16g. Dequantizes 8,192 rows at
    a time (bounded temporaries)."""
    import json as _json
    import os as _os

    fmax = torch.finfo(torch.float8_e4m3fn).max
    bf16_rows = None
    if mode == "tier":
        hot = {i for a, b in _json.load(open(_os.environ["ARC_LM_HEAD_BF16_IDS"]))["token_ranges"]
               for i in range(int(a), int(b))}
        bf16_rows = torch.tensor([g in hot for g in row_gids.tolist()], device=keep.device)
    g = 128 if mode in ("w8a16g", "tier") else keep.shape[1]   # columns per weight scale
    w_fp8 = torch.empty(keep.shape, dtype=torch.float8_e4m3fn, device=keep.device)
    w_scale = torch.empty((keep.shape[0], keep.shape[1] // g, 1), dtype=torch.float32, device=keep.device)
    for r0 in range(0, keep.shape[0], 8192):
        blk = keep[r0:r0 + 8192].float().reshape(-1, keep.shape[1] // g, g)
        sc = blk.abs().amax(dim=2, keepdim=True).clamp_min(1e-12) / fmax
        w_fp8[r0:r0 + 8192] = (blk / sc).clamp(-fmax, fmax).to(torch.float8_e4m3fn).reshape(-1, keep.shape[1])
        w_scale[r0:r0 + 8192] = sc
    hot_w = keep[bf16_rows].contiguous() if bf16_rows is not None else None
    hot_idx = bf16_rows.nonzero().flatten() if bf16_rows is not None else None

    def fake_quant(x):   # per token and group of 128 channels: x -> FP8 -> x's dtype
        g = x.float().reshape(x.shape[0], -1, 128)
        sc = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / fmax
        return ((g / sc).clamp(-fmax, fmax).to(torch.float8_e4m3fn).float() * sc).reshape(x.shape).to(x.dtype)

    def mm(x):
        xa = fake_quant(x) if mode == "w8a8g" else x
        out = torch.empty((x.shape[0], w_fp8.shape[0]), dtype=x.dtype, device=x.device)
        for r0 in range(0, w_fp8.shape[0], 8192):
            wb = w_fp8[r0:r0 + 8192].float()
            w = (wb.reshape(wb.shape[0], -1, g) * w_scale[r0:r0 + 8192]).reshape(wb.shape).to(x.dtype)
            out[:, r0:r0 + 8192] = torch.mm(xa, w.t())
        if hot_w is not None and hot_idx.numel():
            out.index_copy_(1, hot_idx, torch.mm(x, hot_w.t()))
        return out

    nbytes = w_fp8.numel() + w_scale.numel() * 4 + (hot_w.numel() * hot_w.element_size() if hot_w is not None else 0)
    return mm, nbytes


def _arc_int8_marlin(keep, group=128):
    """Kept rows -> INT8 symmetric with one BF16 scale per `group` inputs on Marlin W8A16 (uint8b128, BF16 activations):
    online_wq_patch's INT8 path for the head (2026-10-22, user "yes" to a fast weight-only head). (mm, bytes). Checked
    once at load: the Marlin GEMM vs x @ the dequantized rows (relative error < 2%, else the server refuses to start)."""
    from vllm import _custom_ops as _arc_ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as _mu
    from vllm.model_executor.layers.quantization.utils.quant_utils import pack_quantized_values_into_int32
    from vllm.scalar_type import scalar_types

    n, k = keep.shape
    group = group if group > 0 and k % group == 0 else -1
    g = group if group > 0 else k
    wtype = scalar_types.uint8b128
    s = torch.empty((n, k // g), dtype=torch.bfloat16, device=keep.device)
    uq = torch.empty((k, n), dtype=torch.int32, device=keep.device)
    deq = torch.empty((n, k), dtype=torch.bfloat16, device=keep.device)
    err2 = ref2 = 0.0
    for r0 in range(0, n, 8192):                          # (bounded fp32 temporaries)
        wg = keep[r0:r0 + 8192].float().reshape(-1, k // g, g)
        sc = (wg.abs().amax(-1) / 127).clamp(min=1e-12).to(torch.bfloat16)
        q = torch.round(wg / sc.float().unsqueeze(-1)).clamp(-127, 127)
        d = (q * sc.float().unsqueeze(-1)).reshape(-1, k)
        err2 += float((d - wg.reshape(-1, k)).pow(2).sum())
        ref2 += float(wg.pow(2).sum())
        s[r0:r0 + 8192] = sc
        deq[r0:r0 + 8192] = d.to(torch.bfloat16)
        uq[:, r0:r0 + 8192] = (q.reshape(-1, k) + 128).to(torch.int32).t()
        del wg, q, d
    packed = pack_quantized_values_into_int32(uq, wtype, packed_dim=0).contiguous()
    del uq
    pn, pk = _mu.marlin_padded_nk(n, k, group)
    qw = _arc_ops.gptq_marlin_repack(_mu.marlin_pad_qweight(packed, n, k, pn, pk), size_k=pk, size_n=pn, num_bits=8,
                                     is_a_8bit=False)
    ss = _mu.marlin_permute_scales(_mu.marlin_pad_scales(s.t().contiguous(), n, k, pn, pk, group), size_k=pk,
                                   size_n=pn, group_size=group)
    zp = _mu.marlin_make_empty(keep.device)
    del packed, s
    apply = _mu.apply_gptq_marlin_linear

    def mm(x):
        return apply(input=x, weight=qw, weight_scale=ss, weight_zp=zp, workspace=None, wtype=wtype,
                     output_size_per_partition=n, input_size_per_partition=k, bias=None)

    gen = torch.Generator(device=keep.device).manual_seed(0)   # (a private generator: the sampler's RNG untouched)
    x = torch.randn(8, k, device=keep.device, dtype=torch.bfloat16, generator=gen)
    ref = x.float() @ deq.float().t()
    gemm_err = float((mm(x).float() - ref).norm() / ref.norm().clamp(min=1e-30))
    del deq, ref
    if not gemm_err < 0.02:
        raise RuntimeError(f"ARC_LM_HEAD_FP8=int8: Marlin GEMM vs dequantized reference relative error {gemm_err:.4f} "
                           "-- layout bug, refusing to serve")
    logger.info("ARC_LM_HEAD_FAST: INT8 g%d Marlin W8A16 head %d x %d: weight error %.4f, GEMM check %.5f",
                group, n, k, (err2 / max(ref2, 1e-30)) ** 0.5, gemm_err)
    return mm, qw.numel() * qw.element_size() + ss.numel() * ss.element_size()


def _arc_lm_head_fast(lm_head, embed=None) -> None:
    import json as _json
    import os as _os

    subset = _os.environ.get("ARC_LM_HEAD_SUBSET", "")
    fp8 = _os.environ.get("ARC_LM_HEAD_FP8", "")
    fp8 = {"1": "w8a8", "0": ""}.get(fp8, fp8)            # w8a8 | w8a16 | w8a16g | w8a8g | tier | int8 ('' = BF16)
    assert fp8 in ("", "w8a8", "w8a16", "w8a16g", "w8a8g", "tier", "int8"), f"ARC_LM_HEAD_FP8={fp8!r}"
    balance = _os.environ.get("ARC_LM_HEAD_BALANCE", "") == "1"
    if not (subset or fp8) or lm_head is None or not hasattr(lm_head, "shard_indices") \\
            or getattr(lm_head, "_arc_head", None) is not None:
        return
    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or weight.shape[0] == 0:
        return
    embed_w = getattr(embed, "weight", None)
    if isinstance(embed_w, torch.Tensor) and embed_w.numel() and embed_w.data_ptr() == weight.data_ptr():
        logger.info("ARC_LM_HEAD_FAST: the head is tied to the input embeddings -- left alone")
        return
    si = lm_head.shard_indices
    start, end = int(si.org_vocab_start_index), int(si.org_vocab_end_index)
    width, hidden = weight.shape
    try:
        from vllm.distributed import get_pp_group as _arc_pp

        last = _arc_pp().is_last_rank
    except Exception:  # noqa: BLE001  (no PP group: one stage)
        last = True
    if not last:   # logits and the drafter run on the last PP stage only: the head is never read here
        full_bytes = weight.numel() * weight.element_size()
        lm_head.weight.data = torch.empty((0, hidden), dtype=weight.dtype, device=weight.device)
        del weight
        torch.cuda.empty_cache()
        logger.info("ARC_LM_HEAD_FAST: shard [%d, %d) on a non-last PP stage, never used here: dropped %.2f GiB",
                    start, end, full_bytes / 2**30)
        return
    world, rank, per = 1, 0, 0
    if balance:
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        world, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
    all_gids = gids = None
    ids = sorted({i for a, b in _json.load(open(subset))["token_ranges"] for i in range(int(a), int(b))}) if subset else None
    if balance and world > 1:
        # every rank holds an equal slice of the sorted kept ids, wherever their rows live: chunk by chunk each id's owner
        # fills its row, an all-reduce (sum, zeros elsewhere: exact) hands every rank the chunk, each keeps its slice
        from vllm.distributed import tensor_model_parallel_all_reduce

        assert ids is not None, "ARC_LM_HEAD_BALANCE needs ARC_LM_HEAD_SUBSET"
        per = -(-len(ids) // world)
        n_pad = -(-per // 16) * 16
        mine = ids[rank * per:(rank + 1) * per]
        n = len(mine)
        keep = weight.new_zeros(n_pad, hidden)
        for c0 in range(0, len(ids), 8192):
            chunk = ids[c0:c0 + 8192]
            buf = weight.new_zeros(len(chunk), hidden)
            own = [j for j, i in enumerate(chunk) if start <= i < end]
            if own:
                src = torch.tensor([chunk[j] - start for j in own], dtype=torch.long, device=weight.device)
                buf[torch.tensor(own, dtype=torch.long, device=weight.device)] = weight.data.index_select(0, src)
            buf = tensor_model_parallel_all_reduce(buf)
            lo, hi = max(c0, rank * per), min(c0 + len(chunk), (rank + 1) * per)
            if lo < hi:
                keep[lo - rank * per: hi - rank * per] = buf[lo - c0: hi - c0]
        pad = lambda xs: xs + [-1] * (n_pad - len(xs))  # noqa: E731  (padding rows: zero weights, gid -1)
        gids = torch.tensor(pad(mine), dtype=torch.long, device=weight.device)
        all_gids = torch.tensor(sum((pad(ids[r * per:(r + 1) * per]) for r in range(world)), []),
                                dtype=torch.long, device=weight.device)
        rows = None
    else:
        local = [i - start for i in ids if start <= i < end] if subset else list(range(end - start))
        if not local:
            return
        n = len(local)
        n_pad = -(-n // 16) * 16
        rows = torch.tensor(local, dtype=torch.long, device=weight.device)
        keep = weight.data.index_select(0, rows)
        if n_pad > n:
            keep = torch.cat([keep, keep.new_zeros(n_pad - n, hidden)])
    keep = keep.contiguous()
    row_gids = gids if gids is not None else torch.cat([rows + start, rows.new_full((n_pad - n,), -1)])
    full_bytes = weight.numel() * weight.element_size()
    if fp8 == "int8":
        mm, kept_bytes = _arc_int8_marlin(keep)
        del keep
    elif fp8 in ("w8a16", "w8a16g", "w8a8g", "tier"):
        mm, kept_bytes = _arc_fp8_ref(keep, fp8, row_gids)
        del keep
    elif fp8:
        from vllm import _custom_ops as _arc_ops

        fmax = torch.finfo(torch.float8_e4m3fn).max
        w_fp8 = torch.empty((n_pad, hidden), dtype=torch.float8_e4m3fn, device=keep.device)
        w_scale = torch.empty((n_pad, 1), dtype=torch.float32, device=keep.device)
        for r0 in range(0, n_pad, 8192):                  # (bounded fp32 temporaries)
            blk = keep[r0:r0 + 8192].float()
            sc = blk.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / fmax
            w_fp8[r0:r0 + 8192] = (blk / sc).clamp(-fmax, fmax).to(torch.float8_e4m3fn)
            w_scale[r0:r0 + 8192] = sc
        b, sb = w_fp8.t(), w_scale.t().contiguous()       # [hidden, n_pad] column-major, [1, n_pad]
        del keep

        def mm(x):
            xq, sa = _arc_ops.scaled_fp8_quant(x.contiguous(), use_per_token_if_dynamic=True)
            return _arc_ops.cutlass_scaled_mm(xq, b, sa, sb, out_dtype=x.dtype)

        kept_bytes = w_fp8.numel() + w_scale.numel() * 4
    else:
        def mm(x):
            return torch.mm(x, keep.t())

        kept_bytes = keep.numel() * keep.element_size()
    lm_head._arc_head = _ArcHead(mm, rows, n, width, start, gids=gids, all_gids=all_gids)
    lm_head.weight.data = torch.empty((0, hidden), dtype=weight.dtype, device=weight.device)
    del weight
    torch.cuda.empty_cache()
    logger.info(
        "ARC_LM_HEAD_FAST: shard [%d, %d) keeps %d of %d rows (%s), %s%s; %.2f GiB -> %.2f GiB",
        start, end, n, end - start, subset or "all",
        "INT8 g128 Marlin" if fp8 == "int8" else f"FP8 {fp8}" if fp8 else "BF16",
        f", balanced: TP rank {rank} of {world} holds kept ids [{rank * per}, {rank * per + n})" if all_gids is not None
        else "",
        full_bytes / 2**30, kept_bytes / 2**30,
    )
''')


def patch(site: Path, rel: str, edits, helper: str = "") -> bool:
    p = site / rel
    text = p.read_text()
    if OTHER in text:
        print(f"{rel}: lm_head_subset_tp_patch is applied -- apply one or the other")
        return False
    if MARK in text:
        print(f"{rel}: already patched")
        return True
    for old, new in edits:
        if text.count(old) != 1:
            print(f"{rel}: anchor found {text.count(old)} times -- not patched: {old[:60]!r}")
            return False
        text = text.replace(old, new)
    if helper:
        if "\\nlogger = " not in text and "\nlogger = " not in text:
            print(f"{rel}: no module logger -- not patched")
            return False
        text += helper
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_lmfast"))
    p.write_text(text)
    print(f"{rel}: patched")
    return True


def main() -> int:
    site = Path(sys.argv[1])
    ok = patch(site, LP, LP_EDITS)
    ok = patch(site, MODEL, [(MODEL_OLD, MODEL_NEW)], MODEL_HELPER) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
