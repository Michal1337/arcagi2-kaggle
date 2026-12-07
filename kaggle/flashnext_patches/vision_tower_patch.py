"""The Qwen3-VL vision tower of Flash-Next, smaller on the GPUs: weight-only INT8 / INT4 on Marlin while the weights load,
and/or freed on the pipeline stages that never run it. No new checkpoint; both switches off = nothing changes.

2026-10-27 (user: "you can prepare the patches" -- the pre-pruning quantization list, "the main goal is speed on L4 or
more kv cache = more sessions"). The NVIDIA checkpoint keeps the vision tower BF16 ("model.visual*" excluded): 27 blocks
of width 1152 (MLP 4304) + the patch merger, ~0.45 GB per GPU at TP2. Two facts of the lord runtime (e9757321 + arc3):
  * Qwen4ExpForConditionalGeneration builds and loads it on EVERY pipeline stage (no is_first_rank check), but the
    runner runs the encoder on the first stage only (`self.supports_mm_inputs and is_first_rank`; the MTP drafter on
    the last stage reads the first stage's cached embeddings only); the exceptions: the legacy gpu_model_runner's
    profile run (embed_multimodal on every stage) and kernel_warmup's qwen_vl_triton_warmup (the ViT on every stage
    whose tower is on the accelerator).
  * its linears (attn.qkv / attn.proj, mlp.linear_fc1 / fc2, merger.linear_fc1 / fc2) are QKV / Column / RowParallel
    with UnquantizedLinearMethod, all with biases; per TP rank attn.proj has 576 inputs and mlp.linear_fc2 2152 (not a
    multiple of 128).

    ARC_VISION_WQ=int8 | int4   the vision tower's linears (prefix *visual.*) weight-only on Marlin W8A16 / W4A16 (BF16
        activations), symmetric round-to-nearest with one BF16 scale per 128 inputs; K is zero-padded up to a multiple
        of 128 first (the padded columns decode to 0, Marlin pads the activations itself); the bias is added after the
        GEMM (Marlin would get it unpadded while fc1's 2152 outputs pad to 2176). Every layer is checked once at load:
        a random BF16 batch through the Marlin GEMM vs the same batch times the dequantized weight (relative error must
        be < 2%, else the server fails to start). ARC_VISION_WQ_LOG=1: one line per layer (weight error, GEMM check).
    ARC_VISION_DROP=1   on every pipeline stage but the first: the vision tower's weights freed right after they load
        (left as empty CPU tensors, so the ViT kernel warm-up skips the tower there as it does for CPU offload), and the
        legacy runner's profile-run encoder pass skipped there (the served v2 runner, vllm/v1/worker/gpu/model_runner.py,
        encodes on the first stage only by itself). Answer-neutral: serving never runs the encoder on those stages. One
        stage (no PP): nothing to drop.

Three edits:
  vllm/model_executor/layers/linear.py                 appended: wraps UnquantizedLinearMethod's
                                                       process_weights_after_loading / apply (only with ARC_VISION_WQ
                                                       set when the module is imported)
  vllm/models/qwen4_exp/nvidia/model.py                Qwen4ExpForConditionalGeneration.load_weights -> _arc_vision_drop
  vllm/v1/worker/gpu_model_runner.py                   profile_run: the encoder pass gated on ARC_VISION_DROP + stage

    python3 vision_tower_patch.py SITE_PACKAGES      (idempotent; *.orig_vision backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ARC_VISION_TOWER_PATCH"

LINEAR = "vllm/model_executor/layers/linear.py"
LINEAR_NEEDS = ("class UnquantizedLinearMethod(", "class LinearBase(", "\nimport torch\n", "\nlogger = init_logger(")
LINEAR_BLOCK = '''


''' + MARK + ''': the vision tower's linears weight-only INT8 / INT4 on Marlin (kaggle/flashnext_patches/vision_tower_patch.py)
_ARC_VWQ_RE = __import__("re").compile(r"(^|\\.)visual\\.")
_ARC_VWQ_TOTALS = {"layers": 0, "bf16_bytes": 0, "bytes": 0}


def _arc_vwq_int(wf, qmax, group):
    """Symmetric round-to-nearest of FP32 [N, K] (K % group == 0), one scale per `group` inputs: (q FP32 in [-qmax,
    qmax] [N, K], scales BF16 [N, K / group], the dequantized weight FP32 [N, K]). An all-zero group gets the floor
    scale, so its q is 0."""
    n, k = wf.shape
    wg = wf.reshape(n, k // group, group)
    s = (wg.abs().amax(-1) / qmax).clamp(min=1e-12).to(torch.bfloat16)
    q = torch.round(wg / s.float().unsqueeze(-1)).clamp(-qmax, qmax)
    deq = (q * s.float().unsqueeze(-1)).reshape(n, k)
    return q.reshape(n, k), s, deq


def _arc_vwq_mm(st, x):
    apply, qw, ss, zp, wtype, n, k = st
    return apply(input=x, weight=qw, weight_scale=ss, weight_zp=zp, workspace=None, wtype=wtype,
                 output_size_per_partition=n, input_size_per_partition=k, bias=None)


def _arc_vwq_quantize(layer, mode):
    """layer.weight (BF16 [N, K], this TP rank's shard) -> Marlin uint8b128 / uint4b8, group 128, K zero-padded to a
    multiple of 128. False = not done (the layer stays BF16). Imports happen here, at load."""
    from vllm import _custom_ops as _arc_ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
    from vllm.model_executor.layers.quantization.utils.quant_utils import pack_quantized_values_into_int32
    from vllm.scalar_type import scalar_types

    w = layer.weight.data
    if w.dim() != 2 or w.dtype != torch.bfloat16 or w.numel() == 0 or not w.is_cuda:
        return False
    n, k = w.shape
    bits = 8 if mode == "int8" else 4
    wtype = scalar_types.uint8b128 if bits == 8 else scalar_types.uint4b8
    qmax, zero, group = 2 ** (bits - 1) - 1, 2 ** (bits - 1), 128
    kg = -(-k // group) * group
    q, s, deq = _arc_vwq_int(torch.nn.functional.pad(w.float(), (0, kg - k)), qmax, group)
    uq = (q + zero).to(torch.int32).t().contiguous()                       # [Kg, N], stored unsigned
    packed = pack_quantized_values_into_int32(uq, wtype, packed_dim=0).contiguous()
    del uq, q
    pn, pk = mu.marlin_padded_nk(n, kg, group)
    qw = _arc_ops.gptq_marlin_repack(mu.marlin_pad_qweight(packed, n, kg, pn, pk), size_k=pk, size_n=pn, num_bits=bits,
                                     is_a_8bit=False)
    ss = mu.marlin_permute_scales(mu.marlin_pad_scales(s.t().contiguous(), n, kg, pn, pk, group), size_k=pk,
                                  size_n=pn, group_size=group)
    del packed
    st = (mu.apply_gptq_marlin_linear, qw, ss, mu.marlin_make_empty(w.device), wtype, n, k)
    # the load-time check: Marlin GEMM == x @ dequantized weight (the padded columns included)
    gen = torch.Generator(device=w.device).manual_seed(0)   # (a private generator: the sampler's RNG untouched)
    x = torch.randn(8, k, device=w.device, dtype=torch.bfloat16, generator=gen)
    ref = x.float() @ deq[:, :k].t()
    gemm_err = ((_arc_vwq_mm(st, x).float() - ref).norm() / ref.norm().clamp(min=1e-30)).item()
    if not gemm_err < 0.02:
        raise RuntimeError(f"ARC_VISION_WQ={mode}: {getattr(layer, 'prefix', '?')} Marlin GEMM vs dequantized "
                           f"reference relative error {gemm_err:.4f} -- layout bug, refusing to serve")
    err = ((deq[:, :k] - w.float()).norm() / w.float().norm().clamp(min=1e-30)).item()
    del deq, ref
    layer._arc_vwq = st
    layer.weight = torch.nn.Parameter(qw, requires_grad=False)   # (the BF16 weight goes; qw is st's own tensor)
    t = _ARC_VWQ_TOTALS
    t["layers"] += 1
    t["bf16_bytes"] += n * k * 2
    t["bytes"] += qw.numel() * qw.element_size() + ss.numel() * ss.element_size()
    if __import__("os").environ.get("ARC_VISION_WQ_LOG") == "1":
        print(f"[arc_vision_wq] {getattr(layer, 'prefix', '?')} {mode} g{group} {n}x{k} (K padded to {kg}) weight_err "
              f"{err:.4f} gemm_check {gemm_err:.5f}", file=__import__("sys").stderr, flush=True)
    if t["layers"] % 16 == 0:
        logger.info("ARC_VISION_WQ=%s: %d vision linears so far, %.3f GiB BF16 -> %.3f GiB", mode, t["layers"],
                    t["bf16_bytes"] / 2**30, t["bytes"] / 2**30)
    return True


def _arc_vwq_install():
    mode = __import__("os").environ.get("ARC_VISION_WQ", "")
    if mode not in ("int8", "int4"):
        return
    cls = UnquantizedLinearMethod
    process0, apply0 = cls.process_weights_after_loading, cls.apply

    def process_weights_after_loading(self, layer):
        process0(self, layer)
        if getattr(layer, "_arc_vwq", None) is None and isinstance(layer, LinearBase) \\
                and _ARC_VWQ_RE.search(getattr(layer, "prefix", "") or ""):
            _arc_vwq_quantize(layer, mode)

    def apply(self, layer, x, bias=None):
        st = getattr(layer, "_arc_vwq", None)
        if st is None:
            return apply0(self, layer, x, bias)
        out = _arc_vwq_mm(st, x)
        return out if bias is None else out + bias

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply


_arc_vwq_install()
'''

MODEL = "vllm/models/qwen4_exp/nvidia/model.py"
MODEL_OLD = '''            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)
'''
MODEL_NEW = '''            orig_to_new_prefix={"visual.": None} if self.language_model_only else {},
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_QWEN4_EXP_IGNORED_MISSING_SUFFIXES.copy(),
        )
        loaded = loader.load_weights(weights, mapper=mapper)
        _arc_vision_drop(self)  ''' + MARK + '''
        return loaded
'''
MODEL_HELPER = '''


def _arc_vision_drop(model) -> None:  ''' + MARK + '''
    """ARC_VISION_DROP=1: on a pipeline stage other than the first, free the vision tower's weights (every TP rank its
    shard). The runner runs the encoder on the first stage only; this patch's gpu_model_runner edit skips the profile
    run's encoder pass on the others (kaggle/flashnext_patches/vision_tower_patch.py)."""
    import os as _os

    visual = getattr(model, "visual", None)
    if _os.environ.get("ARC_VISION_DROP") != "1" or not isinstance(visual, torch.nn.Module) \\
            or isinstance(visual, StageMissingLayer) or get_pp_group().is_first_rank:
        return
    freed = 0
    for p in visual.parameters():
        freed += p.numel() * p.element_size()
        # (on the CPU: kernel_warmup's qwen_vl_triton_warmup warms the ViT on EVERY stage but skips a tower whose
        # weights are off the accelerator, as with CPU offload -- left empty on the GPU, it read the freed pos_embed
        # and stage 2 died at boot, 1933467)
        p.data = torch.empty(0, dtype=p.dtype)
    torch.cuda.empty_cache()
    logger.info("ARC_VISION_DROP: pipeline stage %d never runs the vision encoder -- freed %.3f GiB of its weights",
                get_pp_group().rank_in_group, freed / 2**30)
'''

RUNNER = "vllm/v1/worker/gpu_model_runner.py"
RUNNER_OLD = '''    def profile_run(self) -> None:
        # Profile with multimodal encoder & encoder cache.
        if self.supports_mm_inputs:
'''
RUNNER_NEW = '''    def profile_run(self) -> None:
        # Profile with multimodal encoder & encoder cache.
        if self.supports_mm_inputs and not (  ''' + MARK + ''': not where ARC_VISION_DROP freed the tower
            __import__("os").environ.get("ARC_VISION_DROP") == "1" and not get_pp_group().is_first_rank
        ):
'''


def patch_linear(text: str) -> str:
    for need in LINEAR_NEEDS:
        if need not in text:
            raise ValueError(f"{LINEAR}: {need.strip()!r} not found")
    return text + LINEAR_BLOCK


def patch_model(text: str) -> str:
    if text.count(MODEL_OLD) != 1:
        raise ValueError(f"{MODEL}: Qwen4ExpForConditionalGeneration.load_weights anchor found {text.count(MODEL_OLD)} times")
    for need in ("\nlogger = ", "StageMissingLayer", "get_pp_group"):
        if need not in text:
            raise ValueError(f"{MODEL}: {need.strip()!r} not found")
    return text.replace(MODEL_OLD, MODEL_NEW) + MODEL_HELPER


def patch_runner(text: str) -> str:
    if text.count(RUNNER_OLD) != 1:
        raise ValueError(f"{RUNNER}: profile_run anchor found {text.count(RUNNER_OLD)} times")
    if "get_pp_group" not in text:
        raise ValueError(f"{RUNNER}: get_pp_group not imported")
    return text.replace(RUNNER_OLD, RUNNER_NEW)


def main() -> int:
    site = Path(sys.argv[1])
    todo = []
    for rel, fn in ((LINEAR, patch_linear), (MODEL, patch_model), (RUNNER, patch_runner)):
        p = site / rel
        text = p.read_text()
        if MARK in text:
            print(f"{rel}: already patched")
            continue
        try:
            new = fn(text)
        except ValueError as e:
            print(f"{e} -- nothing patched")
            return 1
        compile(new, str(p), "exec")
        todo.append((rel, p, new))
    for rel, p, new in todo:   # (all three checked before any file is written)
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_vision"))
        p.write_text(new)
        print(f"{rel}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
