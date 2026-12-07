"""Weight-only INT8 / INT4 / NVFP4 (Marlin W8A16 / W4A16) instead of the per-tensor online FP8 for the layers that
online_fp8_attn_patch and online_fp8_dense_patch quantize while the weights load (no new checkpoint). Only when the
server runs with ARC_WQ=int8 | int4 | nvfp4; unset, nothing changes.

Why (2026-10-21; user "but shouldnt we quantize them offline?", "doesnt this give more kv cache?", "do that"): the
online per-tensor FP8 of the attention / GDN projections is the largest single drift in the KL probe (cur18 0.0355 vs
0.0151 with BF16 projections, floor ~0.013), and FP8's error is set by its 3-bit mantissa (~3.75% relative, per-channel
scales do not help). Offline FP8 would be the same bytes and the same error, and this vLLM's block FP8 for linears
(FP8_PB_WO) is W8A8. Instead:
    int8   symmetric INT8, one BF16 scale per 128 inputs (uint8b128 on Marlin): ~4-6x less weight error than FP8 at
           the same bytes (+1.6% for the scales) -- the quality arm;
    int4   the same at 4 bits (uint4b8, group 128): ~0.52 B/param -- a memory arm;
    nvfp4  NVFP4 (E2M1, FP8 E4M3 scale per 16, one FP32 global per layer partition; the FP4 Marlin kernel, BF16
           activations), quantized with vLLM's ref_nvfp4_quant recipe as in mtp_nvfp4_convert.py: ~0.56 B/param --
           a memory arm. Either 4-bit arm frees ~0.44 B/param of the FP8 bytes on the GPUs that hold the layers.
ARC_WQ_GROUP = the INT modes' group (default 128; 32 / 64; -1 = per output channel -- the unit test's INT8 g128 GEMMs
were ~3x slower than g-1 on the narrow layers, scripts/eden/online_wq_unit.py).
ARC_WQ_SCOPE = all (default: every layer the two FP8 patches route here) | proj (the target model's attention / GDN
projections only: *.self_attn.qkv_proj / o_proj, *.linear_attn.in_proj_qkvz / out_proj, not mtp.*) | dense (the rest:
hyper-connection mixers, shared experts, the MTP layer). Out-of-scope layers keep the FP8 path untouched.

Every quantized layer is checked once at load: a random BF16 batch through the Marlin GEMM vs the same batch times the
dequantized weight (relative error must be < 2%, else the server fails to start), and its weight error vs the original
BF16 is logged next to the per-tensor FP8 error of the same weight (ARC_WQ_LOG=1, stderr; plus running totals of the
bytes FP8 would have used and the bytes used).

One edit: appended to vllm/model_executor/layers/quantization/online/fp8.py, a block that (with ARC_WQ set when the
module is imported) wraps Fp8PerTensorOnlineLinearMethod's create_weights / process_weights_after_loading / apply; the
online_fp8_dense_patch subclass (pad-row zeroing, the Marlin override) reaches them through super().

    python3 online_wq_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_wq backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ONLINE_WQ_PATCH"
REL = "vllm/model_executor/layers/quantization/online/fp8.py"
BLOCK = '''


''' + MARK + ''': weight-only INT8 / INT4 / NVFP4 on Marlin (kaggle/flashnext_patches/online_wq_patch.py)
_ARC_WQ_PROJ = __import__("re").compile(r"\\.(self_attn\\.(qkv_proj|o_proj)|linear_attn\\.(in_proj_qkvz|out_proj))$")
_ARC_WQ_MTP = __import__("re").compile(r"(^|\\.)mtp\\.")
_ARC_WQ_TOTALS = {"layers": 0, "fp8_bytes": 0, "bytes": 0}
_ARC_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _arc_wq_in_scope(prefix):
    scope = __import__("os").environ.get("ARC_WQ_SCOPE", "all")
    proj = bool(_ARC_WQ_PROJ.search(prefix)) and not _ARC_WQ_MTP.search(prefix)
    return scope == "all" or (scope == "proj" and proj) or (scope == "dense" and not proj)


def _arc_cast_to_fp4(x):   # vLLM nvfp4_emulation_utils.cast_to_fp4 (its rounding boundaries)
    sign = torch.sign(x)
    x = torch.abs(x)
    x[(x >= 0.0) & (x <= 0.25)] = 0.0
    x[(x > 0.25) & (x < 0.75)] = 0.5
    x[(x >= 0.75) & (x <= 1.25)] = 1.0
    x[(x > 1.25) & (x < 1.75)] = 1.5
    x[(x >= 1.75) & (x <= 2.5)] = 2.0
    x[(x > 2.5) & (x < 3.5)] = 3.0
    x[(x >= 3.5) & (x <= 5.0)] = 4.0
    x[x > 5.0] = 6.0
    return x * sign


def _arc_nvfp4(wf):
    """vLLM ref_nvfp4_quant with global_scale = 1 / scale_2, scale_2 = amax / (6 * 448): (packed U8 [N, K/2], low
    nibble = even element; FP8 E4M3 block scales [N, K/16]; scale_2 FP32 []; the dequantized weight FP32 [N, K])."""
    n, k = wf.shape
    scale_2 = (wf.abs().amax() / (6.0 * 448.0)).clamp(min=1e-12).to(torch.float32)
    gs = 1.0 / scale_2
    e2m1 = torch.tensor(_ARC_E2M1, device=wf.device)
    packed = torch.empty(n, k // 2, dtype=torch.uint8, device=wf.device)
    scales = torch.empty(n, k // 16, dtype=torch.float8_e4m3fn, device=wf.device)
    deq = torch.empty_like(wf)
    for r in range(0, n, 2048):
        xb = wf[r:r + 2048].reshape(-1, k // 16, 16)
        vec_max = xb.abs().amax(-1, keepdim=True)
        scale = (gs * (vec_max / 6.0)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        inv = scale.float() / gs
        out_scale = torch.where(inv == 0, torch.zeros_like(inv), 1.0 / inv)
        q = _arc_cast_to_fp4((xb * out_scale).clamp(-6.0, 6.0))
        deq[r:r + 2048] = (q * inv).reshape(-1, k)
        q = q.reshape(-1, k)
        codes = ((q < 0).to(torch.uint8) << 3) | torch.bucketize(q.abs(), e2m1).to(torch.uint8)
        packed[r:r + 2048] = codes[:, 0::2] | (codes[:, 1::2] << 4)
        scales[r:r + 2048] = scale.squeeze(-1)
    return packed, scales, scale_2, deq


def _arc_wq_quantize(method, layer):
    """Quantize layer.weight (BF16 [N, K]) to method._arc_wq and repack it for Marlin; False = not supported here
    (the caller keeps the FP8 path). Imports happen here, at load: the forward only calls what is stashed on method."""
    from vllm.model_executor.layers.quantization.utils import marlin_utils as mu
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import apply_fp4_marlin_linear
    from vllm.model_executor.layers.quantization.utils.quant_utils import pack_quantized_values_into_int32
    from vllm.scalar_type import scalar_types
    method._arc_fp4_linear, method._arc_int_linear = apply_fp4_marlin_linear, mu.apply_gptq_marlin_linear
    mode = method._arc_wq
    w = layer.weight.data
    n, k = w.shape
    if getattr(layer, "bias", None) is not None or w.dtype != torch.bfloat16 or k % 16:
        return False
    wf = w.float()
    if mode == "nvfp4":
        from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import prepare_fp4_layer_for_marlin
        packed, scales, scale_2, deq = _arc_nvfp4(wf)
        group = 16
        layer.weight = torch.nn.Parameter(packed, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
        layer.weight_global_scale = torch.nn.Parameter(scale_2, requires_grad=False)
        layer.params_dtype = w.dtype
        prepare_fp4_layer_for_marlin(layer)
        nbytes = n * k // 2 + n * k // 16
    else:
        bits = 8 if mode == "int8" else 4
        method._arc_wtype = scalar_types.uint8b128 if bits == 8 else scalar_types.uint4b8
        qmax, bias = 2 ** (bits - 1) - 1, 2 ** (bits - 1)
        group = int(__import__("os").environ.get("ARC_WQ_GROUP", "128"))   # (-1 = one scale per output channel)
        group = group if group > 0 and k % group == 0 else -1
        wg = wf.reshape(n, k // group, group) if group > 0 else wf.reshape(n, 1, k)
        s = (wg.abs().amax(-1) / qmax).clamp(min=1e-12).to(torch.bfloat16)          # [N, groups]
        q = torch.round(wg / s.float().unsqueeze(-1)).clamp(-qmax, qmax)
        deq = (q * s.float().unsqueeze(-1)).reshape(n, k)
        uq = (q.reshape(n, k) + bias).to(torch.int32).t().contiguous()                # [K, N], stored unsigned
        packed = pack_quantized_values_into_int32(uq, method._arc_wtype, packed_dim=0).contiguous()
        del uq, q
        pn, pk = mu.marlin_padded_nk(n, k, group)
        qw = ops.gptq_marlin_repack(mu.marlin_pad_qweight(packed, n, k, pn, pk), size_k=pk, size_n=pn,
                                    num_bits=bits, is_a_8bit=False)
        ss = mu.marlin_permute_scales(mu.marlin_pad_scales(s.t().contiguous(), n, k, pn, pk, group), size_k=pk,
                                      size_n=pn, group_size=group)
        layer.weight = torch.nn.Parameter(qw, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(ss, requires_grad=False)
        layer._arc_wq_zp = mu.marlin_make_empty(w.device)
        nbytes = n * k * bits // 8 + s.numel() * 2
    layer._arc_wq_nk = (n, k)
    layer.input_scale = None
    # the load-time check: Marlin GEMM == x @ dequantized weight
    gen = torch.Generator(device=w.device).manual_seed(0)   # (a private generator: the sampler's RNG untouched)
    x = torch.randn(8, k, device=w.device, dtype=torch.bfloat16, generator=gen)
    ref = x.float() @ deq.t()
    out = _arc_wq_apply(method, layer, x, None).float()
    gemm_err = ((out - ref).norm() / ref.norm().clamp(min=1e-30)).item()
    if not gemm_err < 0.02:
        raise RuntimeError(f"ARC_WQ={mode}: {getattr(layer, 'prefix', '?')} Marlin GEMM vs dequantized reference "
                           f"relative error {gemm_err:.4f} -- layout bug, refusing to serve")
    t = _ARC_WQ_TOTALS
    t["layers"] += 1
    t["fp8_bytes"] += n * k
    t["bytes"] += nbytes
    if __import__("os").environ.get("ARC_WQ_LOG") == "1":
        norm = wf.norm().clamp(min=1e-30)
        err = ((deq - wf).norm() / norm).item()
        fs = (wf.abs().amax() / 448.0).clamp(min=1e-12)
        fp8_err = (((wf / fs).to(torch.float8_e4m3fn).float() * fs - wf).norm() / norm).item()
        print(f"[arc_wq] {getattr(layer, 'prefix', '?')} {mode} g{group} {n}x{k} weight_err {err:.4f} "
              f"(fp8 per-tensor {fp8_err:.4f}) gemm_check {gemm_err:.5f} | {t['layers']} layers, "
              f"{t['bytes'] / 2**30:.3f} GiB vs FP8 {t['fp8_bytes'] / 2**30:.3f} GiB",
              file=__import__("sys").stderr, flush=True)
    return True


def _arc_wq_apply(method, layer, x, bias):
    n, k = layer._arc_wq_nk
    if method._arc_wq == "nvfp4":
        return method._arc_fp4_linear(input=x, weight=layer.weight, weight_scale=layer.weight_scale,
                                      weight_global_scale=layer.weight_global_scale, workspace=None, size_n=n,
                                      size_k=k, bias=bias)
    return method._arc_int_linear(input=x, weight=layer.weight, weight_scale=layer.weight_scale,
                                  weight_zp=layer._arc_wq_zp, workspace=None, wtype=method._arc_wtype,
                                  output_size_per_partition=n, input_size_per_partition=k, bias=bias)


def _arc_wq_install():
    mode = __import__("os").environ.get("ARC_WQ", "")
    if mode not in ("int8", "int4", "nvfp4"):
        return
    cls = Fp8PerTensorOnlineLinearMethod
    create0, process0, apply0 = cls.create_weights, cls.process_weights_after_loading, cls.apply

    def create_weights(self, layer, *args, **kwargs):
        create0(self, layer, *args, **kwargs)
        self._arc_wq = mode if _arc_wq_in_scope(getattr(layer, "prefix", "") or "") else None

    def process_weights_after_loading(self, layer):
        if getattr(self, "_arc_wq", None) is None:
            return process0(self, layer)
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if not _arc_wq_quantize(self, layer):
            self._arc_wq = None
            return process0(self, layer)
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer, x, bias=None):
        if getattr(self, "_arc_wq", None) is None:
            return apply0(self, layer, x, bias)
        return _arc_wq_apply(self, layer, x, bias)

    cls.create_weights = create_weights
    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply


_arc_wq_install()
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    for need in ("class Fp8PerTensorOnlineLinearMethod(", "\nimport torch\n", "\nfrom vllm import _custom_ops as ops\n"):
        if need not in text:
            print(f"{REL}: {need.strip()} not found -- not patched")
            return 1
    text = text + BLOCK
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_wq"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
