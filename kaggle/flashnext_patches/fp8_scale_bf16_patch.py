"""The online FP8 per-tensor weight scale rounded UP to a BF16 value, for the layers that run on Marlin W8A16 only, and
only when the server runs with ARC_FP8_SCALE_BF16=1.

Why (2026-10-19): Marlin W8A16 (MarlinFP8ScaledMMLinearKernel) casts the per-tensor fp32 scale to BF16
(prepare_fp8_layer_for_marlin: weight_scale.to(layer.orig_dtype), marlin_utils_fp8.py:146), a systematic gain on every
output of the layer of up to +-0.39% (seen 0.9978-1.0032 on our projections, scripts/marlin_fp8_check.py). Rounded up
to the BF16 grid the cast is exact, and the weights still fit e4m3 (|w| / scale <= 448). Eden eval-120: Marlin
projections with the cast 99.17, with exact scales 104.50 (baseline mean 104.17).

Marlin-only (user 2026-10-19 "yes"): layers on the W8A8 kernels (cutlass) use the fp32 scale exactly, so rounding there
buys nothing and coarsens their FP8 grid by up to one BF16 step -- they keep vLLM's scale bit for bit, and the switch can
stay on in every config. Marlin layers = Fp8PerTensorOnlineLinearMethod with use_marlin (VLLM_DISABLED_KERNELS, or
online_fp8_dense_patch's ARC_ONLINE_FP8_DENSE_MARLIN override). Unset, nothing changes.

Two edits in vllm/model_executor/layers/quantization/online/fp8.py: a helper after _fp8_scale, and in
Fp8PerTensorOnlineLinearMethod.process_weights_after_loading the scale passed through it when the layer runs Marlin.

    python3 fp8_scale_bf16_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_scale backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# FP8_SCALE_BF16_PATCH"
REL = "vllm/model_executor/layers/quantization/online/fp8.py"
HELPER_ANCHOR = ("def _fp8_scale(amax: torch.Tensor) -> torch.Tensor:\n"
                 "    amax = amax.to(torch.float32)\n"
                 "    return amax / _fp8_max(amax.device)\n")
HELPER = ("\n"
          "\n"
          "def _arc_bf16_ceil(scale: torch.Tensor) -> torch.Tensor:  " + MARK + "\n"
          "    \"\"\"ARC_FP8_SCALE_BF16=1: the (positive) scale rounded up to the BF16 grid -- Marlin's BF16 cast is then exact.\"\"\"\n"
          "    if __import__(\"os\").environ.get(\"ARC_FP8_SCALE_BF16\") != \"1\":\n"
          "        return scale\n"
          "    bits = scale.contiguous().view(torch.int32)\n"
          "    return ((bits + 0xFFFF) & -0x10000).view(torch.float32)\n")
CALL_ANCHOR = ("        weight_scale = _fp8_scale(amax)\n"
               "        qweight, _ = ops.scaled_fp8_quant(layer.weight, scale=weight_scale)\n")
CALL = ("        weight_scale = _fp8_scale(amax)\n"
        "        if self.use_marlin:  " + MARK + " (Marlin layers only)\n"
        "            weight_scale = _arc_bf16_ceil(weight_scale)\n"
        "        qweight, _ = ops.scaled_fp8_quant(layer.weight, scale=weight_scale)\n")


def patch(text: str) -> str:
    for name, anchor in (("_fp8_scale", HELPER_ANCHOR), ("the per-tensor online scale call", CALL_ANCHOR)):
        if text.count(anchor) != 1:
            raise SystemExit(f"{REL}: {name} found {text.count(anchor)} times -- not patched")
    return text.replace(HELPER_ANCHOR, HELPER_ANCHOR + HELPER).replace(CALL_ANCHOR, CALL)


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    text = patch(text)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_scale"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
