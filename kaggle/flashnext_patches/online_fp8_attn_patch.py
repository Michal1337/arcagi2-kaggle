"""FP8 for the attention + GDN projections of a ModelOpt Flash-Next checkpoint that leaves them BF16,
quantized while the weights load (no new checkpoint). Only when the server runs with ARC_ONLINE_FP8=1.

REAP-448 (boristown, modelopt_mixed) keeps self_attn and linear_attn BF16 ("exclude_modules"), while
primitive-ai's mixed checkpoint stores exactly those projections FP8 (per-channel weights, dynamic
per-token activations). ~2.5B parameters: ~2.5 GB of BF16 weight bytes saved over the 4 GPUs, i.e.
~0.6 GiB per GPU more KV cache. vLLM's online FP8 method (Fp8PerTensorOnlineLinearMethod: per-tensor
weight scale, per-token dynamic activations; L4 runs FP8 GEMMs natively) quantizes each layer as it
loads. Applies to the excluded LinearBase layers named
    *.self_attn.qkv_proj / .o_proj        (the 12 QSA layers)
    *.linear_attn.in_proj_qkvz / .out_proj (the 36 GDN layers; in_proj_ba stays BF16, as in the mixed one)
everything else keeps its method (embeddings, lm_head, gates, shared experts, indexer, vision).

    python3 online_fp8_attn_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ONLINE_FP8_ATTN_PATCH"
REL = "vllm/model_executor/layers/quantization/modelopt.py"
OLD = ("        if self.is_layer_excluded(prefix):\n"
       "            if isinstance(layer, (LinearBase, ParallelLMHead)):\n"
       "                return UnquantizedLinearMethod()\n")
NEW = ("        if self.is_layer_excluded(prefix):\n"
       "            if (__import__('os').environ.get('ARC_ONLINE_FP8') == '1'  " + MARK + "\n"
       "                    and isinstance(layer, LinearBase)\n"
       "                    and __import__('re').search(r'\\.(self_attn\\.(qkv_proj|o_proj)|linear_attn\\.'\n"
       "                                                r'(in_proj_qkvz|out_proj))$', prefix)):\n"
       "                from vllm.model_executor.layers.quantization.online.fp8 import (\n"
       "                    Fp8PerTensorOnlineLinearMethod)\n"
       "                return Fp8PerTensorOnlineLinearMethod()\n"
       "            if isinstance(layer, (LinearBase, ParallelLMHead)):\n"
       "                return UnquantizedLinearMethod()\n")


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    n = text.count(OLD)
    if n == 0:
        print(f"{REL}: anchor not found -- not patched")
        return 1
    text = text.replace(OLD, NEW)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text)
    print(f"{REL}: patched ({n} excluded-layer branches)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
