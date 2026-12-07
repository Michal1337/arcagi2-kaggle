"""Fake-quantized tensor-parallel all-reduce: the numerics of an INT8 / FP8 all-reduce, without its kernel.

Found 2026-10-24 (the real-L4 v20 profile, probe_summary.json): stage 1 runs 53 custom all-reduces per decode step
(2 per layer + the n-gram embedding), ~104 us each over the L4s' PCIe host bridge (~4 GB/s, bandwidth-bound) =
5.4-5.7 ms of the 54.6 ms step. User: "do we need 53 cross device per step, maybe we can batch it or sth or try fp8".
They cannot be batched (each feeds the next layer); half the bytes would save ~2.5 ms of the binding stage, IF the
answers survive the quantization. This patch measures that first: with ARC_AR_FAKEQ=int8|fp8, every all-reduce of a
tensor-parallel group (unique_name "tp...") quantizes its input to the format per ARC_AR_FAKEQ_GROUP (128) elements
of the last dim -- symmetric INT8 (scale amax/127) or FP8 e4m3 (scale amax/448) -- and dequantizes it before the
usual BF16 all-reduce. Each rank quantizes its OWN partial sum, so both ranks reduce q(a) + q(b) and stay identical,
exactly what a real quantized all-reduce would compute. Pure torch ops: they trace into torch.compile and CUDA graphs.

    python3 ar_fakequant_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup; inert unless ARC_AR_FAKEQ is set)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ARC_AR_FAKEQ"
REL = "vllm/distributed/parallel_state.py"
HELPER = '''

''' + MARK + ''' (kaggle/flashnext_patches/ar_fakequant_patch.py): INT8 / FP8 all-reduce numerics, no kernel
import os as _arc_os
_ARC_AR_FAKEQ = _arc_os.environ.get("ARC_AR_FAKEQ", "")
_ARC_AR_FAKEQ_G = int(_arc_os.environ.get("ARC_AR_FAKEQ_GROUP", "128"))
if _ARC_AR_FAKEQ:   # (logged here: a print inside the traced forward would break vLLM's fullgraph torch.compile)
    print(f"ARC_AR_FAKEQ {_ARC_AR_FAKEQ} group {_ARC_AR_FAKEQ_G}: tensor-parallel all-reduce inputs fake-quantized",
          flush=True)


def _arc_ar_fakeq(x, group_name):
    """x quantized per _ARC_AR_FAKEQ_G elements of the last dim to INT8 / FP8 e4m3 and back (same dtype / shape)."""
    g = _ARC_AR_FAKEQ_G
    if x.dim() == 0 or x.shape[-1] % g:
        return x
    f = x.float().reshape(*x.shape[:-1], x.shape[-1] // g, g)
    amax = f.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    if _ARC_AR_FAKEQ == "int8":
        s = amax / 127.0
        y = torch.round(f / s).clamp(-127.0, 127.0) * s
    else:
        s = amax / 448.0
        y = (f / s).to(torch.float8_e4m3fn).to(torch.float32) * s
    return y.reshape(x.shape).to(x.dtype)
'''
EDITS = [
    (   # the helper after the module's imports (anchor: the first top-level def/class after them)
        "\n\n@dataclass\nclass GraphCaptureContext:",
        HELPER + "\n\n@dataclass\nclass GraphCaptureContext:",
    ),
    (
        "        # Bypass the function if we are using only 1 GPU.\n"
        "        if self.world_size == 1:\n"
        "            return input_\n"
        "\n"
        "        if self.use_custom_op_call:\n"
        "            return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)\n",
        "        # Bypass the function if we are using only 1 GPU.\n"
        "        if self.world_size == 1:\n"
        "            return input_\n"
        "\n"
        "        if _ARC_AR_FAKEQ and self.unique_name.startswith(\"tp\") and input_.dtype == torch.bfloat16:  " + MARK + "\n"
        "            input_ = _arc_ar_fakeq(input_, self.unique_name)\n"
        "        if self.use_custom_op_call:\n"
        "            return torch.ops.vllm.all_reduce(input_, group_name=self.unique_name)\n",
    ),
]


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text(encoding="utf-8")
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    for old, new in EDITS:
        if text.count(old) != 1:
            print(f"{REL}: anchor found {text.count(old)} times -- not patched: {old[:60]!r}")
            return 1
        text = text.replace(old, new)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text, encoding="utf-8")
    print(f"{REL}: patched ({len(EDITS)} edits)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
