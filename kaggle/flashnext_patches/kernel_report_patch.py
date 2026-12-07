"""Which GEMM / MoE kernel every quantized layer runs, logged once per worker after warm-up (2026-10-22; user: "also
ensure we are using correct kernels everywhere").

vLLM logs each kernel CHOICE once per process ("Selected MarlinFP8ScaledMMLinearKernel for Fp8PerTensorOnlineLinearMethod",
"Using 'MARLIN' NvFp4 MoE backend"), but not what each layer ended up with: online_wq_patch (ARC_WQ=int8) swaps the FP8
Marlin path for INT8 Marlin after that line is printed and logs nothing by default, a layer it cannot take (bias, not
BF16, K % 16) silently stays FP8, and the MTP draft's experts are NVFP4 or FP8 depending on the overlay. With
ARC_KERNEL_REPORT=1 each worker walks the target model and the MTP draft at the end of Worker.compile_or_warm_up_model
(vllm/v1/worker/gpu_worker.py, before the GC heap is frozen; nothing traced) and prints one "KERNEL_REPORT" line per
(model part, layer class, quant method, kernel) group with its layer count and one example prefix:
    KERNEL_REPORT pp1 tp0 | target QKVParallelLinear Fp8PerTensorOnlineLinearMethod -> ARC_WQ int8 uint8b128: 11 (...)
kernel = ARC_WQ <mode> <Marlin type> for online_wq layers, else the class of the method's fp8_linear / kernel /
moe_kernel (for a fused-MoE kernel, its experts implementation). Without ARC_KERNEL_REPORT nothing changes.

    python3 kernel_report_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_kernel_report backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# KERNEL_REPORT_PATCH"
REL = "vllm/v1/worker/gpu_worker.py"
OLD = '''        # Freeze the worker heap so the GC won't scan static objects
        # (model weights, KV caches, CUDA graphs) during inference.
        freeze_gc_heap()
'''
NEW = '''        _arc_kernel_report(self)  ''' + MARK + '''
''' + OLD
TAIL = '''

''' + MARK + ''': the kernel each quantized layer runs (kaggle/flashnext_patches/kernel_report_patch.py)
def _arc_kernel_desc(obj, depth=0):
    """A kernel object's name; for a fused-MoE kernel wrapper, the experts implementation inside it."""
    name = type(obj).__name__
    if depth < 2 and ("FusedMoEKernel" in name or "Modular" in name or "Monolithic" in name):
        for value in vars(obj).values():
            inner = type(value).__name__
            if "Experts" in inner or "Marlin" in inner or "FusedMoEKernel" in inner or "Impl" in inner:
                return _arc_kernel_desc(value, depth + 1)
    return name


def _arc_kernel_report(worker) -> None:
    import os as _os

    if _os.environ.get("ARC_KERNEL_REPORT") != "1":
        return
    try:
        _arc_kernel_report_lines(worker)
    except Exception as e:  # noqa: BLE001 (a report must never stop the server)
        logger.warning("KERNEL_REPORT failed: %r", e)


def _arc_kernel_report_lines(worker) -> None:
    import collections as _collections

    try:
        from vllm.distributed import get_pp_group, get_tp_group

        where = f"pp{get_pp_group().rank_in_group} tp{get_tp_group().rank_in_group}"
    except Exception:  # noqa: BLE001
        where = "?"
    runner = worker.model_runner
    parts = [("target", runner.get_model())]
    drafter = getattr(getattr(runner, "drafter", None), "model", None) \\
        or getattr(getattr(runner, "speculator", None), "model", None)   # (V1 runner: drafter; V2: speculator)
    if drafter is not None:
        parts.append(("draft", drafter))
    groups = _collections.OrderedDict()
    for part, model in parts:
        for prefix, module in model.named_modules():
            qm = getattr(module, "quant_method", None)
            if qm is None:
                continue
            if getattr(qm, "_arc_wq", None):
                kernel = f"ARC_WQ {qm._arc_wq} {getattr(qm, '_arc_wtype', '')}".strip()
            else:
                kernel = next((_arc_kernel_desc(getattr(qm, a)) for a in ("fp8_linear", "kernel", "moe_kernel")
                               if getattr(qm, a, None) is not None), "-")
            key = (part, type(module).__name__, type(qm).__name__, kernel)
            n, example = groups.get(key, (0, prefix))
            groups[key] = (n + 1, example)
    for (part, kind, method, kernel), (n, example) in groups.items():
        logger.info("KERNEL_REPORT %s | %s %s %s -> %s: %d (%s)", where, part, kind, method, kernel, n, example)
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    if text.count(OLD) != 1:
        print(f"{REL}: anchor found {text.count(OLD)} times -- not patched")
        return 1
    text = text.replace(OLD, NEW) + TAIL
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_kernel_report"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
