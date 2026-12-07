"""torch.cuda.empty_cache() once warm-up is over (2026-10-22; user: "you can prepare the kaggle code, also include the
torch.cuda.empty_cache()").

Kaggle v19 (28 sessions on a 1.90M-token pool) scored 0.00: the real-L4 probe had tested that config only after a warm
boot, and a cold first boot (torch.compile, Triton autotune, FlashInfer JIT) leaves stage 2 ~380 MiB less free memory.
Whatever of that the PyTorch caching allocator still holds unallocated after the boot (autotune benchmark tensors, compile
temporaries, the dummy runs' activations) only goes back to the driver when an allocation fails or empty_cache() runs;
until then NCCL, cuBLAS workspaces and JIT-loaded modules cannot use it. With ARC_EMPTY_CACHE_AFTER_WARMUP=1 each worker
runs gc.collect() + torch.cuda.empty_cache() at the end of Worker.compile_or_warm_up_model (vllm/v1/worker/gpu_worker.py:
after the CUDA graph capture and the last rank's sampler warm-up, before the GC heap is frozen) and logs one
"EMPTY_CACHE" line: the device's free MiB and PyTorch's reserved / allocated MiB before and after. The CUDA graphs' private
pools and live tensors are untouched. The sampler warm-up's buffers go back too (vLLM keeps them reserved against
fragmentation; at 28 sessions they are ~50 MB). Without ARC_EMPTY_CACHE_AFTER_WARMUP nothing changes.

    python3 empty_cache_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_empty_cache backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# EMPTY_CACHE_PATCH"
REL = "vllm/v1/worker/gpu_worker.py"
OLD = '''        # Freeze the worker heap so the GC won't scan static objects
        # (model weights, KV caches, CUDA graphs) during inference.
        freeze_gc_heap()
'''
NEW = '''        _arc_empty_cache_after_warmup()  ''' + MARK + '''
''' + OLD
TAIL = '''

''' + MARK + ''': torch.cuda.empty_cache() after warm-up (kaggle/flashnext_patches/empty_cache_patch.py)
def _arc_empty_cache_after_warmup() -> None:
    import gc as _gc
    import os as _os

    if _os.environ.get("ARC_EMPTY_CACHE_AFTER_WARMUP") != "1":
        return
    mib = 1 << 20

    def _state():
        free, _total = torch.cuda.mem_get_info()
        return free // mib, torch.cuda.memory_reserved() // mib, torch.cuda.memory_allocated() // mib

    before = _state()
    _gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    after = _state()
    logger.info(
        "EMPTY_CACHE after warm-up: device free %d -> %d MiB (+%d), PyTorch reserved %d -> %d MiB, allocated %d -> %d MiB",
        before[0], after[0], after[0] - before[0], before[1], after[1], before[2], after[2],
    )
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
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_empty_cache"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
