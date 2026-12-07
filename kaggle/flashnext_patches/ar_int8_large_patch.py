"""A real INT8 tensor-parallel all-reduce for the LARGE (prefill-sized) messages: quantize, NCCL all-gather, dequantize
and sum -- half the bytes over the L4s' PCIe host bridge. Inert unless ARC_AR_INT8_MIN_BYTES is set.

Why (2026-10-28, the one-L4 bench + the real-L4 profile; user: "test EVERYTHING that can speed us up"): a 2,304-token
prefill chunk makes stage 1 run 53 all-reduces of ~12-13 MB. They are above the custom all-reduce's size limit, so they
go through NCCL at ~3.2 ms each (commbench, ~4 GB/s) = ~170 ms of a ~430 ms prefill step (a decode step is 54 ms);
full LB runs compute ~1.2 prompt tokens per generated token (traces), so prefill is ~20% of the GPU time. The numerics
are the ones ar_fakequant_patch measured (ARC_AR_FAKEQ=int8 on EVERY all-reduce: KL +0.3%, Eden 1925270; the
2026-10-27/28 eval-120 runs all ran it): each rank quantizes its OWN partial sum to symmetric INT8 with one FP32 scale
per 128 elements, both ranks sum q(a) + q(b) in the same order (FP32), so the replicated activations stay identical.
Here only messages of >= ARC_AR_INT8_MIN_BYTES take it (e.g. 8388609: exactly the ones the custom all-reduce refuses);
decode steps (KB-sized, CUDA-graph captured) never do.

How: CudaCommunicator.all_reduce first checks the size; if large: one Triton pass writes INT8 + scales into one byte
buffer (13 MB BF16 -> 6.6 MB), pynccl all_gather of the buffers (for TP2: each rank sends 6.6 MB instead of the ring
all-reduce's 13 MB), one Triton pass dequantizes every rank's buffer and sums them (FP32) into the BF16 output. Prefill
steps run outside CUDA graphs (larger than any capture size), so the NCCL call and the allocations are plain eager code
inside vLLM's opaque all_reduce custom op.

    python3 ar_int8_large_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_ari8 backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ARC_AR_INT8_LARGE"
REL = "vllm/distributed/device_communicators/cuda_communicator.py"
ANCHOR = "    def all_reduce(self, input_):\n        fi_ar_comm = self.fi_ar_comm\n"
HOOK = ("    def all_reduce(self, input_):\n"
        "        if _ARC_AR_I8_MIN and _arc_ar_i8_ok(self, input_):  " + MARK + "\n"
        "            return _arc_ar_int8_gather(self, input_)\n"
        "        fi_ar_comm = self.fi_ar_comm\n")
HELPER = '''

''' + MARK + ''' (kaggle/flashnext_patches/ar_int8_large_patch.py): INT8 all-gather all-reduce for large messages
import os as _arc_os
_ARC_AR_I8_MIN = int(_arc_os.environ.get("ARC_AR_INT8_MIN_BYTES", "0") or 0)
_ARC_AR_I8_G = 128


try:   # (module level: the JIT resolves `tl` from the kernels' globals; inert without triton)
    import triton as _arc_triton
    import triton.language as tl

    @_arc_triton.jit
    def _arc_ar_i8_quant(x_ptr, q_ptr, s_ptr, G: tl.constexpr):
        # one program per group of G elements: q = round(x / s) in [-127, 127], s = amax / 127 (FP32)
        r = tl.program_id(0)
        offs = r * G + tl.arange(0, G)
        x = tl.load(x_ptr + offs).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
        # ar_fakequant's exact numerics: s = amax / 127.0 with a Python scalar, which torch on CUDA computes as
        # amax * fl32(1/127) (div by a CPU scalar = multiply by its reciprocal; one ulp off amax / 127 in ~4.5% of
        # groups), then f / s tensor by tensor = IEEE division. Triton's FP32 `/` is div.full (~2 ulp): with BF16 inputs
        # exact .5 ties are frequent and moved to the other integer (v26x v2 check: 7.3e-4 of the elements; with
        # div_rn for both divisions: 1.1e-4, the scale)
        s = amax * 0.007874015718698502      # (fl32(1/127))
        y = tl.math.div_rn(x, tl.zeros_like(x) + s)
        q = tl.floor(y + 0.5)                     # round half to even, as torch.round (ar_fakequant's numerics):
        odd = (q - 2.0 * tl.floor(q * 0.5)) != 0.0   # a tie that landed on an odd value steps back by one
        q = tl.where(((q - y) == 0.5) & odd, q - 1.0, q)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        tl.store(q_ptr + offs, q.to(tl.int8))
        tl.store(s_ptr + r, s)

    @_arc_triton.jit
    def _arc_ar_i8_dequant_sum(buf_ptr, out_ptr, n_bytes_rank, n_q, WORLD: tl.constexpr, G: tl.constexpr):
        # out[group] = sum over ranks (in rank order) of q_rank * s_rank, FP32, stored BF16
        r = tl.program_id(0)
        offs = r * G + tl.arange(0, G)
        acc = tl.zeros((G,), dtype=tl.float32)
        for w in tl.static_range(WORLD):
            base = buf_ptr + w * n_bytes_rank
            q = tl.load(base.to(tl.pointer_type(tl.int8)) + offs).to(tl.float32)
            s = tl.load((base + n_q).to(tl.pointer_type(tl.float32)) + r)
            acc += q * s
        tl.store(out_ptr + offs, acc.to(tl.bfloat16))
except Exception as _arc_e:  # noqa: BLE001
    print(f"ARC_AR_INT8_LARGE unavailable: {_arc_e!r}", flush=True)
    _ARC_AR_I8_MIN = 0


def _arc_ar_i8_ok(comm, x):
    return (x.dtype == torch.bfloat16 and x.numel() * 2 >= _ARC_AR_I8_MIN and x.numel() % _ARC_AR_I8_G == 0
            and x.is_contiguous() and comm.pynccl_comm is not None and not comm.pynccl_comm.disabled
            and not torch.cuda.is_current_stream_capturing())


_ARC_AR_I8_USES = [0]


def _arc_ar_int8_gather(comm, x):
    g, world = _ARC_AR_I8_G, comm.world_size
    _ARC_AR_I8_USES[0] += 1
    if _ARC_AR_I8_USES[0] in (1, 1000):   # (eager prefill path: a log line is safe here)
        print(f"ARC_AR_INT8_LARGE: all-reduce #{_ARC_AR_I8_USES[0]} as INT8 all-gather, {x.numel() * 2} B, "
              f"world {world}", flush=True)
    n = x.numel()
    groups = n // g
    nb = n + groups * 4                                    # INT8 values, then one FP32 scale per group
    buf = torch.empty(nb, dtype=torch.uint8, device=x.device)
    # enable_fp_fusion=False: no FMA contraction -- acc += q * s rounds the product and the sum separately, as
    # ar_fakequant's torch ops (fused, exact cancellations left FP32 residues: 2.3e-5 of the elements, H100 1934716)
    _arc_ar_i8_quant[(groups,)](x, buf[:n].view(torch.int8), buf[n:].view(torch.float32), G=g, enable_fp_fusion=False)
    allb = torch.empty(world * nb, dtype=torch.uint8, device=x.device)
    comm.pynccl_comm.all_gather(allb, buf)
    out = torch.empty_like(x)
    _arc_ar_i8_dequant_sum[(groups,)](allb, out, nb, n, WORLD=world, G=g, enable_fp_fusion=False)
    return out
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text(encoding="utf-8")
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    if text.count(ANCHOR) != 1:
        print(f"{REL}: all_reduce anchor found {text.count(ANCHOR)} times -- not patched")
        return 1
    cls = text.index("\nclass CudaCommunicator(")
    text = text[:cls] + HELPER + text[cls:]
    text = text.replace(ANCHOR, HOOK, 1)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_ari8"))
    p.write_text(text, encoding="utf-8")
    print(f"{REL}: patched (helper + the all_reduce size check)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
