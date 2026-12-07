"""Router statistics from real traffic, for expert-pruning masks (user 2026-10-30: pruning as arcagi3 does it).

With ARC_ROUTER_STATS=FILE every MoE router call adds, per layer and routed expert, into float64 buffers on the GPU
(index_add_, so CUDA graphs capture it like any other op; padded rows carry id -1 and are skipped):
    row 0  routings (top-k picks of the expert)
    row 1  router mass (the sum of the expert's renormalized top-k weights)
    row 2  [calls, routed rows, 0, ...]
    row 3  top-1 picks (the expert had the row's largest weight)
    rows 4-7  picks by weight: <= 0.1, (0.1, 0.25], (0.25, 0.4], > 0.4
A daemon thread writes {"t": time, "stats": {layer name: [8, E]}} to FILE every ARC_ROUTER_STATS_EVERY seconds (60),
cumulative since startup, and keeps every dump (float32) in FILE.snaps/<epoch seconds>.pt. The format is arcagi3's
dev-router-stats, so its pruning tools (scripts/local/prune) read it unchanged. Layer names are the FusedMoE layer
names ("...layers.N.mlp.experts"; the MTP draft's own "mtp..." name). Under TP the router's logits are replicated,
so only global rank 0 counts and writes. With ARC_EXPERT_MASK the masked experts are never picked: the columns stay
original expert ids (with ARC_EXPERT_PRUNE they are the loaded model's numbering). Without ARC_ROUTER_STATS nothing
changes. Edits vllm_topk_softmax: the CUDA op's path and, when arcagi3's router-topk-triton is applied, its Triton
path -- so this runs after the arc3 step (registry: after_arc3).

    python3 router_stats_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# ROUTER_STATS_PATCH"
REL = "vllm/model_executor/layers/fused_moe/router/fused_topk_router.py"
HELPER_AT = "\n\ndef _get_padding_mask(num_tokens: int) -> torch.Tensor | None:\n"
HELPER = '''

''' + MARK + ''': router statistics (kaggle/flashnext_patches/router_stats_patch.py)
_ARC_RSTATS: dict = {}
_ARC_RSTATS_RANK = [None]


def _arc_router_stats(topk_indices, topk_weights, num_experts):
    import os
    import sys as _sys

    path = os.environ.get("ARC_ROUTER_STATS")
    if not path or not topk_indices.is_cuda or topk_indices.dim() != 2:
        return
    if _ARC_RSTATS_RANK[0] is None:
        dist = torch.distributed
        _ARC_RSTATS_RANK[0] = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    if _ARC_RSTATS_RANK[0] != 0:
        return
    fr, name = _sys._getframe(1), None
    for _ in range(40):
        if fr is None:
            break
        s = fr.f_locals.get("self")
        n = getattr(s, "layer_name", None) if s is not None else None
        if isinstance(n, str) and "experts" in n:
            name = n
            break
        fr = fr.f_back
    name = name or f"unknown_{num_experts}"
    buf = _ARC_RSTATS.get(name)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return  # (a layer first seen while capturing: not counted)
        buf = _ARC_RSTATS[name] = torch.zeros(8, num_experts, dtype=torch.float64, device=topk_indices.device)
        if len(_ARC_RSTATS) == 1:
            _arc_router_stats_thread(path, topk_indices.device)
    ids = topk_indices.reshape(-1).long()
    w = topk_weights.reshape(-1).double()
    valid = ((ids >= 0) & (ids < num_experts)).double()
    ids = ids.clamp(0, num_experts - 1)
    buf[0].index_add_(0, ids, valid)
    # (padded rows' weights can be NaN, and NaN * 0 is NaN: clamped to expert 0 they poisoned its mass, 2026-10-31)
    buf[1].index_add_(0, ids, torch.where(valid > 0, w, torch.zeros_like(w)))
    buf[2, 0:1].add_(1.0)
    buf[2, 1:2].add_((topk_indices[:, 0] >= 0).sum().double())
    top = topk_weights.argmax(1, keepdim=True)
    ids1 = topk_indices.gather(1, top).reshape(-1).long()
    buf[3].index_add_(0, ids1.clamp(0, num_experts - 1), ((ids1 >= 0) & (ids1 < num_experts)).double())
    bins = (w > 0.1).long() + (w > 0.25).long() + (w > 0.4).long()
    buf.view(-1).index_add_(0, (4 + bins) * num_experts + ids, valid)


def _arc_capture_guard():
    """A condition counting the CUDA graph captures in progress (torch.cuda.CUDAGraph.capture_begin .. capture_end:
    torch.cuda.graph() and vLLM's breakable graphs both go through them). The dump thread's CUDA calls (stream, pinned
    copies, synchronize) during a global-mode capture in the main thread invalidate that capture (an arcagi3 server
    start failed so, 10-30): the thread waits for no capture and holds the condition while it copies, so no capture
    starts mid-copy. (arcagi3's runtime_patches/dev/gen_router_stats_patch.py)"""
    import threading

    G = torch.cuda.CUDAGraph
    if getattr(G, "_arc_capture_cv", None) is not None:
        return G._arc_capture_cv
    cv = threading.Condition()
    cv.n = 0
    begin, end = G.capture_begin, G.capture_end

    def capture_begin(self, *args, **kwargs):
        with cv:
            cv.n += 1
        try:
            return begin(self, *args, **kwargs)
        except BaseException:
            with cv:
                cv.n -= 1
                cv.notify_all()
            raise

    def capture_end(self):
        try:
            return end(self)
        finally:
            with cv:
                cv.n = max(0, cv.n - 1)
                cv.notify_all()

    G.capture_begin, G.capture_end, G._arc_capture_cv = capture_begin, capture_end, cv
    return cv


def _arc_router_stats_thread(path, device):
    import os
    import threading
    import time

    cv = _arc_capture_guard()  # (installed here, in the main thread, at an eager call: no capture in progress)

    def run():
        stream = None
        every = float(os.environ.get("ARC_ROUTER_STATS_EVERY", "60"))
        while True:
            time.sleep(every)
            try:
                with cv:
                    if not cv.wait_for(lambda: cv.n == 0, timeout=every):
                        continue  # (a capture that long: skip this dump)
                    if stream is None:
                        torch.cuda.set_device(device)
                        stream = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(stream):
                        snap = {k: v.to("cpu", non_blocking=True) for k, v in list(_ARC_RSTATS.items())}
                    stream.synchronize()
                now = time.time()
                torch.save({"t": now, "stats": snap}, path + ".tmp")
                os.replace(path + ".tmp", path)
                os.makedirs(path + ".snaps", exist_ok=True)
                torch.save({"t": now, "stats": {k: v.float() for k, v in snap.items()}},
                           os.path.join(path + ".snaps", f"{int(now)}.pt"))
            except Exception:  # noqa: BLE001 -- statistics never break serving
                pass

    threading.Thread(target=run, daemon=True, name="arc-router-stats").start()
'''
CALL = "_arc_router_stats(topk_indices, topk_weights, gating_output.shape[1])  " + MARK + "\n"
# the CUDA op's path (every runtime) and router-topk-triton's early return (when arc3 applied it)
CUDA_OLD = ("        is_padding=_get_padding_mask(topk_indices.shape[0]),\n    )\n\n    return topk_weights, topk_indices\n"
            "\n\ndef vllm_topk_sigmoid(")
CUDA_NEW = ("        is_padding=_get_padding_mask(topk_indices.shape[0]),\n    )\n    " + CALL +
            "\n    return topk_weights, topk_indices\n\n\ndef vllm_topk_sigmoid(")
TRITON_OLD = "        return topk_weights, topk_indices\n    ops.topk_softmax(\n"
TRITON_NEW = "        " + CALL + "        return topk_weights, topk_indices\n    ops.topk_softmax(\n"


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    for old in (HELPER_AT, CUDA_OLD):
        if text.count(old) != 1:
            print(f"{REL}: anchor found {text.count(old)} times -- not patched: {old.strip()[:60]!r}")
            return 1
    triton = text.count(TRITON_OLD)
    if triton > 1:
        print(f"{REL}: the router-topk-triton anchor found {triton} times -- not patched")
        return 1
    text = text.replace(HELPER_AT, HELPER + HELPER_AT, 1).replace(CUDA_OLD, CUDA_NEW, 1)
    if triton:
        text = text.replace(TRITON_OLD, TRITON_NEW, 1)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text)
    print(f"{REL}: patched (CUDA op path{' + router-topk-triton path' if triton else ''})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
