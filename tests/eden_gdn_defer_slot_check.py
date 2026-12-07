"""GPU check of gdn_defer_slot_patch: the deferred verify + our slot-driven deferred commit against the per-step slot
commit (recoverssm_pp_patch), bitwise, over many random steps (arcagi3's dev/test_defer_scale.py method):
  - every window output (it depends on the true running state: the history replay is exact or this fails);
  - every mamba block-boundary checkpoint block either path wrote (align mode, small blocks);
  - every decode-tail checkpoint block (decode_tail_patch's record_tail targets inside / at the end of a window);
  - pipeline order: two slot groups whose batches interleave, each committed one batch late (a non-last PP stage:
    batch N+1's forward runs before batch N's commit).
Run on a GPU with the patched runtime first on PYTHONPATH (kaggle + cache + defer groups) and VLLM_ARC3_GDN_DEFER=8:
    python tests/eden_gdn_defer_slot_check.py
"""
import sys
from types import SimpleNamespace

import torch

import vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm as gr

assert gr.ARC3_DEFER_HIST > 0, "set VLLM_ARC3_GDN_DEFER"
assert hasattr(gr, "_arc_defer_slot_flush_kernel"), "gdn_defer_slot_patch not applied"
dev = "cuda"
H, HV, K, V, W = 8, 24, 128, 128, 4      # one TP2 rank's GDN heads; window = 1 + 3 MTP drafts
SLOTS, BLOCKS = 48, 64 + 48 * 64 + 4096


class Path:
    """One side: its states, records, (history), context and slot store."""

    def __init__(self, state0, defer: bool):
        self.state = state0.clone()
        self.rec = gr.allocate_gdn_recoverssm_records(SLOTS, H, HV, K, V, W, dev)
        self.hist = gr.allocate_gdn_defer_history(SLOTS, H, HV, K, V, gr.ARC3_DEFER_HIST, dev) if defer else None
        layer = SimpleNamespace(kv_cache=(None, self.state), recoverssm_records=self.rec, arc3_defer_hist=self.hist)
        self.ctx = gr.GDNRecoverSSMCommitContext.create([layer])
        assert (self.ctx.defer is not None) == defer
        self.store = self.ctx.slot_store()


def run(align: bool, tails: bool, interleave: bool, steps: int, block_size: int, seed: int) -> int:
    torch.manual_seed(seed)
    gr.ARC3_ROW_SLOT[0] = None
    gr.ARC3_HIST_LENGTHS.clear()
    state0 = (torch.randn(BLOCKS, HV, V, K, device=dev) * 0.05).to(torch.bfloat16)
    a_side, b_side = Path(state0, False), Path(state0, True)
    A_log = torch.randn(HV, device=dev) * 0.5
    dt_bias = torch.randn(HV, device=dev) * 0.5
    group_sizes = (12, 10) if interleave else (22,)
    slots_all = torch.randperm(SLOTS, device=dev)[: sum(group_sizes)].to(torch.int32)
    groups, start = [], 0
    for g, n in enumerate(group_sizes):
        slots = slots_all[start:start + n]
        start += n
        groups.append(dict(
            slots=slots, n=n,
            running=torch.arange(1 + start - n, 1 + start, dtype=torch.int32, device=dev),
            computed=torch.randint(3, 40, (n,), dtype=torch.int64, device=dev),
            table=(torch.arange(n * 64, dtype=torch.int32, device=dev).view(n, 64) + 64 + (start - n) * 64),
            pending=None))
    tail_pool = iter(range(64 + 48 * 64, BLOCKS))
    tail_target = torch.zeros(SLOTS, dtype=torch.int64, device=dev)
    tail_pair = torch.full((SLOTS, 2), -1, dtype=torch.int64, device=dev)
    checked = {"windows": 0, "boundary": 0, "tail": 0}

    def forward(g):
        n, slots = g["n"], g["slots"]
        qsl = torch.arange(0, (n + 1) * W, W, dtype=torch.int32, device=dev)
        kw = dict(num_computed_tokens=g["computed"], block_table=g["table"], mamba_block_size=block_size) if align else {}
        tails_now = []
        if tails:
            for r in range(n):
                s = int(slots[r])
                if torch.rand(()) < 0.5:
                    t = int(g["computed"][r]) + int(torch.randint(1, W + 1, ()))
                    tail_target[s] = t
                    tail_pair[s, 1] = next(tail_pool)
                    tails_now.append((r, s, t))
                else:
                    tail_target[s] = 0
                    tail_pair[s, 1] = -1
        for side in (a_side, b_side):
            side.store.flush()
            side.store.record(slots, g["running"], qsl, None, **kw)
            if tails:
                side.store.record_tail(slots, tail_target, tail_pair)
        T = n * W
        q = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
        k = torch.randn(1, T, H, K, device=dev).to(torch.bfloat16)
        v = torch.randn(1, T, HV, V, device=dev).to(torch.bfloat16)
        a = torch.randn(T, HV, device=dev).to(torch.bfloat16)
        b = torch.randn(T, HV, device=dev).to(torch.bfloat16)
        gr.ARC3_ROW_SLOT[0][:n] = slots            # (the model runner, before each forward)
        out_a = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, a_side.state, qsl, g["running"], a_side.rec)
        out_b = gr.gdn_recoverssm_verify(q, k, v, a, b, A_log, dt_bias, b_side.state, qsl, g["running"], b_side.rec,
                                         hist=b_side.hist)
        if not torch.equal(out_a, out_b):
            print(f"  OUTPUT MISMATCH max |diff| {(out_a.float() - out_b.float()).abs().max().item():.3e}")
            return False
        checked["windows"] += n
        g["pending"] = (torch.randint(1, W + 1, (n,), dtype=torch.int32, device=dev), tails_now)
        return True

    def commit(g):
        ns, tails_now = g["pending"]
        for side in (a_side, b_side):
            side.store.commit(ns, g["slots"])
        torch.cuda.synchronize()
        if align:
            cols = g["computed"] // block_size
            crossed = ((cols + 1) * block_size - g["computed"]) <= ns
            for r in range(g["n"]):
                if crossed[r] and cols[r] < g["table"].shape[1]:
                    blk = int(g["table"][r, cols[r]])
                    if not torch.equal(a_side.state[blk], b_side.state[blk]):
                        print(f"  BOUNDARY CHECKPOINT MISMATCH row {r} block {blk}")
                        return False
                    checked["boundary"] += 1
        for r, s, t in tails_now:
            if t - int(g["computed"][r]) <= int(ns[r]):
                blk = int(tail_pair[s, 1])
                if not torch.equal(a_side.state[blk], b_side.state[blk]):
                    print(f"  TAIL CHECKPOINT MISMATCH row {r} block {blk}")
                    return False
                checked["tail"] += 1
        g["computed"] += ns.to(torch.int64)
        g["pending"] = None
        return True

    for _ in range(steps):
        if not interleave:
            if not (forward(groups[0]) and commit(groups[0])):
                return 1
            continue
        # a non-last PP stage: batch N+1 runs before batch N commits
        for g, other in ((groups[0], groups[1]), (groups[1], groups[0])):
            if not forward(g):
                return 1
            if other["pending"] is not None and not commit(other):
                return 1
    for g in groups:
        if g["pending"] is not None and not commit(g):
            return 1
    lens = b_side.hist.length[slots_all.long()].tolist()
    print(f"  align={align} tails={tails} interleave={interleave} block={block_size}: {checked['windows']} windows, "
          f"{checked['boundary']} boundary + {checked['tail']} tail checkpoints bit-identical; history lengths "
          f"{min(lens)}-{max(lens)}")
    return 0


fail = 0
fail |= run(False, False, False, 40, 6, 0)
fail |= run(True, False, False, 40, 6, 1)
fail |= run(True, True, False, 40, 13, 2)
fail |= run(True, True, True, 40, 7, 3)
fail |= run(False, False, True, 40, 6, 4)
print("PASS" if not fail else "FAIL")
sys.exit(fail)
