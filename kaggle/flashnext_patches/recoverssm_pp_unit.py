"""Bit-exactness test of kaggle/flashnext_patches/recoverssm_pp_patch.py on one GPU (run with the PATCHED runtime).

Two speculative batches with disjoint request slots, in the order a non-last pipeline stage runs them:
  record A -> verify A -> record B (stashes A's records) -> verify B (overwrites the batch-row records A used)
  -> commit A -> commit B
must leave every GDN state bit-identical to the overlay's own single-rank order (verify A -> commit A -> verify B
-> commit B, the original commit kernel). Also: the verify outputs match, a second commit of the same batch changes
nothing, a masked row (idx_mapping -1) is not committed, both align (boundary checkpoint) and none cache modes, and
batch B has non-speculative rows (request_indices path). Negative control: the ORIGINAL commit in the pipeline order
must NOT match (the test sees the bug it fixes).

    PYTHONPATH=<patched vllm>:<site-packages> python3.12 recoverssm_pp_unit.py
"""
import sys
from types import SimpleNamespace

import torch

from vllm.model_executor.layers.mamba.ops.arc3_gdn_recoverssm import (
    GDNRecoverSSMCommitContext,
    allocate_gdn_recoverssm_records,
    gdn_recoverssm_verify,
)

DEV = "cuda"
L, H, HV, K, V, S = 3, 4, 8, 128, 128, 4      # layers, k heads, v heads, dims, window (MTP-3 + bonus)
ROWS, NB, MB = 16, 160, 8                      # record rows (= max_num_seqs), state blocks, mamba block size


def make_world(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    states = [torch.randn(NB, HV, V, K, generator=g, device=DEV).mul_(0.1).to(torch.bfloat16) for _ in range(L)]
    params = [(torch.randn(HV, generator=g, device=DEV) * 0.5,          # A_log
               torch.randn(HV, generator=g, device=DEV) * 0.5) for _ in range(L)]   # dt_bias
    return states, params


def make_batch(seed, n_spec):
    g = torch.Generator(device=DEV).manual_seed(seed)
    T = n_spec * S
    per_layer = [dict(q=torch.randn(1, T, H, K, generator=g, device=DEV).to(torch.bfloat16),
                      k=torch.randn(1, T, H, K, generator=g, device=DEV).to(torch.bfloat16),
                      v=torch.randn(1, T, HV, V, generator=g, device=DEV).to(torch.bfloat16),
                      a=torch.randn(T, HV, generator=g, device=DEV).to(torch.bfloat16),
                      b=torch.randn(T, HV, generator=g, device=DEV).to(torch.bfloat16)) for _ in range(L)]
    qsl = torch.arange(0, T + 1, S, dtype=torch.int32, device=DEV)
    return per_layer, qsl


def i32(x):
    return torch.tensor(x, dtype=torch.int32, device=DEV)


# batch A: 5 batch rows, all speculative (request_indices None); batch B: 6 batch rows, rows 1 and 4 prefill
A = dict(idx=i32([3, 7, 1, 12, 9]), src=i32([10, 11, 12, 13, 14]), req=None,
         computed=i32([5, 14, 7, 30, 6]), sampled=i32([1, 4, 2, 3, 4]), n=5, seed=11)
B = dict(idx=i32([0, 6, 2, 5, 8, 14]), src=i32([20, 21, 22, 23]), req=i32([0, 2, 3, 5]),
         computed=i32([9, 0, 21, 3, 0, 44]), sampled=i32([4, 1, 3, 2, 1, 1]), n=4, seed=12)


def block_table(batch, base):
    rows = batch["idx"].shape[0]
    return (torch.arange(rows * 8, dtype=torch.int32, device=DEV).view(rows, 8) + base).contiguous()


def run(order, align, use_slot_store, seed=0):
    states, params = make_world(seed)
    layers = []
    for st in states:
        rec = allocate_gdn_recoverssm_records(ROWS, H, HV, K, V, S, DEV)
        layers.append(SimpleNamespace(kv_cache=(None, st), recoverssm_records=rec))
    ctx = GDNRecoverSSMCommitContext.create(layers)
    batches = {"A": dict(A, bt=block_table(A, 40)), "B": dict(B, bt=block_table(B, 100))}  # disjoint targets
    outs = {}

    def align_args(bat):
        return dict(num_computed_tokens=bat["computed"], block_table=bat["bt"], mamba_block_size=MB) if align else {}

    def verify(name):
        bat = batches[name]
        inputs, qsl = make_batch(bat["seed"], bat["n"])
        outs[name] = [gdn_recoverssm_verify(q=x["q"], k=x["k"], v=x["v"], a=x["a"], b=x["b"], A_log=p[0],
                                            dt_bias=p[1], state=lay.kv_cache[1], query_start_loc=qsl,
                                            state_indices=bat["src"], records=lay.recoverssm_records)
                      for x, p, lay in zip(inputs, params, layers)]
        bat["qsl"] = qsl

    def record(name):
        bat = batches[name]
        _, qsl = make_batch(bat["seed"], bat["n"])
        if use_slot_store:
            store = ctx.slot_store()
            store.flush()
            store.clear(bat["idx"])
            store.record(bat["idx"], bat["src"], qsl, request_indices=bat["req"], **align_args(bat))

    def commit(name, masked_row=None):
        bat = batches[name]
        sampled, idx = bat["sampled"].clone(), bat["idx"].clone()
        if masked_row is not None:
            idx[masked_row] = -1
            sampled_ref = sampled.clone()
            sampled_ref[masked_row] = 0
        else:
            sampled_ref = sampled
        if use_slot_store:
            ctx.slot_store().commit(sampled, idx)
        else:   # the overlay's commit: spec rows of the step, num_sampled by batch row
            ctx.commit(sampled_ref, bat["src"], bat["qsl"], request_indices=bat["req"], **align_args(bat))

    if order == "single_rank":
        record("A"); verify("A"); commit("A")
        record("B"); verify("B"); commit("B", masked_row=3)
    else:  # a non-last pipeline stage: B runs before A is committed
        record("A"); verify("A")
        record("B"); verify("B")
        commit("A"); commit("B", masked_row=3)
    torch.cuda.synchronize()
    return [s.clone() for s in states], outs, ctx


def same(xs, ys):
    return all(torch.equal(x, y) for x, y in zip(xs, ys))


fails = 0
for align in (True, False):
    ref_states, ref_outs, _ = run("single_rank", align, use_slot_store=False)
    pp_states, pp_outs, ctx = run("pipeline", align, use_slot_store=True)
    ok_states = same(ref_states, pp_states)
    ok_outs = all(same(ref_outs[n], pp_outs[n]) for n in ("A", "B"))
    changed = sum(int(not torch.equal(a, b)) for a, b in zip(make_world(0)[0], ref_states))
    # a second commit of A must be a no-op
    before = [s.clone() for s in ctx.states]
    ctx.slot_store().commit(A["sampled"], A["idx"])
    torch.cuda.synchronize()
    ok_twice = same(before, ctx.states)
    bad_states, _, _ = run("pipeline", align, use_slot_store=False)
    control_differs = not same(ref_states, bad_states)
    mode = "align" if align else "none"
    print(f"[{mode}] states bit-identical: {ok_states} | verify outputs identical: {ok_outs} | "
          f"layers changed by the commits: {changed}/{L} | second commit no-op: {ok_twice} | "
          f"negative control (original commit, pipeline order) differs: {control_differs}")
    fails += not (ok_states and ok_outs and ok_twice and control_differs and changed == L)
print("RECOVERSSM_PP_UNIT", "PASS" if not fails else f"FAIL ({fails})")
sys.exit(1 if fails else 0)
