"""arcagi3's deferred GDN commit (gdn-deferred-commit, a4af5cd -- the race-fixed version) on our request-slot
RecoverSSM: pipeline-parallel safe, with decode_tail_patch's reply-tail checkpoints (2026-10-28, user: "now do the
deferred commit").

Why: RecoverSSM's commit reads and rewrites every request's GDN state (~0.75 MB per GDN layer per L4 at TP2) every
decode step, although the next step's verify loads that state anyway. Deferred (VLLM_ARC3_GDN_DEFER=N, e.g. 8), the
verify writes its window's records into the request slot's history and replays the slot's earlier, not yet committed
entries onto the state it loads (arcagi3's verify edits, bit-exact vs the per-step commit), and writes the state back
only when the history would overflow. GDN state traffic per step about halves (~1 ms of the 54 ms stage-1 step).

What arcagi3 has and we cannot use as is: its commit and count kernels read the batch row -> slot map
(ARC3_ROW_SLOT) and the step's metadata at commit time. Under PP a non-last stage commits batch N only pp_size steps
later (recoverssm_pp_patch), after batch N+1's forward has overwritten both; and our stack never calls the stock
GDNRecoverSSMCommitContext.commit their hook sits in -- the commit is GDNRecoverSSMSlotStore.commit
(recoverssm_pp_patch). So with the deferral on, the slot store's commit runs these kernels instead, driven by its
per-slot descriptors (source block, window length, boundary target, read at record time) and the committed batch's own
idx_mapping:
  flush (rows whose accepted window reaches a checkpoint): replay the slot's history and the accepted tokens from the
      running block, store the mamba block-boundary checkpoint (align mode) and the decode-tail checkpoint at T
      (decode_tail_patch's target, when the window reaches it), then the running state -- arcagi3's flush with a
      second checkpoint; a running state behind its history is never what a checkpoint or a prefix hit sees.
  count (every row, after flush): the new history length (0 after a flush), the step-end rounding flag, the key
      buffer parity flip when the verify flushed -- arcagi3's count kernel.
The slot store's record-copy flush is skipped (the verify writes the records into the histories itself). The verify,
history allocation (per GDN layer, max_num_seqs slots), the row -> slot map set before each forward and the reset
when a request starts come from arc3_apply's gdn-verify-v2 + gdn-copy-free + gdn-deferred-commit, applied first.
Without VLLM_ARC3_GDN_DEFER nothing changes.

    python3 gdn_defer_slot_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_defer_slot backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# GDN_DEFER_SLOT_PATCH"
REL = "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py"
NEEDS = {"# RECOVERSSM_PP_PATCH": "recoverssm_pp_patch", "class GDNDeferHistory": "arc3 gdn-deferred-commit"}

KERNELS = '''
''' + MARK + ''': arcagi3's deferred-commit flush / count, driven by the slot store's descriptors -------------------


@triton.jit
def _arc_defer_slot_flush_kernel(
    state_reference,
    state_base_addrs,
    state_block_strides,
    correction_reference,
    correction_base_addrs,
    key_reference,
    key_base_addrs,
    gate_reference,
    gate_base_addrs,
    length_reference,
    length_base_addrs,
    round_reference,
    round_base_addrs,
    parity_reference,
    parity_base_addrs,
    idx_mapping,
    num_sampled,
    slot_src_block,
    slot_len,
    slot_boundary_len,
    slot_boundary_block,
    slot_tail_len,
    slot_tail_block,
    num_slots,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    HIST: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    TAILS: tl.constexpr,
):
    """A row whose accepted window reaches its block boundary or decode-tail target: replay history + accepted tokens
    from the running block, store the checkpoint(s) and the running state (arcagi3's _gdn_defer_commit_kernel)."""
    i_v, row, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    layer = i_lh // HV
    i_hv = i_lh % HV
    i_h = i_hv // (HV // H)
    slot = tl.load(idx_mapping + row).to(tl.int64)
    if (slot < 0) | (slot >= num_slots):

        return
    query_len = tl.load(slot_len + slot)
    source_block = tl.load(slot_src_block + slot)
    if (query_len <= 0) | (source_block <= 0):

        return
    commit_len = tl.load(num_sampled + row).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)
    if commit_len <= 0:

        return
    b_at = -1
    b_block = source_block
    if ALIGN_MODE:
        b_len = tl.load(slot_boundary_len + slot)
        b_block = tl.load(slot_boundary_block + slot)
        if (b_len <= commit_len) & (b_block != -1):
            b_at = b_len - 1
    t_at = -1
    t_block = source_block
    if TAILS:
        t_len = tl.load(slot_tail_len + slot)
        t_block = tl.load(slot_tail_block + slot)
        if (t_len > 0) & (t_len <= commit_len):
            t_at = t_len - 1
    if (b_at < 0) & (t_at < 0):

        return
    length_pointer = tl.load(length_base_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))
    n_old = tl.load(length_pointer + slot).to(tl.int32)
    flushed = (n_old + query_len) > HIST
    base = tl.where(flushed, 0, n_old)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    state_pointer = tl.load(state_base_addrs + layer).to(tl.pointer_type(state_reference.dtype.element_ty))
    block_stride = tl.load(state_block_strides + layer)
    head_offsets = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    p_source = state_pointer + source_block * block_stride + head_offsets
    p_boundary = state_pointer + b_block * block_stride + head_offsets
    p_tail = state_pointer + t_block * block_stride + head_offsets
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    h_raw = tl.load(p_source, mask=mask_h, other=0)
    b_h += h_raw.to(tl.float32)  # (zeros + the running block: the stock commit's start)
    correction_pointer = tl.load(correction_base_addrs + layer).to(
        tl.pointer_type(correction_reference.dtype.element_ty)
    )
    key_pointer = tl.load(key_base_addrs + layer).to(tl.pointer_type(key_reference.dtype.element_ty))
    gate_pointer = tl.load(gate_base_addrs + layer).to(tl.pointer_type(gate_reference.dtype.element_ty))
    round_pointer = tl.load(round_base_addrs + layer).to(tl.pointer_type(round_reference.dtype.element_ty))
    parity_pointer = tl.load(parity_base_addrs + layer).to(tl.pointer_type(parity_reference.dtype.element_ty))
    # the keys replayed here are in the buffer the verify wrote: the other one if it flushed (then base = 0)
    key_buf = tl.load(parity_pointer + slot).to(tl.int64)
    key_buf = tl.where(flushed, 1 - key_buf, key_buf)
    p_correction = correction_pointer + ((slot * HV + i_hv) * HIST) * V + o_v
    p_key = key_pointer + (((slot * 2 + key_buf) * H + i_h) * HIST) * K + o_k
    p_gate = gate_pointer + (slot * HV + i_hv) * HIST
    p_round = round_pointer + slot * HIST
    for j in range(0, base + commit_len):
        b_g = tl.load(p_gate + j)
        b_v = tl.load(p_correction + j * V, mask=mask_v, other=0)
        b_k = tl.load(p_key + j * K, mask=mask_k, other=0)
        b_h = b_h * tl.exp(b_g)
        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h)
        if j < base:
            if tl.load(p_round + j) != 0:
                b_h = b_h.to(h_raw.dtype).to(tl.float32)
        if j == base + b_at:
            if (b_block > 0) & (b_block != source_block):
                tl.store(p_boundary, b_h.to(p_boundary.dtype.element_ty), mask=mask_h)
        if j == base + t_at:
            if (t_block > 0) & (t_block != source_block):
                tl.store(p_tail, b_h.to(p_tail.dtype.element_ty), mask=mask_h)
    tl.store(p_source, b_h.to(p_source.dtype.element_ty), mask=mask_h)


@triton.jit
def _arc_defer_slot_count_kernel(
    length_reference,
    length_base_addrs,
    round_reference,
    round_base_addrs,
    parity_reference,
    parity_base_addrs,
    idx_mapping,
    num_sampled,
    slot_src_block,
    slot_len,
    slot_boundary_len,
    slot_boundary_block,
    slot_tail_len,
    num_slots,
    HIST: tl.constexpr,
    BH: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
    TAILS: tl.constexpr,
):
    """After the flush: each row's history length (0 after a flush), its step-end rounding flag, the key buffer
    parity (arcagi3's _gdn_defer_count_kernel)."""
    row, layer = tl.program_id(0), tl.program_id(1)
    slot = tl.load(idx_mapping + row).to(tl.int64)
    if (slot < 0) | (slot >= num_slots):

        return
    query_len = tl.load(slot_len + slot)
    source_block = tl.load(slot_src_block + slot)
    if (query_len <= 0) | (source_block <= 0):

        return
    commit_len = tl.load(num_sampled + row).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)
    length_pointer = tl.load(length_base_addrs + layer).to(tl.pointer_type(length_reference.dtype.element_ty))
    round_pointer = tl.load(round_base_addrs + layer).to(tl.pointer_type(round_reference.dtype.element_ty))
    n_old = tl.load(length_pointer + slot).to(tl.int32)
    flushed = (n_old + query_len) > HIST
    base = tl.where(flushed, 0, n_old)
    if flushed:
        # the verify flushed and wrote this step's keys to the other key buffer: it is the one in use now
        parity_pointer = tl.load(parity_base_addrs + layer).to(tl.pointer_type(parity_reference.dtype.element_ty))
        tl.store(parity_pointer + slot, 1 - tl.load(parity_pointer + slot))
    new_len = base + tl.maximum(commit_len, 0)
    if commit_len > 0:
        if ALIGN_MODE:
            b_len = tl.load(slot_boundary_len + slot)
            b_block = tl.load(slot_boundary_block + slot)
            if (b_len <= commit_len) & (b_block != -1):
                new_len = 0  # flushed by the flush kernel
        if TAILS:
            t_len = tl.load(slot_tail_len + slot)
            if (t_len > 0) & (t_len <= commit_len):
                new_len = 0
    tl.store(length_pointer + slot, new_len)
    o_j = tl.arange(0, BH)
    in_step = (o_j >= base) & (o_j < new_len)
    flags = (o_j == new_len - 1).to(tl.uint8)
    tl.store(round_pointer + slot * HIST + o_j, flags, mask=in_step & (o_j < HIST))


'''

FLUSH_OLD = '''    def flush(self) -> None:
        """Stash the last recorded step's verify records by slot (before anything can overwrite them)."""
        if not self.pending_rows:
'''
FLUSH_NEW = '''    def flush(self) -> None:
        """Stash the last recorded step's verify records by slot (before anything can overwrite them)."""
        if getattr(self.context, "defer", None) is not None:  ''' + MARK + ''': the verify wrote the histories
            self.pending_rows = 0
            return
        if not self.pending_rows:
'''
COMMIT_OLD = '''        """Fold the accepted prefixes of a batch (rows of idx_mapping / num_sampled) into the running states."""
        self.flush()
        num_rows = idx_mapping.shape[0]
        if num_rows == 0:

            return
'''
COMMIT_NEW = '''        """Fold the accepted prefixes of a batch (rows of idx_mapping / num_sampled) into the running states."""
        self.flush()
        num_rows = idx_mapping.shape[0]
        if num_rows == 0:

            return
        if getattr(self.context, "defer", None) is not None:  ''' + MARK + '''
            self._arc_defer_commit(num_sampled, idx_mapping)
            self.clear(idx_mapping)
            return
'''
METHOD_OLD = '''    def clear(self, idx_mapping: torch.Tensor) -> None:
        if idx_mapping.shape[0]:
'''
METHOD_NEW = '''    def _arc_defer_commit(self, num_sampled: torch.Tensor, idx_mapping: torch.Tensor) -> None:  ''' + MARK + '''
        """Deferred commit of a batch: flush the rows reaching a checkpoint, then every row's history length."""
        context = self.context
        histories, corr_addrs, key_addrs, gate_addrs, len_addrs, round_addrs, parity_addrs = context.defer
        reference = histories[0]
        reference_state = context.states[0]
        _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape
        num_k_heads = reference.key.shape[2]
        num_rows = idx_mapping.shape[0]
        spec_query_len = context.records[0].spec_query_len
        align = self.mamba_block_size is not None
        tails = bool(getattr(self, "arc_tail_on", False))
        tail_len = getattr(self, "slot_tail_len", self.slot_boundary_len)
        tail_block = getattr(self, "slot_tail_block", self.slot_boundary_block)
        if align or tails:
            block_v = min(triton.next_power_of_2(head_v_dim), COMMIT_BLOCK_V)
            _arc_defer_slot_flush_kernel[(triton.cdiv(head_v_dim, block_v), num_rows, len(context.states) * num_v_heads)](
                reference_state, context.state_base_addrs, context.state_block_strides,
                reference.correction, corr_addrs, reference.key, key_addrs, reference.gate, gate_addrs,
                reference.length, len_addrs, reference.round, round_addrs, reference.parity, parity_addrs,
                idx_mapping, num_sampled, self.slot_src_block, self.slot_len, self.slot_boundary_len,
                self.slot_boundary_block, tail_len, tail_block, self.num_slots,
                H=num_k_heads, HV=num_v_heads, K=head_k_dim, V=head_v_dim,
                BK=triton.next_power_of_2(head_k_dim), BV=block_v, HIST=reference.size,
                SPEC_QUERY_LEN=spec_query_len, ALIGN_MODE=align, TAILS=tails,
                num_warps=COMMIT_NUM_WARPS, num_stages=2,
            )
        _arc_defer_slot_count_kernel[(num_rows, len(context.states))](
            reference.length, len_addrs, reference.round, round_addrs, reference.parity, parity_addrs,
            idx_mapping, num_sampled, self.slot_src_block, self.slot_len, self.slot_boundary_len,
            self.slot_boundary_block, tail_len, self.num_slots,
            HIST=reference.size, BH=triton.next_power_of_2(reference.size), SPEC_QUERY_LEN=spec_query_len,
            ALIGN_MODE=align, TAILS=tails, num_warps=1,
        )

''' + METHOD_OLD
STORE_OLD = '''class GDNRecoverSSMSlotStore:
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text(encoding="utf-8")
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    for need, name in NEEDS.items():
        if need not in text:
            print(f"{REL}: needs {name} first -- nothing patched")
            return 1
    edits = [(STORE_OLD, KERNELS + STORE_OLD), (FLUSH_OLD, FLUSH_NEW), (COMMIT_OLD, COMMIT_NEW), (METHOD_OLD, METHOD_NEW)]
    for old, new in edits:
        if text.count(old) != 1:
            print(f"{REL}: anchor found {text.count(old)} times -- not patched")
            return 1
        text = text.replace(old, new)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_defer_slot"))
    p.write_text(text, encoding="utf-8")
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
