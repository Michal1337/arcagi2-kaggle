"""ARC3 GDN RecoverSSM under pipeline (and tensor) parallelism: records and commit keyed by REQUEST SLOT.

RecoverSSM (VLLM_ARC3_GDN_RECOVERSSM=1, the arcagi3 overlay) verifies an MTP window from each request's single
running GDN state, records per token the correction / normalized key / gate, and after sampling folds the accepted
prefix back into the state. Without it every request keeps num_spec + 1 state blocks per GDN cache group
(MambaSpec.num_speculative_blocks): on L4 x4 with REAP-448 MTP-3 that was most of the difference between a 489k-token
pool and what the same memory holds with one block (Kaggle probe v11).

The overlay allows it on ONE rank only, and for a reason. Its records are one buffer per GDN layer indexed by the
row of the speculative batch, and its commit reads the step's metadata (RecoverSSMState._step, the builder's
persistent state-index / query-start buffers, the block table rows). With pipeline parallelism and async scheduling
up to pp + 1 batches are in flight; a non-last stage commits batch N only when its requests are scheduled again
(GPUModelRunner.update_pp_decode_requests, pp_size steps later), after batches N+1.. have run on that stage and
overwritten all of the above -> silent state corruption.

This patch keeps the verify kernel and the layer untouched and moves everything the commit needs to storage keyed
by the request slot (idx_mapping: batch row -> req_state_idx), which a request holds for its lifetime and which no
two in-flight batches share:
  record (prepare_attn of batch N, metadata fresh): per spec row, the slot's source block, window length and the
      align-mode boundary checkpoint (length + target block from the block table row) -> per-slot descriptors;
      the spec-row -> slot map is kept as "pending".
  flush (before the next forward can overwrite the records, i.e. at the next record and at every commit): copy the
      pending step's records rows into per-slot record storage (a second set of record tensors, ~1 MiB per layer).
  commit (postprocess, whenever it comes): per batch row, slot -> descriptors + slot records, the SAME replay
      arithmetic and launch config as the overlay's commit kernel (bit-identical states), then the slots' window
      length is cleared so nothing is replayed twice.
Rows that are not speculative in a batch get their slot's window length cleared at record time, so a slot reused by a
new request never replays a stale window. KDA RecoverSSM (Kimi) keeps the overlay's own path. The validator's
"one TP, PP" requirement becomes "one DP, DCP and PCP rank" (TP was already safe: records hold the rank's heads).

    python3 recoverssm_pp_patch.py SITE_PACKAGES      (idempotent; keeps *.orig backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# RECOVERSSM_PP_PATCH"

SLOT_STORE = '''
# ''' + MARK[2:] + ''': request-slot storage for the commit (pipeline-parallel safe) ---------------------------------


@triton.heuristics(
    {
        "HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None,
        "ALIGN_MODE": lambda args: args["block_table"] is not None,
    }
)
@triton.jit
def _gdn_recoverssm_slot_record_kernel(
    idx_mapping,
    request_indices,
    source_blocks,
    query_start_loc,
    num_computed_tokens,
    block_table,
    stride_source_blocks,
    stride_block_table_row,
    block_table_width,
    pending_slots,
    slot_src_block,
    slot_len,
    slot_boundary_len,
    slot_boundary_block,
    num_slots,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    HAS_REQUEST_INDICES: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    """One speculative row: its slot's commit descriptor, read while the step's metadata is current."""
    row = tl.program_id(0)
    batch_row = row
    if HAS_REQUEST_INDICES:
        batch_row = tl.load(request_indices + row).to(tl.int64)
    slot = tl.load(idx_mapping + batch_row).to(tl.int64)
    if (slot < 0) | (slot >= num_slots):
        tl.store(pending_slots + row, -1)

        return
    tl.store(pending_slots + row, slot.to(tl.int32))
    source_block = tl.load(source_blocks + row * stride_source_blocks).to(tl.int64)
    query_len = tl.load(query_start_loc + row + 1) - tl.load(query_start_loc + row)
    tl.store(slot_src_block + slot, source_block)
    tl.store(slot_len + slot, tl.where(source_block > 0, query_len, 0).to(tl.int32))
    if ALIGN_MODE:
        computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)
        boundary_col = computed // MAMBA_BLOCK_SIZE
        boundary_len = ((boundary_col + 1) * MAMBA_BLOCK_SIZE - computed).to(tl.int32)
        target_block = tl.load(
            block_table + batch_row * stride_block_table_row + boundary_col,
            mask=boundary_col < block_table_width,
            other=-1,
        ).to(tl.int64)
        tl.store(slot_boundary_len + slot, boundary_len)
        tl.store(slot_boundary_block + slot, target_block)
    else:
        tl.store(slot_boundary_block + slot, -1)


@triton.jit
def _gdn_recoverssm_slot_clear_kernel(idx_mapping, slot_len, num_slots):
    """Forget the window of every slot in a batch (non-speculative rows, committed rows)."""
    row = tl.program_id(0)
    slot = tl.load(idx_mapping + row)
    if (slot >= 0) & (slot < num_slots):
        tl.store(slot_len + slot, 0)


@triton.jit
def _gdn_recoverssm_slot_flush_kernel(
    pending_slots,
    correction_reference,
    src_correction_addrs,
    dst_correction_addrs,
    key_reference,
    src_key_addrs,
    dst_key_addrs,
    gate_reference,
    src_gate_addrs,
    dst_gate_addrs,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
):
    """Copy one (spec row, layer, v-head) of the verify records into its slot's records, bit for bit."""
    row, i_lh = tl.program_id(0), tl.program_id(1)
    layer = i_lh // HV
    i_hv = i_lh % HV
    i_h = i_hv // (HV // H)
    slot = tl.load(pending_slots + row).to(tl.int64)
    if slot < 0:

        return
    src_c = tl.load(src_correction_addrs + layer).to(tl.pointer_type(correction_reference.dtype.element_ty))
    dst_c = tl.load(dst_correction_addrs + layer).to(tl.pointer_type(correction_reference.dtype.element_ty))
    src_g = tl.load(src_gate_addrs + layer).to(tl.pointer_type(gate_reference.dtype.element_ty))
    dst_g = tl.load(dst_gate_addrs + layer).to(tl.pointer_type(gate_reference.dtype.element_ty))
    o_v = tl.arange(0, BV)
    mask_v = o_v < V
    for t in range(0, SPEC_QUERY_LEN):
        x = tl.load(src_c + ((row * HV + i_hv) * SPEC_QUERY_LEN + t) * V + o_v, mask=mask_v)
        tl.store(dst_c + ((slot * HV + i_hv) * SPEC_QUERY_LEN + t) * V + o_v, x, mask=mask_v)
        g = tl.load(src_g + (row * HV + i_hv) * SPEC_QUERY_LEN + t)
        tl.store(dst_g + (slot * HV + i_hv) * SPEC_QUERY_LEN + t, g)
    if i_hv % (HV // H) == 0:
        src_k = tl.load(src_key_addrs + layer).to(tl.pointer_type(key_reference.dtype.element_ty))
        dst_k = tl.load(dst_key_addrs + layer).to(tl.pointer_type(key_reference.dtype.element_ty))
        o_k = tl.arange(0, BK)
        mask_k = o_k < K
        for t in range(0, SPEC_QUERY_LEN):
            y = tl.load(src_k + ((row * H + i_h) * SPEC_QUERY_LEN + t) * K + o_k, mask=mask_k)
            tl.store(dst_k + ((slot * H + i_h) * SPEC_QUERY_LEN + t) * K + o_k, y, mask=mask_k)


@triton.jit
def _gdn_recoverssm_slot_commit_kernel(
    state_reference,
    state_base_addrs,
    state_block_strides,
    correction_reference,
    correction_base_addrs,
    key_reference,
    key_base_addrs,
    gate_reference,
    gate_base_addrs,
    idx_mapping,
    num_sampled,
    slot_src_block,
    slot_len,
    slot_boundary_len,
    slot_boundary_block,
    num_slots,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    ALIGN_MODE: tl.constexpr,
):
    """_gdn_recoverssm_commit_kernel with the row's facts read from its request slot instead of the step.

    The replay (decay, then the FMA rank-one update, per accepted token, from the source block) is the overlay's
    operation for operation, so the stored state is bit-identical to a single-rank RecoverSSM commit.
    """
    i_v, row, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    layer = i_lh // HV
    i_hv = i_lh % HV
    i_h = i_hv // (HV // H)

    slot = tl.load(idx_mapping + row).to(tl.int64)
    if (slot < 0) | (slot >= num_slots):

        return
    query_len = tl.load(slot_len + slot)
    if query_len <= 0:

        return
    source_block = tl.load(slot_src_block + slot)
    commit_len = tl.load(num_sampled + row).to(tl.int32)
    commit_len = tl.minimum(tl.maximum(commit_len, 0), query_len)
    commit_len = tl.minimum(commit_len, SPEC_QUERY_LEN)
    if commit_len <= 0:

        return

    if ALIGN_MODE:
        boundary_len = tl.load(slot_boundary_len + slot)
        target_block = tl.load(slot_boundary_block + slot)
        if (boundary_len > commit_len) | (target_block <= 0) | (target_block == source_block):

            return
        replay_len = boundary_len
    else:
        target_block = source_block
        replay_len = commit_len

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_pointer = tl.load(state_base_addrs + layer).to(
        tl.pointer_type(state_reference.dtype.element_ty)
    )
    block_stride = tl.load(state_block_strides + layer)
    head_offsets = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    p_source = state_pointer + source_block * block_stride + head_offsets
    p_target = state_pointer + target_block * block_stride + head_offsets
    b_h = tl.zeros([BV, BK], dtype=tl.float32)
    b_h += tl.load(p_source, mask=mask_h, other=0).to(tl.float32)

    correction_pointer = tl.load(correction_base_addrs + layer).to(
        tl.pointer_type(correction_reference.dtype.element_ty)
    )
    key_pointer = tl.load(key_base_addrs + layer).to(
        tl.pointer_type(key_reference.dtype.element_ty)
    )
    gate_pointer = tl.load(gate_base_addrs + layer).to(
        tl.pointer_type(gate_reference.dtype.element_ty)
    )
    p_correction = correction_pointer + ((slot * HV + i_hv) * SPEC_QUERY_LEN) * V + o_v
    p_key = key_pointer + ((slot * H + i_h) * SPEC_QUERY_LEN) * K + o_k
    p_gate = gate_pointer + (slot * HV + i_hv) * SPEC_QUERY_LEN

    for token_index in range(0, replay_len):
        b_g = tl.load(p_gate + token_index)
        b_v = tl.load(p_correction + token_index * V, mask=mask_v, other=0)
        b_k = tl.load(p_key + token_index * K, mask=mask_k, other=0)
        b_h = b_h * tl.exp(b_g)
        b_h = tl.fma(b_v[:, None], b_k[None, :], b_h)

    tl.store(p_target, b_h.to(p_target.dtype.element_ty), mask=mask_h)


class GDNRecoverSSMSlotStore:
    """One KV cache group's commit facts keyed by request slot (see recoverssm_pp_patch.py)."""

    def __init__(self, context: "GDNRecoverSSMCommitContext") -> None:
        reference = context.records[0]
        device = reference.correction.device
        self.context = context
        self.num_slots = reference.num_rows
        self.slot_records = tuple(
            GDNRecoverSSMRecords(
                correction=torch.zeros_like(record.correction),
                key=torch.zeros_like(record.key),
                gate=torch.zeros_like(record.gate),
            )
            for record in context.records
        )
        self.correction_base_addrs = collect_base_addresses(
            [record.correction for record in self.slot_records], device
        )
        self.key_base_addrs = collect_base_addresses(
            [record.key for record in self.slot_records], device
        )
        self.gate_base_addrs = collect_base_addresses(
            [record.gate for record in self.slot_records], device
        )
        self.slot_src_block = torch.zeros(self.num_slots, dtype=torch.int64, device=device)
        self.slot_len = torch.zeros(self.num_slots, dtype=torch.int32, device=device)
        self.slot_boundary_len = torch.zeros(self.num_slots, dtype=torch.int32, device=device)
        self.slot_boundary_block = torch.full((self.num_slots,), -1, dtype=torch.int64, device=device)
        self.pending_slots = torch.full((self.num_slots,), -1, dtype=torch.int32, device=device)
        self.pending_rows = 0
        self.mamba_block_size: int | None = None

    def clear(self, idx_mapping: torch.Tensor) -> None:
        if idx_mapping.shape[0]:
            _gdn_recoverssm_slot_clear_kernel[(idx_mapping.shape[0],)](
                idx_mapping, self.slot_len, self.num_slots
            )

    def record(
        self,
        idx_mapping: torch.Tensor,
        source_blocks: torch.Tensor,
        query_start_loc: torch.Tensor,
        request_indices: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
        block_table: torch.Tensor | None = None,
        mamba_block_size: int | None = None,
    ) -> None:
        """Descriptors of this step's speculative rows; their records are stashed by the next flush."""
        num_rows = source_blocks.shape[0]
        if num_rows == 0:

            return
        if num_rows > self.num_slots:
            raise ValueError("GDN RecoverSSM step has more speculative rows than record rows")
        align = block_table is not None
        if align and (num_computed_tokens is None or mamba_block_size is None):
            raise ValueError("GDN RecoverSSM align metadata is incomplete")
        if align and block_table.stride(1) != 1:
            raise ValueError("GDN RecoverSSM block table rows must be contiguous")
        self.mamba_block_size = mamba_block_size
        _gdn_recoverssm_slot_record_kernel[(num_rows,)](
            idx_mapping,
            request_indices,
            source_blocks,
            query_start_loc,
            num_computed_tokens if align else None,
            block_table,
            source_blocks.stride(0),
            block_table.stride(0) if align else 0,
            block_table.shape[1] if align else 0,
            self.pending_slots,
            self.slot_src_block,
            self.slot_len,
            self.slot_boundary_len,
            self.slot_boundary_block,
            self.num_slots,
            MAMBA_BLOCK_SIZE=mamba_block_size or 1,
        )
        self.pending_rows = num_rows

    def flush(self) -> None:
        """Stash the last recorded step's verify records by slot (before anything can overwrite them)."""
        if not self.pending_rows:

            return
        context = self.context
        reference = context.records[0]
        _, num_v_heads, spec_query_len, head_v_dim = reference.correction.shape
        num_k_heads, head_k_dim = reference.key.shape[1], reference.key.shape[3]
        grid = (self.pending_rows, len(context.records) * num_v_heads)
        _gdn_recoverssm_slot_flush_kernel[grid](
            self.pending_slots,
            reference.correction,
            context.correction_base_addrs,
            self.correction_base_addrs,
            reference.key,
            context.key_base_addrs,
            self.key_base_addrs,
            reference.gate,
            context.gate_base_addrs,
            self.gate_base_addrs,
            H=num_k_heads,
            HV=num_v_heads,
            K=head_k_dim,
            V=head_v_dim,
            BK=triton.next_power_of_2(head_k_dim),
            BV=triton.next_power_of_2(head_v_dim),
            SPEC_QUERY_LEN=spec_query_len,
        )
        self.pending_rows = 0

    def commit(self, num_sampled: torch.Tensor, idx_mapping: torch.Tensor) -> None:
        """Fold the accepted prefixes of a batch (rows of idx_mapping / num_sampled) into the running states."""
        self.flush()
        num_rows = idx_mapping.shape[0]
        if num_rows == 0:

            return
        context = self.context
        reference_state = context.states[0]
        _, num_v_heads, head_v_dim, head_k_dim = reference_state.shape
        reference = self.slot_records[0]
        num_k_heads = reference.key.shape[1]
        block_v = min(triton.next_power_of_2(head_v_dim), COMMIT_BLOCK_V)
        grid = (
            triton.cdiv(head_v_dim, block_v),
            num_rows,
            len(context.states) * num_v_heads,
        )
        passes = (True, False) if self.mamba_block_size is not None else (False,)
        for checkpoint_only in passes:
            _gdn_recoverssm_slot_commit_kernel[grid](
                reference_state,
                context.state_base_addrs,
                context.state_block_strides,
                reference.correction,
                self.correction_base_addrs,
                reference.key,
                self.key_base_addrs,
                reference.gate,
                self.gate_base_addrs,
                idx_mapping,
                num_sampled,
                self.slot_src_block,
                self.slot_len,
                self.slot_boundary_len,
                self.slot_boundary_block,
                self.num_slots,
                H=num_k_heads,
                HV=num_v_heads,
                K=head_k_dim,
                V=head_v_dim,
                BK=triton.next_power_of_2(head_k_dim),
                BV=block_v,
                SPEC_QUERY_LEN=reference.spec_query_len,
                ALIGN_MODE=checkpoint_only,
                num_warps=COMMIT_NUM_WARPS,
                num_stages=2,
            )
        self.clear(idx_mapping)


def _recoverssm_slot_store(self) -> GDNRecoverSSMSlotStore:
    store = getattr(self, "_arc_slot_store", None)
    if store is None:
        store = GDNRecoverSSMSlotStore(self)
        self._arc_slot_store = store

    return store


GDNRecoverSSMCommitContext.slot_store = _recoverssm_slot_store


'''

RECORD_STEP_OLD = '''    def record_step(
        self,
        attn_metadata: dict[str, Any],
        attn_groups: list[list[AttentionGroup]],
        *,
        for_capture: bool,
    ) -> None:
        if for_capture:
            self._step = None
            return

        step: list[RecoverSSMMetadata] = []
        for group_list in attn_groups:
            for group in group_list:
                metadata = attn_metadata[group.layer_names[0]]
                if isinstance(metadata, RecoverSSMMetadata):
                    step.append(metadata)
        self._step = tuple(step)
'''
RECORD_STEP_NEW = '''    def record_step(
        self,
        attn_metadata: dict[str, Any],
        attn_groups: list[list[AttentionGroup]],
        *,
        for_capture: bool,
        idx_mapping: torch.Tensor | None = None,
        real_batch: bool = True,
    ) -> None:  ''' + MARK + '''
        if for_capture:
            self._step = None
            return

        step: list[RecoverSSMMetadata] = []
        slot_metadata = []
        for group_list in attn_groups:
            for group in group_list:
                metadata = attn_metadata[group.layer_names[0]]
                if isinstance(metadata, RecoverSSMMetadata):
                    # GDN: commit facts keyed by request slot, safe with several batches in flight
                    if idx_mapping is not None and hasattr(metadata, "record_recoverssm_slots"):
                        slot_metadata.append(metadata)
                    else:
                        step.append(metadata)
        self._step = tuple(step)
        stores = self.__dict__.setdefault("_slot_stores", {})
        for store in stores.values():  # this forward may overwrite the last step's records
            store.flush()
        if idx_mapping is None or not real_batch:
            return
        for store in stores.values():
            store.clear(idx_mapping)
        for metadata in slot_metadata:
            store = metadata.record_recoverssm_slots(idx_mapping)
            if store is not None:
                stores[id(store)] = store
'''
COMMIT_OLD = '''        step = self._step
        self._step = None
        if isinstance(num_sampled, int) or step is None:
            return
'''
COMMIT_NEW = '''        for store in self.__dict__.get("_slot_stores", {}).values():  ''' + MARK + '''
            if isinstance(num_sampled, int):
                store.flush()
            else:
                store.commit(num_sampled, idx_mapping)
        step = self._step
        self._step = None
        if isinstance(num_sampled, int) or step is None:
            return
'''

FILES = {
    "vllm/config/vllm.py": [
        ('''            "one TP, PP, DP, DCP and PCP rank": (
                parallel.tensor_parallel_size == 1
                and parallel.pipeline_parallel_size == 1
                and parallel.data_parallel_size == 1
''', '''            "one DP, DCP and PCP rank": (  ''' + MARK + ''': TP/PP via request-slot commits
                parallel.data_parallel_size == 1
'''),
    ],
    "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py": [
        ("\n__all__ = [\n", SLOT_STORE + "__all__ = [\n"),
    ],
    "vllm/v1/attention/backends/gdn_attn.py": [
        ('''    def commit_recoverssm_state(
        self, num_accepted_tokens: torch.Tensor
    ) -> RecoverSSMPostprocessMetadata | None:
''', '''    def record_recoverssm_slots(self, idx_mapping: torch.Tensor):  ''' + MARK + '''
        """Hand this step's speculative rows to the group's request-slot store; returns the store."""
        commit = self.recoverssm_commit
        if commit is None or self.recoverssm_context is None:

            return None
        store = self.recoverssm_context.slot_store()
        store.record(
            idx_mapping,
            commit.source_blocks,
            commit.query_start_loc,
            request_indices=commit.request_indices,
            num_computed_tokens=commit.num_computed_tokens,
            block_table=commit.block_table,
            mamba_block_size=commit.mamba_block_size,
        )

        return store

    def commit_recoverssm_state(
        self, num_accepted_tokens: torch.Tensor
    ) -> RecoverSSMPostprocessMetadata | None:
'''),
    ],
    "vllm/v1/worker/gpu/model_states/recoverssm.py": [
        (RECORD_STEP_OLD, RECORD_STEP_NEW),
        (COMMIT_OLD, COMMIT_NEW),
    ],
    "vllm/v1/worker/gpu/model_states/mamba_hybrid.py": [
        ('''        is visible to the forward kernels.
        """
''', '''        is visible to the forward kernels.
        """
        self._recoverssm_real_batch = True  ''' + MARK + ''': dummy runs skip preprocess_state
'''),
        ('''            self.recoverssm.record_step(
                attn_metadata,
                attn_groups,
                for_capture=for_capture,
            )
''', '''            real_batch = self.__dict__.pop("_recoverssm_real_batch", False)  ''' + MARK + '''
            self.recoverssm.record_step(
                attn_metadata,
                attn_groups,
                for_capture=for_capture,
                idx_mapping=input_batch.idx_mapping,
                real_batch=real_batch,
            )
'''),
    ],
}


# Anchor variants of later vLLM versions (v0.31.0 put the record_step arguments on one line).
ALT = {
    """            self.recoverssm.record_step(
                attn_metadata,
                attn_groups,
                for_capture=for_capture,
            )
""": ("""            self.recoverssm.record_step(
                attn_metadata, attn_groups, for_capture=for_capture
            )
""",),
}


def main() -> int:
    root = Path(sys.argv[1])
    texts = {}
    for rel, edits in FILES.items():
        p = root / rel
        text = p.read_text()
        if MARK in text:
            print(f"{rel}: already patched")
            continue
        for old, new in edits:
            if text.count(old) != 1:  # (vLLM v0.31.0 reformatted some anchors: try their known variants)
                old = next((a for a in ALT.get(old, ()) if text.count(a) == 1), old)
            if text.count(old) != 1:
                print(f"{rel}: anchor found {text.count(old)} times -- nothing patched:\n{old[:160]}")
                return 1
            text = text.replace(old, new)
        compile(text, str(p), "exec")
        texts[p] = text
    for p, text in texts.items():  # all anchors matched: write
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
