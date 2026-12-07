"""Run the deferred mamba "align" postprocess of PP non-last ranks against the block-table rows of its own step.

The bug behind the MTP + PP crash (found 2026-10-10 on Eden's MIG slices). Under pipeline parallelism a non-last
rank learns a step's sampled / rejected counts pp_size steps later (PPHandler ring) and runs that step's
postprocess then: `update_pp_decode_requests` -> `postprocess_sampled` -> `MambaHybridModelState.postprocess_state`
-> `run_fused_postprocess_align`. That kernel (`postprocess_mamba_fused_kernel`, HAS_IDX_MAPPING) indexes the
PERSISTENT BATCH-ORDER block table with the old step's batch rows (`bt_row_idx = batch_idx`), but by then the
table holds the most recent batch's rows, and rows past it hold stale ids of freed blocks. The align copy (only
with speculative decoding: it saves the running state at the block-aligned position after acceptance) then writes
GDN / short-conv state bytes into another request's blocks or into reallocated blocks of other cache groups --
which alias the same physical block. Seen as: the QSA raw-K ring of an unrelated request turning into state bytes
(ring debug: its own last commit landed, the rows read back as packed bf16), the pre-indexer reading a "position"
of ~10^18 and faulting ("Warp Out-of-range Address", qsa_pre_indexer.py line 45); silently, corrupted GDN states
and attention KV of other requests.

Fix: preprocess_state keeps a copy of the step's batch-order rows of the mamba groups' block tables; the non-last
rank attaches it to the step's PPHandler slot after `receive`; the deferred postprocess hands it to
`run_fused_postprocess_align`, which points the kernel at those rows instead of the live table. Last-rank and
non-deferred postprocesses are unchanged (no override). The override's row pointers go to the GPU from pinned memory
without blocking: the first version's pageable copy synchronized the stream every step, so a non-last rank waited for
its in-flight forward before preparing the next step (profile 2026-10-12: ~10 ms of every ~51 ms step idle on L4 x4).

    python3 pp_align_snapshot_patch.py SITE_PACKAGES      (idempotent; keeps *.orig_snap backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# PP_ALIGN_SNAPSHOT"
FILES = {
    "vllm/v1/worker/gpu/model_states/mamba_hybrid.py": [
        (   # keep this step's batch-order rows
            "        ctx.run_fused_precopy(\n"
            "            num_reqs,\n"
            "            self._mamba_state_idx_gpu,\n"
            "            self._mamba_src_col_gpu,\n"
            "            self._mamba_src_off_gpu,\n"
            "            input_batch.idx_mapping,\n"
            "        )\n",
            "        ctx.run_fused_precopy(\n"
            "            num_reqs,\n"
            "            self._mamba_state_idx_gpu,\n"
            "            self._mamba_src_col_gpu,\n"
            "            self._mamba_src_off_gpu,\n"
            "            input_batch.idx_mapping,\n"
            "        )\n"
            "        " + MARK + ": this step's batch-order rows, for a postprocess a PP non-last rank\n"
            "        # runs pp_size steps later (the live table then holds another batch's rows)\n"
            "        self.last_align_bt_snapshot = (\n"
            "            num_reqs, [block_tables[gid][:num_reqs].clone() for gid in mamba_group_ids])\n",
        ),
        (
            "    def postprocess_state(\n"
            "        self,\n"
            "        idx_mapping: torch.Tensor,\n"
            "        num_sampled: torch.Tensor | int,\n"
            "        num_computed_tokens: torch.Tensor | None = None,\n"
            "    ) -> None:\n",
            "    def postprocess_state(\n"
            "        self,\n"
            "        idx_mapping: torch.Tensor,\n"
            "        num_sampled: torch.Tensor | int,\n"
            "        num_computed_tokens: torch.Tensor | None = None,\n"
            "        block_tables_override: list[torch.Tensor] | None = None,  " + MARK + "\n"
            "    ) -> None:\n",
        ),
        (
            "            self._mamba_ctx.run_fused_postprocess_align(\n"
            "                num_reqs,\n"
            "                self.num_accepted_tokens_gpu,\n"
            "                self._mamba_state_idx_gpu,\n"
            "                num_computed_tokens,\n"
            "                idx_mapping,\n"
            "            )\n",
            "            self._mamba_ctx.run_fused_postprocess_align(\n"
            "                num_reqs,\n"
            "                self.num_accepted_tokens_gpu,\n"
            "                self._mamba_state_idx_gpu,\n"
            "                num_computed_tokens,\n"
            "                idx_mapping,\n"
            "                block_tables_override=block_tables_override,  " + MARK + "\n"
            "            )\n",
        ),
    ],
    "vllm/v1/worker/mamba_utils.py": [
        (
            "        new_num_computed_tokens_gpu: torch.Tensor,\n"
            "        idx_mapping: torch.Tensor,\n"
            "    ) -> None:\n"
            "        \"\"\"V2 align postprocess: save the running state to the block-aligned\n",
            "        new_num_computed_tokens_gpu: torch.Tensor,\n"
            "        idx_mapping: torch.Tensor,\n"
            "        block_tables_override: list[torch.Tensor] | None = None,  " + MARK + "\n"
            "    ) -> None:\n"
            "        \"\"\"V2 align postprocess: save the running state to the block-aligned\n",
        ),
        (
            "        total_states = self.num_states\n"
            "        grid = (num_reqs, total_states, _TEMPORAL_TILES)\n"
            "        postprocess_mamba_fused_kernel[grid](\n",
            "        bt_ptrs, bt_stride = self.block_table_ptrs, self.block_table_stride_req\n"
            "        if block_tables_override is not None:  " + MARK + ": the deferred step's own rows\n"
            "            # pinned + non_blocking: a pageable host copy syncs the stream, i.e. waits for the in-flight\n"
            "            # forward before the next step's inputs can be prepared (~35 ms a step on L4 x4)\n"
            "            bt_ptrs = torch.tensor(\n"
            "                [_reinterpret_u64_as_i64(t.data_ptr()) for t in block_tables_override],\n"
            "                dtype=torch.int64, pin_memory=True,\n"
            "            ).to(self.block_table_ptrs.device, non_blocking=True)\n"
            "            bt_stride = block_tables_override[0].stride(0)\n"
            "        total_states = self.num_states\n"
            "        grid = (num_reqs, total_states, _TEMPORAL_TILES)\n"
            "        postprocess_mamba_fused_kernel[grid](\n",
        ),
        (
            "            None,  # num_draft: unused under PRECOMPUTED_NEW_COMPUTED\n"
            "            self.block_table_ptrs,\n"
            "            self.block_table_stride_req,\n",
            "            None,  # num_draft: unused under PRECOMPUTED_NEW_COMPUTED\n"
            "            bt_ptrs,  " + MARK + "\n"
            "            bt_stride,\n",
        ),
    ],
    "vllm/v1/worker/gpu/pp_utils.py": [
        (
            "        return dict(\n"
            "            sampled_tokens=slot.sampled_tokens,\n"
            "            num_sampled=slot.num_sampled,\n"
            "            num_rejected=slot.num_rejected,\n"
            "            idx_mapping=idx_mapping,\n"
            "        )\n",
            "        return dict(\n"
            "            sampled_tokens=slot.sampled_tokens,\n"
            "            num_sampled=slot.num_sampled,\n"
            "            num_rejected=slot.num_rejected,\n"
            "            idx_mapping=idx_mapping,\n"
            "            bt_snapshot=getattr(slot, \"bt_snapshot\", None),  " + MARK + "\n"
            "        )\n",
        ),
    ],
    "vllm/v1/worker/gpu/model_runner.py": [
        (   # attach the step's rows to its ring slot
            "            all_decode_next = self.pp_handler.receive(input_batch)\n",
            "            all_decode_next = self.pp_handler.receive(input_batch)\n"
            "            snap = self.model_state.__dict__.pop(\"last_align_bt_snapshot\", None)  " + MARK + "\n"
            "            if self.pp_handler.queue and self.pp_handler.queue[-1] is not None and (\n"
            "                snap is not None and snap[0] == input_batch.num_reqs\n"
            "            ):\n"
            "                self.pp_handler.queue[-1].bt_snapshot = snap[1]\n",
        ),
        (
            "        num_rejected: torch.Tensor,\n"
            "        query_start_loc: torch.Tensor | None = None,\n"
            "    ) -> None:\n"
            "        # Update the number of computed tokens.\n",
            "        num_rejected: torch.Tensor,\n"
            "        query_start_loc: torch.Tensor | None = None,\n"
            "        bt_snapshot: list[torch.Tensor] | None = None,  " + MARK + "\n"
            "    ) -> None:\n"
            "        # Update the number of computed tokens.\n",
        ),
        (
            "        self.model_state.postprocess_state(\n"
            "            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu\n"
            "        )\n",
            "        self.model_state.postprocess_state(\n"
            "            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu,\n"
            "            **({\"block_tables_override\": bt_snapshot} if bt_snapshot is not None else {}),  "
            + MARK + "\n"
            "        )\n",
        ),
    ],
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
            if text.count(old) != 1:
                print(f"{rel}: anchor found {text.count(old)} times -- nothing patched:\n{old[:160]}")
                return 1
            text = text.replace(old, new)
        compile(text, str(p), "exec")
        texts[p] = text
    for p, text in texts.items():  # all anchors matched: write
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_snap"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
