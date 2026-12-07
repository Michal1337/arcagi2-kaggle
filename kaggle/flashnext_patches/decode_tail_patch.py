"""Reply-tail GDN state checkpoints: a session's next turn resumes at the end of the previous reply, not its prompt.

The measurement (2026-10-28, crash_repro 1933977, --enable-prompt-tokens-details + a per-call usage log): every
agent turn re-prefills the whole previous reply (excess / previous reply = 1.19-1.29 per turn; ~1 prefilled token
per generated token). The cause is the runtime's align-mode prefix cache, not the harness:
  * a hybrid hit needs a GDN (and PLE short-conv) state at the hit position in every mamba group, and those states
    exist only where a scheduler step ENDED: full 2,304-token blocks and the prompt's last 128-token boundary (the
    scheduler splits the prompt so a chunk ends there; MambaManager._cache_partial_tail_block);
  * decode steps are 1-4 tokens (MTP-3), so a reply crosses 128-token boundaries mid-step: no state there. Even the
    full-block checkpoints a decode step writes (RecoverSSM's boundary replay + the align postprocess) are lost:
    MambaManager.remove_skipped_blocks frees that block before cache_blocks hashes it, unless the step ended
    exactly on the boundary;
  * the attention groups register a partial entry only at the prompt's last 128 boundary.
--mamba-cache-mode all does not change it (1933977: 1.25-1.31).

This patch writes the exact state at every ARC_DECODE_TAIL_UNIT-token boundary (default off; 128 = the hash unit)
a reply crosses into a per-request "tail" block and registers it as a partial prefix-cache entry, the same entry the
prompt tail has; the attention groups get an extra key at the same position. The next turn's hit then ends <= 1 unit
+ the MTP hash-unit drop below the previous reply's end.

2026-10-29 consolidation (with arcagi3's decode-ckpt, see its TOKS_FINDINGS.md):
  * the attention keys at the reply tails are EXTRA keys (BlockPool._insert_block_hash); the prompt-tail entry stays.
    The first version moved the attention group's partial entry to the reply's latest boundary with
    cache_partial_block, which removes a block's shorter entries -- and the prompt-tail entry with them: with
    ARC_REPLY_PIN=0 one re-tokenized reply token sent the next turn back to the junction (whole-context re-prefill;
    reproduced on the real KV manager classes);
  * pipeline parallelism: a non-last stage writes T in the reaching step's deferred postprocess, which runs only if
    the request is scheduled again pp_size steps later (pp_utils.get_prev_sampled_outputs drops freed requests). A
    reached T is registered once the request has been scheduled pp_size - 1 more times; one reached in a request's
    last pp_size - 1 steps is dropped (the next turn resumes at the tail before it, <= 1 unit earlier);
  * a target is assigned at the step that can reach it (T - computed <= the step's scheduled tokens), not
    ARC_DECODE_TAIL_LEAD (was 32) tokens before: the target block is held for one step (~0.1 extra blocks per group
    per running request instead of ~0.75);
  * a previous turn's reply tail this request resumes from goes to the front of the free queue (still cached) once
    this request registers its own first tail: it is superseded (arcagi3 decode-ckpt's SETTLE);
  * block-aligned targets too (the first version skipped them: with the INT cache's 2304-token blocks every 18th
    unit had no tail -- a reply ending in the 128 tokens after one resumed a unit or more earlier, at the prompt tail
    if it was the reply's first boundary).

  scheduler (KVCacheManager.allocate_slots, after cache_blocks): a decoding request gets a target T (the first
      multiple of the unit above its optimistic num_computed_tokens, block ends included) and one
      fresh block per align mamba group (GDN, PLE), sent to the workers as SchedulerOutput.arc_decode_tails. When the
      request's real token count shows T was passed (request.num_tokens - 1 >= T, at its next allocation or when it
      is freed), each group's block gets the partial hash at T. The two newest are held until the request is freed
      (then freed last = evicted last): MTP drops one hash unit below the attention entry (the reply's latest 128
      boundary), so the next turn resumes at the second-newest (one is held when the speculative config disables
      that drop: disable_eagle_block_drop). Older ones go back UNCACHED (the next target reuses
      them; freed cached, every new target evicted another session's cached block). The first reply tail releases the
      runtime's retained prompt-tail state (still cached: the fallback when the next prompt's tokens differ inside
      the reply). A target is assigned at the step that can reach it; steady state ~1.1 extra blocks per group. An
      unregistered target goes back with the request's blocks (pop_blocks_for_free).
  workers (V2 model runner, keyed by request slot like recoverssm_pp_patch, so PP's deferred postprocess is safe):
      preprocess_state snapshots each row's running state block; postprocess_state, for a row whose accepted window
      reached T (nc_before < T <= nc_after), copies the conv / short-conv windows ending at T into the tail block
      (_copy_mamba_state_block with token_bias = T - nc_before - 1, the align postprocess's own copy) and, when the
      step ended exactly at T, the committed GDN state of the running block; the GDN state at a T inside the window
      is replayed by RecoverSSM's slot commit (a third pass, before the in-place one: exactly T - nc_before accepted
      tokens from the pre-step state, the boundary checkpoint's arithmetic).
The worker writes T iff nc_before < T <= nc_after for a step that carries T, and the scheduler registers iff the
request's tokens reached T after a target it assigned above every in-flight step's start -- the same event.

Needs recoverssm_pp_patch (applied by the sbatch) and pp_align_snapshot_patch (pass it before this one).

    python3 decode_tail_patch.py SITE_PACKAGES      (idempotent; keeps *.orig_tail backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# DECODE_TAIL_PATCH"

# ----------------------------------------------------------------------------------------------------- scheduler side
STKM_HEADER_OLD = "import itertools\nfrom abc import ABC, abstractmethod\n"
STKM_HEADER_NEW = ("import itertools\nimport os as _arc_os  " + MARK + "\nfrom abc import ABC, abstractmethod\n")
STKM_UNIT = '''
_ARC_TAIL_UNIT = int(_arc_os.environ.get("ARC_DECODE_TAIL_UNIT", "0") or 0)  ''' + MARK + '''


class SingleTypeKVCacheManager(ABC):
'''

# (The attention groups' stock prompt-tail registration, _cache_partial_tail_block, stays as it is: it re-registers
# the prompt-tail entry every step, so the entry survives a block's partial -> full promotion. The reply tails get
# extra keys from KVCacheManager._arc_decode_tail.)

POP_OLD = '''        retained_tail = None
        if self.mamba_cache_mode == "align":
'''
POP_NEW = '''        arc_tail = self.__dict__.get("_arc_tail_blocks", {}).pop(request_id, None)  ''' + MARK + '''
        arc_held = self.__dict__.get("_arc_tail_held", {}).pop(request_id, None)
        # a previous reply tail it resumed from and never superseded stays where it is (the game's resume point)
        self.__dict__.get("_arc_consumed", {}).pop(request_id, None)
        retained_tail = None
        if self.mamba_cache_mode == "align":
'''
POP2_OLD = '''        blocks = super().pop_blocks_for_free(request_id)
        if retained_tail is None:
            return blocks
'''
POP2_NEW = '''        blocks = super().pop_blocks_for_free(request_id)
        if arc_tail is not None:  ''' + MARK + ''': a decode-tail target never registered
            blocks = [*blocks, arc_tail]
        if arc_held:  # the two newest reply tails: freed last, evicted last (the next turn resumes at one of them)
            blocks = [*arc_held[::-1], *blocks] if retained_tail is None else [*arc_held[::-1], retained_tail, *blocks]
            retained_tail = None
        if retained_tail is None:
            return blocks
'''

REGISTER_OLD = '''    def _cache_partial_tail_block(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None,
    ) -> BlockHashWithGroupId | None:
'''
REGISTER_NEW = '''    def _arc_register_decode_tail(self, request: Request, num_tokens: int) -> None:  ''' + MARK + '''
        """The worker wrote this group's state at ``num_tokens`` into the request's target block: key it there and
        keep it as the request's tail copy (the previous copy is released)."""
        block = self.__dict__.get("_arc_tail_blocks", {}).pop(request.request_id, None)
        if block is None:
            return
        if num_tokens % self.block_size == 0:
            # a block end (cache_partial_block takes partial positions only): the same chain-hash key, on the fresh
            # target block
            from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

            partial_hash = make_block_hash_with_group_id(
                request.block_hashes[num_tokens // self.block_pool.hash_block_size - 1], self.kv_cache_group_id
            )
            self.block_pool._insert_block_hash(partial_hash, block, num_tokens=num_tokens)
        else:
            partial_hash = self.block_pool.cache_partial_block(
                request=request,
                block=block,
                num_tokens=num_tokens,
                kv_cache_group_id=self.kv_cache_group_id,
                block_size=self.block_size,
            )
        if partial_hash is not None:
            self.cached_blocks_this_step.add(partial_hash)
            # (a later copy-on-write from this block is a next turn resuming from a reply tail)
            self.block_pool.__dict__.setdefault("_arc_tail_ids", {})[block.block_id] = partial_hash
        held_by_request = self.__dict__.setdefault("_arc_tail_held", {})
        if request.request_id not in held_by_request:
            # the first reply tail: the previous turn's tail this request resumed from is superseded -> the front of
            # the free queue, still cached
            queue = self.block_pool.free_block_queue
            for consumed, consumed_hash in self.__dict__.get("_arc_consumed", {}).pop(request.request_id, ()):
                if not consumed.is_null and consumed.block_hash == consumed_hash and consumed.ref_cnt == 0:
                    queue.remove(consumed)
                    queue.prepend_n([consumed])
            # and the runtime's retained prompt-tail state goes back to the pool, still cached: the next turn resumes
            # there only if its tokens differ inside this reply (re-tokenized text; none with reply_token_pin_patch)
            released = []
            copy = self._retained_tail_blocks.pop(request.request_id, None)
            if copy is not None:
                released.append(copy)
            retained_idx = self._retained_state_block_idx.pop(request.request_id, None)
            if retained_idx is not None:
                blocks = self.req_to_blocks[request.request_id]
                released.append(blocks[retained_idx])
                blocks[retained_idx] = self._null_block
            if released:
                self.block_pool.free_blocks(released)
        # With the EAGLE/MTP block drop the next turn's hit falls one hash unit below the attention entry (the reply's
        # latest 128 boundary), usually where the newest tail is -- the hit lands on the one before, so the TWO newest
        # are held (1934072: only the newest put every hit back at the prompt tail). With the drop disabled
        # (speculative config disable_eagle_block_drop) the hit lands on the newest itself: one is held.
        keep = 2 if self.drop_eagle_checkpoint_block else 1
        held = held_by_request.setdefault(request.request_id, [])
        held.append(block)  # (the allocation's reference, until the request is freed)
        if len(held) > keep:
            # superseded: back to the pool UNCACHED, so the next target reuses it -- freed with its hash it would sit
            # at the cached end of the free queue and every new target would evict another session's cached block
            oldest = held.pop(0)
            self.block_pool.__dict__.get("_arc_tail_ids", {}).pop(oldest.block_id, None)
            self.block_pool._maybe_evict_cached_block(oldest)
            self.block_pool.free_blocks([oldest])

''' + REGISTER_OLD

COW_OLD = '''        self._pending_cow_copies.append((source_block, cow_block))
        cow_block.ref_cnt += 1
'''
COW_NEW = COW_OLD + '''        tail_hash = self.block_pool.__dict__.get("_arc_tail_ids", {}).get(source_block.block_id)  ''' + MARK + '''
        if tail_hash is not None and tail_hash == source_block.block_hash:
            # a previous turn's reply tail this request resumes from: superseded once it registers its own
            self.__dict__.setdefault("_arc_consumed", {}).setdefault(request_id, []).append((source_block, tail_hash))
'''

KVM_IMPORT_OLD = "import itertools\nfrom collections.abc import Sequence\n"
KVM_IMPORT_NEW = ("import itertools\nimport os as _arc_os  " + MARK + "\nfrom collections.abc import Sequence\n")
KVM_CACHE_OLD = '''        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        return self.create_kv_cache_blocks(new_blocks)
'''
KVM_CACHE_NEW = '''        self.coordinator.cache_blocks(request, num_tokens_to_cache)
        if _ARC_TAIL_UNIT > 0:  ''' + MARK + '''
            self._arc_decode_tail(request, scheduled=num_new_tokens)

        return self.create_kv_cache_blocks(new_blocks)
'''
KVM_FREE_OLD = '''            request: The request to free the blocks.

        """
        self.coordinator.free(request.request_id)
'''
KVM_FREE_NEW = '''            request: The request to free the blocks.

        """
        if _ARC_TAIL_UNIT > 0:  ''' + MARK + ''': register a target its last step reached
            self._arc_decode_tail(request, finishing=True)
        self.coordinator.free(request.request_id)
'''
KVM_LOOKUP_OLD = '''        computed_blocks, num_new_computed_tokens, num_uncached = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length
            )
        )
'''
KVM_LOOKUP_NEW = KVM_LOOKUP_OLD + '''        if _ARC_TAIL_DEBUG:  ''' + MARK + '''
            self._arc_tail_debug(request, num_new_computed_tokens, max_cache_hit_length)
'''
KVM_METHODS_OLD = '''    def take_kv_cache_block_copies(
        self,
'''
KVM_METHODS_NEW = '''    def _arc_tail_managers(self) -> list:  ''' + MARK + '''
        managers = self.__dict__.get("_arc_managers")
        if managers is None:
            from vllm.v1.core.single_type_kv_cache_manager import MambaManager

            managers = [
                m for m in self.coordinator.single_type_managers
                if isinstance(m, MambaManager) and m.mamba_cache_mode == "align" and m.enable_caching
                and m.block_pool.hash_block_size < m.block_size
            ]
            if managers and _ARC_TAIL_UNIT % managers[0].block_pool.hash_block_size:
                managers = []
            # the GDN state inside an MTP window is written by RecoverSSM's slot commit only
            if _arc_os.environ.get("VLLM_ARC3_GDN_RECOVERSSM", "0") != "1":
                managers = []
            self._arc_managers = managers
        return managers

    def _arc_attn_managers(self) -> list:  ''' + MARK + '''
        managers = self.__dict__.get("_arc_attn")
        if managers is None:
            from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

            managers = [
                m for m in self.coordinator.single_type_managers
                if isinstance(m, FullAttentionManager) and m.enable_caching
                and type(m).__name__ not in ("CircularBufferManager", "KpoolTailManager")
            ]
            self._arc_attn = managers
        return managers

    def _arc_decode_tail(self, request: Request, finishing: bool = False, scheduled: int = 0) -> None:
        """Register a reached decode-tail target; give a decoding request its next one (see decode_tail_patch.py)."""
        managers = self._arc_tail_managers()
        if not managers:
            return
        request_id = request.request_id
        pending = self.__dict__.setdefault("_arc_tail_pending", {})
        target = pending.get(request_id)
        if target is not None:
            hash_unit = managers[0].block_pool.hash_block_size
            if request.num_tokens - 1 >= target and len(request.block_hashes) * hash_unit >= target:
                # Pipeline parallelism: a non-last stage writes T in the reaching step's deferred postprocess, run
                # when the request is scheduled again pp_size steps later -- never if it was freed first
                # (pp_utils.get_prev_sampled_outputs). Register once it has been scheduled pp_size - 1 more times
                # since the reach was seen (pp_size 1: now); at its free, only if that already holds.
                seen = self.__dict__.setdefault("_arc_tail_seen", {})
                waited = seen.get(request_id)
                waited = 0 if waited is None else waited + (0 if finishing else 1)
                seen[request_id] = waited
                if waited < max(getattr(self, "_arc_pp", 2), 1) - 1:
                    if not finishing:
                        return
                    del pending[request_id]  # (dropped: its blocks go back with the request's)
                    seen.pop(request_id, None)
                    self.__dict__.get("_arc_tail_updates", {}).pop(request_id, None)
                    return
                seen.pop(request_id, None)
                for manager in managers:
                    manager._arc_register_decode_tail(request, target)
                # the attention groups: an extra key at T on the block holding it (BlockPool._insert_block_hash;
                # cache_partial_block would drop the block's shorter keys, the prompt-tail entry among them)
                from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

                key = request.block_hashes[target // hash_unit - 1]
                for manager in self._arc_attn_managers():
                    if target % manager.block_size == 0:
                        continue  # (a block end: the full block's own hash is that key)
                    blocks = manager.req_to_blocks.get(request_id) or []
                    idx = target // manager.block_size
                    if idx < len(blocks) and not blocks[idx].is_null:
                        manager.block_pool._insert_block_hash(
                            make_block_hash_with_group_id(key, manager.kv_cache_group_id), blocks[idx],
                            num_tokens=target,
                        )
                del pending[request_id]
                if _ARC_TAIL_DEBUG:  # (task key = the chain hash at unit 63: the system prompt + the task's start)
                    import time as _arc_time

                    self.__dict__.setdefault("_arc_dbg_last", {})[
                        request.block_hashes[min(63, len(request.block_hashes) - 1)]
                    ] = (target, request.block_hashes[target // hash_unit - 1], _arc_time.monotonic())
                count = self.__dict__.get("_arc_tail_count", 0) + 1
                self._arc_tail_count = count
                if count in (1, 100, 1000, 10000, 100000):
                    from vllm.logger import init_logger as _arc_init_logger

                    _arc_init_logger("vllm.arc_decode_tail").info(
                        "ARC decode tail: %d reply-tail checkpoints registered (unit %d, this one at %d of %d prompt "
                        "+ output tokens)", count, _ARC_TAIL_UNIT, target, request.num_tokens)
            elif finishing:
                del pending[request_id]  # (its blocks go back with the request's: pop_blocks_for_free)
                self.__dict__.get("_arc_tail_seen", {}).pop(request_id, None)
                self.__dict__.get("_arc_tail_updates", {}).pop(request_id, None)
                return
            else:
                return
        if finishing:
            return
        computed = request.num_computed_tokens  # (optimistic under async scheduling: >= every in-flight step's start)
        if computed < request.num_prompt_tokens or computed < request.num_tokens - 1:
            return  # not decoding (prefill, or a preempted request's recompute)
        # (block-aligned targets too: the decode step's own full-block checkpoint is freed before it is cached, see
        # above -- skipping them lost every block_size / unit-th unit, every 18th with the INT cache's 2304 blocks)
        target = (computed // _ARC_TAIL_UNIT + 1) * _ARC_TAIL_UNIT
        # assigned at the step that can reach it: this step covers [computed, computed + scheduled) (no earlier,
        # in-flight step can: computed is optimistic), so the target block is held about one step
        if target - computed > (_ARC_TAIL_LEAD or scheduled):
            return
        block_pool = managers[0].block_pool
        if block_pool.get_num_free_blocks() < len(managers) + _ARC_TAIL_RESERVE:
            return
        block_ids = {}
        for manager in managers:
            block = block_pool.get_new_blocks(1)[0]
            manager.__dict__.setdefault("_arc_tail_blocks", {})[request_id] = block
            block_ids[manager.kv_cache_group_id] = block.block_id
        pending[request_id] = target
        self.__dict__.setdefault("_arc_tail_updates", {})[request_id] = (target, block_ids)

    def _arc_tail_debug(self, request: Request, hit: int, max_length: int) -> None:
        """ARC_DECODE_TAIL_DEBUG: one line per long request whose hit is under half its prompt -- where its task's
        last reply tail was, whether this prompt still has those tokens, which groups still cache it, the longest
        cached entry and the leading full-block chain per group."""
        prompt = request.num_prompt_tokens
        if prompt <= 8192 or hit >= prompt // 2:
            return
        seen = self.__dict__.setdefault("_arc_dbg_seen", set())
        if request.request_id in seen or len(seen) > 5000:
            return
        seen.add(request.request_id)
        import time as _arc_time

        from vllm.logger import init_logger as _arc_init_logger

        managers = [
            m for m in self.coordinator.single_type_managers
            if m.enable_caching and type(m).__name__ not in ("CircularBufferManager", "KpoolTailManager")
        ]
        if not managers:
            return
        pool = managers[0].block_pool
        unit = pool.hash_block_size
        hashes = request.block_hashes
        top = min(max_length // unit, len(hashes))
        longest, leading = {}, {}
        for m in managers:
            gid = m.kv_cache_group_id
            longest[gid] = next(((i + 1) * unit for i in range(top - 1, -1, -1)
                                 if pool.get_cached_block(hashes[i], [gid])), 0)
            step, k = m.block_size // unit, 0
            while (k + 1) * step <= top and pool.get_cached_block(hashes[(k + 1) * step - 1], [gid]):
                k += 1
            leading[gid] = k * m.block_size
        prev = self.__dict__.get("_arc_dbg_last", {}).get(hashes[min(63, len(hashes) - 1)])
        if prev is None:
            prev_text = "no earlier tail for this task key"
        else:
            target, target_hash, t = prev
            same = len(hashes) >= target // unit and hashes[target // unit - 1] == target_hash
            groups = [m.kv_cache_group_id for m in managers if pool.get_cached_block(target_hash, [m.kv_cache_group_id])]
            prev_text = (f"last tail at {target} ({_arc_time.monotonic() - t:.0f} s ago), this prompt has it: {same}, "
                         f"cached in groups {groups}")
        _arc_init_logger("vllm.arc_decode_tail").info(
            "ARC tail debug: prompt %d hit %d images %d | %s | longest entry per group %s | leading full blocks per "
            "group %s | free blocks %d", prompt, hit, len(getattr(request, "mm_features", None) or []), prev_text,
            longest, leading, pool.get_num_free_blocks())

    def take_arc_decode_tails(self) -> dict | None:
        """This step's new targets for the workers: request id -> (T, {kv cache group id: block id})."""
        updates = self.__dict__.get("_arc_tail_updates")
        if not updates:
            return None
        self._arc_tail_updates = {}
        return updates

''' + KVM_METHODS_OLD
KVM_UNIT_OLD = "\nclass KVCacheManager:\n"
KVM_UNIT_NEW = ('''
_ARC_TAIL_UNIT = int(_arc_os.environ.get("ARC_DECODE_TAIL_UNIT", "0") or 0)  ''' + MARK + '''
_ARC_TAIL_RESERVE = int(_arc_os.environ.get("ARC_DECODE_TAIL_RESERVE", "64"))  # free blocks left for admissions
_ARC_TAIL_DEBUG = _arc_os.environ.get("ARC_DECODE_TAIL_DEBUG", "0") == "1"
# tokens before T a target is assigned at (0: the scheduled step that can reach it)
_ARC_TAIL_LEAD = int(_arc_os.environ.get("ARC_DECODE_TAIL_LEAD", "0") or 0)

''' + KVM_UNIT_OLD)

SCHED_OLD = '''            ec_manager_metadata=self.encoder_cache_manager.get_manager_metadata(),
        )
'''
SCHED_NEW = '''            ec_manager_metadata=self.encoder_cache_manager.get_manager_metadata(),
        )
        if hasattr(self.kv_cache_manager, "take_arc_decode_tails"):  ''' + MARK + '''
            scheduler_output.arc_decode_tails = self.kv_cache_manager.take_arc_decode_tails()
            # (the pipeline depth: a reached tail is registered pp_size - 1 scheduled steps later)
            self.kv_cache_manager._arc_pp = self.vllm_config.parallel_config.pipeline_parallel_size
'''

# -------------------------------------------------------------------------------------------------------- worker side
RUNNER_OLD = '''            self.update_requests(scheduler_output)
            self.block_tables.apply_staged_writes()
'''
RUNNER_NEW = '''            self.update_requests(scheduler_output)
            arc_tails = getattr(scheduler_output, "arc_decode_tails", None)  ''' + MARK + '''
            if arc_tails and hasattr(self.model_state, "arc_set_decode_tails"):
                self.model_state.arc_set_decode_tails(
                    arc_tails, self.req_states.req_id_to_index, self.kv_cache_config
                )
            self.block_tables.apply_staged_writes()
'''

HYBRID_ADD_OLD = '''        self.num_accepted_tokens_gpu[req_index].fill_(1)
'''
HYBRID_ADD_NEW = '''        self.num_accepted_tokens_gpu[req_index].fill_(1)
        if self.__dict__.get("_arc_tail_T") is not None:  ''' + MARK + ''': a new request has no tail target
            self._arc_tail_T[req_index].fill_(-1)
'''
HYBRID_SNAP_OLD = '''            num_reqs, [block_tables[gid][:num_reqs].clone() for gid in mamba_group_ids])
'''
HYBRID_SNAP_NEW = HYBRID_SNAP_OLD + '''        if self.__dict__.get("_arc_tail_T") is not None:  ''' + MARK + ''': each row's running block, by slot
            _arc_tail_snap_kernel[(num_reqs,)](
                input_batch.idx_mapping,
                self._mamba_state_idx_gpu,
                ctx.block_table_ptrs,
                ctx.block_table_stride_req,
                self._arc_pair,
                self._arc_pair.shape[1],
                NUM_GROUPS=self._arc_pair.shape[0],
            )
'''
HYBRID_POST_OLD = '''        if (
            self._align_mode
            and num_computed_tokens is not None
            and self._mamba_ctx is not None
        ):
            self._mamba_ctx.run_fused_postprocess_align(
'''
HYBRID_POST_NEW = '''        if (  ''' + MARK + ''': the windows ending at a reached tail target (before the align
            # postprocess, which may reset num_accepted for rows that crossed a mamba block)
            num_computed_tokens is not None
            and self.__dict__.get("_arc_tail_T") is not None
            and self._mamba_ctx is not None
            and self._mamba_ctx.is_initialized
        ):
            ctx = self._mamba_ctx
            _arc_tail_copy_kernel[(num_reqs, ctx.num_states)](
                idx_mapping,
                self._arc_tail_T,
                num_computed_tokens,
                self.num_accepted_tokens_gpu,
                self._arc_pair_ptrs,
                ctx.state_base_addrs,
                ctx.state_block_strides,
                ctx.state_elem_sizes,
                ctx.state_inner_sizes,
                ctx.state_conv_widths,
                ctx.state_group_indices,
                ctx.state_dim_row_count,
                ctx.state_dim_row_stride,
                COPY_BLOCK_SIZE=1024,
                CONV_STATE_DIM_FIRST=_arc_mu.is_conv_state_dim_first(),
            )
''' + HYBRID_POST_OLD
HYBRID_TAIL = '''

# ''' + MARK[2:] + ''': reply-tail state checkpoints (see decode_tail_patch.py) ---------------------------------------
from vllm.v1.worker import mamba_utils as _arc_mu  # noqa: E402
from vllm.v1.worker.mamba_utils import (  # noqa: E402
    TEMPORAL_RUNNING_SLOT as _ARC_TEMPORAL_RUNNING_SLOT,
    _copy_mamba_state_block as _arc_copy_mamba_state_block,
)


@triton.jit
def _arc_tail_snap_kernel(
    idx_mapping_ptr,
    state_idx_ptr,
    block_table_ptrs_ptr,
    block_table_stride_req,
    pair_ptr,
    max_slots,
    NUM_GROUPS: tl.constexpr,
):
    """pair[group, slot, 0] = the row's running state block (block_table[row, state_idx[slot]])."""
    row = tl.program_id(0)
    slot = tl.load(idx_mapping_ptr + row).to(tl.int64)
    if slot < 0:
        return
    col = tl.load(state_idx_ptr + slot).to(tl.int64)
    if (col < 0) | (col >= block_table_stride_req):
        return
    for group in tl.static_range(NUM_GROUPS):
        table = tl.load(block_table_ptrs_ptr + group).to(tl.pointer_type(tl.int32))
        block = tl.load(table + row * block_table_stride_req + col)
        tl.store(pair_ptr + (group * max_slots + slot) * 2, block)


@triton.jit
def _arc_tail_copy_kernel(
    idx_mapping_ptr,
    tail_target_ptr,
    num_computed_ptr,
    num_accepted_ptr,
    pair_ptrs_ptr,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
):
    """A row whose accepted window reached its slot's target T: the state ending at T -> the slot's tail block.

    Conv / short-conv windows for any T in the window (shift T - nc_before - 1, as the align postprocess); the
    recurrent state only when the step ended at T (the committed running state; inside the window RecoverSSM's
    slot commit replays it).
    """
    row = tl.program_id(0)
    state_idx = tl.program_id(1)
    slot = tl.load(idx_mapping_ptr + row).to(tl.int64)
    if slot < 0:
        return
    target = tl.load(tail_target_ptr + slot)
    if target <= 0:
        return
    new_computed = tl.load(num_computed_ptr + slot).to(tl.int64)
    accepted = tl.load(num_accepted_ptr + slot).to(tl.int64)
    running_tokens = new_computed - accepted + 1
    if (target < running_tokens) | (target > new_computed):
        return
    conv_width = tl.load(state_conv_widths_ptr + state_idx)
    if (conv_width == 0) & (target != new_computed):
        return
    zero = slot - slot  # (runtime column / stride values, as the align kernels pass them)
    _arc_copy_mamba_state_block(
        state_idx,
        slot,
        zero,
        zero + 1,
        (target - running_tokens).to(tl.int32),
        pair_ptrs_ptr,
        zero + 2,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        state_dim_row_count_ptr,
        state_dim_row_stride_ptr,
        zero,
        COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST,
        1,
        _ARC_TEMPORAL_RUNNING_SLOT,
    )


def _arc_set_decode_tails(self, tails, req_id_to_index, kv_cache_config) -> None:
    """The scheduler's new targets: tails = {request id: (T, {kv cache group id: tail block id})}, by slot."""
    if not self._align_mode:
        return
    group_ids, _ = self._get_mamba_group_info(kv_cache_config)
    if self.__dict__.get("_arc_tail_T") is None:
        n = self.max_num_reqs
        self._arc_tail_T = torch.full((n,), -1, dtype=torch.int64, device=self.device)
        self._arc_pair = torch.zeros((len(group_ids), n, 2), dtype=torch.int32, device=self.device)
        self._arc_pair_ptrs = torch.tensor(
            [self._arc_pair[i].data_ptr() for i in range(len(group_ids))], dtype=torch.int64, device=self.device
        )
        if self.recoverssm is not None:
            group_index = {gid: i for i, gid in enumerate(group_ids)}
            tail_T, pair = self._arc_tail_T, self._arc_pair

            def record_tail(store, idx_mapping, gid):
                i = group_index.get(gid)
                if i is not None and hasattr(store, "record_tail"):
                    store.record_tail(idx_mapping, tail_T, pair[i])

            self.recoverssm.arc_decode_tail = record_tail
    slots, targets, blocks = [], [], []
    for request_id, (target, block_ids) in tails.items():
        slot = req_id_to_index.get(request_id)
        if slot is None:
            continue
        slots.append(slot)
        targets.append(target)
        blocks.append([block_ids.get(gid, 0) for gid in group_ids])
    if not slots:
        return
    # pinned + non_blocking: a pageable copy would wait for the in-flight forward (see pp_align_snapshot_patch)
    slot_t = torch.tensor(slots, dtype=torch.int64, pin_memory=True).to(self.device, non_blocking=True)
    target_t = torch.tensor(targets, dtype=torch.int64, pin_memory=True).to(self.device, non_blocking=True)
    block_t = torch.tensor(blocks, dtype=torch.int32, pin_memory=True).to(self.device, non_blocking=True)
    self._arc_tail_T.index_copy_(0, slot_t, target_t)
    for i in range(len(group_ids)):
        self._arc_pair[i, :, 1].index_copy_(0, slot_t, block_t[:, i].contiguous())


MambaHybridModelState.arc_set_decode_tails = _arc_set_decode_tails
'''

RSSM_INIT_OLD = '''        self.pending_rows = 0
        self.mamba_block_size: int | None = None
'''
RSSM_INIT_NEW = RSSM_INIT_OLD + '''        self.slot_tail_len = torch.zeros(self.num_slots, dtype=torch.int32, device=device)  ''' + MARK + '''
        self.slot_tail_block = torch.full((self.num_slots,), -1, dtype=torch.int64, device=device)
        self.arc_tail_on = False
        self._arc_last = None
'''
RSSM_REC_OLD = '''        """Descriptors of this step's speculative rows; their records are stashed by the next flush."""
        num_rows = source_blocks.shape[0]
'''
RSSM_REC_NEW = '''        """Descriptors of this step's speculative rows; their records are stashed by the next flush."""
        self._arc_last = None  ''' + MARK + '''
        num_rows = source_blocks.shape[0]
'''
RSSM_REC2_OLD = '''        self.pending_rows = num_rows

    def flush(self) -> None:
'''
RSSM_REC2_NEW = '''        self.pending_rows = num_rows
        self._arc_last = (request_indices, num_computed_tokens if align else None, num_rows)  ''' + MARK + '''

    def record_tail(self, idx_mapping, tail_target, tail_pair) -> None:  ''' + MARK + '''
        """This step's rows: the replay length to the slot's decode-tail target and its block (-1: none)."""
        last = self._arc_last
        if last is None or last[1] is None:
            return
        request_indices, num_computed_tokens, num_rows = last
        _arc_slot_tail_record_kernel[(num_rows,)](
            idx_mapping,
            request_indices,
            num_computed_tokens,
            tail_target,
            tail_pair,
            self.slot_tail_len,
            self.slot_tail_block,
            self.num_slots,
        )
        self.arc_tail_on = True

    def flush(self) -> None:
'''
RSSM_KERNEL_OLD = '''class GDNRecoverSSMSlotStore:
'''
RSSM_KERNEL_NEW = '''@triton.heuristics({"HAS_REQUEST_INDICES": lambda args: args["request_indices"] is not None})
@triton.jit
def _arc_slot_tail_record_kernel(  ''' + MARK + '''
    idx_mapping,
    request_indices,
    num_computed_tokens,
    tail_target,
    tail_pair,
    slot_tail_len,
    slot_tail_block,
    num_slots,
    HAS_REQUEST_INDICES: tl.constexpr,
):
    """One speculative row: tokens from its pre-step state to the slot's tail target, and the target's block."""
    row = tl.program_id(0)
    batch_row = row
    if HAS_REQUEST_INDICES:
        batch_row = tl.load(request_indices + row).to(tl.int64)
    slot = tl.load(idx_mapping + batch_row).to(tl.int64)
    if (slot < 0) | (slot >= num_slots):
        return
    target = tl.load(tail_target + slot)
    computed = tl.load(num_computed_tokens + batch_row).to(tl.int64)
    tail_len = target - computed
    block = tl.load(tail_pair + slot * 2 + 1).to(tl.int64)
    ok = (target > 0) & (tail_len > 0) & (block > 0)
    tl.store(slot_tail_len + slot, tl.where(ok, tail_len, 0).to(tl.int32))
    tl.store(slot_tail_block + slot, tl.where(ok, block, -1))


''' + RSSM_KERNEL_OLD
RSSM_PASSES_OLD = '''        passes = (True, False) if self.mamba_block_size is not None else (False,)
        for checkpoint_only in passes:
'''
RSSM_PASSES_NEW = '''        passes = ()  ''' + MARK + ''': + the decode-tail replay, before the in-place pass overwrites the source
        if self.mamba_block_size is not None:
            passes += ((True, self.slot_boundary_len, self.slot_boundary_block),)
            if self.arc_tail_on:
                passes += ((True, self.slot_tail_len, self.slot_tail_block),)
        passes += ((False, self.slot_boundary_len, self.slot_boundary_block),)
        for checkpoint_only, boundary_lens, boundary_blocks in passes:
'''
RSSM_ARGS_OLD = '''                self.slot_src_block,
                self.slot_len,
                self.slot_boundary_len,
                self.slot_boundary_block,
                self.num_slots,
                H=num_k_heads,
'''
RSSM_ARGS_NEW = '''                self.slot_src_block,
                self.slot_len,
                boundary_lens,  ''' + MARK + '''
                boundary_blocks,
                self.num_slots,
                H=num_k_heads,
'''

STEP_GID_OLD = '''                    if idx_mapping is not None and hasattr(metadata, "record_recoverssm_slots"):
                        slot_metadata.append(metadata)
'''
STEP_GID_NEW = '''                    if idx_mapping is not None and hasattr(metadata, "record_recoverssm_slots"):
                        slot_metadata.append((metadata, group.kv_cache_group_id))  ''' + MARK + '''
'''
STEP_REC_OLD = '''        for metadata in slot_metadata:
            store = metadata.record_recoverssm_slots(idx_mapping)
            if store is not None:
                stores[id(store)] = store
'''
STEP_REC_NEW = '''        record_tail = getattr(self, "arc_decode_tail", None)  ''' + MARK + '''
        for metadata, gid in slot_metadata:
            store = metadata.record_recoverssm_slots(idx_mapping)
            if store is not None:
                stores[id(store)] = store
                if record_tail is not None:
                    record_tail(store, idx_mapping, gid)
'''

FILES = {
    "vllm/v1/core/single_type_kv_cache_manager.py": [
        (STKM_HEADER_OLD, STKM_HEADER_NEW),
        ("\n\nclass SingleTypeKVCacheManager(ABC):\n", STKM_UNIT),
        (COW_OLD, COW_NEW),
        (POP_OLD, POP_NEW),
        (POP2_OLD, POP2_NEW),
        (REGISTER_OLD, REGISTER_NEW),
    ],
    "vllm/v1/core/kv_cache_manager.py": [
        (KVM_IMPORT_OLD, KVM_IMPORT_NEW),
        (KVM_UNIT_OLD, KVM_UNIT_NEW),
        (KVM_CACHE_OLD, KVM_CACHE_NEW),
        (KVM_FREE_OLD, KVM_FREE_NEW),
        (KVM_LOOKUP_OLD, KVM_LOOKUP_NEW),
        (KVM_METHODS_OLD, KVM_METHODS_NEW),
    ],
    "vllm/v1/core/sched/scheduler.py": [(SCHED_OLD, SCHED_NEW)],
    "vllm/v1/worker/gpu/model_runner.py": [(RUNNER_OLD, RUNNER_NEW)],
    "vllm/v1/worker/gpu/model_states/mamba_hybrid.py": [
        (HYBRID_ADD_OLD, HYBRID_ADD_NEW),
        (HYBRID_SNAP_OLD, HYBRID_SNAP_NEW),
        (HYBRID_POST_OLD, HYBRID_POST_NEW),
    ],
    "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py": [
        (RSSM_INIT_OLD, RSSM_INIT_NEW),
        (RSSM_REC_OLD, RSSM_REC_NEW),
        (RSSM_REC2_OLD, RSSM_REC2_NEW),
        (RSSM_KERNEL_OLD, RSSM_KERNEL_NEW),
        (RSSM_PASSES_OLD, RSSM_PASSES_NEW),
        (RSSM_ARGS_OLD, RSSM_ARGS_NEW),
    ],
    "vllm/v1/worker/gpu/model_states/recoverssm.py": [
        (STEP_GID_OLD, STEP_GID_NEW),
        (STEP_REC_OLD, STEP_REC_NEW),
    ],
}
APPEND = {"vllm/v1/worker/gpu/model_states/mamba_hybrid.py": HYBRID_TAIL}
REQUIRES = {   # (the patches whose text this one edits)
    "vllm/model_executor/layers/mamba/ops/arc3_gdn_recoverssm.py": "# RECOVERSSM_PP_PATCH",
    "vllm/v1/worker/gpu/model_states/recoverssm.py": "# RECOVERSSM_PP_PATCH",
    "vllm/v1/worker/gpu/model_states/mamba_hybrid.py": "# PP_ALIGN_SNAPSHOT",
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
        if rel in REQUIRES and REQUIRES[rel] not in text:
            print(f"{rel}: needs {REQUIRES[rel]} first -- nothing patched")
            return 1
        for old, new in edits:
            if text.count(old) != 1:
                print(f"{rel}: anchor found {text.count(old)} times -- nothing patched:\n{old[:160]}")
                return 1
            text = text.replace(old, new)
        text += APPEND.get(rel, "")
        compile(text, str(p), "exec")
        texts[p] = text
    for p, text in texts.items():  # all anchors matched: write
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_tail"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
