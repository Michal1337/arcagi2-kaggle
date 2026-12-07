"""The replicated PLE short-conv state inside a GDN KV cache group at TP > 1, at its real page size (user 2026-11-01: "can
you do some more research on this, maybe we can free up some more" -> "do that, we have lots of time").

In the block-outermost (BLHNC) packed layout every KV cache group draws whole blocks from one shared pool, each block as
wide as the widest group on its worker, and an align-mode state group holds 2 blocks per request. At TP 1 vLLM folds
Flash-Next's PLE short-conv state (layer 1) into the GDN state groups (_normalize_qwen4_exp_ple_replication); at TP > 1
its tp_replicated marker keeps it out of the GDN bucket, so it gets a group of its own: the Kaggle v29 plan
(kv_layout_dump_patch, Eden 1936203) has 6 groups, the PLE group 2 blocks per request for one 245,760-byte state
(padded to 884,736) in a 5.75 MB block on stage 1 and nothing at all on stage 2 -- 64 of 1,198 blocks at 32 sessions.
Folding it in padded (as TP 1 does) would put 7 states in a stage-1 GDN group (6.19 MB > the 5.75 MB block). With
ARC_PLE_PACK=1 the replicated PLE states leave the bucketing and then join the GDN group with the fewest states at
their real page size (stage 1: 5,308,416 + 245,760 B, inside the attention group's 5,750,784): one group fewer, the
blocks unchanged. The state copies, RecoverSSM and the caching patches go per layer and per mamba group, as for TP 1's
mixed GDN + PLE groups. The plan is checked once projected to the workers: if a PLE state would widen any worker's
block the boot stops (RuntimeError). Refused with a KV transfer connector (NIXL reads the replicated marker per
group). Without ARC_PLE_PACK, or at TP 1, nothing changes.

    python3 ple_pack_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_plepack backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# PLE_PACK_PATCH"
REL = "vllm/v1/core/kv_cache_utils.py"
EDITS = [
    ("    kv_cache_spec = _normalize_qwen4_exp_ple_replication(vllm_config, kv_cache_spec)\n\n"
     "    buckets: list[dict[str, KVCacheSpec]] = []\n",
     "    kv_cache_spec = _normalize_qwen4_exp_ple_replication(vllm_config, kv_cache_spec)\n"
     "    _arc_full_spec = kv_cache_spec  " + MARK + "\n"
     "    kv_cache_spec, _arc_ple = _arc_ple_pack_split(vllm_config, kv_cache_spec)  " + MARK + "\n\n"
     "    buckets: list[dict[str, KVCacheSpec]] = []\n"),
    ("            groups.append(KVCacheGroupSpec(group_layer_names, group_spec))\n\n"
     "    _annotate_eagle_groups(\n",
     "            groups.append(KVCacheGroupSpec(group_layer_names, group_spec))\n\n"
     "    groups = _arc_ple_pack_merge(vllm_config, groups, _arc_ple)  " + MARK + "\n"
     "    kv_cache_spec = _arc_full_spec  " + MARK + "\n"
     "    _annotate_eagle_groups(\n"),
    ("    projected_groups_per_worker = [\n"
     "        _project_kv_cache_groups_to_worker(global_kv_cache_groups, worker_spec)\n"
     "        for worker_spec in kv_cache_specs\n"
     "    ]\n",
     "    projected_groups_per_worker = [\n"
     "        _project_kv_cache_groups_to_worker(global_kv_cache_groups, worker_spec)\n"
     "        for worker_spec in kv_cache_specs\n"
     "    ]\n"
     "    _arc_ple_pack_check(projected_groups_per_worker)  " + MARK + "\n"),
]
TAIL = '''

''' + MARK + ''': the PLE state in a GDN group at TP > 1 (kaggle/flashnext_patches/ple_pack_patch.py)
_ARC_PLE_PACKED: dict = {}   # layer name -> the group index it joined


def _arc_ple_pack_split(vllm_config, kv_cache_spec):
    """ARC_PLE_PACK=1: (the specs without the replicated PLE states, those states); at TP 1 there are none left."""
    if os.environ.get("ARC_PLE_PACK") != "1":
        return kv_cache_spec, {}
    ple = {name: spec for name, spec in kv_cache_spec.items() if _is_replicated_short_conv_spec(spec)}
    if not ple:
        return kv_cache_spec, {}
    if vllm_config.kv_transfer_config is not None:
        raise RuntimeError("PLE_PACK_PATCH: ARC_PLE_PACK=1 with a KV transfer connector, which needs the replicated "
                           "PLE state in a group of its own")
    return {name: spec for name, spec in kv_cache_spec.items() if name not in ple}, ple


def _arc_ple_pack_merge(vllm_config, groups, ple):
    """The PLE states into the GDN group with the fewest states, at their real page size."""
    if not ple:
        return groups
    targets = [i for i, g in enumerate(groups)
               if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs)
               and isinstance(g.kv_cache_spec.first_spec, MambaSpec)
               and not g.kv_cache_spec.first_spec.tp_replicated]
    if not targets:
        raise RuntimeError("PLE_PACK_PATCH: no GDN state group to take the PLE state")
    i = min(targets, key=lambda k: (len(groups[k].layer_names), k))
    g = groups[i]
    specs = dict(g.kv_cache_spec.kv_cache_specs)
    for name, spec in ple.items():
        specs[name] = replace(spec, page_size_padded=None)
    spec = UniformTypeKVCacheSpecs(block_size=g.kv_cache_spec.block_size, kv_cache_specs=specs)
    # one block-table width and one per-request block budget for the group (asserts / raises otherwise)
    spec.max_num_blocks_per_req(vllm_config, vllm_config.model_config.max_model_len)
    if spec.max_memory_usage_pages(vllm_config) != g.kv_cache_spec.max_memory_usage_pages(vllm_config):
        raise RuntimeError("PLE_PACK_PATCH: the PLE state needs another per-request block budget than the GDN group")
    groups = list(groups)
    groups[i] = KVCacheGroupSpec(list(g.layer_names) + list(ple), spec, is_eagle_group=g.is_eagle_group,
                                 host_resident=g.host_resident)
    _ARC_PLE_PACKED.clear()
    _ARC_PLE_PACKED.update({name: i for name in ple})
    logger.info("PLE_PACK_PATCH: %s into KV cache group %d (%d GDN states) at the real page %s B (padded was %s); "
                "%d groups", list(ple), i, len(g.layer_names), [specs[n].page_size_bytes for n in ple],
                [s.page_size_bytes for s in ple.values()], len(groups))
    return groups


def _arc_ple_pack_check(projected_groups_per_worker) -> None:
    """Every worker's block as wide with the PLE states as without them."""
    if not _ARC_PLE_PACKED:
        return
    for w, groups in enumerate(projected_groups_per_worker):
        if not groups:
            continue
        def width(skip):
            return max(sum(_get_per_layer_spec(g, n).page_size_bytes for n in g.layer_names if n not in skip)
                       for g in groups)
        with_ple, without = width(()), width(_ARC_PLE_PACKED)
        if with_ple > without:
            raise RuntimeError(f"PLE_PACK_PATCH: the PLE state widens worker {w}'s KV block {without} -> {with_ple} B")
    logger.info("PLE_PACK_PATCH: no worker's block widened (%d workers)", len(projected_groups_per_worker))
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    for old, _ in EDITS:
        if text.count(old) != 1:
            print(f"{REL}: anchor found {text.count(old)} times -- not patched: {old[:80]!r}")
            return 1
    for old, new in EDITS:
        text = text.replace(old, new)
    text += TAIL
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_plepack"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
