"""Load-time expert pruning for Flash-Next REAP-448: drop the routed experts ARC traffic hardly uses (user 2026-10-06).

expert_mask_patch.py measures what dropping them costs (router mask); this one actually frees their memory, so MTP
fits the L4 KV budget. ARC_EXPERT_PRUNE = a JSON file in one of two formats:
  ours     {"total": 512, "layers": {"<layer>": [expert ids to drop]}, "order": {"<layer>": [kept ids]}}
           (scripts/helios/fn_prune_mask.py, scripts/eden/prune_balance.py; "total" 448 when absent = REAP-448)
  arcagi3  {"<layer>": [expert ids to drop]} (arcagi3 runtime_patches/expert_masks/*.json: the original ids of the
           512-expert checkpoint; 2026-10-31, user: "i just want code ready so we can load this format")
A layer may drop a different number of experts than another (arcagi3's s3_t9216: 96-288 per layer); a main layer the
file does not list keeps all of them.
  1. the TARGET model's text config and the model_arch_config the EP weight filter reads get num_experts = the largest
     layer's kept count, and each MoE layer is built with its own (Qwen4ExpSparseMoeBlock.__init__ sees that layer's
     count; vllm/models/qwen4_exp/nvidia/model.py -- the MTP draft has its own config, sized by mtp_tp_patch from
     the checkpoint's 512 MTP experts, untouched);
  2. the safetensors iterator (vllm/model_executor/model_loader/weight_utils.py) renames each main-layer expert
     tensor to its new id (0 .. kept-1, kept experts in their old order) BEFORE the EP filter looks at the id, never
     reads a dropped expert's tensors, and keeps only the kept experts' rows of each layer's router gate.
     (2026-10-21) An optional {"order": {"<layer>": [kept old ids]}} sets the new-id order instead -- the same experts
     and routing, placed differently: EP puts new ids 0 .. n/2-1 on the first rank, so a load-balanced order
     (scripts/eden/prune_balance.py, which also takes the arcagi3 format) evens the experts each rank reads per step
     (linear placement: 52.6% / 47.4%). The arcagi3 format has no order: kept experts in their old order.
  3. the EP weight filter: vLLM computes ONE set of local expert ids from the model-level count
     (model_loader/default_loader.py), wrong for a layer that keeps fewer experts (a 256-kept layer's rank 1 owns
     new ids 128-255, the set from 416 says 208-415). default_loader.py records the filter's EP rank, and the iterator
     judges a pruned layer's expert tensors by that layer's own local ids (vLLM's compute_local_expert_ids on its kept
     count). With the same count in every layer this is the set vLLM computes -- v28's 176 loads as before.
The router then picks its top-k among the kept experts and renormalizes over them -- exactly what
expert_mask_patch.py simulates. Under EP every kept count must split evenly over the EP ranks (all of s3's are
multiples of 32). Without ARC_EXPERT_PRUNE nothing changes.

    python3 expert_prune_patch.py SITE_PACKAGES      (idempotent; keeps *.orig backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# EXPERT_PRUNE_PATCH"

MODEL_REL = "vllm/models/qwen4_exp/nvidia/model.py"
MODEL_OLD = ('''        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
''')
MODEL_NEW = ('''        _arc_prune_config(vllm_config)  ''' + MARK + '''
        config: Qwen4ExpTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.num_redundant_experts = (
''')
MODEL_TAIL = '''

def _arc_prune_config(vllm_config) -> None:  ''' + MARK + '''
    """The target model's routed experts from ARC_EXPERT_PRUNE (idempotent): num_experts = the largest layer's kept
    count; config._arc_prune_kept = each pruned layer's, which its MoE block is built with (_arc_prune_moe_init)."""
    from vllm.model_executor.model_loader.weight_utils import _arc_prune_spec

    spec = _arc_prune_spec()
    if not spec:
        return
    config = vllm_config.model_config.hf_text_config
    if getattr(config, "_arc_prune_kept", None) is not None:
        return
    total, path = spec["total"], spec["path"]
    if config.num_experts != total:
        raise RuntimeError(f"EXPERT_PRUNE_PATCH: the model has {config.num_experts} experts, {path} assumes {total}")
    kept = {layer: len(ids) for layer, ids in spec["kept"].items()}
    outside = sorted(set(kept) - set(range(config.num_hidden_layers)))
    if outside:
        raise RuntimeError(f"EXPERT_PRUNE_PATCH: {path} lists layers {outside}, not main layers "
                           f"0-{config.num_hidden_layers - 1}")
    if min(kept.values()) < config.num_experts_per_tok:
        raise RuntimeError(f"EXPERT_PRUNE_PATCH: {path} keeps {min(kept.values())} experts in a layer, fewer than "
                           f"the router's top-{config.num_experts_per_tok}")
    parallel = vllm_config.parallel_config
    if len(set(kept.values())) > 1 and parallel.enable_eplb:
        raise RuntimeError(f"EXPERT_PRUNE_PATCH: {path} keeps a different count per layer; EPLB needs one count")
    if parallel.enable_expert_parallel:
        ep = parallel.data_parallel_size * parallel.prefill_context_parallel_size * parallel.tensor_parallel_size
        uneven = sorted(layer for layer, n in kept.items() if n % ep)
        if uneven:
            raise RuntimeError(f"EXPERT_PRUNE_PATCH: {path}: the kept experts of layers {uneven} do not split evenly "
                               f"over the {ep} EP ranks")
    n = max(kept.values()) if len(kept) == config.num_hidden_layers else total
    config.num_experts = n
    arch = getattr(vllm_config.model_config, "model_arch_config", None)
    if arch is not None and hasattr(arch, "num_experts"):
        arch.num_experts = n
    config._arc_prune_kept = kept
    counts = sorted(set(kept.values()))
    if len(counts) == 1 and len(kept) == config.num_hidden_layers:
        logger.info("EXPERT_PRUNE_PATCH: %d of %d routed experts kept per layer (%s)", n, total, path)
    else:
        logger.info("EXPERT_PRUNE_PATCH: %d-%d of %d routed experts kept in %d pruned layers, %d dropped in all; "
                    "model-level count %d (%s)", counts[0], counts[-1], total, len(kept),
                    sum(total - k for k in kept.values()), n, path)


def _arc_prune_moe_init(init):  ''' + MARK + '''
    """Qwen4ExpSparseMoeBlock.__init__ with num_experts = its own layer's kept count while it builds (the router gate,
    FusedMoE and its EP expert map); the model-level count is restored after."""

    def __init__(self, vllm_config, prefix: str = "") -> None:
        import re as _re

        config = vllm_config.model_config.hf_text_config
        kept = getattr(config, "_arc_prune_kept", None)
        m = _re.search(r"layers\\.(\\d+)\\.mlp$", prefix)
        n = kept.get(int(m.group(1))) if kept and m else None
        if n is None or n == config.num_experts:
            init(self, vllm_config=vllm_config, prefix=prefix)
            return
        saved = config.num_experts
        config.num_experts = n
        try:
            init(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            config.num_experts = saved

    return __init__


Qwen4ExpSparseMoeBlock.__init__ = _arc_prune_moe_init(Qwen4ExpSparseMoeBlock.__init__)  ''' + MARK + '''
'''

LOADER_REL = "vllm/model_executor/model_loader/weight_utils.py"
LOADER_OLD = ('''            with safe_open(st_file, framework="pt") as f:
                for name in f.keys():  # noqa: SIM118
                    if should_skip_weight(name, local_expert_ids) or (
                        weight_name_filter is not None and not weight_name_filter(name)
                    ):
                        continue
                    param = f.get_tensor(name)
                    yield name, param
''')
LOADER_NEW = ('''            with safe_open(st_file, framework="pt") as f:
                for src_name in f.keys():  # noqa: SIM118
                    name = _arc_prune_name(src_name)  ''' + MARK + '''
                    if name is None:
                        continue
                    if _arc_prune_skip(name, local_expert_ids) or (
                        weight_name_filter is not None and not weight_name_filter(name)
                    ):
                        continue
                    param = _arc_prune_tensor(name, f.get_tensor(src_name))
                    yield name, param
''')
LOADER_TAIL = '''

''' + MARK + ''': load-time expert pruning (kaggle/flashnext_patches/expert_prune_patch.py)
_ARC_PRUNE = None
_ARC_PRUNE_EP = None
_ARC_PRUNE_LOCAL: dict = {}
_ARC_ARC3_TOTAL = 512   # the arcagi3 format's ids: the original ids of the 512-expert checkpoint
_ARC_EXPERT_NAME = re.compile(r"^(model\\.language_model\\.layers\\.(\\d+)\\.mlp\\.experts\\.)(\\d+)(\\..+)$")
_ARC_GATE_NAME = re.compile(r"^model\\.language_model\\.layers\\.(\\d+)\\.mlp\\.gate\\.weight$")


def _arc_prune_spec() -> dict:
    """ARC_EXPERT_PRUNE parsed once ({} without it): {"path", "total": the checkpoint's routed experts, "kept": {layer:
    kept old ids in new-id order}, "new": {layer: {old id: new id}}}. Ours {"total", "layers": {layer: [dropped]},
    "order": {layer: [kept]}} or arcagi3's {layer: [dropped]}."""
    global _ARC_PRUNE
    if _ARC_PRUNE is None:
        _ARC_PRUNE = {}
        path = os.environ.get("ARC_EXPERT_PRUNE")
        if path:
            with open(path) as fh:
                spec = json.load(fh)
            if isinstance(spec, dict) and "layers" in spec:
                total, layers = int(spec.get("total", 448)), spec["layers"]
                orders = spec.get("order") or {}
            elif isinstance(spec, dict) and spec and all(str(k).isdigit() for k in spec):
                total, layers, orders = _ARC_ARC3_TOTAL, spec, {}
            else:
                raise RuntimeError(f"EXPERT_PRUNE_PATCH: {path} is neither {{total, layers, [order]}} nor "
                                   f"{{layer: [dropped ids]}}")
            kept_by_layer = {}
            for layer, dropped in layers.items():
                gone = [int(e) for e in dropped]
                if len(set(gone)) != len(gone) or not all(0 <= e < total for e in gone):
                    raise RuntimeError(f"EXPERT_PRUNE_PATCH: layer {layer}: the dropped ids repeat or fall outside "
                                       f"0-{total - 1}")
                kept = [e for e in range(total) if e not in set(gone)]
                if layer in orders:   # (a permutation of the kept experts: their placement over the EP ranks)
                    order = [int(e) for e in orders[layer]]
                    if sorted(order) != kept:
                        raise RuntimeError(f"EXPERT_PRUNE_PATCH: layer {layer}: order is not a permutation of the kept experts")
                    kept = order
                kept_by_layer[int(layer)] = kept
            _ARC_PRUNE = {"path": path, "total": total, "kept": kept_by_layer,
                          "new": {layer: {e: i for i, e in enumerate(kept)} for layer, kept in kept_by_layer.items()}}
    return _ARC_PRUNE


def _arc_prune_ep(ep_size: int, ep_rank: int, placement: str) -> None:
    """The EP weight filter's rank (model_loader/default_loader.py), for the pruned layers' own local expert ids."""
    global _ARC_PRUNE_EP
    _ARC_PRUNE_EP = (ep_size, ep_rank, placement)


def _arc_prune_name(name: str):
    """A main-layer expert tensor's name with its new expert id, None for a dropped expert, else unchanged."""
    prune = _arc_prune_spec()
    if prune:
        m = _ARC_EXPERT_NAME.match(name)
        if m and int(m.group(2)) in prune["new"]:
            new = prune["new"][int(m.group(2))].get(int(m.group(3)))
            return None if new is None else f"{m.group(1)}{new}{m.group(4)}"
    return name


def _arc_prune_skip(name: str, local_expert_ids) -> bool:
    """should_skip_weight, a pruned layer's (renamed) expert tensors judged by that layer's own local expert ids:
    vLLM's set comes from the model-level count (the largest layer's)."""
    prune = _arc_prune_spec()
    m = _ARC_EXPERT_NAME.match(name) if prune and local_expert_ids is not None else None
    if m is None or int(m.group(2)) not in prune["kept"]:
        return should_skip_weight(name, local_expert_ids)
    if _ARC_PRUNE_EP is None:
        raise RuntimeError("EXPERT_PRUNE_PATCH: the EP weight filter is on but its EP rank was not recorded "
                           "(model_loader/default_loader.py not patched)")
    layer = int(m.group(2))
    key = (layer,) + _ARC_PRUNE_EP
    if key not in _ARC_PRUNE_LOCAL:
        from vllm.model_executor.model_loader.ep_weight_filter import compute_local_expert_ids

        size, rank, placement = _ARC_PRUNE_EP
        _ARC_PRUNE_LOCAL[key] = compute_local_expert_ids(len(prune["kept"][layer]), size, rank, placement=placement)
    return should_skip_weight(name, _ARC_PRUNE_LOCAL[key])


def _arc_prune_tensor(name: str, tensor):
    """A pruned layer's router gate: only the kept experts' rows, in new-id order."""
    prune = _arc_prune_spec()
    if prune:
        m = _ARC_GATE_NAME.match(name)
        if m and int(m.group(1)) in prune["kept"]:
            kept = prune["kept"][int(m.group(1))]
            tensor = tensor[torch.tensor(kept, dtype=torch.long)].contiguous()
    return tensor
'''

FILTER_REL = "vllm/model_executor/model_loader/default_loader.py"
FILTER_OLD = ('''        self.local_expert_ids = compute_local_expert_ids(
            num_experts,
            ep_size,
            ep_rank,
            placement=parallel_config.expert_placement_strategy,
        )
''')
FILTER_NEW = FILTER_OLD + ('''        from vllm.model_executor.model_loader.weight_utils import _arc_prune_ep  ''' + MARK + '''

        _arc_prune_ep(ep_size, ep_rank, parallel_config.expert_placement_strategy)
''')


def patch(root: Path, rel: str, old: str, new: str, tail: str) -> int:
    p = root / rel
    text = p.read_text()
    if MARK in text:
        print(f"{rel}: already patched")
        return 0
    if text.count(old) != 1:
        print(f"{rel}: anchor found {text.count(old)} times -- not patched")
        return 1
    text = text.replace(old, new) + tail
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text)
    print(f"{rel}: patched")
    return 0


def main() -> int:
    root = Path(sys.argv[1])
    return (patch(root, MODEL_REL, MODEL_OLD, MODEL_NEW, MODEL_TAIL)
            | patch(root, LOADER_REL, LOADER_OLD, LOADER_NEW, LOADER_TAIL)
            | patch(root, FILTER_REL, FILTER_OLD, FILTER_NEW, ""))


if __name__ == "__main__":
    sys.exit(main())
