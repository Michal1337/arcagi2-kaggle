"""Let Flash-Next's KV cache allocate under pipeline parallelism (TP2 x PP2 on L4x4).

Probe v6 (arcagi3 runtime, mixed checkpoint, TP2 x PP2) sized the pool (526,134 tokens) and then both
second-stage workers died in allocate_kv_cache: StopIteration at
    group_id, group = next(... if layer_name in group.layer_names)
get_kv_cache_configs projects the model's KV cache groups onto each worker's layers
(_project_kv_cache_groups_to_worker), but for a UniformTypeKVCacheSpecs group it narrows the spec's
layer -> spec map only when the worker owns at least one of the group's layers. A group whose layers all
sit in the first stage therefore reaches the second stage with no layer names and the FULL spec map,
and get_kv_cache_config_from_groups builds that worker a KV cache tensor for layers it does not have.
Fix: build a uniform-type group's tensors from the layers the group lists for this worker (an empty
group contributes none). The spec map stays whole (an empty UniformTypeKVCacheSpecs would break its
first_spec / max(...) properties); every per-worker size is already computed from group.layer_names.

    python3 pp_kv_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# PP_KV_PATCH"
REL = "vllm/v1/core/kv_cache_utils.py"
OLD = ("        if isinstance(group_spec, UniformTypeKVCacheSpecs):\n"
       "            for layer_name, spec in group_spec.kv_cache_specs.items():\n"
       "                layers_by_spec[spec].append(layer_name)\n")
NEW = ("        if isinstance(group_spec, UniformTypeKVCacheSpecs):\n"
       "            owned = set(group.layer_names)  " + MARK + ": a PP stage may own none of them\n"
       "            for layer_name, spec in group_spec.kv_cache_specs.items():\n"
       "                if layer_name in owned:\n"
       "                    layers_by_spec[spec].append(layer_name)\n")


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    if text.count(OLD) != 1:
        print(f"{REL}: anchor found {text.count(OLD)} times -- not patched")
        return 1
    text = text.replace(OLD, NEW)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
