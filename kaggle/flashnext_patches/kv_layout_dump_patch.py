"""The KV cache plan of every worker as vLLM builds it, for finding the memory the packed layout wastes (user 2026-11-01:
"can you do some more research on this, maybe we can free up some more").

In the block-outermost (BLHNC) layout every KV cache group draws whole blocks from one shared pool and each block is as
wide as the widest group on that worker: a group with few or small layers (Flash-Next at TP>1: the replicated PLE
short-conv state alone in its own group; the QSA raw-key ring) holds full-width blocks for every request. With
ARC_KV_LAYOUT_DUMP=<file> get_kv_cache_configs writes, after its plan (num_blocks unified over the workers):
  <file>            JSON: max_model_len, mamba cache mode, TP / PP, and per worker num_blocks, bytes per block and every
                    group (spec type, layer names, per-layer page bytes and real bytes, block size, blocks per request);
  <file>.specs.pkl  the per-worker KV cache specs as vLLM got them, to re-plan variants offline;
and logs one "KV_LAYOUT_DUMP" line per worker. Without ARC_KV_LAYOUT_DUMP nothing changes.

    python3 kv_layout_dump_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_kvdump backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# KV_LAYOUT_DUMP_PATCH"
REL = "vllm/v1/core/kv_cache_utils.py"
OLD = "    return kv_cache_configs\n\n\nclass BlockHashListWithBlockSize:\n"
NEW = ("    _arc_kv_layout_dump(vllm_config, kv_cache_specs, kv_cache_configs)  " + MARK + "\n"
       "    return kv_cache_configs\n\n\nclass BlockHashListWithBlockSize:\n")
TAIL = '''

''' + MARK + ''': the KV cache plan per worker (kaggle/flashnext_patches/kv_layout_dump_patch.py)
def _arc_kv_layout_dump(vllm_config, kv_cache_specs, kv_cache_configs) -> None:
    import json
    import pickle

    path = os.environ.get("ARC_KV_LAYOUT_DUMP")
    if not path:
        return
    try:
        out = {"max_model_len": vllm_config.model_config.max_model_len,
               "mamba_cache_mode": vllm_config.cache_config.mamba_cache_mode,
               "tp": vllm_config.parallel_config.tensor_parallel_size,
               "pp": vllm_config.parallel_config.pipeline_parallel_size, "workers": []}
        for w, cfg in enumerate(kv_cache_configs):
            groups = []
            for gi, g in enumerate(cfg.kv_cache_groups):
                per = [_get_per_layer_spec(g, n) for n in g.layer_names]
                row = {"i": gi, "type": type(per[0] if per else g.kv_cache_spec).__name__, "n": len(per),
                       "layers": list(g.layer_names), "pages": [s.page_size_bytes for s in per],
                       "real_pages": [getattr(s, "real_page_size_bytes", s.page_size_bytes) for s in per],
                       "bytes": sum(s.page_size_bytes for s in per), "block_size": g.kv_cache_spec.block_size,
                       "eagle": bool(g.is_eagle_group)}
                try:
                    row["blocks_per_req"] = cdiv(g.kv_cache_spec.max_memory_usage_bytes(vllm_config),
                                                 g.kv_cache_spec.page_size_bytes)
                except Exception as e:  # noqa: BLE001 -- a diagnostic never breaks the boot
                    row["blocks_per_req"] = repr(e)[:200]
                groups.append(row)
            bpb = _pool_bytes_per_block(cfg.kv_cache_groups) if cfg.kv_cache_groups else 0
            out["workers"].append({"num_blocks": cfg.num_blocks, "bytes_per_block": bpb,
                                   "kv_bytes": cfg.num_blocks * bpb, "groups": groups})
            logger.info("KV_LAYOUT_DUMP worker %d: %d blocks x %d bytes = %.3f GiB; groups %s", w, cfg.num_blocks,
                        bpb, cfg.num_blocks * bpb / 2**30,
                        [(r["type"], r["n"], r["bytes"], r["block_size"], r.get("blocks_per_req")) for r in groups])
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        with open(path + ".specs.pkl", "wb") as f:
            pickle.dump({"kv_cache_specs": kv_cache_specs}, f)
        logger.info("KV_LAYOUT_DUMP written to %s", path)
    except Exception as e:  # noqa: BLE001
        logger.warning("KV_LAYOUT_DUMP failed: %r", e)
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    if text.count(OLD) != 1:
        print(f"{REL}: anchor found {text.count(OLD)} times -- not patched")
        return 1
    text = text.replace(OLD, NEW) + TAIL
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_kvdump"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
