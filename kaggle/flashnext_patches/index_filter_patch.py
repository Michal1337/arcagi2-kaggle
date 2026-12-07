"""Load only what model.safetensors.index.json maps to each file (2026-10-21; user: "okay get the patches ready").

Ships the MTP draft's experts as a small overlay instead of a rewritten 54 GB MTP/PLE file: a model directory of links
to the original checkpoint plus the overlay's safetensors file, index, config.json and hf_quant_config.json
(scripts/eden/mtp_nvfp4_convert.py --overlay: the kept MTP experts NVFP4, renumbered, and the MTP router's kept rows).
vLLM's safetensors iterator yields EVERY tensor of every file the index names, so the original MTP/PLE file would
still yield the old FP8 experts and the old router next to the overlay's. With ARC_INDEX_FILTER=1 each opened file
only lists the tensors the directory's index maps to that very file; everything else in it is skipped before it is
read (one "[index filter] ..." line per file that had any). Without ARC_INDEX_FILTER nothing changes.

Wraps the default path's safe_open in vllm/model_executor/model_loader/weight_utils.py. Apply AFTER
expert_prune_patch.py: its anchor includes the line this one rewrites (the kernel's patch order; on a runtime without
the prune patch the anchor is the same line).

    python3 index_filter_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_index backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# INDEX_FILTER_PATCH"
REL = "vllm/model_executor/model_loader/weight_utils.py"
OLD = '''        else:
            with safe_open(st_file, framework="pt") as f:
'''
NEW = '''        else:
            with _arc_index_view(st_file, safe_open(st_file, framework="pt")) as f:  ''' + MARK + '''
'''
TAIL = '''

''' + MARK + ''': load only what the index maps to each file (kaggle/flashnext_patches/index_filter_patch.py)
_ARC_INDEX_MAPS = {}


def _arc_index_map(directory):
    import json as _json
    import os as _os

    if _os.environ.get("ARC_INDEX_FILTER") != "1":
        return None
    if directory not in _ARC_INDEX_MAPS:
        path = _os.path.join(directory, "model.safetensors.index.json")
        _ARC_INDEX_MAPS[directory] = _json.load(open(path))["weight_map"] if _os.path.exists(path) else None
    return _ARC_INDEX_MAPS[directory]


class _arc_index_view:
    """safe_open(...) whose keys() lists only the tensors the index maps to this file."""

    def __init__(self, path, handle):
        self._path, self._handle, self._f = path, handle, None

    def __enter__(self):
        import os as _os
        import sys as _sys

        self._f = self._handle.__enter__()
        wm = _arc_index_map(_os.path.dirname(self._path))
        names = list(self._f.keys())
        if wm is None:
            self._keys = names
        else:
            base = _os.path.basename(self._path)
            self._keys = [n for n in names if wm.get(n) == base]
            if len(self._keys) < len(names):
                print(f"[index filter] {base}: {len(names) - len(self._keys)} of {len(names)} tensors not mapped to it "
                      f"by the index -- skipped", file=_sys.stderr, flush=True)
        return self

    def __exit__(self, *exc):
        return self._handle.__exit__(*exc)

    def keys(self):
        return self._keys

    def __getattr__(self, name):
        return getattr(self._f, name)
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
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_index"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
