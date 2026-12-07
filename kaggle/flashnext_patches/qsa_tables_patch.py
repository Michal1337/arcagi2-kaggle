"""QSA sparse-attention read configs from a tuned table (ARC_QSA_TABLES=<json>), for the L4.

2026-10-16 (the INT KV cache ran -20% decode on the L4 topology; user: "shouldnt we tune it on kaggle?"): the FP8 read
picks (block_n, splits, warps) from an sm_120 table, an sm_90 table, or the GB300 default -- the L4 (sm_89) gets the
GB300 one -- and arcagi3's INT read (qsa-kv-int) has one table, measured on an RTX PRO 6000. With ARC_QSA_TABLES set,
both take their configs from the file instead (scripts/intkv_bench.py --tables writes it from measurements on the
GPU that serves):

    {"fp8":      {"decode": [[max_bp, block_n, splits, warps], ...], "prefill": [...]},
     "int_k5v6": {"decode": [[max_bp, block_n, warps, splits, stages, compact], ...], "prefill": [...]},
     "int_k7v4": {...}}

base_programs = rows x KV heads per rank; the first row with base_programs <= max_bp is used and the last row covers
everything above. "prefill" = the batch has a query longer than a decode/verify step (the kernels'
use_prefill_config). A kind or phase missing from the file keeps the stock choice; ARC3_INTKV_CFG still overrides
the INT read (tuning). The FP8 warmup enumerates _select_config, so it compiles the table's configs at boot. Unset:
no change. The INT edit needs arcagi3's qsa-kv-int patch (applied after it); without it only the FP8 edit is made.

    python3 qsa_tables_patch.py SITE_PACKAGES      (idempotent per edit; keeps a *.orig_tables backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# QSA_TABLES"
REL = "vllm/models/qwen4_exp/nvidia/ops/qsa.py"
LOADER = '''

_ARC_QSA_TABLES = None  ''' + MARK + ''': ARC_QSA_TABLES, read once


def _arc_qsa_table(kind: str, base_programs: int, use_prefill_config: bool):
    """The tuned config tuple for this kind ("fp8", "int_k5v6", ...) and batch, or None (stock choice)."""
    global _ARC_QSA_TABLES
    if _ARC_QSA_TABLES is None:
        import json
        import os

        path = os.environ.get("ARC_QSA_TABLES")
        _ARC_QSA_TABLES = json.load(open(path)) if path else {}
        if path:
            print(f"QSA_TABLES loaded {path}: " + ", ".join(
                f"{k} {sorted(v)}" for k, v in _ARC_QSA_TABLES.items()), flush=True)
    rows = (_ARC_QSA_TABLES.get(kind) or {}).get("prefill" if use_prefill_config else "decode")
    if not rows:
        return None
    for row in rows:
        if base_programs <= row[0]:
            return tuple(int(x) for x in row[1:])
    return tuple(int(x) for x in rows[-1][1:])
'''
EDITS = [   # (old, new, required)
    (   # the loader, after the sm_90 check
        '    """True on sm_90 (H100/H200/H20): selects the sm_90 tuning table."""\n'
        "    return current_platform.get_device_capability() == (9, 0)\n",
        '    """True on sm_90 (H100/H200/H20): selects the sm_90 tuning table."""\n'
        "    return current_platform.get_device_capability() == (9, 0)\n" + LOADER,
        True,
    ),
    (   # FP8 read: the table before the per-GPU tables
        "    base_programs = num_rows * num_kv_heads\n    if _is_sm120():\n",
        "    base_programs = num_rows * num_kv_heads\n"
        "    tuned = _arc_qsa_table(\"fp8\", base_programs, use_prefill_config) if is_fp8 else None  " + MARK + "\n"
        "    if tuned is not None:\n"
        "        BLOCK_N, target_splits, num_warps = tuned\n"
        "    elif _is_sm120():\n",
        True,
    ),
    (   # INT read (arcagi3 qsa-kv-int): the table after the RTX PRO 6000 one, before the tuning override
        '    import os\n\n    if os.environ.get("ARC3_INTKV_CFG"):',
        "    import os\n\n"
        "    tuned = _arc_qsa_table(f\"int_k{k_bits}v{v_bits}\", base_programs, use_prefill_config)  " + MARK + "\n"
        "    if tuned is not None:\n"
        "        block_n, warps, num_splits, stages, compact = tuned\n"
        '    if os.environ.get("ARC3_INTKV_CFG"):',
        False,
    ),
]


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    orig, done = text, []
    for old, new, required in EDITS:
        if new in text:
            done.append("already")
            continue
        n = text.count(old)
        if n != 1:
            if required or n > 1:
                print(f"{REL}: anchor found {n} times -- not patched: {old[:60]!r}")
                return 1
            done.append("skipped (no qsa-kv-int)")
            continue
        text = text.replace(old, new)
        done.append("applied")
    if text != orig:
        compile(text, str(p), "exec")
        backup = p.with_suffix(p.suffix + ".orig_tables")
        if not backup.exists():
            shutil.copy2(p, backup)
        p.write_text(text)
    print(f"{REL}: loader {done[0]}, fp8 {done[1]}, int {done[2]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
