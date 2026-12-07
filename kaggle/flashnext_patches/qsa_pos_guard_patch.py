"""Bound the RoPE positions the fused QSA pre-indexer uses as cos/sin table rows.

Found 2026-10-10 (Eden MIG repro of the Kaggle MTP crash, GPU core dump + cuda-gdb): with MTP under TP2 x PP2
both first-stage workers die with "Warp Out-of-range Address" in `_qsa_pre_indexer_kernel`, at
`_norm_rope`'s MRoPE cos/sin load (`cos_sin_ptr + pos * stride`, masked only on the rotary-pair axis), reached
from the K path: a pooled compression group whose first token lies before the chunk takes its MRoPE position
from the request's raw-K circular ring (`cached_pos_t/h/w`). A ring row the request never wrote holds no
position -- the dump's address was K bytes read as int64 -- and the unmasked load walks off the table.

The patch passes the table's row count (max_pos) to the kernel, clamps the Q path's positions into it, and in
the K path falls back to the group's logical position when the cached one is out of range, printing one
`QSA_POS_GUARD` device line per event so the server log counts them. It removes the out-of-range load; what
wrote (or failed to write) the ring row under MTP + PP is a separate question.

    python3 qsa_pos_guard_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# QSA_POS_GUARD"
REL = "vllm/models/qwen4_exp/nvidia/ops/qsa_pre_indexer.py"
EDITS = [
    (   # max_pos is a runtime int: no recompile per table size
        '        "num_k_work",\n    ]\n)\ndef _qsa_pre_indexer_kernel(\n',
        '        "num_k_work",\n        "max_pos",  ' + MARK + '\n    ]\n)\ndef _qsa_pre_indexer_kernel(\n',
    ),
    (
        "    num_k_work,\n    HQ: tl.constexpr,\n",
        "    num_k_work,\n    max_pos,  " + MARK + ": rows of the cos/sin table\n    HQ: tl.constexpr,\n",
    ),
    (   # Q path: the current tokens' positions
        "        else:\n            pos_h = pos_t\n            pos_w = pos_t\n        y = _norm_rope(\n            x,\n",
        "        else:\n            pos_h = pos_t\n            pos_w = pos_t\n"
        "        " + MARK + ": a position indexes the cos/sin table unmasked\n"
        "        pos_t = tl.minimum(tl.maximum(pos_t, 0), max_pos - 1)\n"
        "        pos_h = tl.minimum(tl.maximum(pos_h, 0), max_pos - 1)\n"
        "        pos_w = tl.minimum(tl.maximum(pos_w, 0), max_pos - 1)\n"
        "        y = _norm_rope(\n            x,\n",
    ),
    (   # K path: positions read back from the raw-K ring
        "                pos_w = tl.where(first_in_chunk, first_pos_w.to(tl.int64), cached_pos_w)\n",
        "                pos_w = tl.where(first_in_chunk, first_pos_w.to(tl.int64), cached_pos_w)\n"
        "                " + MARK + ": a ring row this request never wrote holds no position (MTP + PP:\n"
        "                # K bytes read as int64 -> a wild cos/sin address); use the logical position\n"
        "                bad_pos = ((pos_t < 0) | (pos_t >= max_pos) | (pos_h < 0) | (pos_h >= max_pos)\n"
        "                           | (pos_w < 0) | (pos_w >= max_pos))\n"
        "                if bad_pos:\n"
        "                    # where this chunk's last row is written vs where a read expects it\n"
        "                    last_slot = tl.load(state_slots_ptr + query_end - 1)\n"
        "                    expect_slot = state_block * STATE_SIZE + chunk_end % STATE_SIZE\n"
        "                    tl.device_print(\"QSA_POS_GUARD row/block/first/start/end/S/last_slot/expect \",\n"
        "                                    request, state_block, first_position, chunk_start, chunk_end,\n"
        "                                    tl.full((), STATE_SIZE, tl.int32), last_slot, expect_slot)\n"
        "                fallback = tl.minimum(tl.maximum(first_position, 0), max_pos - 1).to(tl.int64)\n"
        "                pos_t = tl.where(bad_pos, fallback, pos_t)\n"
        "                pos_h = tl.where(bad_pos, fallback, pos_h)\n"
        "                pos_w = tl.where(bad_pos, fallback, pos_w)\n",
    ),
    (   # launcher: the table's row count
        "        num_k_work,\n        HQ=num_q_heads,\n",
        "        num_k_work,\n        cos_sin_cache.numel() // (head_dim // 2),  " + MARK + " max_pos\n"
        "        HQ=num_q_heads,\n",
    ),
]


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    for old, new in EDITS:
        if text.count(old) != 1:
            print(f"{REL}: anchor found {text.count(old)} times -- not patched: {old[:60]!r}")
            return 1
        text = text.replace(old, new)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text)
    print(f"{REL}: patched ({len(EDITS)} edits)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
