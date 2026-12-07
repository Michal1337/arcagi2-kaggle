"""Backport of vLLM PR #59528 for Flash-Next's QSA circular ring: never write the null block (user 2026-10-25).

Block id 0 is the null block. Every KV cache group shares it and assumes it stays zero. The runners mark rows that own
no state with 0 in the block table: dummy runs, CUDA graph capture and the padding rows of every padded decode step.
Our runtime (vLLM nightly e9757321 + the 2nd-place overlay) maps a QSA ring token to block_table[req, 0] and keeps
every block >= 0, so those rows write their ring entries into block 0. Upstream (merged 2026-10-08, after e9757321)
requires block > 0 in both ring slot mappings, so a request on the null block maps to PAD_SLOT_ID, which the ring
writers already skip. Every scheduled request owns its ring block (id > 0), so real requests are unchanged.

Two edits in vllm/models/qwen4_exp/common/qsa_cache.py, exactly upstream's:
  1. circular_qsa_slot_mapping (torch):              valid &= physical_blocks >= 0  ->  > 0
  2. _build_qsa_metadata_kernel, the ring branch:    valid &= physical_block >= 0   ->  > 0
The paged slot mapping and the compressed QSA branch keep >= 0, as upstream does (the compressed path already keeps
dummy slots inert through the common slot mapping). No other patch of ours or of arc3_apply edits this file.

    python3 qsa_null_block_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# QSA_NULL_BLOCK_PATCH"
REL = "vllm/models/qwen4_exp/common/qsa_cache.py"
EDITS = [
    (
        """        physical_blocks = block_table[safe_requests, 0].long()
        valid &= physical_blocks >= 0
""",
        """        physical_blocks = block_table[safe_requests, 0].long()
        # Dummy and padding requests own no ring and sit on the null block,
        # which must never be written.  """ + MARK + """ (vLLM PR #59528)
        valid &= physical_blocks > 0
""",
    ),
    (
        """            mask=valid,
            other=-1,
        )
        valid &= physical_block >= 0
        slot = physical_block * circular_buffer_size + (
""",
        """            mask=valid,
            other=-1,
        )
        # Dummy and padding requests own no ring and sit on the null block.
        """ + MARK + """ (vLLM PR #59528)
        valid &= physical_block > 0
        slot = physical_block * circular_buffer_size + (
""",
    ),
]


def patch_text(text: str) -> str:
    """The patched file text; raises if an anchor is not found exactly once."""
    for old, new in EDITS:
        n = text.count(old)
        if n != 1:
            raise ValueError(f"{REL}: anchor found {n} times -- not patched:\n{old}")
        text = text.replace(old, new)
    return text


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    try:
        new = patch_text(text)
    except ValueError as e:
        print(e)
        return 1
    compile(new, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(new)
    print(f"{REL}: patched ({len(EDITS)} edits)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
