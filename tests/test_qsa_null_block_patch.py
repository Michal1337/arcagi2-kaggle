"""qsa_null_block_patch (vLLM PR #59528 backport): the QSA ring slot mappings map a request sitting on the null block
(block_table[req, 0] == 0: dummy / padding rows) to PAD instead of writing block 0; real requests (block > 0) and the
paged / compressed branches are unchanged; the patch is idempotent and refuses a file it was not written against."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p", ROOT / "kaggle/flashnext_patches/qsa_null_block_patch.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

PAD = -1
# circular_qsa_slot_mapping's torch body as it sits in the runtime (vLLM e9757321 qsa_cache.py), trimmed to the ring
TORCH_FN = '''
def circular_qsa_slot_mapping(block_table, token_to_req, logical_positions, compressor_state_size):
    requests = token_to_req.to(device=block_table.device, dtype=torch.long)
    positions = logical_positions.to(device=block_table.device, dtype=torch.long)
    if not all(block_table.shape):
        slots = torch.full_like(positions, PAD_SLOT_ID)
    else:
        valid = (requests >= 0) & (requests < block_table.shape[0]) & (positions >= 0)
        safe_requests = requests.clamp(0, block_table.shape[0] - 1)
        physical_blocks = block_table[safe_requests, 0].long()
        valid &= physical_blocks >= 0
        slots = physical_blocks * compressor_state_size + positions.remainder(
            compressor_state_size
        )
        slots = torch.where(valid, slots, PAD_SLOT_ID)
    return slots
'''
# the Triton metadata builder's ring branch and the compressed branch that follows it (text only)
TRITON_BRANCHES = '''
    if circular_buffer_size > 0:
        valid = (
            mapped
            & (logical_position >= 0)
        )
        physical_block = tl.load(
            block_table_ptr + request_idx * block_table_stride_0,
            mask=valid,
            other=-1,
        )
        valid &= physical_block >= 0
        slot = physical_block * circular_buffer_size + (
            logical_position % circular_buffer_size
        )
    elif compress_ratio != 1:
        physical_block = tl.load(
            block_table_ptr,
            mask=valid,
            other=-1,
        )
        valid &= physical_block >= 0
        slot = physical_block * storage_block_size + (
            compressed_position % storage_block_size
        )
'''
SRC = TORCH_FN + TRITON_BRANCHES


def ring(src):
    ns = {"torch": torch, "PAD_SLOT_ID": PAD}
    exec(compile(src.split("\n    if circular_buffer_size")[0], "qsa_cache.py", "exec"), ns)   # the torch function only
    return ns["circular_qsa_slot_mapping"]


def test_patch_text_edits_both_ring_paths_only():
    out = P.patch_text(SRC)
    assert out.count(P.MARK) == 2
    assert "valid &= physical_blocks > 0" in out
    ring_branch = out[out.index("if circular_buffer_size > 0:"): out.index("elif compress_ratio != 1:")]
    compressed = out[out.index("elif compress_ratio != 1:"):]
    assert "valid &= physical_block > 0" in ring_branch
    assert "valid &= physical_block >= 0" in compressed and "> 0" not in compressed.replace(">= 0", "")


def test_null_block_rows_map_to_pad_real_rows_unchanged():
    # request 0 is a padding row on the null block, requests 1 and 2 own ring blocks 3 and 5
    block_table = torch.tensor([[0, 0], [3, 7], [5, 9]], dtype=torch.int32)
    token_to_req = torch.tensor([0, 0, 1, 1, 2], dtype=torch.int32)
    positions = torch.tensor([0, 9, 2, 13, 4], dtype=torch.int32)
    before = ring(SRC)(block_table, token_to_req, positions, 8)
    after = ring(P.patch_text(SRC))(block_table, token_to_req, positions, 8)
    assert before.tolist()[:2] == [0, 1]                 # stock: the padding row writes block 0's slots
    assert after.tolist()[:2] == [PAD, PAD]              # patched: it maps to PAD (the writers skip it)
    assert after.tolist()[2:] == before.tolist()[2:] == [3 * 8 + 2, 3 * 8 + 5, 5 * 8 + 4]


def test_refuses_foreign_file_and_is_idempotent(tmp_path):
    with pytest.raises(ValueError):
        P.patch_text(SRC.replace("valid &= physical_blocks >= 0", "valid &= physical_blocks >= 1"))
    f = tmp_path / P.REL
    f.parent.mkdir(parents=True)
    f.write_text(SRC)
    import sys
    argv = sys.argv
    try:
        sys.argv = ["x", str(tmp_path)]
        assert P.main() == 0
        once = f.read_text()
        assert P.main() == 0                              # already patched
        assert f.read_text() == once
        assert (f.parent / "qsa_cache.py.orig").read_text() == SRC
    finally:
        sys.argv = argv
