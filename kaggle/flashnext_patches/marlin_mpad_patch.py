"""Dense Marlin GEMMs with 64 < M rows padded up to a multiple of 64 (2026-10-31; user: "can you do it now?" after the
Kaggle L4 row sweep, majkel1337/flashnext-marlin-rows-bench v2).

Marlin's host loop (csrc marlin.cu: par_count = rest_m / 64, floored) runs M rows as one launch of the largest multiple
of 64 and a second launch for the remainder, and each launch reads the whole weight. On an L4 the stage-1 dense mix
(26 layers, Marlin INT8 g128) costs 7.82 ms per decode step at 64 rows, 10.14 at 65, 10.29 at 72, 12.25 at 112 -- and
9.18 at 128, one launch. With ARC_MARLIN_MPAD_MAX=N, every vllm::marlin_gemm call (the custom op that the INT8 / INT4
(apply_gptq_marlin_linear), FP8 and FP4 Marlin linears all call) with 64 < size_m <= N gets zero rows appended up to the
next multiple of 64, and the output is the first size_m rows. Calls with activation scales (W4A8 / W8A8 on Marlin) are
not padded. The custom op is opaque to torch.compile, so the padding runs with concrete sizes, inside the captured CUDA
graphs too. Without ARC_MARLIN_MPAD_MAX (or 0) nothing changes. Use 127.

The L4 check (bench kernel v3 / v4, the switch off / on in one process, the activation copy included):
  - NOT bit-exact: a padded call runs Marlin's 128-row configuration, whose rows differ from the 64-row one by up to one
    BF16 step (unpadded Marlin is already batch-dependent: the first 64 rows of a 128-row call differ from a 64-row
    call); deterministic either way -> answers change, an eval decides.
  - the stage-1 dense mix per decode step, ms (off -> padded): 72 rows 10.13 -> 9.45, 96 rows 11.15 -> 9.31, 120 rows
    13.19 -> 9.37; 56 / 64 / 128 rows untouched. Per shape, one launch wins on the narrow GEMMs (launch-bound) and loses
    a little on the wide ones (gdn out_proj / attn o_proj, the 48k-row head +0.05 ms at 65-96 rows), net a gain. Above
    128 rows it is mostly a loss (1,025 rows 49.7 -> 55.7) -> MAX = 127.
One edit: vllm/model_executor/layers/quantization/utils/marlin_utils.py, _marlin_gemm (the op's real implementation).

    python3 marlin_mpad_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_mpad backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# MARLIN_MPAD_PATCH"
REL = "vllm/model_executor/layers/quantization/utils/marlin_utils.py"
OLD = '''    if workspace is None:
        workspace = get_marlin_workspace(a.device)
    return torch.ops._C.marlin_gemm(
        a,
        None,
'''
NEW = '''    if workspace is None:
        workspace = get_marlin_workspace(a.device)
    pad = _arc_mpad(size_m, a_scales)  ''' + MARK + '''
    if pad:
        return torch.ops._C.marlin_gemm(
            torch.nn.functional.pad(a, (0, 0, 0, pad)), None, b_q_weight, b_bias, b_scales, a_scales, global_scale,
            b_zeros, workspace, b_q_type_id, size_m + pad, size_n, size_k, use_atomic_add, use_fp32_reduce,
            is_zp_float)[:size_m]
    return torch.ops._C.marlin_gemm(
        a,
        None,
'''
HELPER_ANCHOR = "def _marlin_gemm(\n"
HELPER = MARK + ''': rows above 64 padded to a multiple of 64 (kaggle/flashnext_patches/marlin_mpad_patch.py)
_ARC_MPAD_MAX = int(__import__("os").environ.get("ARC_MARLIN_MPAD_MAX") or 0)


def _arc_mpad(size_m: int, a_scales) -> int:
    """Rows to append so that 64 < size_m <= ARC_MARLIN_MPAD_MAX runs as one Marlin launch (0 = none)."""
    if a_scales is not None or not 64 < size_m <= _ARC_MPAD_MAX:
        return 0
    return -size_m % 64


''' + HELPER_ANCHOR


def patch(text: str) -> str:
    for anchor in (OLD, HELPER_ANCHOR):
        if text.count(anchor) != 1:
            raise ValueError(f"anchor found {text.count(anchor)} times: {anchor.splitlines()[0].strip()!r}")
    return text.replace(OLD, NEW).replace(HELPER_ANCHOR, HELPER)


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    try:
        text = patch(text)
    except ValueError as e:
        print(f"{REL}: {e} -- not patched")
        return 1
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_mpad"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
