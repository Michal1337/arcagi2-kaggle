"""marlin_mpad_patch: with ARC_MARLIN_MPAD_MAX set, a Marlin GEMM of 64 < M <= MAX rows runs on M rounded up to a
multiple of 64 (zero rows appended) and returns the first M rows; every other call -- and every call without the
switch -- reaches the kernel unchanged."""
import importlib.util
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p", ROOT / "kaggle/flashnext_patches/marlin_mpad_patch.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

# _marlin_gemm as it sits in vLLM's marlin_utils.py (the anchors verbatim), with a stand-in kernel
SRC = ("def get_marlin_workspace(device):\n    return None\n\n\n" + P.HELPER_ANCHOR +
       "    a, b_q_weight, b_bias, b_scales, a_scales, global_scale, b_zeros, workspace, b_q_type_id, size_m, size_n,\n"
       "    size_k, use_atomic_add=False, use_fp32_reduce=False, is_zp_float=False,\n):\n" + P.OLD +
       "        b_q_weight, b_bias, b_scales, a_scales, global_scale, b_zeros, workspace, b_q_type_id, size_m, size_n,\n"
       "        size_k, use_atomic_add, use_fp32_reduce, is_zp_float,\n    )\n")


def gemm(monkeypatch, mpad_max, n=48, k=32):
    if mpad_max is None:
        monkeypatch.delenv("ARC_MARLIN_MPAD_MAX", raising=False)
    else:
        monkeypatch.setenv("ARC_MARLIN_MPAD_MAX", str(mpad_max))
    calls = []

    def kernel(a, c, w, bias, scales, a_scales, global_scale, zeros, ws, qtype, size_m, size_n, size_k, *flags):
        assert a.shape[0] == size_m
        calls.append((a, size_m))
        return a @ w

    fake = types.SimpleNamespace(ops=types.SimpleNamespace(_C=types.SimpleNamespace(marlin_gemm=kernel)), nn=torch.nn)
    ns = {"torch": fake}
    exec(compile(P.patch(SRC), "marlin_utils.py", "exec"), ns)
    w = torch.randint(-8, 8, (k, n)).double()        # (small integers: the products are exact at any blocking)

    def run(m, a_scales=None):
        x = torch.randint(-8, 8, (m, k)).double()
        out = ns["_marlin_gemm"](x, w, None, None, a_scales, None, None, None, 0, m, n, k)
        assert out.shape == (m, n) and torch.equal(out, x @ w)
        a, size_m = calls[-1]
        return size_m, a is x, a
    return run


def test_switch_off_is_unchanged(monkeypatch):
    run = gemm(monkeypatch, None)
    for m in (1, 64, 65, 72, 127, 300, 2304):
        size_m, same, _ = run(m)
        assert size_m == m and same


def test_rows_above_64_padded_to_a_multiple_of_64(monkeypatch):
    run = gemm(monkeypatch, 1024, n=640, k=10240)      # (any shape: the padding does not look at N / K)
    for m, padded in ((65, 128), (72, 128), (127, 128), (129, 192), (260, 320), (1000, 1024)):
        size_m, same, a = run(m)
        assert size_m == padded and not same
        assert torch.equal(a[m:], torch.zeros(padded - m, a.shape[1], dtype=a.dtype))   # the appended rows are zeros


def test_untouched_calls(monkeypatch):
    run = gemm(monkeypatch, 1024)
    for m in (1, 56, 64, 128, 1024, 1025, 2304):      # <= 64, already a multiple of 64, or above the switch's MAX
        size_m, same, _ = run(m)
        assert size_m == m and same
    size_m, same, _ = run(72, a_scales=torch.ones(72))  # activation-quantized Marlin: its scales are per row
    assert size_m == 72 and same


def test_main_is_idempotent_and_refuses_a_missing_anchor(tmp_path, capsys):
    f = tmp_path / P.REL
    f.parent.mkdir(parents=True)
    f.write_text(SRC)
    import sys
    argv = sys.argv
    try:
        sys.argv = ["marlin_mpad_patch.py", str(tmp_path)]
        assert P.main() == 0 and P.MARK in f.read_text()
        assert P.main() == 0 and "already patched" in capsys.readouterr().out
        f.write_text(SRC.replace("workspace = get_marlin_workspace(a.device)", "workspace = None"))
        assert P.main() == 1 and P.MARK not in f.read_text()
    finally:
        sys.argv = argv
