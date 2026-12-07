"""fp8_scale_bf16_patch: with the switch, layers on Marlin get their scale rounded up onto the BF16 grid (a valid FP8
scale: every weight / scale within e4m3's 448); layers on the W8A8 kernels and every layer without the switch keep
vLLM's scale bit for bit."""
import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p", ROOT / "kaggle/flashnext_patches/fp8_scale_bf16_patch.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

# the two anchors as they sit in vLLM's online/fp8.py, around a stand-in for the online method
SRC = ("import torch\n\n\ndef _fp8_max(device):\n    return 448.0\n\n\n" + P.HELPER_ANCHOR +
       "\n\nclass Method:\n    def __init__(self, use_marlin):\n        self.use_marlin = use_marlin\n\n"
       "    def scale(self, layer, amax):\n" + P.CALL_ANCHOR + "        return weight_scale\n")


class _Ops:
    @staticmethod
    def scaled_fp8_quant(w, scale):
        return w, None


class _Layer:
    weight = None


def method(use_marlin):
    ns = {"ops": _Ops}
    exec(compile(P.patch(SRC), "fp8.py", "exec"), ns)
    m = ns["Method"](use_marlin)
    return lambda amax: m.scale(_Layer, amax)


def test_switch_off_is_unchanged(monkeypatch):
    monkeypatch.delenv("ARC_FP8_SCALE_BF16", raising=False)
    amax = torch.tensor([0.0123457, 3.3, 1e-4])
    assert torch.equal(method(True)(amax), amax / 448.0)


def test_w8a8_layers_unchanged(monkeypatch):
    monkeypatch.setenv("ARC_FP8_SCALE_BF16", "1")
    amax = torch.tensor([0.0123457, 3.3, 1e-4])
    assert torch.equal(method(False)(amax), amax / 448.0)


def test_marlin_layers_bf16_ceil(monkeypatch):
    monkeypatch.setenv("ARC_FP8_SCALE_BF16", "1")
    amax = torch.rand(10000) * 10 + 1e-6
    exact = amax / 448.0
    s = method(True)(amax)
    assert torch.equal(s.to(torch.bfloat16).float(), s)                # on the BF16 grid: the cast is exact
    assert (s >= exact).all() and (s <= exact * (1 + 2 ** -7)).all()   # rounded up, by less than one BF16 step
    assert (amax / s <= 448.0).all()                                     # the weights still fit e4m3
    grid = torch.tensor([0.5, 1.0, 0.0078125]) * 448.0                   # already on the grid: unchanged
    assert torch.equal(method(True)(grid), grid / 448.0)


def test_patch_is_unique():
    with pytest.raises(SystemExit):
        P.patch(SRC + P.CALL_ANCHOR)
