"""vision_tower_patch: the three edits apply to their anchors and compile; ARC_VISION_WQ routes only the vision tower's
linears to the quantized GEMM (bias added after it) and quantizes with zero-padded K exactly; ARC_VISION_DROP frees the
tower's weights on later pipeline stages only, and the profile run skips the encoder exactly there. The Marlin pack /
GEMM itself needs vLLM's CUDA ops: at load every layer is checked against its dequantized weight (refuses to serve).
ARC_RT_SITE=<a runtime's site-packages> also checks the anchors against the real files."""
import importlib.util
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p", ROOT / "kaggle/flashnext_patches/vision_tower_patch.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

LINEAR_SRC = ('"""linear."""\nimport torch\nfrom vllm.logger import init_logger\n\nlogger = init_logger(__name__)\n\n\n'
              "class UnquantizedLinearMethod(object):\n    pass\n\n\nclass LinearBase(object):\n    pass\n")
MODEL_SRC = ("import torch\nlogger = None\nStageMissingLayer = None\nget_pp_group = None\n\n\nclass M:\n"
             "    def load_weights(self, weights):\n        mapper = WeightsMapper(\n" + P.MODEL_OLD)
RUNNER_SRC = "from vllm.distributed.parallel_state import get_pp_group\n\n\nclass R:\n" + P.RUNNER_OLD + "            pass\n"


class _Log:
    def info(self, *a):
        self.last = a


def test_edits_apply_and_compile():
    for fn, src in ((P.patch_linear, LINEAR_SRC), (P.patch_model, MODEL_SRC), (P.patch_runner, RUNNER_SRC)):
        new = fn(src)
        assert P.MARK in new
        compile(new, "x.py", "exec")


def test_missing_or_duplicated_anchor_refused():
    with pytest.raises(ValueError):
        P.patch_model(MODEL_SRC.replace(P.MODEL_OLD, ""))
    with pytest.raises(ValueError):
        P.patch_model(MODEL_SRC + P.MODEL_OLD)
    with pytest.raises(ValueError):
        P.patch_runner(RUNNER_SRC.replace("get_pp_group", "x"))
    with pytest.raises(ValueError):
        P.patch_linear(LINEAR_SRC.replace("class LinearBase(", "class Other("))


@pytest.mark.skipif(not os.environ.get("ARC_RT_SITE"), reason="ARC_RT_SITE not set")
def test_real_runtime_anchors():
    site = Path(os.environ["ARC_RT_SITE"])
    for rel, fn in ((P.LINEAR, P.patch_linear), (P.MODEL, P.patch_model), (P.RUNNER, P.patch_runner)):
        compile(fn((site / rel).read_text()), rel, "exec")


def block_ns(monkeypatch, mode=None):
    if mode:
        monkeypatch.setenv("ARC_VISION_WQ", mode)
    else:
        monkeypatch.delenv("ARC_VISION_WQ", raising=False)

    class LinearBase(torch.nn.Module):
        pass

    class UnquantizedLinearMethod:
        def process_weights_after_loading(self, layer):
            layer.processed = True

        def apply(self, layer, x, bias=None):
            return "stock"

    ns = {"torch": torch, "logger": _Log(), "LinearBase": LinearBase, "UnquantizedLinearMethod": UnquantizedLinearMethod}
    exec(compile(P.LINEAR_BLOCK, "linear.py", "exec"), ns)
    return ns


@pytest.mark.parametrize("bits,tol", [(8, 0.01), (4, 0.15)])
def test_quant_math_with_padded_k(monkeypatch, bits, tol):
    ns = block_ns(monkeypatch)
    g = torch.Generator().manual_seed(0)
    n, k = 64, 2152                                    # mlp.linear_fc2's inputs per TP rank
    w = torch.randn(n, k, generator=g) * 0.02
    kg = -(-k // 128) * 128
    q, s, deq = ns["_arc_vwq_int"](torch.nn.functional.pad(w, (0, kg - k)), 2 ** (bits - 1) - 1, 128)
    qmax = 2 ** (bits - 1) - 1
    assert q.shape == (n, kg) and s.shape == (n, kg // 128) and s.dtype == torch.bfloat16
    assert q.abs().max() <= qmax and torch.equal(q, q.round())
    assert torch.count_nonzero(q[:, k:]) == 0 and torch.count_nonzero(deq[:, k:]) == 0   # padding decodes to 0
    assert ((deq[:, :k] - w).norm() / w.norm()) < tol
    z, sz, dz = ns["_arc_vwq_int"](torch.zeros(4, 128), qmax, 128)                          # an all-zero group
    assert torch.isfinite(sz.float()).all() and torch.count_nonzero(z) == 0 and torch.count_nonzero(dz) == 0


def test_switch_off_leaves_the_method_alone(monkeypatch):
    ns = block_ns(monkeypatch)
    layer = ns["LinearBase"]()
    layer.prefix = "visual.blocks.0.attn.qkv"
    m = ns["UnquantizedLinearMethod"]()
    m.process_weights_after_loading(layer)
    assert m.apply(layer, None) == "stock" and not hasattr(layer, "_arc_vwq")


def test_only_vision_linears_take_the_quantized_gemm(monkeypatch):
    ns = block_ns(monkeypatch, "int8")
    g = torch.Generator().manual_seed(1)
    W = torch.randn(6, 16, generator=g)

    def fake_apply(input, weight, **_):
        return input @ weight.t()

    def fake_quantize(layer, mode):
        assert mode == "int8"
        layer._arc_vwq = (fake_apply, W, None, None, None, 6, 16)
        return True

    ns["_arc_vwq_quantize"] = fake_quantize   # (the wrapper looks it up when it runs)
    m = ns["UnquantizedLinearMethod"]()
    seen = {}
    for prefix in ("visual.blocks.3.mlp.linear_fc2", "visual.merger.linear_fc1", "language_model.model.layers.0.mlp.gate",
                   "mtp.layers.0.mlp.shared_expert_gate", "language_model.lm_head"):
        layer = ns["LinearBase"]()
        layer.prefix = prefix
        m.process_weights_after_loading(layer)
        assert layer.processed                     # the stock processing still ran first
        x, b = torch.randn(3, 16, generator=g), torch.randn(6, generator=g)
        seen[prefix] = m.apply(layer, x, b)
        if prefix.startswith("visual."):
            assert torch.allclose(seen[prefix], x @ W.t() + b)
            assert torch.allclose(m.apply(layer, x), x @ W.t())
        else:
            assert seen[prefix] == "stock"
    plain = torch.nn.Linear(16, 6)                 # not a LinearBase: never touched
    plain.prefix = "visual.patch_embed.proj"
    m.process_weights_after_loading(plain)
    assert not hasattr(plain, "_arc_vwq")


class _PP:
    def __init__(self, first, rank=0):
        self.is_first_rank, self.rank_in_group = first, rank


def drop_ns(first):
    class StageMissingLayer(torch.nn.Module):
        pass

    ns = {"torch": torch, "logger": _Log(), "StageMissingLayer": StageMissingLayer, "get_pp_group": lambda: _PP(first, 1)}
    exec(compile(P.MODEL_HELPER, "model.py", "exec"), ns)
    return ns


@pytest.mark.parametrize("env,first,dropped", [("1", False, True), ("1", True, False), (None, False, False)])
def test_vision_drop(monkeypatch, env, first, dropped):
    if env:
        monkeypatch.setenv("ARC_VISION_DROP", env)
    else:
        monkeypatch.delenv("ARC_VISION_DROP", raising=False)
    ns = drop_ns(first)
    model = torch.nn.Module()
    model.visual = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
    model.lm = torch.nn.Linear(8, 8)
    ns["_arc_vision_drop"](model)
    sizes = [p.numel() for p in model.visual.parameters()]
    assert (sum(sizes) == 0) == dropped
    assert model.lm.weight.numel() == 64           # nothing outside the vision tower is touched
    if dropped:
        assert all(p.dtype == torch.float32 for p in model.visual.parameters())   # dtype kept
        assert all(p.device.type == "cpu" for p in model.visual.parameters())     # (off the GPU: the ViT warm-up skips it)


def test_vision_drop_skips_a_missing_tower(monkeypatch):
    monkeypatch.setenv("ARC_VISION_DROP", "1")
    ns = drop_ns(False)
    model = torch.nn.Module()
    model.visual = ns["StageMissingLayer"]()
    ns["_arc_vision_drop"](model)                  # (language-model-only: nothing there)


@pytest.mark.parametrize("env,first,profiled", [("1", False, False), ("1", True, True), (None, False, True)])
def test_profile_run_gate(monkeypatch, env, first, profiled):
    if env:
        monkeypatch.setenv("ARC_VISION_DROP", env)
    else:
        monkeypatch.delenv("ARC_VISION_DROP", raising=False)
    src = ("class R:\n    supports_mm_inputs = True\n" + P.RUNNER_NEW +
           "            return 'profiled'\n        return 'skipped'\n")
    ns = {"get_pp_group": lambda: _PP(first)}
    exec(compile(src, "runner.py", "exec"), ns)
    assert (ns["R"]().profile_run() == "profiled") == profiled
