"""expert_prune_patch: ARC_EXPERT_PRUNE in our {total, layers, [order]} format or arcagi3's {layer: [dropped ids]}, with
the same or a different count per layer. Each MoE layer is built with its own kept count, the model-level count is the
largest, and under EP every rank loads exactly its layer's local experts (vLLM's one filter set comes from the
model-level count). The three runtime files are stand-ins around the patch's anchors (verbatim), patched by main()."""
import json
import random
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle/flashnext_patches"))
import expert_prune_patch as P  # noqa: E402

# vllm/model_executor/model_loader/ep_weight_filter.py of the runtime (e9757321), the functions the patch uses
EPF_SRC = '''import re

_EXPERT_ID_RE = re.compile(r"\\.experts\\.(\\d+)\\.")


def parse_expert_id(weight_name):
    m = _EXPERT_ID_RE.search(weight_name)
    return int(m.group(1)) if m else None


def compute_local_expert_ids(num_experts, ep_size, ep_rank, placement="linear"):
    if ep_size <= 1:
        return None
    if placement == "linear":
        base = num_experts // ep_size
        remainder = num_experts % ep_size
        start = ep_rank * base + min(ep_rank, remainder)
        local_count = base + (1 if ep_rank < remainder else 0)
        return set(range(start, start + local_count))
    elif placement == "round_robin":
        return set(range(ep_rank, num_experts, ep_size))
    raise ValueError(placement)


def should_skip_weight(weight_name, local_expert_ids):
    if local_expert_ids is None:
        return False
    eid = parse_expert_id(weight_name)
    if eid is None:
        return False
    if not weight_name.endswith((".weight", ".weight_packed")):
        return False
    return eid not in local_expert_ids
'''
WU_SRC = ("import json\nimport os\nimport re\n\nimport torch\n\n"
          "from vllm.model_executor.model_loader.ep_weight_filter import should_skip_weight\n\n\n"
          "def safe_open(st_file, framework):\n    return st_file\n\n\n"
          "def safetensors_weights_iterator(files, local_expert_ids=None, weight_name_filter=None):\n"
          "    for st_file in files:\n        if st_file is None:\n            continue\n        else:\n" + P.LOADER_OLD)
DL_SRC = ("from vllm.model_executor.model_loader.ep_weight_filter import compute_local_expert_ids\n\n\n"
          "class Loader:\n    def init(self, num_experts, ep_size, ep_rank, parallel_config):\n" + P.FILTER_OLD +
          "        return self.local_expert_ids\n")
MODEL_SRC = ('import torch\n\n\nclass _Log:\n    def __init__(self):\n        self.lines = []\n\n'
             '    def info(self, fmt, *args):\n        self.lines.append(fmt % args)\n\n\n'
             'logger = _Log()\nQwen4ExpTextConfig = object\n\n\n'
             'class Qwen4ExpSparseMoeBlock:\n    def __init__(self, vllm_config, prefix=""):\n'
             '        self.n_routed_experts = vllm_config.model_config.hf_text_config.num_experts\n\n\n'
             'class Qwen4ExpModel:\n    def __init__(self, *, vllm_config, prefix=""):\n' + P.MODEL_OLD +
             '            0\n        )\n'
             '        self.blocks = [Qwen4ExpSparseMoeBlock(vllm_config=vllm_config,\n'
             '                                              prefix=f"language_model.model.layers.{i}.mlp")\n'
             '                       for i in range(config.num_hidden_layers)]\n'
             '        self.mtp = Qwen4ExpSparseMoeBlock(vllm_config=vllm_config, prefix="mtp.layers.48.mlp")\n')
SOURCES = ((P.MODEL_REL, MODEL_SRC), (P.LOADER_REL, WU_SRC), (P.FILTER_REL, DL_SRC))
EXPERT = re.compile(r"layers\.(\d+)\.mlp\.experts\.(\d+)\.gate_proj\.(weight|weight_scale)$")


class FakeFile:
    """A safetensors file: keys(), get_tensor() (recording what was read), a context manager."""

    def __init__(self, tensors, reads):
        self.tensors, self.reads = tensors, reads

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(self.tensors)

    def get_tensor(self, name):
        self.reads.append(name)
        return self.tensors[name]


def runtime(monkeypatch, tmp_path, mask):
    """The stand-ins patched by main() and loaded as a fake vllm package; ARC_EXPERT_PRUNE = mask (None = unset)."""
    if mask is None:
        monkeypatch.delenv("ARC_EXPERT_PRUNE", raising=False)
    else:
        (tmp_path / "mask.json").write_text(json.dumps(mask))
        monkeypatch.setenv("ARC_EXPERT_PRUNE", str(tmp_path / "mask.json"))
    site = tmp_path / "site"
    for rel, src in SOURCES:
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(src)
    monkeypatch.setattr(sys, "argv", ["expert_prune_patch.py", str(site)])
    assert P.main() == 0
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.model_loader"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))

    def module(name, src):
        m = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, m)
        exec(compile(src, name, "exec"), m.__dict__)
        return m
    module("vllm.model_executor.model_loader.ep_weight_filter", EPF_SRC)
    wu = module("vllm.model_executor.model_loader.weight_utils", (site / P.LOADER_REL).read_text())
    dl = module("vllm.model_executor.model_loader.default_loader", (site / P.FILTER_REL).read_text())
    model = module("vllm.models.qwen4_exp.nvidia.model", (site / P.MODEL_REL).read_text())
    return SimpleNamespace(wu=wu, dl=dl, model=model, path=str(tmp_path / "mask.json"))


def build(rt, num_experts=512, layers=48, ep=2, eplb=False):
    cfg = SimpleNamespace(num_experts=num_experts, num_hidden_layers=layers, num_experts_per_tok=10)
    vc = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=cfg, model_arch_config=SimpleNamespace(num_experts=num_experts)),
        parallel_config=SimpleNamespace(enable_eplb=eplb, enable_expert_parallel=ep > 1, data_parallel_size=1,
                                        prefill_context_parallel_size=1, tensor_parallel_size=ep))
    return rt.model.Qwen4ExpModel(vllm_config=vc), vc


def load(rt, layers, ep_rank, model_level, ep=2, total=512):
    """vLLM's EP filter (default_loader, from the model-level count), then the iterator over these layers' experts:
    {layer: ({new id: old id} of the loaded weights, scale ids, gate rows)} and the old ids read from disk."""
    local = rt.dl.Loader().init(model_level, ep, ep_rank, SimpleNamespace(expert_placement_strategy="linear"))
    tensors = {}
    for layer in layers:
        tensors[f"model.language_model.layers.{layer}.mlp.gate.weight"] = torch.arange(total).float().unsqueeze(1)
        for e in range(total):
            for part in ("weight", "weight_scale"):
                tensors[f"model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj.{part}"] = torch.tensor([e])
    reads = []
    out = dict(rt.wu.safetensors_weights_iterator([FakeFile(tensors, reads)], local_expert_ids=local))
    got = {}
    for layer in layers:
        hits = [(m, out[k]) for k in out if (m := EXPERT.search(k)) and int(m.group(1)) == layer]
        got[layer] = ({int(m.group(2)): int(t) for m, t in hits if m.group(3) == "weight"},
                      {int(m.group(2)) for m, t in hits if m.group(3) == "weight_scale"},
                      out[f"model.language_model.layers.{layer}.mlp.gate.weight"][:, 0].long().tolist())
    read = {}
    for name in reads:
        m = EXPERT.search(name)
        if m and m.group(3) == "weight":
            read.setdefault(int(m.group(1)), set()).add(int(m.group(2)))
    return got, read


def arc3_mask():
    """arcagi3's format, s3-like: 96-288 dropped per layer (kept 224-416, multiples of 32)."""
    return {str(layer): random.Random(layer).sample(range(512), 96 + 32 * (layer % 7)) for layer in range(48)}


def test_arcagi3_format_with_a_count_per_layer(monkeypatch, tmp_path):
    mask = arc3_mask()
    rt = runtime(monkeypatch, tmp_path, mask)
    model, vc = build(rt)
    kept = {layer: sorted(set(range(512)) - set(mask[str(layer)])) for layer in range(48)}
    assert vc.model_config.hf_text_config.num_experts == 416 == vc.model_config.model_arch_config.num_experts
    assert [b.n_routed_experts for b in model.blocks] == [len(kept[layer]) for layer in range(48)]
    assert model.mtp.n_routed_experts == 416                  # (layer 48 = the MTP layer: never a mask's)
    assert rt.model.logger.lines == [f"EXPERT_PRUNE_PATCH: 224-416 of 512 routed experts kept in 48 pruned layers, "
                                     f"{sum(len(v) for v in mask.values())} dropped in all; model-level count 416 "
                                     f"({rt.path})"]
    layers = [0, 3, 6]                                       # kept 416 / 320 / 224
    both = {layer: set() for layer in layers}
    for rank in (0, 1):
        got, read = load(rt, layers, rank, 416)
        for layer in layers:
            n = len(kept[layer])
            local = set(range(rank * n // 2, (rank + 1) * n // 2))
            weights, scales, gate = got[layer]
            assert set(weights) == local and all(weights[i] == kept[layer][i] for i in local)
            assert scales == set(range(n))                    # (scales of every kept expert, as vLLM's filter does)
            assert gate == kept[layer]                        # the router's kept rows, kept ascending (no order)
            assert read[layer] == {kept[layer][i] for i in local}   # nothing else read from disk
            both[layer] |= set(weights)
    assert all(both[layer] == set(range(len(kept[layer]))) for layer in layers)


def test_ours_uniform_with_order_loads_as_before(monkeypatch, tmp_path):
    """v28's shape (176 dropped everywhere + an EP order): the per-layer local ids = vLLM's own set."""
    rng = random.Random(0)
    layers_, order = {}, {}
    for layer in range(48):
        gone = rng.sample(range(512), 176)
        kept = [e for e in range(512) if e not in set(gone)]
        rng.shuffle(kept)
        layers_[str(layer)], order[str(layer)] = gone, kept
    rt = runtime(monkeypatch, tmp_path, {"k": 176, "total": 512, "layers": layers_, "order": order})
    model, vc = build(rt)
    assert vc.model_config.hf_text_config.num_experts == 336 and {b.n_routed_experts for b in model.blocks} == {336}
    assert rt.model.logger.lines == [f"EXPERT_PRUNE_PATCH: 336 of 512 routed experts kept per layer ({rt.path})"]
    for rank in (0, 1):
        vllm_set = rt.dl.Loader().init(336, 2, rank, SimpleNamespace(expert_placement_strategy="linear"))
        got, _ = load(rt, [5, 40], rank, 336)
        for layer in (5, 40):
            weights, _, gate = got[layer]
            assert set(weights) == vllm_set and all(weights[i] == order[str(layer)][i] for i in vllm_set)
            assert gate == order[str(layer)]


def test_unlisted_layers_keep_every_expert(monkeypatch, tmp_path):
    rt = runtime(monkeypatch, tmp_path, {"3": list(range(0, 512, 4)), "7": list(range(64))})
    model, vc = build(rt)
    sizes = [b.n_routed_experts for b in model.blocks]
    assert vc.model_config.hf_text_config.num_experts == 512 and sizes[3] == 384 and sizes[7] == 448
    assert set(sizes[:3] + sizes[4:7] + sizes[8:]) == {512}
    got, read = load(rt, [2, 3], 1, 512)
    assert set(got[2][0]) == set(range(256, 512)) and set(got[3][0]) == set(range(192, 384))
    assert read[3] == {[e for e in range(512) if e % 4][i] for i in range(192, 384)}


def test_without_the_switch_nothing_changes(monkeypatch, tmp_path):
    rt = runtime(monkeypatch, tmp_path, None)
    model, vc = build(rt)
    assert vc.model_config.hf_text_config.num_experts == 512 and {b.n_routed_experts for b in model.blocks} == {512}
    assert rt.model.logger.lines == []
    got, _ = load(rt, [0], 0, 512)
    weights, scales, gate = got[0]
    assert weights == {e: e for e in range(256)} and scales == set(range(512)) and gate == list(range(512))


def mask_with(layer, dropped):
    m = arc3_mask()
    m[str(layer)] = dropped
    return m


@pytest.mark.parametrize("mask, kw, error", [
    (mask_with(4, list(range(95))), {}, "do not split evenly over the 2 EP ranks"),       # 417 kept
    (mask_with(4, list(range(505))), {}, "fewer than the router's top-10"),
    (dict(arc3_mask(), **{"48": [1, 2]}), {}, "not main layers 0-47"),
    (mask_with(4, [1, 2, 2]), {}, "repeat or fall outside 0-511"),
    (mask_with(4, [512]), {}, "repeat or fall outside 0-511"),
    (arc3_mask(), {"num_experts": 448}, "the model has 448 experts"),
    (arc3_mask(), {"eplb": True}, "EPLB needs one count"),
    ([[1, 2]], {}, "is neither"),
])
def test_refusals(monkeypatch, tmp_path, mask, kw, error):
    rt = runtime(monkeypatch, tmp_path, mask)
    with pytest.raises(RuntimeError, match=re.escape(error)):
        build(rt, **kw)


def test_the_ep_rank_must_be_recorded(monkeypatch, tmp_path):
    mask = arc3_mask()
    rt = runtime(monkeypatch, tmp_path, mask)
    e = min(set(range(512)) - set(mask["0"]))             # a kept expert (a dropped one is never looked at)
    files = [FakeFile({f"model.language_model.layers.0.mlp.experts.{e}.gate_proj.weight": torch.zeros(1)}, [])]
    with pytest.raises(RuntimeError, match="its EP rank was not recorded"):
        list(rt.wu.safetensors_weights_iterator(files, local_expert_ids={0, 1}))


def test_main_is_idempotent_and_refuses_a_missing_anchor(monkeypatch, tmp_path, capsys):
    site = tmp_path / "site"
    for rel, src in SOURCES:
        (site / rel).parent.mkdir(parents=True, exist_ok=True)
        (site / rel).write_text(src)
    monkeypatch.setattr(sys, "argv", ["expert_prune_patch.py", str(site)])
    assert P.main() == 0 and all(P.MARK in (site / rel).read_text() for rel, _ in SOURCES)
    assert P.main() == 0 and capsys.readouterr().out.count("already patched") == 3
    (site / P.FILTER_REL).write_text(DL_SRC.replace("ep_rank,\n            placement", "ep_rank,\n  placement"))
    assert P.main() == 1 and P.MARK not in (site / P.FILTER_REL).read_text()
