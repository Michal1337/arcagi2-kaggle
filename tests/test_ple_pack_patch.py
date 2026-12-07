"""ple_pack_patch: the edits apply once to the three anchors, and its split / merge / check logic on stand-ins shaped like
the Kaggle v29 plan (kv_layout_dump_patch, Eden 1936203: 884,736-byte GDN pages, a 245,760-byte PLE state padded to
884,736, 5,750,784 / 6,709,248-byte attention groups on stage 1 / 2)."""
import dataclasses
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ple_pack_patch", ROOT / "kaggle/flashnext_patches/ple_pack_patch.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

GDN, PLE_REAL, PADDED, CQ = 884_736, 245_760, 884_736, 73_728


@dataclasses.dataclass(frozen=True)
class MambaSpec:
    real: int
    page_size_padded: int | None = PADDED
    tp_replicated: bool = False
    block_size: int = 2304

    @property
    def page_size_bytes(self):
        return self.page_size_padded or self.real


@dataclasses.dataclass(frozen=True)
class AttnSpec:
    page_size_bytes: int
    block_size: int = 2304


@dataclasses.dataclass(frozen=True)
class UniformTypeKVCacheSpecs:
    block_size: int
    kv_cache_specs: dict

    @property
    def first_spec(self):
        return next(iter(self.kv_cache_specs.values()))

    def max_num_blocks_per_req(self, vllm_config, max_len):
        widths = {-(-max_len // s.block_size) for s in self.kv_cache_specs.values()}
        assert len(widths) == 1
        return widths.pop()

    def max_memory_usage_pages(self, vllm_config):
        return 2


@dataclasses.dataclass
class KVCacheGroupSpec:
    layer_names: list
    kv_cache_spec: object
    is_eagle_group: bool = False
    host_resident: bool = False


def _ns():
    ns = dict(os=__import__("os"), replace=dataclasses.replace, logger=logging.getLogger("t"), MambaSpec=MambaSpec,
              UniformTypeKVCacheSpecs=UniformTypeKVCacheSpecs, KVCacheGroupSpec=KVCacheGroupSpec,
              _is_replicated_short_conv_spec=lambda s: isinstance(s, MambaSpec) and s.tp_replicated,
              _get_per_layer_spec=lambda g, n: g.kv_cache_spec.kv_cache_specs[n]
              if isinstance(g.kv_cache_spec, UniformTypeKVCacheSpecs) else g.kv_cache_spec)
    exec(compile(P.TAIL, "tail", "exec"), ns)
    return ns


def _model():
    gdn = [f"layers.{i}.linear_attn" for i in range(48) if i % 4 != 3]
    specs = {n: MambaSpec(847_872) for n in gdn}
    specs["layers.1.ple"] = MambaSpec(PLE_REAL, tp_replicated=True)
    groups = [KVCacheGroupSpec(gdn[k::3], UniformTypeKVCacheSpecs(2304, {n: specs[n] for n in gdn[k::3]}))
              for k in range(3)]
    attn = {f"layers.{i}.{x}": AttnSpec(CQ if x == "ck" else GDN) for i in range(3, 48, 4) for x in ("ck", "attn")}
    groups.append(KVCacheGroupSpec(list(attn), UniformTypeKVCacheSpecs(2304, attn)))
    return specs, groups


def _vc(kv_transfer=None):
    return SimpleNamespace(kv_transfer_config=kv_transfer, model_config=SimpleNamespace(max_model_len=139_264))


def _project(groups, stage):
    lo, hi = (0, 24) if stage == 1 else (24, 48)
    out = []
    for g in groups:
        names = [n for n in g.layer_names if lo <= int(n.split(".")[1]) < hi]
        out.append(KVCacheGroupSpec(names, UniformTypeKVCacheSpecs(g.kv_cache_spec.block_size,
                                                                   {n: g.kv_cache_spec.kv_cache_specs[n] for n in names})))
    return out


def test_split_merge_check(monkeypatch):
    ns, (specs, groups) = _ns(), _model()
    monkeypatch.delenv("ARC_PLE_PACK", raising=False)
    assert ns["_arc_ple_pack_split"](_vc(), specs) == (specs, {})
    monkeypatch.setenv("ARC_PLE_PACK", "1")
    rest, ple = ns["_arc_ple_pack_split"](_vc(), specs)
    assert list(ple) == ["layers.1.ple"] and "layers.1.ple" not in rest and len(rest) == len(specs) - 1
    merged = ns["_arc_ple_pack_merge"](_vc(), groups, ple)
    assert len(merged) == len(groups) and merged[0].layer_names[-1] == "layers.1.ple"
    assert merged[0].kv_cache_spec.kv_cache_specs["layers.1.ple"].page_size_bytes == PLE_REAL
    assert groups[0].layer_names[-1] != "layers.1.ple"          # (the input groups are untouched)
    s1 = _project(merged, 1)
    assert sum(s.page_size_bytes for s in s1[0].kv_cache_spec.kv_cache_specs.values()) == 6 * PADDED + PLE_REAL
    ns["_arc_ple_pack_check"]([s1, _project(merged, 2)])        # 5,554,176 B inside the 5,750,784 B attention block


def test_check_refuses_a_wider_block(monkeypatch):
    ns, (specs, groups) = _ns(), _model()
    monkeypatch.setenv("ARC_PLE_PACK", "1")
    _, ple = ns["_arc_ple_pack_split"](_vc(), specs)
    merged = ns["_arc_ple_pack_merge"](_vc(), groups, {n: dataclasses.replace(s, real=900_000) for n, s in ple.items()})
    with pytest.raises(RuntimeError, match="widens worker 0"):
        ns["_arc_ple_pack_check"]([_project(merged, 1)])


def test_refusals(monkeypatch):
    ns, (specs, groups) = _ns(), _model()
    monkeypatch.setenv("ARC_PLE_PACK", "1")
    with pytest.raises(RuntimeError, match="KV transfer connector"):
        ns["_arc_ple_pack_split"](_vc(kv_transfer=object()), specs)
    _, ple = ns["_arc_ple_pack_split"](_vc(), specs)
    with pytest.raises(RuntimeError, match="no GDN state group"):
        ns["_arc_ple_pack_merge"](_vc(), groups[3:], ple)


def test_main_applies_once_and_refuses_a_missing_anchor(tmp_path):
    f = tmp_path / P.REL
    f.parent.mkdir(parents=True)
    a1, a2, a3 = (old for old, _ in P.EDITS)
    f.write_text("import os\n\n\ndef f(vllm_config, kv_cache_spec, groups, group_layer_names, group_spec):\n" + a1
                 + "    for _ in ():\n        for _ in ():\n" + a2 + "        vllm_config,\n    )\n" + a3
                 + "    return groups\n")
    import sys
    argv = sys.argv
    try:
        sys.argv = ["x", str(tmp_path)]
        assert P.main() == 0 and P.main() == 0
        text = f.read_text()
        assert text.count(P.MARK) == 6 and "_arc_ple_pack_check(projected_groups_per_worker)" in text
        f.write_text("nothing here\n")
        assert P.main() == 1
    finally:
        sys.argv = argv
