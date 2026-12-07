"""Simulated expert pruning for Flash-Next: mask chosen routed experts out of the router (user 2026-10-06).

Free GPU memory on Kaggle (MTP at 16 sessions) by dropping the routed experts ARC traffic hardly uses -- first
measure what dropping them costs. With ARC_EXPERT_MASK=<json {"layers": {"<layer>": [expert ids]}}> (or arcagi3's
{"<layer>": [expert ids]}, runtime_patches/expert_masks/*.json; 2026-10-31) each
listed expert's router logit gets -1e4 in that layer, so every token's top-k comes from the remaining experts and
renormalizes over them: what removing the experts from the checkpoint would do (REAP-style), without a new
checkpoint. The router gate is an unquantized ReplicatedLinear called as a module by the MoE runner
(router_logits, _ = self.gate(hidden_states)), so the mask is a buffer added to its output -- captured by CUDA
graphs and torch.compile like any other op. Without ARC_EXPERT_MASK nothing changes. The MTP layer is left
alone. Each masked layer is logged once at load ("[expert mask] ...").

    python3 expert_mask_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# EXPERT_MASK_PATCH"
REL = "vllm/model_executor/models/qwen3_next.py"
OLD = ('''        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
''')
NEW = OLD + "        _arc_mask_gate(self, prefix, config.num_experts)  " + MARK + "\n"
TAIL = '''

''' + MARK + ''': simulated expert pruning (kaggle/flashnext_patches/expert_mask_patch.py)
class _ArcMaskedGate(ReplicatedLinear):
    """The router gate with -1e4 added to the logits of the masked experts."""

    def forward(self, *args, **kwargs):
        out = super().forward(*args, **kwargs)
        if isinstance(out, tuple):
            return (out[0] + self.arc_router_mask.to(out[0].dtype),) + tuple(out[1:])
        return out + self.arc_router_mask.to(out.dtype)


_ARC_EXPERT_MASK = None


def _arc_mask_gate(block, prefix: str, num_experts: int) -> None:
    global _ARC_EXPERT_MASK
    import json
    import os
    import re
    path = os.environ.get("ARC_EXPERT_MASK")
    if not path or "mtp" in prefix:
        return
    if _ARC_EXPERT_MASK is None:
        with open(path) as f:
            spec = json.load(f)
        spec = spec["layers"] if "layers" in spec else spec   # (ours {"layers": ...} or arcagi3's {layer: [ids]})
        _ARC_EXPERT_MASK = {int(k): [int(e) for e in v] for k, v in spec.items()}
    m = re.search(r"layers\\.(\\d+)\\.", prefix + ".")
    ids = _ARC_EXPERT_MASK.get(int(m.group(1))) if m else None
    if not ids:
        return
    mask = torch.zeros(num_experts, dtype=torch.float32, device=block.gate.weight.device)
    mask[torch.tensor(ids, dtype=torch.long, device=mask.device)] = -1.0e4
    block.gate.__class__ = _ArcMaskedGate
    block.gate.register_buffer("arc_router_mask", mask, persistent=False)
    print(f"[expert mask] {prefix}: {len(ids)} of {num_experts} experts masked", file=sys.stderr, flush=True)
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    if text.count(OLD) != 1:
        print(f"{REL}: anchor found {text.count(OLD)} times -- not patched")
        return 1
    text = text.replace(OLD, NEW) + TAIL
    if "\nimport sys\n" not in text:
        text = text.replace("\nimport torch\n", "\nimport sys\n\nimport torch\n", 1)
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
