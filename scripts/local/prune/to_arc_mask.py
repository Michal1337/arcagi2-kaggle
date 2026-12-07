"""to_arc_mask.py MASK.json OUT.json [--basis TEXT]: a masks.py mask ({"L": [pruned original ids]}) in this repo's
mask schema - {"total": 512, "basis", "layers": {"L": [ids]}} - which expert_mask_patch (ARC_EXPERT_MASK, the eval
loop) reads. expert_prune_patch (ARC_EXPERT_PRUNE, load-time) also reads it, but only with the same count in every
layer: a per-layer allocation needs that patch extended first (scripts/local/README.md)."""
import argparse
import json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("mask")
p.add_argument("out")
p.add_argument("--basis", default="router mass per layer, global allocation in blocks of 32 (scripts/local/prune)")
a = p.parse_args()
m = {str(int(k)): sorted(int(x) for x in v) for k, v in json.load(open(a.mask)).items()}
counts = sorted({len(v) for v in m.values()})
out = {"total": 512, "basis": a.basis, "layers": m}
if len(counts) == 1:
    out["k"] = counts[0]
json.dump(out, open(a.out, "w"))
print(f"wrote {a.out}: {sum(len(v) for v in m.values())} experts in {len(m)} layers, per-layer counts {counts}")
