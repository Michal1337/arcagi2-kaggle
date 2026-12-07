"""A load-balanced expert placement for expert_prune_patch's "order" (2026-10-21; user: "did you include all the
balancing"): EP (TP2 x EP2 on Kaggle) places the kept experts' new ids 0 .. n/2-1 on rank 0 and the rest on rank 1, and
the kept experts keep their old order -> on ARC routing rank 0 carries 52.6% (44.5-59.6% per layer) and the slower
rank reads ~2.8% more distinct experts per decode step than a balanced split. Per layer: each kept expert's
probability of being read in an M-row decode step (1 - (1 - q)^M, q = generated-token routings per token), experts
assigned greedily (most used first) to the rank with less expected reading, n/2 each; "order" = rank 0's experts then
rank 1's (each by old id). The drop lists are the input mask's unchanged; the count may differ per layer, and a layer
the mask does not list gets no order (it keeps every expert). The mask may also be arcagi3's {layer: [dropped ids]}
(runtime_patches/expert_masks/*.json, ids of the 512-expert checkpoint); OUT is then ours, {"total": 512, "layers"}.

    python prune_balance.py routing.npz mask96.json OUT.json [M=48] [EP=2]
    python prune_balance.py scores.pt mass_u176.prune.json OUT.json      (the 512-expert base: expert_scores.py's freq)
    python prune_balance.py routing.npz s3_t9216.json OUT.json 64        (an arcagi3 mask)
"""
import json
import sys

import numpy as np


def main():
    spec = json.load(open(sys.argv[2]))
    if "layers" not in spec:            # arcagi3's {layer: [dropped ids]}
        spec = {"total": 512, "layers": spec}
    out = sys.argv[3]
    M = int(sys.argv[4]) if len(sys.argv) > 4 else 48
    ep = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    if sys.argv[1].endswith(".pt"):     # expert_scores.py's scores.pt: {layer: {"freq": [experts] routing counts}}
        import torch
        s = torch.load(sys.argv[1])
        layers = sorted(int(k) for k in s)
        gen = np.stack([s[li]["freq"].double().numpy() for li in layers])
    else:
        z = np.load(sys.argv[1])
        gen = z["gen"].astype(np.float64)
        layers = [int(x) for x in z["layers"]]
    topk = 10
    order, rows = {}, []
    for i, li in enumerate(layers):
        if str(li) not in spec["layers"]:
            continue
        gone = {int(e) for e in spec["layers"][str(li)]}
        kept = [e for e in range(gen.shape[1]) if e not in gone]
        c = gen[i, kept]
        q = c / max(c.sum() / topk, 1.0)
        use = 1 - (1 - np.clip(q, 0, 1)) ** M
        per = len(kept) // ep
        assert per * ep == len(kept), (li, len(kept), ep)
        load, members = [0.0] * ep, [[] for _ in range(ep)]
        for j in np.argsort(-use, kind="stable"):
            r = min((r for r in range(ep) if len(members[r]) < per), key=lambda r: load[r])
            members[r].append(kept[j])
            load[r] += use[j]
        order[str(li)] = [e for r in range(ep) for e in sorted(members[r])]
        lin = [use[r * per:(r + 1) * per].sum() for r in range(ep)]
        rows.append((max(lin), max(load), sum(lin) / ep))
    a = np.array(rows)
    res = dict(spec, order=order, balance={"M": M, "ep": ep, "source": sys.argv[1],
                                           "linear_max": float(a[:, 0].mean()), "balanced_max": float(a[:, 1].mean())})
    json.dump(res, open(out, "w"))
    print(f"{out}: {len(order)} layers, M={M}, EP={ep}: distinct experts per step on the slower rank "
          f"{a[:, 0].mean():.1f} (linear) -> {a[:, 1].mean():.1f} (balanced; mean {a[:, 2].mean():.1f}) = "
          f"-{100 * (1 - a[:, 1].sum() / a[:, 0].sum()):.1f}%")


if __name__ == "__main__":
    main()
