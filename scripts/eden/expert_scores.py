"""Expert-pruning scores and candidate masks for Flash-Next from the ORIGINAL 512-expert checkpoint (2026-10-21 night;
user: "test different prunning techniques, maybe the original one used in reap? or whatever is know to work well",
"you can check online for good prunning techniques", "are you sure we shouldnt start from the base reap model" -> "yes").

Today's model = the 512-expert Qwen3.8-Flash-Next-NVFP4 with 160 experts per layer dropped in two steps: boristown's
REAP-448 (64, general calibration; REAP-448 is a byte-exact subset of the 512 checkpoint, verified) + our mask96 (96 by
ARC routing mass). This scores all 512 experts on ARC traffic in one shot, as the REAP paper prunes.

Input: adaptive_topk_patch's ARC_MOE_DUMP of a probe replay on the unpruned 512 server (layer_NN.pt: sampled MoE
inputs x [n, 2560] bf16 + the router's top-10 ids / weights; the dumps already on Eden -- the patch and the
serving_probe_eden dump arm that made them: git tag archive/v27-dev since the 2026-10-30 consolidation), the 512
checkpoint (router rows, NVFP4 experts dequantized on the GPU), the REAP-448 checkpoint (its router rows -> which 64 REAP dropped) and mask96 / mask128 (REAP-448 ids).
Per layer, for every expert j (X_j = the sampled tokens routed to j, g_j(x) its renormalized top-10 weight, f_j(x) its
SwiGLU output):
    freq   |X_j|                                mass   sum g_j(x)   (our mask96 criterion)
    ean    sum ||f_j(x)||    (EAN, frequency-weighted activation norm)
    man    mean ||f_j(x)||   msan  mean ||f_j(x)||^2   (MAN / MSAN: arXiv 2609.18916's strongest task-agnostic)
    reap   mean g_j(x) ||f_j(x)||   (REAP, arXiv 2510.13999: router-weighted expert activation)
For each budget D in --drops (160 = today's 352 kept; 192 = 320 kept):
    <crit>_u<D>   the D lowest by <crit> in every layer
    recon_g<D>    REAP order within each layer, per-layer counts in [D-32, D+32] by measured reconstruction error (the
                  routed output with the k lowest removed -- re-routed top-10 over the rest, renormalized -- vs the full
                  one), greedy smallest-marginal-error allocation of 48 x D (EvoESAP-style: within-layer ranking +
                  across-layer budget)
    today160      REAP-448's 64 + mask96 (= today's model: its KL must equal cur18's)   today192  REAP-448's 64 + mask128
Outputs per mask: <name>.drop.json ({"total": 512, "layers": {L: [dropped 512-ids]}}), <name>.prune.json (the
load-time prune for expert_prune_patch: the same K per layer = the mask's per-layer minimum, lowest REAP first),
<name>.mask.json (non-uniform masks only: the rest as router-mask ids after that prune), summary.json (removed routing
mass share, per-layer reconstruction error mean / max, the error curves).
The scores use the SERVED routing (the dumped ids / weights, exact); the reconstruction errors re-route with the
recomputed router (x @ W) for both the full and the masked output. Its agreement with the served top-10 is logged per
layer (~88-93% on the 512 dump: the served router sees something the dump does not); below --min-agree (0.8) it
refuses. The warm-up dummy batches' all-zero rows are dropped.

    python expert_scores.py DUMP_DIR MODEL512 REAP448 MASK96 MASK128 OUT_DIR [--drops 160,192] [--spread 32]
"""
import argparse
import json
import os
import struct
import sys
import time

import torch
import torch.nn.functional as F

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
L = "model.language_model.layers."
TOPK = 10
CRITS = ("mass", "freq", "ean", "man", "msan", "reap")


def header(path, cache={}):
    if path not in cache:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            cache[path] = (json.loads(f.read(n)), 8 + n)
    return cache[path]


DT = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn}


def read(model, wmap, name):
    path = os.path.join(model, wmap[name])
    h, base = header(path)
    info = h[name]
    a, b = info["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        buf = bytearray(f.read(b - a))
    return torch.frombuffer(buf, dtype=torch.uint8).view(DT[info["dtype"]]).reshape(info["shape"])


def nvfp4(model, wmap, name, dev):
    """ModelOpt NVFP4 -> f32 [N, K]: E2M1 codes (low nibble = even element) x FP8 block scale (16) x weight_scale_2."""
    p = read(model, wmap, name + ".weight").to(dev)
    s = read(model, wmap, name + ".weight_scale").to(dev).float()
    s2 = read(model, wmap, name + ".weight_scale_2").float().item()
    nib = torch.stack((p & 0x0F, p >> 4), dim=-1).reshape(p.shape[0], -1).long()
    v = E2M1.to(dev)[nib & 7] * (1 - 2 * ((nib >> 3) & 1)).float()
    return v * s.repeat_interleave(16, dim=1) * s2


def route(logits, removed=None):
    if removed is not None and len(removed):
        logits = logits.clone()
        logits[:, list(removed)] = float("-inf")
    w, ids = torch.topk(torch.softmax(logits, dim=-1), TOPK, dim=-1)
    return w / w.sum(-1, keepdim=True), ids


def moe_out(x, w, ids, W1, W3, W2, stats=None):
    """y = sum_k w_k f_{ids_k}(x); stats (optional): per expert count, mass, sum ||f||, sum ||f||^2, sum w ||f||."""
    y = torch.zeros(x.shape[0], x.shape[1], device=x.device)
    for j in torch.unique(ids).tolist():
        t, k = (ids == j).nonzero(as_tuple=True)
        xj = x[t]
        f = (F.silu(xj @ W1[j].T) * (xj @ W3[j].T)) @ W2[j].T
        g = w[t, k]
        y.index_add_(0, t, g[:, None] * f)
        if stats is not None:
            nf = f.norm(dim=-1)
            stats[0, j] += len(t)
            stats[1, j] += g.sum()
            stats[2, j] += nf.sum()
            stats[3, j] += (nf * nf).sum()
            stats[4, j] += (g * nf).sum()
    return y


def rel_err(y, yr):
    return ((y - yr).norm() / y.norm().clamp(min=1e-30)).item()


def main():
    ap = argparse.ArgumentParser()
    for name in ("dump", "model", "reap448", "mask96", "mask128", "out"):
        ap.add_argument(name)
    ap.add_argument("--drops", default="160,192")
    ap.add_argument("--spread", type=int, default=32)
    ap.add_argument("--layers", type=int, default=48)
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--min-agree", type=float, default=0.8)
    ap.add_argument("--crits", default=",".join(CRITS), help="criteria to build uniform masks for")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = a.device
    torch.backends.cuda.matmul.allow_tf32 = True
    drops = [int(d) for d in a.drops.split(",")]
    wmap = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    wmap448 = json.load(open(os.path.join(a.reap448, "model.safetensors.index.json")))["weight_map"]
    m96 = {int(k): v for k, v in json.load(open(a.mask96))["layers"].items()}
    m128 = {int(k): v for k, v in json.load(open(a.mask128))["layers"].items()}
    grid = sorted({k for d in drops for k in range(d - a.spread, d + a.spread + 1, a.step)})
    crits = [c for c in a.crits.split(",") if c]
    data, all_scores, t0 = {}, {}, time.time()
    for li in range(a.layers):
        d = torch.load(os.path.join(a.dump, f"layer_{li:02d}.pt"))
        keep = d["x"].float().norm(dim=-1) > 0                   # (the warm-up dummy batches' all-zero rows)
        x = d["x"][keep].to(dev).float()
        p = f"{L}{li}.mlp."
        g512 = read(a.model, wmap, p + "gate.weight")
        g448 = read(a.reap448, wmap448, p + "gate.weight")
        b512, b448 = g512.view(torch.int16), g448.view(torch.int16)
        rows = {b512[i].numpy().tobytes(): i for i in range(g512.shape[0])}
        to512 = [rows[b448[j].numpy().tobytes()] for j in range(g448.shape[0])]   # REAP-448 id -> 512 id
        reap64 = sorted(set(range(g512.shape[0])) - set(to512))
        E = g512.shape[0]
        Wg = g512.to(dev).float()
        W1 = torch.stack([nvfp4(a.model, wmap, f"{p}experts.{e}.gate_proj", dev) for e in range(E)])
        W3 = torch.stack([nvfp4(a.model, wmap, f"{p}experts.{e}.up_proj", dev) for e in range(E)])
        W2 = torch.stack([nvfp4(a.model, wmap, f"{p}experts.{e}.down_proj", dev) for e in range(E)])
        logits = x @ Wg.T
        w, ids = route(logits)
        served = d["ids"][keep].to(dev).long()
        served_w = d["w"][keep].to(dev).float()
        agree = (torch.sort(ids, -1).values == torch.sort(served, -1).values).float().mean().item()
        if agree < a.min_agree:
            sys.exit(f"layer {li}: recomputed top-10 matches the served routing on only {agree:.3f} -- refusing")
        # the scores from the SERVED routing (exact: the dumped ids / weights); the reconstruction errors re-route with
        # the recomputed router for both the full and the masked output (self-consistent; 2026-10-22: x @ W matches the
        # served top-10 on only ~88-93% of the slots -- the served router sees something the dump does not)
        st = torch.zeros(5, E, device=dev, dtype=torch.float64)
        moe_out(x, served_w, served, W1, W3, W2, st)
        y = moe_out(x, w, ids, W1, W3, W2)
        cnt = st[0].clamp(min=1)
        sc = {"freq": st[0], "mass": st[1], "ean": st[2], "man": st[2] / cnt, "msan": st[3] / cnt,
              "reap": st[4] / cnt}
        sc = {k: v.cpu().double() for k, v in sc.items()}
        order = {k: torch.argsort(v).tolist() for k, v in sc.items()}     # lowest first
        err = lambda removed: rel_err(y, moe_out(x, *route(logits, removed), W1, W3, W2))  # noqa: E731
        curve = {k: err(order["reap"][:k]) for k in grid}
        masks = {}
        for D in drops:
            for crit in crits:
                masks[f"{crit}_u{D}"] = order[crit][:D]
        all_scores[li] = {k: v.float() for k, v in sc.items()}
        masks["today160"] = sorted(set(reap64) | {to512[i] for i in m96[li]})
        masks["today192"] = sorted(set(reap64) | {to512[i] for i in m128[li]})
        errs = {name: err(m) for name, m in masks.items()}
        data[li] = dict(masks=masks, errs=errs, curve=curve, reap_order=order["reap"], mass=sc["mass"],
                        n=x.shape[0], agree=agree, reap64=reap64, E=E)
        D0 = drops[0]
        print(f"layer {li:2d}: n {x.shape[0]} agree {agree:.4f} | today160 err {errs['today160']:.4f} | "
              + " ".join(f"{c}_u{D0} {errs[f'{c}_u{D0}']:.4f}" for c in crits) + f" | {time.time() - t0:.0f}s", flush=True)
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    final = {}
    for li in data:
        for name, m in data[li]["masks"].items():
            final.setdefault(name, {})[li] = (m, data[li]["errs"][name])
    for D in drops:                                      # recon_g<D>: greedy over the measured error curves
        k = {li: D - a.spread for li in data}
        for _ in range(len(data) * a.spread // a.step):
            best = min((data[li]["curve"][k[li] + a.step] - data[li]["curve"][k[li]], li)
                       for li in data if k[li] + a.step <= D + a.spread)
            k[best[1]] += a.step
        final[f"recon_g{D}"] = {li: (data[li]["reap_order"][:k[li]], data[li]["curve"][k[li]]) for li in data}

    summary = {"drops": drops, "spread": a.spread, "grid": grid,
               "layers": {li: {"n": v["n"], "agree": v["agree"], "curve": v["curve"]} for li, v in data.items()},
               "masks": {}}
    total_mass = sum(data[li]["mass"].sum().item() for li in data)
    for name, per in sorted(final.items()):
        sizes = {li: len(m) for li, (m, _) in per.items()}
        kmin = min(sizes.values())
        prune, rest = {}, {}
        for li, (m, _) in per.items():
            ro = data[li]["reap_order"]
            ms = set(m)
            first = [e for e in ro if e in ms][:kmin]            # the per-layer minimum, lowest REAP first
            prune[li] = sorted(first)
            kept = [e for e in range(data[li]["E"]) if e not in set(first)]
            rest[li] = sorted(kept.index(e) for e in ms - set(first))
        errs = [e for _, e in per.values()]
        removed = sum(data[li]["mass"][list(m)].sum().item() for li, (m, _) in per.items())
        summary["masks"][name] = {"drop_total": sum(sizes.values()), "per_layer_min": kmin,
                                  "per_layer_max": max(sizes.values()), "removed_mass_share": removed / total_mass,
                                  "recon_mean": sum(errs) / len(errs), "recon_max": max(errs),
                                  "recon": {li: e for li, (_, e) in per.items()}, "sizes": sizes}
        E0 = data[next(iter(data))]["E"]
        json.dump({"total": E0, "basis": f"{name} (scripts/eden/expert_scores.py, {E0}-expert one-shot)",
                   "layers": {str(li): sorted(m) for li, (m, _) in per.items()}},
                  open(os.path.join(a.out, f"{name}.drop.json"), "w"))
        json.dump({"total": E0, "basis": f"{name}: the load-time part (K = {kmin} per layer)",
                   "layers": {str(li): v for li, v in prune.items()}}, open(os.path.join(a.out, f"{name}.prune.json"), "w"))
        if any(rest.values()):
            json.dump({"layers": {str(li): v for li, v in rest.items()}}, open(os.path.join(a.out, f"{name}.mask.json"), "w"))
        s = summary["masks"][name]
        print(f"MASK {name:12s} dropped {s['drop_total']} (per layer {kmin}-{s['per_layer_max']}) removed mass "
              f"{100 * s['removed_mass_share']:.2f}% | recon err mean {s['recon_mean']:.4f} max {s['recon_max']:.4f}",
              flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    torch.save(all_scores, os.path.join(a.out, "scores.pt"))   # {layer: {criterion: [E] tensor}} -> masks offline
    print("EXPERT_SCORES_DONE", a.out, flush=True)


if __name__ == "__main__":
    main()
