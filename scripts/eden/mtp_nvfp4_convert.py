"""The MTP draft's 512 routed experts FP8 (128 x 128 blocks) -> NVFP4 (group 16), for an acceptance test (2026-10-21;
GCP L4 virtual rank: the MTP MoE 5.04 -> 2.79 ms per stage-2 step, ~+4% tok/s, ~0.55 GB freed per stage-2 GPU; user
"yes"). The draft never changes an answer (every draft is verified), so the only question is acceptance.

OUT = a hard-link copy of SRC in which
  * the MTP/PLE safetensors file is rewritten: the experts' FP8 weight + weight_scale_inv dropped, NVFP4 tensors in
    the target experts' ModelOpt layout added (weight U8 [N, K/2] with the even element in the low nibble,
    weight_scale F8_E4M3 [N, K/16], weight_scale_2 F32 [], input_scale F32 []); every other tensor byte-copied;
  * config.json / hf_quant_config.json list mtp.layers.0.mlp.experts as NVFP4 group 16 (vLLM reads config.json's);
  * model.safetensors.index.json maps the new names to the rewritten file.
Quantization = vLLM's ref_nvfp4_quant / cast_to_fp4 (nvfp4_emulation_utils, copied): weight_scale_2 = amax / (6 * 448)
per expert and projection, gate and up sharing one (vLLM fuses them into w13 with one global scale), block scale =
FP8(amax_block / 6 / weight_scale_2). Checked per tensor: the packed bytes decode (vLLM's break_fp4_bytes order) to the
quantized values exactly; error vs the FP8 dequantization reported.

    python mtp_nvfp4_convert.py SRC OUT [--limit N]      (CPU; --limit: the first N experts only, a dry run)
"""
import argparse
import json
import os
import shutil
import statistics
import struct
import time

import torch

FP4_MAX, FP8_MAX, BLOCK = 6.0, 448.0, 16
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
DTYPES = {"F8_E4M3": torch.float8_e4m3fn, "BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
NAMES = {v: k for k, v in DTYPES.items()}
PREFIX = "mtp.layers.0.mlp.experts."
REPLACED = ("config.json", "hf_quant_config.json", "model.safetensors.index.json")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def read(f, base, info):
    a, b = info["data_offsets"]
    f.seek(base + a)
    t = torch.frombuffer(bytearray(f.read(b - a)), dtype=torch.uint8)
    return t.view(DTYPES[info["dtype"]]).reshape(info["shape"])


def dequant_fp8_block(w, s):
    sf = s.float().repeat_interleave(128, 0)[: w.shape[0]].repeat_interleave(128, 1)[:, : w.shape[1]]
    return w.float() * sf


def cast_to_fp4(x):   # vLLM nvfp4_emulation_utils.cast_to_fp4 (its rounding boundaries)
    sign = torch.sign(x)
    x = torch.abs(x)
    x[(x >= 0.0) & (x <= 0.25)] = 0.0
    x[(x > 0.25) & (x < 0.75)] = 0.5
    x[(x >= 0.75) & (x <= 1.25)] = 1.0
    x[(x > 1.25) & (x < 1.75)] = 1.5
    x[(x >= 1.75) & (x <= 2.5)] = 2.0
    x[(x > 2.5) & (x < 3.5)] = 3.0
    x[(x >= 3.5) & (x <= 5.0)] = 4.0
    x[x > 5.0] = 6.0
    return x * sign


def quant_nvfp4(x, scale_2):
    """vLLM ref_nvfp4_quant with global_scale = 1 / scale_2: (E2M1 values [m, n], FP8 block scales [m, n / 16])."""
    m, n = x.shape
    gs = torch.tensor(1.0 / scale_2, dtype=torch.float32)
    xb = x.reshape(m, n // BLOCK, BLOCK)
    vec_max = xb.abs().amax(-1, keepdim=True)
    scale = (gs * (vec_max / FP4_MAX)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    sf = scale.float()
    inv = sf / gs
    out_scale = torch.where(inv == 0, torch.zeros_like(inv), 1.0 / inv)
    q = cast_to_fp4((xb * out_scale).clamp(-FP4_MAX, FP4_MAX).reshape(m, n))
    return q, scale.squeeze(-1)


def pack(q):
    codes = ((q < 0).to(torch.uint8) << 3) | torch.bucketize(q.abs(), E2M1).to(torch.uint8)
    return codes[:, 0::2] | (codes[:, 1::2] << 4)


def unpack(p):        # vLLM break_fp4_bytes: low nibble first
    flat = p.flatten()
    nib = torch.stack((flat & 0x0F, (flat & 0xF0) >> 4), dim=1).flatten()
    vals = E2M1[(nib & 0x07).long()] * (1.0 - 2.0 * ((nib >> 3) & 1).float())
    return vals.reshape(p.shape[0], p.shape[1] * 2)


OVERLAY_FILE = "model-mtp-nvfp4-overlay.safetensors"
GATE = "mtp.layers.0.mlp.gate.weight"
NVFP4 = {"quant_algo": "NVFP4", "group_size": BLOCK}


def write_configs(src, out, index):
    json.dump(index, open(os.path.join(out, "model.safetensors.index.json"), "w"), indent=2)
    cfg = json.load(open(os.path.join(src, "config.json")))
    qc = cfg.get("quantization_config") or cfg["text_config"]["quantization_config"]
    print(f"config.json {PREFIX[:-1]}: {qc['quantized_layers'].get(PREFIX[:-1])} -> {NVFP4}")
    qc["quantized_layers"][PREFIX[:-1]] = NVFP4
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    hq = json.load(open(os.path.join(src, "hf_quant_config.json")))
    hq["quantization"]["quantized_layers"][PREFIX[:-1]] = NVFP4
    json.dump(hq, open(os.path.join(out, "hf_quant_config.json"), "w"), indent=2)


def write_overlay(a, index, new, kept, t0):
    """OUT = OVERLAY_FILE (the NVFP4 experts + the MTP router's kept rows) + index / config.json / hf_quant_config.json;
    a model directory = links to SRC's files with these four on top, loaded with index_filter_patch."""
    wm = index["weight_map"]
    ghdr, gbase = header(os.path.join(a.src, wm[GATE]))
    with open(os.path.join(a.src, wm[GATE]), "rb") as f:
        gate = read(f, gbase, ghdr[GATE])
    sliced = gate[torch.tensor(kept, dtype=torch.long)].contiguous()
    print(f"{GATE}: {tuple(gate.shape)} -> {tuple(sliced.shape)} ({ghdr[GATE]['dtype']})", flush=True)
    new[GATE] = (ghdr[GATE]["dtype"], list(sliced.shape), sliced.view(torch.uint8).numpy().tobytes())
    os.makedirs(a.out, exist_ok=False)
    order = sorted(new, key=lambda k: (new[k][1] == [], k))      # (the F32 scalars last: every tensor 4-aligned)
    out_hdr, off = {}, 0
    for k in order:
        dt, shape, data = new[k]
        out_hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    out_hdr["__metadata__"] = {"format": "pt"}
    hb = json.dumps(out_hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    dst = os.path.join(a.out, OVERLAY_FILE)
    with open(dst, "wb") as fo:
        fo.write(struct.pack("<Q", len(hb)))
        fo.write(hb)
        for k in order:
            fo.write(new[k][2])
    h2, b2 = header(dst)
    with open(dst, "rb") as f:
        for k in (order[0], GATE, order[-1]):
            assert read(f, b2, h2[k]).reshape(-1).view(torch.uint8).numpy().tobytes() == new[k][2], k
    for k in [k for k in wm if k.startswith(PREFIX) or k == GATE]:
        del wm[k]
    for k in new:
        wm[k] = OVERLAY_FILE
    write_configs(a.src, a.out, index)
    print(f"DONE overlay {a.out}: {os.path.getsize(dst) / 1e9:.2f} GB, {len(new)} tensors ({len(kept)} MTP experts) "
          f"in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--overlay", action="store_true",
                    help="write only an overlay (the new tensors, index, configs) for index_filter_patch")
    ap.add_argument("--drop", help="overlay: JSON {\"drop\": [MTP expert ids]} (mtp_prune_masks.py) -- pruned, the rest "
                                   "renumbered in order, the MTP router sliced to the kept rows")
    a = ap.parse_args()
    assert a.overlay or not a.drop, "--drop needs --overlay (the MTP router lives in another file)"
    t0 = time.time()
    index = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))
    wm = index["weight_map"]
    files = {wm[k] for k in wm if k.startswith(PREFIX)}
    assert len(files) == 1, files
    mtp_file = files.pop()
    hdr, base = header(os.path.join(a.src, mtp_file))
    meta = hdr.pop("__metadata__", None)
    experts = sorted({int(k[len(PREFIX):].split(".")[0]) for k in hdr if k.startswith(PREFIX)})
    print(f"{mtp_file}: {len(hdr)} tensors, {len(experts)} MTP experts; dropping their FP8 tensors", flush=True)

    # target layout + an input_scale value to copy (unused by the W4A16 Marlin path, but the loader expects it)
    tkey = next(k for k in wm if ".mlp.experts.0.gate_proj.input_scale" in k and k.startswith("model.language_model"))
    thdr, tbase = header(os.path.join(a.src, wm[tkey]))
    with open(os.path.join(a.src, wm[tkey]), "rb") as tf:
        in_scale = {p: read(tf, tbase, thdr[tkey.replace("gate_proj", p)]).float().item()
                    for p in ("gate_proj", "up_proj", "down_proj")}
        g2 = read(tf, tbase, thdr[tkey.replace("input_scale", "weight_scale_2")]).item()
        u2 = read(tf, tbase, thdr[tkey.replace("gate_proj.input_scale", "up_proj.weight_scale_2")]).item()
    print(f"target {tkey.rsplit('.', 2)[0]}: gate/up weight_scale_2 {g2:.4g} / {u2:.4g} (shared: {g2 == u2}); "
          f"input_scale {in_scale}", flush=True)

    new = {}            # name -> (dtype, shape, bytes)
    errs = {"gate_proj": [], "up_proj": [], "down_proj": []}
    drop = set(json.load(open(a.drop))["drop"]) if a.drop else set()
    kept = [e for e in experts if e not in drop]
    print(f"kept {len(kept)} of {len(experts)} MTP experts (dropped {len(drop)}), renumbered 0..{len(kept) - 1}",
          flush=True)
    todo = kept[: a.limit] if a.limit else kept
    with open(os.path.join(a.src, mtp_file), "rb") as f:
        for nid, e in enumerate(todo):
            w = {p: dequant_fp8_block(read(f, base, hdr[f"{PREFIX}{e}.{p}.weight"]),
                                      read(f, base, hdr[f"{PREFIX}{e}.{p}.weight_scale_inv"]))
                 for p in ("gate_proj", "up_proj", "down_proj")}
            s2 = {"down_proj": w["down_proj"].abs().max().item() / (FP4_MAX * FP8_MAX)}
            s2["gate_proj"] = s2["up_proj"] = max(w["gate_proj"].abs().max().item(),
                                                  w["up_proj"].abs().max().item()) / (FP4_MAX * FP8_MAX)
            for p, x in w.items():
                q, sc = quant_nvfp4(x, s2[p])
                packed = pack(q)
                assert torch.equal(unpack(packed), q), f"pack/unpack mismatch {e} {p}"
                deq = (q.reshape(q.shape[0], -1, BLOCK) * (sc.float() * s2[p]).unsqueeze(-1)).reshape(q.shape)
                errs[p].append(((deq - x).norm() / x.norm()).item())
                n = f"{PREFIX}{nid}.{p}."
                new[n + "weight"] = ("U8", list(packed.shape), packed.contiguous().numpy().tobytes())
                new[n + "weight_scale"] = ("F8_E4M3", list(sc.shape), sc.contiguous().view(torch.uint8).numpy().tobytes())
                new[n + "weight_scale_2"] = ("F32", [], struct.pack("<f", s2[p]))
                new[n + "input_scale"] = ("F32", [], struct.pack("<f", in_scale[p]))
            if e % 64 == 0:
                print(f"  expert {e}: rel err gate {errs['gate_proj'][-1]:.4f} up {errs['up_proj'][-1]:.4f} "
                      f"down {errs['down_proj'][-1]:.4f} ({time.time() - t0:.0f} s)", flush=True)
    for p, v in errs.items():
        print(f"NVFP4 vs FP8 rel RMS error {p}: median {statistics.median(v):.4f} max {max(v):.4f}", flush=True)
    if a.limit:
        print("--limit: dry run, nothing written")
        return
    if a.overlay:
        write_overlay(a, index, new, kept, t0)
        return

    # OUT: hard links of everything but the rewritten files
    os.makedirs(a.out, exist_ok=False)
    for root, dirs, fs in os.walk(a.src):
        dirs[:] = [d for d in dirs if d != ".cache"]
        rel = os.path.relpath(root, a.src)
        os.makedirs(os.path.join(a.out, rel), exist_ok=True)
        for fn in fs:
            if rel == "." and (fn in REPLACED or fn == mtp_file):
                continue
            os.link(os.path.join(root, fn), os.path.join(a.out, rel, fn))

    # the rewritten MTP/PLE file: kept tensors in their order, then the new big tensors, the F32 scalars last
    drop = {k for k in hdr if k.startswith(PREFIX)}
    kept = sorted((k for k in hdr if k not in drop), key=lambda k: hdr[k]["data_offsets"][0])
    out_hdr, off = {}, 0
    for k in kept:
        a0, b0 = hdr[k]["data_offsets"]
        out_hdr[k] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [off, off + b0 - a0]}
        off += b0 - a0
    order = sorted(new, key=lambda k: (new[k][1] == [], k))
    for k in order:
        dt, shape, data = new[k]
        out_hdr[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(data)]}
        off += len(data)
    if meta is not None:
        out_hdr["__metadata__"] = meta
    hb = json.dumps(out_hdr, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 8)
    dst = os.path.join(a.out, mtp_file)
    with open(os.path.join(a.src, mtp_file), "rb") as fi, open(dst, "wb") as fo:
        fo.write(struct.pack("<Q", len(hb)))
        fo.write(hb)
        for i, k in enumerate(kept):
            a0, b0 = hdr[k]["data_offsets"]
            fi.seek(base + a0)
            left = b0 - a0
            while left:
                chunk = fi.read(min(left, 256 << 20))
                fo.write(chunk)
                left -= len(chunk)
        for k in order:
            fo.write(new[k][2])
    print(f"{dst}: {os.path.getsize(dst) / 1e9:.2f} GB ({len(kept)} kept + {len(new)} new tensors, "
          f"{time.time() - t0:.0f} s)", flush=True)

    # check: the new header reads back, every new tensor's bytes round-trip
    h2, b2 = header(dst)
    with open(dst, "rb") as f:
        for k in (order[0], order[len(order) // 2], order[-1]):
            assert read(f, b2, h2[k]).reshape(-1).view(torch.uint8).numpy().tobytes() == new[k][2], k   # (0-dim F32)

    for k in drop:
        wm.pop(k, None)
    for k in new:
        wm[k] = mtp_file
    json.dump(index, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=2)
    nv = {"quant_algo": "NVFP4", "group_size": BLOCK}
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    qc = cfg.get("quantization_config") or cfg["text_config"]["quantization_config"]
    print(f"config.json {PREFIX[:-1]}: {qc['quantized_layers'].get(PREFIX[:-1])} -> {nv}")
    qc["quantized_layers"][PREFIX[:-1]] = nv
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    hq = json.load(open(os.path.join(a.src, "hf_quant_config.json")))
    hq["quantization"]["quantized_layers"][PREFIX[:-1]] = nv
    json.dump(hq, open(os.path.join(a.out, "hf_quant_config.json"), "w"), indent=2)
    print(f"DONE {a.out} in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
