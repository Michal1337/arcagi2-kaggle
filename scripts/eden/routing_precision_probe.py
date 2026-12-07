"""Does the projection precision move routing onto the pruned experts? (user 2026-10-19: "it looks like we overfit
somewhere, the only thing i can think of are the pruned experts" -- mask64 = the 64 coldest experts per layer from
W8A8-served eval-120 routing, scripts/helios/fn_prune_mask.py; both Marlin W8A16 eval arms were the two lowest
uncapped runs on the v12 harness.)

`run`: scripts/helios/fn_routing_stats.py's replay (each recorded session as ONE prefill up to its first trim, a hook on
every router gate taking its top-10) with the mask OFF, in one projection arm (ARC_ONLINE_FP8 / VLLM_DISABLED_KERNELS /
ARC_FP8_SCALE_BF16 set by the caller). Saves the routing counts (generated / prompt tokens), the routing that lands on
the mask's experts, and the top-10 of every --every-th token (all layers) for the cross-arm comparison.
`compare REF ARM...`: per arm, the share of routing on the masked experts (what the mask takes away, i.e. how often a
token's top-10 gets an expert swapped in), and vs REF per (token, layer): experts of the top-10 that differ, how many of
those swaps go INTO a masked expert.

    python routing_precision_probe.py run --model M --traces DIR --tools tools.json --mask mask64.json --out OUT/arm
    python routing_precision_probe.py compare --mask mask64.json OUT/w8a8 OUT/marlin OUT/bf16 ...
(run: inside the serving runtime, scripts/helios on PYTHONPATH -- the router hooks are fn_routing_stats' own)
"""
import argparse
import json
import os
import time

import numpy as np

E = 448   # (run: --experts; 512 for the NVIDIA checkpoint, user 2026-10-24: all-token routing on training sessions)


def mask_table(path, layers):
    """[len(layers), E] bool: the mask's experts, rows in the order of `layers` (the hooked router gates)."""
    t = np.zeros((len(layers), E), bool)
    if path in (None, "", "none"):
        return t
    m = json.load(open(path))["layers"]
    for i, li in enumerate(layers):
        t[i, m.get(str(int(li)), [])] = True
    return t


def run(args):
    global E
    E = args.experts
    import fn_routing_stats as R   # (scripts/helios: the replay, its router hooks and engine args)
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    tok = AutoTokenizer.from_pretrained(args.model)
    template = open(os.path.join(args.model, "chat_template.jinja"), encoding="utf-8").read()
    tools = json.load(open(args.tools))
    files = sorted(os.path.join(d, f) for d in args.traces for f in os.listdir(d) if f.endswith(".json"))[: args.limit or None]
    prompts = []
    for f in files:
        tr = json.load(open(f))
        msgs = R.session_messages(tr)
        if len(msgs) < 3:
            continue
        text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False,
                                       chat_template=template, preserve_thinking=True, reasoning_effort="xhigh",
                                       enable_thinking=True)
        ids = tok(text, add_special_tokens=False)["input_ids"][: args.max_len - 8]
        prompts.append((tr["task_id"], ids, R.generated_mask(ids, tok)))
    print(f"[{args.arm}] {len(prompts)} sessions, {sum(len(p[1]) for p in prompts):,} tokens", flush=True)
    os.environ["ARC_ROUTING_WEIGHTS"] = "1"   # (the workers spawned by build_llm inherit it: the gate hook keeps weights)
    llm = R.build_llm(args.model, args.max_len, args.batched)
    layers = llm.apply_model(R.install)[0]
    lidx = {li: i for i, li in enumerate(layers)}
    L = len(layers)
    gen = np.zeros((L, E), np.int64)
    prompt = np.zeros((L, E), np.int64)
    subs, sub_gen, tids, sess, msess = [], [], [], [], []
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    t0 = time.time()
    for n, (tid, ids, gmask) in enumerate(prompts):
        llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
        got = llm.apply_model(R.fetch)[0]
        gw = llm.apply_model(R.fetch_weights)[0]
        if not got or any(a.shape[0] < len(ids) for a in got.values()) or set(gw) != set(got):
            raise SystemExit(f"PROBE_FAILED [{args.arm}] {tid}: router hooks recorded "
                             f"{sorted(a.shape[0] for a in got.values())[:3]} rows for {len(ids)} tokens, "
                             f"weights for {len(gw)} of {len(got)} layers")
        per = np.stack([got[li][: len(ids)] for li in layers], 1)          # [T, L, 10] int16
        wts = np.stack([np.asarray(gw[li][: len(ids)]).view(np.float16) for li in layers], 1)   # [T, L, 10] weights
        cnt = np.zeros((2, L, E), np.int64)                                 # this session's generated / prompt counts
        mass = np.zeros((L, E), np.float64)                                 # this session's routing mass (all tokens)
        for i in range(L):
            cnt[0, i] = np.bincount(per[gmask, i].ravel().astype(np.int64), minlength=E)
            cnt[1, i] = np.bincount(per[~gmask, i].ravel().astype(np.int64), minlength=E)
            mass[i] = np.bincount(per[:, i].ravel().astype(np.int64), weights=wts[:, i].ravel().astype(np.float64),
                                  minlength=E)
        gen += cnt[0]
        prompt += cnt[1]
        # per-session all-token counts (2026-10-24, user: "what is the best way ... to select those 160 experts"): a
        # selection can then protect an expert that some task leans on although its total share is low; and the
        # routing mass (sum of the renormalized top-10 weights; user: "cant we just do both at the same time?")
        sess.append(cnt.sum(0).astype(np.int32))
        msess.append(mass.astype(np.float32))
        subs.append(np.sort(per[:: args.every], -1))
        sub_gen.append(gmask[:: args.every])
        tids.append(tid)
        if n % 10 == 0 or n == len(prompts) - 1:
            print(f"[{args.arm}] [{time.time() - t0:5.0f}s] {n + 1}/{len(prompts)} sessions", flush=True)
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "routing_arm.npz"), gen=gen, prompt=prompt, layers=np.array(layers),
                        sub=np.concatenate(subs), sub_gen=np.concatenate(sub_gen), tasks=np.array(tids),
                        sess=np.stack(sess),     # [sessions, L, E] int32 counts, rows in the order of `tasks`
                        mass_sess=np.stack(msess))   # [sessions, L, E] float32 routing mass, same rows
    mt = mask_table(args.mask, layers)
    on = lambda c: 100 * float((c * mt).sum() / max(1, c.sum()))   # noqa: E731
    print(f"[{args.arm}] routing on the mask's experts: generated {on(gen):.4f}%, prompt {on(prompt):.4f}%, "
          f"all {on(gen + prompt):.4f}%", flush=True)
    print(f"PROBE_ARM_DONE {args.arm}", flush=True)


def compare(args):
    arms = [(os.path.basename(p.rstrip("/")), np.load(os.path.join(p, "routing_arm.npz"))) for p in args.arms]
    layers = arms[0][1]["layers"]
    mt = mask_table(args.mask, layers)
    ref_name, ref = arms[0]
    print(f"== routing on mask64's experts (mask OFF; what pruning removes), and the top-10 vs {ref_name} "
          f"on every sampled token x {len(layers)} layers")
    for name, a in arms:
        c, p = a["gen"], a["prompt"]
        sh = lambda x: 100 * float((x * mt).sum() / max(1, x.sum()))   # noqa: E731
        per_layer = (c + p) * mt
        lay = 100 * per_layer.sum(1) / np.maximum(1, (c + p).sum(1))
        s, g = a["sub"], a["sub_gen"]
        hit = mt[np.arange(len(layers))[None, :, None], s.astype(np.int64)]   # [N, L, 10] expert is masked
        line = (f"{name:8s} on masked: generated {sh(c):.4f}%  prompt {sh(p):.4f}%  all {sh(c + p):.4f}% "
                f"(worst layer {lay.max():.3f}%) | token-layers with a masked expert in the top-10: "
                f"{100 * hit.any(-1).mean():.3f}%")
        if name != ref_name:
            r = ref["sub"]
            assert r.shape == s.shape, (name, r.shape, s.shape)
            diff = np.zeros(s.shape[:2], np.int8)
            into = 0
            for k in range(0, s.shape[0], 20000):   # (chunks: [n, L, 10, 10] equality)
                a_, b_ = s[k:k + 20000], r[k:k + 20000]
                in_ref = (a_[..., :, None] == b_[..., None, :]).any(-1)       # arm's expert also in the ref top-10
                diff[k:k + 20000] = (~in_ref).sum(-1)
                into += int((~in_ref & hit[k:k + 20000]).sum())
            out_ = int(((~(r[..., :, None] == s[..., None, :]).any(-1)) &
                        mt[np.arange(len(layers))[None, :, None], r.astype(np.int64)]).sum())
            line += (f" | vs {ref_name}: {diff.mean():.4f} of 10 experts differ (gen {diff[g].mean():.4f}, prompt "
                     f"{diff[~g].mean():.4f}), {100 * (diff > 0).mean():.2f}% of token-layers changed; swaps into "
                     f"masked {into}, out of masked {out_}")
        print(line, flush=True)
    print("PROBE_COMPARE_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--traces", required=True, nargs="+", help="one or more runs' traces dirs")
    r.add_argument("--tools", required=True)
    r.add_argument("--mask", required=True, help="mask json, or none")
    r.add_argument("--out", required=True)
    r.add_argument("--experts", type=int, default=448)
    r.add_argument("--arm", required=True)
    r.add_argument("--limit", type=int, default=60)
    r.add_argument("--every", type=int, default=16)
    r.add_argument("--max-len", type=int, default=139264)
    r.add_argument("--batched", type=int, default=2048)   # (the Eden eval servers' --max-num-batched-tokens)
    c = sub.add_parser("compare")
    c.add_argument("--mask", required=True)
    c.add_argument("arms", nargs="+")
    args = ap.parse_args()
    run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # noqa: BLE001 -- a failure must END the job: vLLM's engine processes would keep the
        # interpreter waiting at exit (1925257 hung 1.5 h after a crash at minute 4)
        import traceback
        traceback.print_exc()
        print(f"PROBE_FAILED {e!r}", flush=True)
        os._exit(1)
