"""Expert routing of Flash-Next (REAP-448) on ARC session traffic -- runs INSIDE the vLLM container (fn_exec).

User 2026-10-06: free GPU memory on Kaggle (for MTP or more sessions) by moving or dropping routed experts our
traffic hardly uses. This measures how cold the coldest experts are: each recorded harness session is replayed as
ONE prefill (max_tokens=1, prefix caching off, eager), up to its first trim -- before it the live context equals the
recorded log, so the router sees exactly the hidden states it saw when the model generated those tokens. A forward
hook on every layer's mlp.gate takes the top-10 of the router logits (= FusedMoE's routing: plain top-k,
renormalize). Counts are kept apart for the tokens the model generated (assistant turns: thinking, text, tool
calls) and the prompt tokens (system prompt, task, tool results).

Output: <out>/routing.npz (gen, prompt: [layers, experts]; per_task_gen: [tasks, layers, experts]; tasks,
tokens) + <out>/summary.json, and the analysis printed to the log.
"""
import argparse
import dataclasses
import glob
import json
import os
import time

import numpy as np

K = 10  # num_experts_per_tok


def install(model):
    """(worker) a forward hook on each decoder layer's router gate collecting its top-K expert ids -- and, with
    ARC_ROUTING_WEIGHTS=1 in the environment, their routing weights (the default router: softmax over all logits,
    top-K, renormalized = a softmax over the top-K logits; 2026-10-24, user: "cant we just do both at the same time?")."""
    import os
    import torch
    gates = []
    for name, mod in model.named_modules():
        if name.endswith(".mlp.gate") and ".layers." in name and "mtp" not in name:
            gates.append((int(name.split(".layers.")[1].split(".")[0]), mod))
    state = {"ids": {}, "w": {}, "calls": 0, "weights": os.environ.get("ARC_ROUTING_WEIGHTS") == "1"}

    def make(li):
        def hook(mod, inp, out):
            logits = out[0] if isinstance(out, tuple) else out
            top = torch.topk(logits.float(), K, dim=-1)
            state["ids"].setdefault(li, []).append(top.indices.to(torch.int16))
            if state["weights"]:
                state["w"].setdefault(li, []).append(torch.softmax(top.values, dim=-1).to(torch.float16))
            state["calls"] += 1
        return hook

    for li, mod in gates:
        mod.register_forward_hook(make(li))
    model._routing_state = state
    return sorted(li for li, _ in gates)


def fetch(model):
    """(worker) the ids collected since the last fetch, per layer, as [tokens, K] int16 arrays."""
    import torch
    st = model._routing_state
    out = {li: torch.cat(v).cpu().numpy() for li, v in st["ids"].items()}
    st["ids"] = {}
    return out


def fetch_weights(model):
    """(worker) the routing weights collected since the last fetch_weights (ARC_ROUTING_WEIGHTS=1), per layer, as
    [tokens, K] float16 bits in int16 arrays -- the same return shape as fetch(), the one that crosses vLLM's worker RPC
    intact (a tuple of two such dicts came back with lists inside, 1925257); .view(np.float16) on the caller's side."""
    import torch
    st = model._routing_state
    out = {li: torch.cat(v).view(torch.int16).cpu().numpy() for li, v in st["w"].items()}
    st["w"] = {}
    return out


def session_messages(tr):
    """The session's messages up to its first trim (the live context = the log until then), text only, tool-call
    arguments as dicts (as vLLM's server hands them to the chat template), no final feedback turn."""
    ms = tr["messages"]
    cut = len(ms)
    for t in tr.get("trims") or []:
        if t.get("kind") in ("trim", "cut", "notes_request") and t.get("at_message") is not None:
            cut = min(cut, int(t["at_message"]))
            break
    out = []
    for m in ms[:cut]:
        m = dict(m)
        c = m.get("content")
        if isinstance(c, list):
            c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
        m["content"] = c or ""
        if m["content"].startswith("[Harness note, not from a user: the session is over"):
            break
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = dict(tc.get("function") or {})
                try:
                    fn["arguments"] = json.loads(fn.get("arguments") or "{}")
                except (TypeError, ValueError):
                    fn["arguments"] = {}
                if not isinstance(fn["arguments"], dict):
                    fn["arguments"] = {}
                calls.append({**tc, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out


def generated_mask(ids, tok):
    """True on the tokens of assistant turns (after '<|im_start|>assistant', through its '<|im_end|>')."""
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    asst = tok("assistant", add_special_tokens=False)["input_ids"]
    mask = np.zeros(len(ids), bool)
    i = 0
    while i < len(ids):
        if ids[i] == im_start and ids[i + 1:i + 1 + len(asst)] == asst:
            j = i + 1 + len(asst)
            e = j
            while e < len(ids) and ids[e] != im_end:
                e += 1
            mask[j:e + 1] = True
            i = e + 1
        else:
            i += 1
    return mask


def build_llm(model, max_len, batched):
    from vllm import LLM
    from vllm.engine.arg_utils import EngineArgs
    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:
        from vllm.utils import FlexibleArgumentParser
    # the serving flags of fn_serve (scripts/helios/fn_serve_helios.sh), minus what a one-at-a-time prefill
    # replay must not have (prefix caching, CUDA graphs / compilation: the hooks run in Python)
    # ARC_ROUTING_TP (2026-10-27: the 124 GB NVIDIA 512 on 2 H100s, H200s queued): the router gate is a ReplicatedLinear
    # (Qwen3NextSparseMoeBlock), so every TP rank sees all tokens' full logits and the caller's [0] (rank 0) is complete
    argv = ["--model", model, "--load-format", "safetensors", "--dtype", "bfloat16",
            "--tensor-parallel-size", os.environ.get("ARC_ROUTING_TP", "1"), "--gpu-memory-utilization", "0.90",
            "--max-model-len", str(max_len),
            "--max-num-seqs", "4", "--kv-cache-dtype", "fp8_e4m3", "--moe-backend", "marlin",
            "--max-num-batched-tokens", str(batched), "--cpu-offload-params", "embed_tokens",
            "--mamba-ssm-cache-dtype", "bfloat16", "--generation-config", "vllm",
            "--engram-config", '{"cpu_offload": true}', "--attention-config", '{"indexer_kv_dtype": "fp8"}',
            "--limit-mm-per-prompt", '{"image": 0, "video": 0}', "--enforce-eager",
            "--no-enable-prefix-caching", "--enable-chunked-prefill"]
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    try:
        ns = parser.parse_args(argv + ["-O0"])
    except SystemExit:
        ns = parser.parse_args(argv)
    ea = EngineArgs.from_cli_args(ns)
    base = EngineArgs(model=model)
    kwargs = {f.name: getattr(ea, f.name) for f in dataclasses.fields(ea)
              if getattr(ea, f.name) != getattr(base, f.name)}
    kwargs.pop("model", None)
    print("engine args:", {k: v for k, v in kwargs.items()}, flush=True)
    return LLM(model, **kwargs)


def analyze(gen, prompt, per_task, tids):
    """How much routing the coldest experts get, per layer; whether a cold set chosen on half the tasks stays cold
    on the other half."""
    lines, summary = [], {}

    def stats(name, c):
        share = c / np.maximum(1, c.sum(1, keepdims=True))
        asc = np.sort(share, 1)
        cold = np.cumsum(asc, 1)                       # routing mass of the k coldest experts, per layer
        desc = asc[:, ::-1]
        need = {q: (np.cumsum(desc, 1) < q).sum(1) + 1 for q in (0.99, 0.999, 0.9999)}
        never = (c == 0).sum(1)
        s = {"tokens": int(c.sum() // K // c.shape[0]),   # (each token is routed once per layer)
             "coldest_k_mass_mean_pct": {k: round(100 * float(cold[:, k - 1].mean()), 4) for k in (32, 64, 96, 128, 192)},
             "coldest_k_mass_max_pct": {k: round(100 * float(cold[:, k - 1].max()), 4) for k in (32, 64, 96, 128, 192)},
             "experts_for_mass": {str(q): [int(need[q].min()), round(float(need[q].mean()), 1), int(need[q].max())]
                                  for q in need},
             "never_used": [int(never.min()), round(float(never.mean()), 1), int(never.max())]}
        lines.append(f"== {name}: {s['tokens']:,} tokens")
        lines.append("  routing mass of the k coldest experts per layer, mean (max) %: " + ", ".join(
            f"k={k}: {s['coldest_k_mass_mean_pct'][k]} ({s['coldest_k_mass_max_pct'][k]})" for k in (32, 64, 96, 128, 192)))
        lines.append("  experts needed for 99 / 99.9 / 99.99% of a layer's routing (min/mean/max): " + " | ".join(
            f"{q}: {v}" for q, v in s["experts_for_mass"].items()))
        lines.append(f"  experts never chosen per layer (min/mean/max): {s['never_used']}")
        summary[name] = s
        return share

    sg = stats("generated tokens (decode routing)", gen)
    stats("prompt tokens", prompt)
    stats("all tokens", gen + prompt)
    # the cold set picked by generated-token routing: its mass on the prompt tokens
    sp = prompt / np.maximum(1, prompt.sum(1, keepdims=True))
    order = np.argsort(sg, 1)
    for k in (64, 128):
        m = np.take_along_axis(sp, order[:, :k], 1).sum(1)
        lines.append(f"  the {k} coldest by generated routing carry {100 * m.mean():.4f}% (max {100 * m.max():.4f}%) "
                     f"of the prompt tokens' routing")
    # held-out check: cold set from even-indexed tasks, its mass on odd-indexed tasks (generated tokens)
    a, b = per_task[0::2].sum(0), per_task[1::2].sum(0)
    sa = a / np.maximum(1, a.sum(1, keepdims=True))
    sb = b / np.maximum(1, b.sum(1, keepdims=True))
    held = {}
    for k in (32, 64, 96, 128):
        cold = np.argsort(sa, 1)[:, :k]
        on_a = np.take_along_axis(sa, cold, 1).sum(1)
        on_b = np.take_along_axis(sb, cold, 1).sum(1)
        held[k] = [round(100 * float(on_a.mean()), 4), round(100 * float(on_b.mean()), 4), round(100 * float(on_b.max()), 4)]
        lines.append(f"  held out: the {k} coldest on half A carry {held[k][0]}% there, {held[k][1]}% "
                     f"(max layer {held[k][2]}%) on half B")
    summary["held_out"] = held
    # per task: how much of each task's generated routing would hit the 64 / 128 globally coldest
    for k in (64, 128):
        cold = np.argsort(sg, 1)[:, :k]
        frac = []
        for t in range(per_task.shape[0]):
            c = per_task[t]
            st = c / np.maximum(1, c.sum(1, keepdims=True))
            frac.append(float(np.take_along_axis(st, cold, 1).sum(1).mean()))
        frac = np.array(frac)
        worst = np.argsort(-frac)[:3]
        lines.append(f"  per task, mass on the {k} coldest: median {100 * np.median(frac):.4f}%, max "
                     f"{100 * frac.max():.4f}% ({', '.join(f'{tids[i]} {100 * frac[i]:.3f}%' for i in worst)})")
    return "\n".join(lines), summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--tools", required=True, help="TOOLS_SCHEMA as JSON (the harness's tool definitions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=139264)
    ap.add_argument("--batched", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-mask", default="",
                    help="a mask json (expert_mask_patch.py): fail unless its experts are never chosen")
    args = ap.parse_args()
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    tok = AutoTokenizer.from_pretrained(args.model)
    template = open(os.path.join(args.model, "chat_template.jinja"), encoding="utf-8").read()
    tools = json.load(open(args.tools))
    files = sorted(glob.glob(os.path.join(args.traces, "*.json")))[: args.limit or None]

    prompts = []
    for f in files:
        tr = json.load(open(f))
        msgs = session_messages(tr)
        if len(msgs) < 3:
            continue
        text = tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=False,
                                       chat_template=template, preserve_thinking=True, reasoning_effort="xhigh",
                                       enable_thinking=True)
        ids = tok(text, add_special_tokens=False)["input_ids"][: args.max_len - 8]
        prompts.append((tr["task_id"], ids, generated_mask(ids, tok)))
    n_tok = sum(len(p[1]) for p in prompts)
    n_gen = sum(int(p[2].sum()) for p in prompts)
    print(f"{len(prompts)} sessions, {n_tok:,} tokens ({n_gen:,} generated)", flush=True)

    llm = build_llm(args.model, args.max_len, args.batched)
    layers = llm.apply_model(install)[0]
    L, E = len(layers), 448
    print(f"hooks on {L} router gates: layers {layers[:3]} ... {layers[-3:]}", flush=True)
    lidx = {li: i for i, li in enumerate(layers)}
    gen = np.zeros((L, E), np.int64)
    prompt = np.zeros((L, E), np.int64)
    per_task = np.zeros((len(prompts), L, E), np.int32)
    tids, mism = [], 0
    sp = SamplingParams(max_tokens=1, temperature=0.0)
    t0 = time.time()
    for n, (tid, ids, mask) in enumerate(prompts):
        llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
        got = llm.apply_model(fetch)[0]
        if not got:
            raise SystemExit("ROUTING_FAILED: the router hooks recorded nothing (compiled graph?)")
        for li, arr in got.items():
            if arr.shape[0] < len(ids):
                mism += 1
                continue
            arr = arr[: len(ids)].astype(np.int64)
            i = lidx[li]
            g = np.bincount(arr[mask].ravel(), minlength=E)
            gen[i] += g
            per_task[n, i] = g
            prompt[i] += np.bincount(arr[~mask].ravel(), minlength=E)
        tids.append(tid)
        if n % 10 == 0 or n == len(prompts) - 1:
            done = sum(len(p[1]) for p in prompts[: n + 1])
            print(f"[{time.time() - t0:6.0f}s] {n + 1}/{len(prompts)} sessions, {done:,} tokens "
                  f"({done / max(1e-9, time.time() - t0):,.0f} tok/s), layer-length mismatches {mism}", flush=True)
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, "routing.npz"), gen=gen, prompt=prompt, per_task_gen=per_task,
                        tasks=np.array(tids), layers=np.array(layers))
    text, summary = analyze(gen, prompt, per_task, tids)
    summary.update(sessions=len(tids), tokens=n_tok, generated=n_gen, mismatches=mism)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(text, flush=True)
    if args.check_mask:  # the mask is live iff no token was routed to a masked expert
        mask = json.load(open(args.check_mask))["layers"]
        leaked = sum(int((gen + prompt)[lidx[int(li)], ids].sum()) for li, ids in mask.items() if int(li) in lidx)
        masked = sum(len(v) for v in mask.values())
        print(f"MASK CHECK: {masked} masked (layer, expert) pairs, {leaked} routings to them", flush=True)
        if leaked or not masked:
            print("ROUTING_MASK_FAILED", flush=True)
            raise SystemExit(3)
    print("ROUTING_DONE", flush=True)


if __name__ == "__main__":
    main()
