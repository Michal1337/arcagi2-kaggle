"""Recorded requests for the serving probes (scripts/kv_probe.py, scripts/replay_gen.py), rebuilt from our eval-120
traces: a session's turn j as the request the harness sent (the transcript up to that assistant message, the session
tools, thinking on, reasoning effort xhigh) and the model's reply. Only turns before the session's first context trim
are used -- there the live context equals the transcript prefix (traces keep the full history; trims are logged per
call). Image parts become "[image]" text (every server sees the same text, so paired comparisons hold). Picked to
spread over context lengths (8 buckets up to 64k, at most one turn per session and bucket), seeded.

    python scripts/probe_records.py --traces RUN_DIR [RUN_DIR ...] --harness-src kaggle/src_dataset/src --out DIR --n 120
Writes DIR/<run>_<task>_<turn>.json = {"body", "message", "status", "finish_reason", "usage": {"prompt_tokens": est}}
(the format kv_probe.py reads; prompt_tokens is a characters/3.3 estimate, used only to order and spread).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

BUCKETS = [0, 8000, 16000, 24000, 32000, 40000, 48000, 56000, 10 ** 9]
TEMPLATE_KWARGS = {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "xhigh"}


def clean(m: dict, keep_images: bool = False) -> dict:
    """A message as the server receives it, images as text (keep_images: the text and image_url parts as sent)."""
    out = {k: v for k, v in m.items() if k in ("role", "content", "reasoning_content", "tool_calls", "tool_call_id", "name")}
    c = out.get("content")
    if isinstance(c, list):
        if keep_images:
            out["content"] = [p for p in c if p.get("type") in ("text", "image_url")]
        else:
            out["content"] = "\n".join(p.get("text", "") if p.get("type") == "text" else "[image]" for p in c)
    if out.get("content") is None:
        out["content"] = ""
    return out


def n_images(msgs) -> int:
    return sum(1 for m in msgs if isinstance(m.get("content"), list) for p in m["content"] if p.get("type") == "image_url")


def tools_schema(src: str):
    sys.path.insert(0, src)
    from arc.agent import session as S  # noqa: E402
    fn = getattr(S, "_tools_schema", None)
    if fn is None:
        return S.TOOLS_SCHEMA
    try:
        return fn(True, True)   # (the v12-era harness: vision, gridlib switches)
    except TypeError:
        return fn()             # (the clean harness on: no switches, the measured defaults -- 2026-10-24, 527786d0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--traces", nargs="+", required=True, help="eval run dirs (their traces/*.json)")
    p.add_argument("--harness-src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    # (2026-10-27, user: "prepare the vision tower probe and queue it") the pictures kept as sent (data URLs), so the
    # vision tower runs in the probe; only turns whose context holds MIN..MAX of them (the server's per-request limit
    # is 64); the context estimate counts IMAGE_TOKENS per picture instead of its base64 length
    p.add_argument("--keep-images", action="store_true")
    p.add_argument("--min-images", type=int, default=0)
    p.add_argument("--max-images", type=int, default=60)
    p.add_argument("--image-tokens", type=int, default=300)
    a = p.parse_args()
    tools = tools_schema(a.harness_src)
    cands = []
    for run in a.traces:
        tag = os.path.basename(run.rstrip("/"))
        for f in sorted(glob.glob(os.path.join(run, "traces", "*.json"))):
            d = json.load(open(f))
            msgs = d["messages"]
            first_trim = min([t["call"] for t in d.get("trims", []) if t.get("kind") == "trim"] or [10 ** 9])
            asst = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
            for j, idx in enumerate(asst, start=1):
                if j >= first_trim:
                    break
                reply = msgs[idx]
                if not ((reply.get("content") or "").strip() or reply.get("tool_calls")):
                    continue
                ctx = [clean(m) for m in msgs[:idx]]
                est = len(json.dumps(ctx)) / 3.3
                if a.keep_images:
                    k = n_images(msgs[:idx])
                    if not a.min_images <= k <= a.max_images:
                        continue
                    est += k * a.image_tokens   # (the text estimate above has each picture as "[image]")
                    ctx = [clean(m, keep_images=True) for m in msgs[:idx]]
                elif n_images(msgs[:idx]) < a.min_images:
                    continue
                cands.append((est, tag, d["task_id"], j, ctx, reply))
    rng = random.Random(a.seed)
    rng.shuffle(cands)
    per_bucket = -(-a.n // (len(BUCKETS) - 1))
    taken, used, picked = {}, set(), []
    for est, tag, tid, j, ctx, reply in cands:
        b = next(k for k in range(len(BUCKETS) - 1) if BUCKETS[k] <= est < BUCKETS[k + 1])
        if taken.get(b, 0) >= per_bucket or (tag, tid, b) in used:
            continue
        taken[b] = taken.get(b, 0) + 1
        used.add((tag, tid, b))
        picked.append((est, tag, tid, j, ctx, reply))
    os.makedirs(a.out, exist_ok=True)
    for est, tag, tid, j, ctx, reply in picked[:a.n]:
        rec = {"body": {"model": "flashnext", "messages": ctx, "tools": tools, "chat_template_kwargs": TEMPLATE_KWARGS},
               "message": {"role": "assistant", "content": reply.get("content") or "",
                           "reasoning_content": reply.get("reasoning_content") or "",
                           **({"tool_calls": reply["tool_calls"]} if reply.get("tool_calls") else {})},
               "status": 200, "finish_reason": "tool_calls" if reply.get("tool_calls") else "stop",
               "usage": {"prompt_tokens": int(est)}, "source": {"run": tag, "task": tid, "turn": j}}
        json.dump(rec, open(os.path.join(a.out, f"{tag.replace('fn_eval120_mtp3_mask64_', '')}_{tid}_{j:03d}.json"), "w"))
    imgs = [n_images(ctx) for _, _, _, _, ctx, _ in picked[:a.n]]
    print(f"{len(cands)} pre-trim turns in {len(a.traces)} runs; wrote {min(a.n, len(picked))} requests, per context "
          "bucket: " + ", ".join(f"{BUCKETS[k] // 1000}k+ {taken.get(k, 0)}" for k in range(len(BUCKETS) - 1)) +
          (f"; pictures kept: {sum(imgs)} in {sum(1 for k in imgs if k)} requests (max {max(imgs, default=0)})"
           if a.keep_images else ""))


if __name__ == "__main__":
    sys.exit(main())
