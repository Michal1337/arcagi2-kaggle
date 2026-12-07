"""Cache-hit exactness: is a reply computed from the prefix cache the same as one computed from scratch? (2026-10-16,
before shipping --prefix-match-unit: under our TP2 x PP2 patches the GDN state comes from a checkpoint at a hit inside
a block -- the same state machinery whose PP misalignment crashed v6 / v7.)

Each recorded request (scripts/probe_records.py) is sent three times, one at a time, greedy (temperature 0) for a few
tokens with their log-probabilities: cold (its own cache_salt, so nothing is reused -- not even the shared system
prompt), warm (the same salt right after: served from what the cold pass cached -- with --prefix-match-unit from the
GDN checkpoint at the prompt's last match boundary, else from the last full block) and cold again (a second salt).
cold vs cold = the server's own run-to-run noise at the same chunking; cold vs warm = that noise + whatever the cache
path changes. A correct cache keeps cold vs warm within the cold vs cold spread; a wrong GDN state or KV diverges
from the first token. (2026-10-16 23:20, first version without the second cold pass, Eden 1853703 control: prompts
under 12k tokens matched to <= 0.008 nats, 16k-41k ones moved the first token's log-probability by up to 0.64 --
noise or cache, it could not tell.) (kv_probe's prompt_logprobs cannot test this: vLLM skips the prefix cache for
such requests.)

    python scripts/cache_hit_check.py --url http://127.0.0.1:PORT --requests DIR --out X.json [--max 24] [--max-ctx 32000]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kv_probe import DROP, post_json, records  # noqa: E402  (stdlib POST; Eden's harness venv has no `requests`)

TOKENS = 8


def counters(url: str) -> dict:
    """vLLM's prefix-cache counters (summed over label sets)."""
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=20) as r:
            text = r.read().decode()
    except OSError:
        return {}
    out = {}
    for key in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"):
        vals = [float(v) for v in re.findall(r"^" + re.escape(key) + r"(?:\{[^}]*\})? ([\d.e+]+)$", text, re.M)]
        out[key.split(":")[1]] = sum(vals)
    return out


def greedy(url: str, rec: dict, salt: str) -> dict:
    """One greedy request with its prefix-cache counter deltas."""
    body = {k: v for k, v in rec["body"].items() if k not in DROP}
    body.update(max_tokens=TOKENS, temperature=0.0, top_p=1.0, logprobs=True, top_logprobs=1, seed=0, cache_salt=salt)
    before, t = counters(url), time.time()
    try:
        r = post_json(f"{url}/v1/chat/completions", body, timeout=1800)
    except (OSError, ValueError) as e:
        return {"error": repr(e)[:200]}
    s, after = round(time.time() - t, 2), counters(url)
    lp = ((r.get("choices") or [{}])[0].get("logprobs") or {}).get("content") or []
    return {"tokens": [x.get("token") for x in lp], "lps": [x.get("logprob") for x in lp],
            "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"), "s": s,
            "hits": after.get("prefix_cache_hits_total", 0) - before.get("prefix_cache_hits_total", 0),
            "queries": after.get("prefix_cache_queries_total", 0) - before.get("prefix_cache_queries_total", 0)}


def compare(a: dict, b: dict) -> dict | None:
    """Agreement of two greedy replies: tokens until the first difference, first-token |d logprob|, the largest
    |d logprob| over the agreed span."""
    if "error" in a or "error" in b or not a.get("lps") or not b.get("lps"):
        return None
    n = min(len(a["tokens"]), len(b["tokens"]))
    agree = next((i for i in range(n) if a["tokens"][i] != b["tokens"][i]), n)
    return {"agree": agree, "n": n, "same": agree == n and len(a["tokens"]) == len(b["tokens"]),
            "d_first": round(abs(a["lps"][0] - b["lps"][0]), 4),
            "d_span": round(max(abs(x - y) for x, y in zip(a["lps"][:agree or 1], b["lps"][:agree or 1])), 4)}


def side(rows: list, key: str) -> dict:
    c = [r[key] for r in rows if r.get(key)]
    d = [x["d_first"] for x in c]
    return {"same_tokens": f"{sum(x['same'] for x in c)}/{len(c)}",
            "first_token_dlp_mean": round(st.mean(d), 4) if d else None,
            "first_token_dlp_max": round(max(d), 4) if d else None,
            "agreed_span_dlp_max": round(max(x["d_span"] for x in c), 4) if c else None}


def pairs(a) -> None:
    """--pairs (2026-10-17, the tune probe: INT's replay reused ~1% of its prompt tokens vs FP8's 15%, while a repeat of
    the same prompt hit 99%): which cross-request hits does the server make? Per pair, one at a time under its own fresh
    salt (only A's blocks can match): A greedy for one token, then B; B's hit tokens from the counters.
      session: an earlier and a later turn of one task (records are pre-first-trim turns: B's prompt contains A's) --
               the most B can reuse is about A's prompt (A's generated token differs from the recorded reply);
      cross:   two different tasks -- they share the system prompt and the tool definitions only."""
    recs = [(n, r) for n, r in records(Path(a.requests), 0)
            if ((r.get("usage") or {}).get("prompt_tokens") or 0) <= a.max_ctx]
    by_task: dict = {}
    for n, r in recs:
        by_task.setdefault(n.split("_")[3], []).append((n, r))
    session = []
    for task, rs in sorted(by_task.items()):
        if len(rs) > 1:
            rs = sorted(rs, key=lambda x: (x[1].get("usage") or {}).get("prompt_tokens") or 0)
            session.append(("session", rs[0], rs[-1]))
    tasks = sorted(by_task)
    cross = [("cross", by_task[tasks[i]][0], by_task[tasks[i + 1]][0]) for i in range(0, min(len(tasks) - 1, 24), 2)]
    rows = []
    run = f"{time.time():.0f}"
    for i, (kind, (na, ra), (nb, rb)) in enumerate(session[:a.max] + cross[:a.max // 2]):
        salt = f"{run}-p{i}"
        ga = greedy(a.url, ra, salt)
        gb = greedy(a.url, rb, salt)
        rows.append({"kind": kind, "a": na, "b": nb, "a_prompt": ga.get("prompt_tokens"), "b_prompt": gb.get("prompt_tokens"),
                     "b_hit_tokens": gb.get("hits"), "a_hit_tokens": ga.get("hits"),
                     "error": ga.get("error") or gb.get("error")})
    summary = {}
    for kind in ("session", "cross"):
        ok = [r for r in rows if r["kind"] == kind and not r["error"] and r["a_prompt"]]
        if not ok:
            continue
        summary[kind] = {"n": len(ok),
                         "b_hit_tokens_mean": round(st.mean(r["b_hit_tokens"] for r in ok)),
                         "a_prompt_mean": round(st.mean(r["a_prompt"] for r in ok)),
                         "b_hit_over_a_prompt": round(sum(r["b_hit_tokens"] for r in ok) / sum(r["a_prompt"] for r in ok), 3),
                         "zero_hit_pairs": sum(1 for r in ok if not r["b_hit_tokens"]),
                         "a_hit_tokens_mean": round(st.mean(r["a_hit_tokens"] or 0 for r in ok))}
    summary["errors"] = sum(1 for r in rows if r["error"])
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


def cross_exact(a) -> None:
    """--cross-exact (2026-10-28, junction_pin_patch): is a reply that resumes at ANOTHER request's junction pin the
    same as one computed from scratch? Per pair under one fresh salt: A greedy (its prefill makes the pins), then B
    (warm), then B under two other fresh salts (cold, cold2). system: A and B are two tasks -- B can reuse the system
    prompt only; task: B = A's system + task message + a different user note (what a post-trim prompt keeps)."""
    recs = [(n, r) for n, r in records(Path(a.requests), 0)
            if ((r.get("usage") or {}).get("prompt_tokens") or 0) <= a.max_ctx]
    by_task: dict = {}
    for n, r in recs:   # (records_eval240 names: <run>_<task>_<call>.json)
        by_task.setdefault(n.rsplit("_", 2)[-2], []).append((n, r))
    tasks = sorted(by_task)
    firsts = [min(by_task[t], key=lambda x: (x[1].get("usage") or {}).get("prompt_tokens") or 0) for t in tasks]
    work = [("system", firsts[i], firsts[i + 1]) for i in range(0, min(len(firsts) - 1, 2 * a.max), 2)][:a.max]
    for na, ra in firsts[:a.max]:
        msgs = ra["body"].get("messages") or []
        if len(msgs) >= 2:
            rb = dict(ra, body=dict(ra["body"], messages=msgs[:2] + [
                {"role": "user", "content": "Continue: look at the training pairs once more before you write code."}]))
            work.append(("task", (na, ra), (na + "+note", rb)))
    # same task at once: A and B (A's system + task message + a note) sent TOGETHER -- both prefills reach the pin
    # positions in the same scheduler steps (two sessions of one task: one pin, created once)
    work += [("same task at once", x[1], x[2]) for x in work if x[0] == "task"][:a.max // 2]
    rows, run = [], f"{time.time():.0f}"
    for i, (kind, (na, ra), (nb, rb)) in enumerate(work):
        salt = f"{run}-x{i}"
        if kind == "same task at once":
            import threading
            box = {}
            ts = [threading.Thread(target=lambda k, r: box.__setitem__(k, greedy(a.url, r, salt)), args=(k, r))
                  for k, r in (("a", ra), ("b", rb))]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            ga, warm = box["a"], box["b"]
        else:
            ga = greedy(a.url, ra, salt)
            warm = greedy(a.url, rb, salt)
        cold = greedy(a.url, rb, salt + "-c")
        cold2 = greedy(a.url, rb, salt + "-c2")
        rows.append({"kind": kind, "a": na, "b": nb, "b_prompt": warm.get("prompt_tokens"), "b_hit_tokens": warm.get("hits"),
                     "warm_vs_cold": compare(cold, warm), "cold2_vs_cold": compare(cold, cold2),
                     "error": ga.get("error") or warm.get("error") or cold.get("error") or cold2.get("error")})
    summary = {}
    for kind in ("system", "task", "same task at once"):
        ok = [r for r in rows if r["kind"] == kind and not r["error"]]
        if ok:
            summary[kind] = {"n": len(ok), "b_hit_tokens_mean": round(st.mean(r["b_hit_tokens"] or 0 for r in ok)),
                             "b_prompt_mean": round(st.mean(r["b_prompt"] or 0 for r in ok)),
                             "warm_vs_cold": side(ok, "warm_vs_cold"), "cold2_vs_cold": side(ok, "cold2_vs_cold")}
    summary["errors"] = sum(1 for r in rows if r["error"])
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max", type=int, default=24)
    p.add_argument("--max-ctx", type=int, default=32000)
    p.add_argument("--pairs", action="store_true",
                   help="cross-request hits instead: request A then B under one fresh salt, one pair at a time")
    p.add_argument("--cross-exact", action="store_true",
                   help="junction pins: B resuming at A's system-prompt / task-message pin vs B from scratch")
    a = p.parse_args()
    if a.pairs:
        return pairs(a)
    if a.cross_exact:
        return cross_exact(a)
    recs = [(n, r) for n, r in records(Path(a.requests), 0)
            if ((r.get("usage") or {}).get("prompt_tokens") or 0) <= a.max_ctx]
    if len(recs) > a.max:
        step = len(recs) / a.max
        recs = [recs[int(i * step)] for i in range(a.max)]
    rows, warm_hq, cold_hq = [], [0.0, 0.0], [0.0, 0.0]
    run = f"{time.time():.0f}"
    for i, (name, rec) in enumerate(recs):
        # cold, then warm right after (its blocks are still cached), then cold again under a second salt
        cold = greedy(a.url, rec, f"{run}-{i}-a")
        warm = greedy(a.url, rec, f"{run}-{i}-a")
        cold2 = greedy(a.url, rec, f"{run}-{i}-b")
        row = {"name": name, "prompt_tokens": cold.get("prompt_tokens"), "cold_s": cold.get("s"),
               "warm_s": warm.get("s"), "noise": compare(cold, cold2), "cache": compare(cold, warm),
               "warm_hit": round(warm["hits"] / warm["queries"], 3) if warm.get("queries") else None,
               "cold_hit": round(cold2["hits"] / cold2["queries"], 3) if cold2.get("queries") else None}
        if row["noise"] is None or row["cache"] is None:
            row["error"] = cold.get("error") or warm.get("error") or cold2.get("error") or "no logprobs"
        for hq, x in ((warm_hq, warm), (cold_hq, cold2)):
            hq[0] += x.get("hits", 0)
            hq[1] += x.get("queries", 0)
        rows.append(row)
    ok = [r for r in rows if "error" not in r]
    summary = {"n": len(rows), "errors": len(rows) - len(ok), **side(ok, "cache"),
               **{f"noise_{k}": v for k, v in side(ok, "noise").items()},
               "warm_hit_share": round(warm_hq[0] / warm_hq[1], 3) if warm_hq[1] else None,
               "cold_hit_share": round(cold_hq[0] / cold_hq[1], 3) if cold_hq[1] else None,
               "cold_s": round(sum(r.get("cold_s") or 0 for r in ok), 1),
               "warm_s": round(sum(r.get("warm_s") or 0 for r in ok), 1)}
    json.dump({"summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
