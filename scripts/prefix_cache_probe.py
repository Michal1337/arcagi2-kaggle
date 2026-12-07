"""Prefix-cache exactness probe (user 2026-10-25: "are you sure this works correctly? it gave good speedup on kaggle"
-> "do that h100s are free"): does a prefix-cache hit give the same next-token distributions as recomputing?

--prefix-match-unit 128 (Kaggle v17 / v22) hashes prefixes every 128 tokens instead of every 2,304 (the hybrid model's
KV block), so hits land inside a block: the cached tail block is copied (copy-on-write) and the GDN state comes from a
checkpoint the scheduler wrote at the prompt's last 128-token boundary. This probe runs every recorded request three
times on the same server (served with VLLM_SERVER_DEV_MODE=1 for /reset_prefix_cache and
--enable-prompt-tokens-details for the cached-token count):
  cold   reset the prefix cache, send the request: greedy, max_tokens K, top-20 log-probabilities, token ids
  warm   send it again: a prefix-cache hit (usage.prompt_tokens_details.cached_tokens), only the rest recomputed
  cold2  reset, send again: the run-to-run floor (batch / kernel nondeterminism with nothing cached)
warm and cold2 are each compared with cold over the generated positions up to and including the first greedy
divergence (before it both continue the same prefix): per position KL(cold || x) on cold's top 20 (a token missing
from x's top 20 gets x's 20th log-probability), |delta| of cold's chosen token's log-probability, the first-divergence
index. Records are split by the warm hit: none, block-aligned (cached % 2304 == 0) and inside a block (the partial
path). A correct cache gives warm ~ cold2. Numbers only (token ids and log-probabilities), never text.

    python scripts/prefix_cache_probe.py --base-urls URL[,URL] --out DIR [--records DIR] [--n 240] [--k 64]
(fn_session_eden.sbatch BENCH=prefix_cache_probe.py; records = scripts/probe_records.py output)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import threading
import time
import urllib.request
from pathlib import Path

DROP = ("stream", "stream_options", "n", "logprobs", "top_logprobs", "max_completion_tokens", "prompt_logprobs")
BLOCK = 2304
TOP = 20


def post_json(url: str, body: dict | None = None, timeout: float = 3600) -> dict:
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get_json(url: str, timeout: float = 60) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def records(folder: Path, limit: int) -> list[tuple[str, dict]]:
    """Usable recorded requests, spread evenly over the prompt lengths (= kv_probe.records)."""
    out = []
    for f in sorted(folder.glob("*.json")):
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            continue
        if rec.get("status") != 200 or not isinstance(rec.get("body"), dict):
            continue
        out.append((f.name, rec))
    out.sort(key=lambda x: (x[1].get("usage") or {}).get("prompt_tokens") or 0)
    if limit and len(out) > limit:
        step = len(out) / limit
        out = [out[int(i * step)] for i in range(limit)]
    return out


def request_body(rec: dict, model: str, k: int) -> dict:
    body = {key: v for key, v in rec["body"].items() if key not in DROP}
    body.update(model=model, temperature=0.0, top_p=1.0, max_tokens=k, logprobs=True, top_logprobs=TOP,
                return_tokens_as_token_ids=True)
    return body


def tid(tok: str) -> int:
    return int(tok.split(":", 1)[1]) if tok.startswith("token_id:") else -1


def parse(reply: dict) -> dict:
    """{gen: [ids], top: [[[id, lp], ...] per position], prompt, cached} from a chat completion reply."""
    ch = (reply.get("choices") or [{}])[0]
    content = ((ch.get("logprobs") or {}).get("content")) or []
    gen = [tid(e["token"]) for e in content]
    top = [[[tid(t["token"]), float(t["logprob"])] for t in (e.get("top_logprobs") or [])] for e in content]
    usage = reply.get("usage") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return {"gen": gen, "top": top, "prompt": usage.get("prompt_tokens"), "cached": cached,
            "finish": ch.get("finish_reason")}


def reset(base: str) -> bool:
    for _ in range(60):
        try:
            if post_json(f"{base}/reset_prefix_cache").get("success"):
                return True
        except OSError:
            pass
        time.sleep(1)
    return False


def compare(ref: dict, x: dict) -> dict:
    """KL / chosen-token |delta| per position up to and including the first divergence of the greedy tokens."""
    n = min(len(ref["gen"]), len(x["gen"]), len(ref["top"]), len(x["top"]))
    div = next((i for i in range(n) if ref["gen"][i] != x["gen"][i]), None)
    last = n if div is None else div + 1
    kls, dlp = [], []
    for i in range(last):
        r = {a: b for a, b in ref["top"][i]}
        q = {a: b for a, b in x["top"][i]}
        if not r or not q:
            break
        qmin = min(q.values())
        kls.append(sum(math.exp(lr) * (lr - q.get(t, qmin)) for t, lr in r.items()))
        dlp.append(abs(r.get(ref["gen"][i], 0.0) - q.get(ref["gen"][i], qmin)))
    return {"positions": len(kls), "div": div, "kl": kls, "dlp": dlp}


def worker(base: str, model: str, items: list, k: int, out_f, lock, done: list) -> None:
    for name, rec in items:
        body = request_body(rec, model, k)
        row = {"record": name}
        try:
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            t0 = time.time(); row["cold"] = parse(post_json(f"{base}/v1/chat/completions", body)); row["t_cold"] = time.time() - t0
            t0 = time.time(); row["warm"] = parse(post_json(f"{base}/v1/chat/completions", body)); row["t_warm"] = time.time() - t0
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            t0 = time.time(); row["cold2"] = parse(post_json(f"{base}/v1/chat/completions", body)); row["t_cold2"] = time.time() - t0
            row["warm_vs_cold"] = compare(row["cold"], row["warm"])
            row["cold2_vs_cold"] = compare(row["cold"], row["cold2"])
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        with lock:
            out_f.write(json.dumps(row) + "\n"); out_f.flush()
            done.append(row)
            if len(done) % 20 == 0:
                print(f"[prefix probe] {len(done)} records done", flush=True)


def kind(row: dict) -> str:
    c = (row.get("warm") or {}).get("cached") or 0
    return "no hit" if c == 0 else ("block-aligned" if c % BLOCK == 0 else "inside a block")


def summarize(rows: list) -> dict:
    ok = [r for r in rows if "error" not in r]
    groups = {"all": ok}
    for r in ok:
        groups.setdefault(kind(r), []).append(r)
    summ = {"records": len(rows), "errors": len(rows) - len(ok), "groups": {}}
    for g, rs in groups.items():
        e = {"records": len(rs)}
        for v in ("warm_vs_cold", "cold2_vs_cold"):
            kl = [x for r in rs for x in r[v]["kl"]]
            dl = [x for r in rs for x in r[v]["dlp"]]
            first = [r[v]["kl"][0] for r in rs if r[v]["kl"]]
            e[v] = {
                "positions": len(kl),
                "kl_mean": st.mean(kl) if kl else None,
                "kl_max": max(kl) if kl else None,
                "kl_first_token_mean": st.mean(first) if first else None,
                "dlp_mean": st.mean(dl) if dl else None,
                "records_diverged": sum(r[v]["div"] is not None for r in rs),
                "records_first_token_differs": sum(r[v]["div"] == 0 for r in rs),
                "identical_records": sum(r[v]["div"] is None and all(x == 0 for x in r[v]["kl"]) for r in rs),
            }
        ca = [(r.get("warm") or {}).get("cached") or 0 for r in rs]
        pr = [(r.get("warm") or {}).get("prompt") or 0 for r in rs]
        e["warm_cached_mean"] = st.mean(ca) if ca else None
        e["warm_uncached_mean"] = st.mean(p - c for p, c in zip(pr, ca)) if ca else None
        e["prompt_mean"] = st.mean(pr) if pr else None
        summ["groups"][g] = e
    return summ


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-urls", required=True, help="comma-separated .../v1 URLs (fn_session_eden BENCH)")
    p.add_argument("--out", required=True)
    p.add_argument("--records", default="/path/to/work/arcagi/results/serving_probe/records_eval240")
    p.add_argument("--n", type=int, default=240)
    p.add_argument("--k", type=int, default=64)
    a = p.parse_args()
    bases = [u.rstrip("/").removesuffix("/v1") for u in a.base_urls.split(",") if u]
    model = get_json(f"{bases[0]}/v1/models")["data"][0]["id"]
    recs = records(Path(a.records), a.n)
    print(f"[prefix probe] {len(recs)} records, {len(bases)} server(s), k={a.k}, model={model}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done, lock = [], threading.Lock()
    with open(out / "prefix_probe.jsonl", "w") as f:
        th = [threading.Thread(target=worker, args=(b, model, recs[i::len(bases)], a.k, f, lock, done))
              for i, b in enumerate(bases)]
        for t in th:
            t.start()
        for t in th:
            t.join()
    summ = summarize(done)
    (out / "prefix_probe_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"[prefix probe] records {summ['records']} errors {summ['errors']}")
    for g, e in summ["groups"].items():
        print(f"[prefix probe] {g}: records {e['records']} prompt {e['prompt_mean']} warm cached {e['warm_cached_mean']} "
              f"uncached {e['warm_uncached_mean']}")
        for v in ("warm_vs_cold", "cold2_vs_cold"):
            s = e[v]
            print(f"[prefix probe]   {v}: positions {s['positions']} KL mean {s['kl_mean']} max {s['kl_max']} "
                  f"first-token KL {s['kl_first_token_mean']} |dlp| {s['dlp_mean']} diverged {s['records_diverged']} "
                  f"first-token differs {s['records_first_token_differs']} identical {s['identical_records']}")
    return 0 if summ["errors"] < summ["records"] else 1


if __name__ == "__main__":
    sys.exit(main())
