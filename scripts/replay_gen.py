"""Generation replay for serving A/Bs that should not change what the model writes but how fast (MTP draft
vocabulary, INT KV cache speed, more sessions): the recorded requests of scripts/probe_records.py are sent again
for generation with the harness's sampling (thinking, temperature 0.6, top-p 0.95, top-k 20), max_tokens each, at
a fixed concurrency; every arm gets the same requests in the same order. Reports completion tokens / wall time; the
MTP acceptance is read from the server's log by the launcher (scripts/eden/serving_probe_eden.sbatch).

    python scripts/replay_gen.py --url http://127.0.0.1:PORT --requests DIR --out X.replay.json \\
        [--concurrency 16] [--max-tokens 2048] [--repeat 1]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kv_probe import post_json  # noqa: E402  (stdlib POST; Eden's harness venv has no `requests`)


def body_of(rec: dict, max_tokens: int, seed: int) -> dict:
    b = {k: v for k, v in rec["body"].items() if k not in ("stream", "stream_options", "n")}
    b.update(max_tokens=max_tokens, temperature=0.6, top_p=0.95, top_k=20, seed=seed)
    return b


def one(url: str, name: str, body: dict) -> dict:
    t0 = time.time()
    try:
        u = post_json(f"{url}/v1/chat/completions", body).get("usage") or {}
        return {"file": name, "ok": True, "completion_tokens": u.get("completion_tokens", 0),
                "prompt_tokens": u.get("prompt_tokens", 0), "seconds": round(time.time() - t0, 2)}
    except (OSError, ValueError) as e:
        return {"file": name, "ok": False, "error": str(e)[:200], "seconds": round(time.time() - t0, 2)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--requests", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    recs = sorted(Path(a.requests).glob("*.json"))
    jobs = [(f.name, body_of(json.loads(f.read_text()), a.max_tokens, seed=k * 1000 + i))
            for k in range(a.repeat) for i, f in enumerate(recs)]
    t0 = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(lambda j: one(a.url, *j), jobs))
    wall = time.time() - t0
    ok = [r for r in res if r["ok"]]
    toks = sum(r["completion_tokens"] for r in ok)
    out = {"requests": len(jobs), "ok": len(ok), "wall_s": round(wall, 1), "completion_tokens": toks,
           "gen_tok_s": round(toks / max(1e-9, wall), 1), "concurrency": a.concurrency, "max_tokens": a.max_tokens,
           "median_request_s": st.median(r["seconds"] for r in ok) if ok else None, "results": res}
    Path(a.out).write_text(json.dumps(out))
    print(f"{len(ok)}/{len(jobs)} ok, {toks} completion tokens in {wall:.0f} s = {out['gen_tok_s']} tok/s "
          f"(concurrency {a.concurrency}, max_tokens {a.max_tokens})", flush=True)


if __name__ == "__main__":
    sys.exit(main())
