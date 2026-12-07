"""Decode-checkpoint probe (user 2026-10-26: "maybe the recoverssm doesnt work with our batch, check it" -> "do the
probe"): is a prefix-cache hit on a GDN checkpoint WRITTEN DURING DECODE exact?

In align mode the GDN state is checkpointed at every 2,304-token block boundary. During prompt prefill the stock
chunked path writes it (scripts/prefix_cache_probe.py tested those hits: exact); during decode with MTP the
checkpoint is written by RecoverSSM's commit (VLLM_ARC3_GDN_RECOVERSSM=1: replays the accepted window up to the
boundary) or, without it, by the stock per-draft states + align postprocess. A session's next turn re-sends the
previous reply, so its prefix hit can end on such a decode-written checkpoint. Per recorded request, on ONE server
(VLLM_SERVER_DEV_MODE=1 for /reset_prefix_cache, --enable-prompt-tokens-details for the cached count):
  gen    reset, P = the request tokenized (/tokenize, chat template + tools), /v1/completions on P: N greedy tokens G
         with ignore_eos (so P + G crosses at least one block boundary during decode)
  warm   /v1/completions on P + G: greedy, K tokens, top-20 log-probabilities -- a hit through the decoded region
  cold   reset, the same request: the reference
  cold2  reset, again: the run-to-run floor
warm and cold2 are compared with cold (prefix_cache_probe.compare: KL(cold || x) per position up to and including the
first greedy divergence). Records split by whether the warm hit reaches into the decoded tokens (cached > len(P): the
state came from a decode-written checkpoint). Run once with RecoverSSM on and once off: a correct commit gives
warm ~ cold2 in both. Numbers only (token ids, log-probabilities), never text.

DRIFT (2026-10-26: v2 found the hits never reach decode-written checkpoints -- they stop at the prompt's tail entry --
so the cross-turn path is unused and RecoverSSM's risk is WITHIN a reply): for records with len(P) <= --drift-max-prompt
the gen step also returns the top-20 log-probabilities at every decoded token (the decode path: MTP verify + the
RecoverSSM commit keep the GDN state), and after a reset P + G is re-scored by one prefill with prompt_logprobs=20 (the
chunked prefill path, no RecoverSSM). Per decoded position j: KL(prefill || decode) on the prefill's top 20 and whether
the prefill's argmax differs from G[j], bucketed by j (0-511 / 512-2303 / 2304-4607 / 4608+). A state error in the
commit grows along the reply; the RecoverSSM-off server is the floor (prefill vs stock decode).

BOUNDARY (--boundary, 2026-10-28; user "yes" to checking vLLM PR #58863's RecoverSSM boundary-column bug): hits ON the
GDN checkpoint decode writes at a 2,304 block boundary b. The runtime keeps that block only when a decode step ended
exactly on b (otherwise it is freed before it is hashed), so a later prompt that shares P + G only up to just past b
can resume there and nowhere later. Per record: P -> G as above, then per boundary b the decode crossed (ascending, so
no warm prompt reaches a later boundary) warm = (P + G)[:b + --margin]; then per boundary cold / cold2 after a reset.
A warm hit of exactly b tokens = the decode-written checkpoint; other hit lengths fell back elsewhere. One row per b.
(#58863's bad column is in the KDA postprocess kernel; the GDN path writes its boundary state in its own commit.)

    python scripts/decode_ckpt_probe.py --base-urls URL[,URL] --out DIR [--records DIR] [--n 48] [--gen 2600] [--k 48]
        [--boundary [--margin 192]]
(fn_session_eden.sbatch BENCH=decode_ckpt_probe.py)
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix_cache_probe import compare, get_json, post_json, records, reset, tid  # noqa: E402

DROP = ("stream", "stream_options", "n", "logprobs", "top_logprobs", "max_completion_tokens", "prompt_logprobs",
        "max_tokens", "temperature", "top_p", "top_k", "min_p")
TOP = 20
BLOCK = 2304
MARGIN = 192    # (--boundary) the warm prompt ends this far past b: past the MTP drop's extra 128 unit (drop on)


def tokenize(base: str, rec: dict, model: str) -> list[int]:
    body = {k: v for k, v in rec["body"].items() if k not in DROP}
    req = {"model": model, "messages": body["messages"], "add_generation_prompt": True}
    if body.get("chat_template_kwargs"):
        req["chat_template_kwargs"] = body["chat_template_kwargs"]
    if body.get("tools"):
        req["tools"] = body["tools"]
    try:
        return post_json(f"{base}/tokenize", req)["tokens"]
    except OSError:
        req.pop("tools", None)                       # (a /tokenize without tool support: the prompt minus the tools)
        return post_json(f"{base}/tokenize", req)["tokens"]


def parse_completion(reply: dict) -> dict:
    """{gen, top, prompt, cached} from a /v1/completions reply (logprobs=N, return_tokens_as_token_ids)."""
    ch = (reply.get("choices") or [{}])[0]
    lp = ch.get("logprobs") or {}
    gen = [tid(t) for t in lp.get("tokens") or []]
    top = []
    for d in lp.get("top_logprobs") or []:
        top.append(sorted(([tid(t), float(v)] for t, v in (d or {}).items()), key=lambda x: -x[1]))
    usage = reply.get("usage") or {}
    return {"gen": gen, "top": top, "prompt": usage.get("prompt_tokens"),
            "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "finish": ch.get("finish_reason")}


def completion(base: str, model: str, prompt: list[int], max_tokens: int, top: int, ignore_eos: bool = False) -> dict:
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
            "logprobs": top, "return_tokens_as_token_ids": True}
    if ignore_eos:
        body["ignore_eos"] = True
    return parse_completion(post_json(f"{base}/v1/completions", body))


DRIFT_BUCKETS = ((0, 512), (512, 2304), (2304, 4608), (4608, 10 ** 9))


def prompt_tops(reply: dict, start: int) -> list[dict]:
    """The prompt_logprobs entries from position `start` on, each {token id: log-probability}."""
    entries = ((reply.get("choices") or [{}])[0].get("prompt_logprobs")) or []
    out = []
    for e in entries[start:]:
        d = {}
        for k, v in (e or {}).items():
            d[int(k)] = float(v["logprob"] if isinstance(v, dict) else v)
        out.append(d)
    return out


def drift(ref_tops: list[dict], gen: dict) -> dict:
    """Per decoded position j: KL(prefill || decode) on the prefill's top 20 (decode's 20th log-probability for a
    missing token) and the prefill-argmax flips, bucketed by j."""
    import math
    rows = {f"{a}-{b}": [] for a, b in DRIFT_BUCKETS}
    flips = {f"{a}-{b}": 0 for a, b in DRIFT_BUCKETS}
    n = min(len(ref_tops), len(gen["top"]), len(gen["gen"]))
    for j in range(n):
        r, q = ref_tops[j], {a: b for a, b in gen["top"][j]}
        if not r or not q:
            continue
        qmin = min(q.values())
        kl = sum(math.exp(lr) * (lr - q.get(t, qmin)) for t, lr in r.items())
        key = next(f"{a}-{b}" for a, b in DRIFT_BUCKETS if a <= j < b)
        rows[key].append(kl)
        flips[key] += max(r, key=r.get) != gen["gen"][j]
    return {"positions": {k: len(v) for k, v in rows.items()},
            "kl_sum": {k: sum(v) for k, v in rows.items()},
            "kl_max": {k: (max(v) if v else 0.0) for k, v in rows.items()},
            "flips": flips}


def worker(base, model, items, gen_n, k, max_len, out_f, lock, done, drift_max_prompt=0):
    for name, rec in items:
        row = {"record": name}
        try:
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            p = tokenize(base, rec, model)
            row["prompt_len"] = len(p)
            if len(p) + gen_n + k + 64 > max_len:
                raise RuntimeError("too long for max_model_len")
            do_drift = 0 < len(p) <= drift_max_prompt
            t0 = time.time()
            g = completion(base, model, p, gen_n, TOP if do_drift else 1, ignore_eos=True)
            row["t_gen"] = time.time() - t0
            row["gen_len"] = len(g["gen"])
            pg = p + g["gen"]
            if do_drift:
                if not reset(base):
                    raise RuntimeError("reset_prefix_cache failed")
                body = {"model": model, "prompt": pg, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": TOP}
                t0 = time.time()
                row["drift"] = drift(prompt_tops(post_json(f"{base}/v1/completions", body), len(p)), g)
                row["t_drift"] = time.time() - t0
            row["blocks_crossed_in_decode"] = len(pg) // BLOCK - len(p) // BLOCK
            t0 = time.time(); row["warm"] = completion(base, model, pg, k, TOP); row["t_warm"] = time.time() - t0
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            t0 = time.time(); row["cold"] = completion(base, model, pg, k, TOP); row["t_cold"] = time.time() - t0
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            row["cold2"] = completion(base, model, pg, k, TOP)
            row["warm_vs_cold"] = compare(row["cold"], row["warm"])
            row["cold2_vs_cold"] = compare(row["cold"], row["cold2"])
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        with lock:
            out_f.write(json.dumps(row) + "\n"); out_f.flush()
            done.append(row)
            print(f"[decode ckpt probe] {len(done)} records done", flush=True)


def boundaries(prompt_len: int, total_len: int, margin: int = MARGIN) -> list[int]:
    """The block boundaries b the decode crossed (prompt_len < b) whose warm prompt b + margin fits in P + G."""
    return [k * BLOCK for k in range(prompt_len // BLOCK + 1, (total_len - margin) // BLOCK + 1)]


def boundary_worker(base, model, items, gen_n, k, max_len, out_f, lock, done, margin=MARGIN):
    for name, rec in items:
        head = {"record": name}
        try:
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            p = tokenize(base, rec, model)
            head["prompt_len"] = len(p)
            if len(p) + gen_n + k + 64 > max_len:
                raise RuntimeError("too long for max_model_len")
            pg = p + completion(base, model, p, gen_n, 1, ignore_eos=True)["gen"]
            bs = boundaries(len(p), len(pg), margin)
            head.update(gen_len=len(pg) - len(p), blocks_crossed_in_decode=len(bs))
            rows = [dict(head, boundary=b, warm=completion(base, model, pg[:b + margin], k, TOP)) for b in bs]
            for r in rows:
                q = pg[:r["boundary"] + margin]
                for key in ("cold", "cold2"):
                    if not reset(base):
                        raise RuntimeError("reset_prefix_cache failed")
                    r[key] = completion(base, model, q, k, TOP)
                r["warm_vs_cold"] = compare(r["cold"], r["warm"])
                r["cold2_vs_cold"] = compare(r["cold"], r["cold2"])
            rows = rows or [dict(head, error="RuntimeError: no block boundary crossed in decode")]
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            rows = [dict(head, error=f"{type(e).__name__}: {str(e)[:200]}")]
        with lock:
            for r in rows:
                out_f.write(json.dumps(r) + "\n")
            out_f.flush()
            done.extend(rows)
            print(f"[decode ckpt probe] {len(done)} rows done", flush=True)


UNIT = 128


def tails_worker(base, model, items, gen_n, k, max_len, out_f, lock, done, offsets=(1, 2, 3)):
    """--tails (2026-10-29): reply-tail resumes at decode_tail_patch's two edge cases.
    T2 -- per offset j: P -> exactly N = T - len(P) + j greedy tokens G, T = the first multiple of 128 at or above
       len(P) + gen, so the request's LAST decode steps reach T. A pipeline-parallel non-last stage writes that state
       one step late, which never happens once the request is freed; a registration at the free then points at a
       state stage 1 never wrote. warm = P + G vs cold / cold2, and where warm resumed (cached: T or the tail before).
    T1 -- once per record, after a fresh gen: P + G with one token of G changed halfway (a re-tokenized reply). With
       the prompt-tail entry kept the resume lands at the prompt tail (len(P) // 128 * 128); lower = it was dropped."""
    for name, rec in items:
        head = {"record": name}
        rows = []
        try:
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            p = tokenize(base, rec, model)
            head["prompt_len"] = len(p)
            t = -(-(len(p) + gen_n) // UNIT) * UNIT
            if t + max(offsets) + k + 64 > max_len:
                raise RuntimeError("too long for max_model_len")
            for j in offsets:
                if not reset(base):
                    raise RuntimeError("reset_prefix_cache failed")
                g = completion(base, model, p, t - len(p) + j, 1, ignore_eos=True)["gen"]
                pg = p + g
                r = dict(head, mode="tail", offset=j, target=t, gen_len=len(g),
                         blocks_crossed_in_decode=len(pg) // BLOCK - len(p) // BLOCK,
                         warm=completion(base, model, pg, k, TOP))
                for key in ("cold", "cold2"):
                    if not reset(base):
                        raise RuntimeError("reset_prefix_cache failed")
                    r[key] = completion(base, model, pg, k, TOP)
                r["warm_vs_cold"] = compare(r["cold"], r["warm"])
                r["cold2_vs_cold"] = compare(r["cold"], r["cold2"])
                rows.append(r)
            if not reset(base):
                raise RuntimeError("reset_prefix_cache failed")
            g = completion(base, model, p, gen_n, 1, ignore_eos=True)["gen"]
            d = len(g) // 2
            w = completion(base, model, p + g[:d] + [(g[d] + 1) % 150000] + g[d + 1:], 1, 1)
            rows.append(dict(head, mode="drift", gen_len=len(g), drift_at=len(p) + d,
                             prompt_tail=len(p) // UNIT * UNIT, warm={"cached": w["cached"], "prompt": w["prompt"]}))
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            rows.append(dict(head, error=f"{type(e).__name__}: {str(e)[:200]}"))
        with lock:
            for r in rows:
                out_f.write(json.dumps(r) + "\n")
            out_f.flush()
            done.extend(rows)
            print(f"[decode ckpt probe] {len(done)} rows done", flush=True)


def summarize_tails(rows: list) -> dict:
    """--tails: the T2 rows grouped by where warm resumed (the last-step tail T / the tail before / other), each with
    warm-vs-cold and the cold2 floor; the T1 rows: resumes at the prompt tail vs below it."""
    ok = [r for r in rows if "error" not in r]
    summ = {"records": len({r["record"] for r in rows}), "errors": len(rows) - len(ok), "groups": {}}
    groups = {}
    for r in (x for x in ok if x["mode"] == "tail"):
        c = r["warm"]["cached"] or 0
        g = ("hit at the last-step tail T" if c == r["target"] else
             "hit at the tail before T" if c == r["target"] - UNIT else "hit elsewhere")
        groups.setdefault(g, []).append(r)
        groups.setdefault("all tail rows", []).append(r)
    for g, rs in groups.items():
        e = {"records": len(rs)}
        for v in ("warm_vs_cold", "cold2_vs_cold"):
            kl = [x for r in rs for x in r[v]["kl"]]
            e[v] = {"kl_mean": st.mean(kl) if kl else None, "kl_max": max(kl) if kl else None,
                    "records_first_token_differs": sum(r[v]["div"] == 0 for r in rs)}
        summ["groups"][g] = e
    dr = [r for r in ok if r["mode"] == "drift"]
    if dr:
        at = sum((r["warm"]["cached"] or 0) >= r["prompt_tail"] for r in dr)
        summ["drift"] = {"records": len(dr), "resumed_at_or_past_prompt_tail": at, "resumed_below": len(dr) - at,
                         "mean_tokens_below_prompt_tail": st.mean(max(0, r["prompt_tail"] - (r["warm"]["cached"] or 0))
                                                                  for r in dr)}
    return summ


def kind(row: dict) -> str:
    c = (row.get("warm") or {}).get("cached") or 0
    if "boundary" in row:
        b = row["boundary"]
        if c == b:
            return "hit on the decode-written block checkpoint"
        if c > b:
            return "hit past the boundary"
        return "hit on an earlier decode checkpoint" if c > row.get("prompt_len", 0) else "hit within the prompt / none"
    if c == 0:
        return "no hit"
    return "hit into the decoded tokens" if c > row.get("prompt_len", 0) else "hit within the prompt"


def summarize(rows: list) -> dict:
    ok = [r for r in rows if "error" not in r]
    groups = {"all": ok}
    for r in ok:
        groups.setdefault(kind(r), []).append(r)
    summ = {"records": len(rows), "errors": len(rows) - len(ok), "groups": {}}
    for g, rs in groups.items():
        e = {"records": len(rs),
             "prompt_mean": st.mean(r["prompt_len"] for r in rs) if rs else None,
             "warm_cached_mean": st.mean((r["warm"]["cached"] or 0) for r in rs) if rs else None,
             "blocks_crossed_mean": st.mean(r["blocks_crossed_in_decode"] for r in rs) if rs else None}
        for v in ("warm_vs_cold", "cold2_vs_cold"):
            kl = [x for r in rs for x in r[v]["kl"]]
            first = [r[v]["kl"][0] for r in rs if r[v]["kl"]]
            e[v] = {"positions": len(kl), "kl_mean": st.mean(kl) if kl else None,
                    "kl_median": st.median(kl) if kl else None, "kl_max": max(kl) if kl else None,
                    "kl_first_token_mean": st.mean(first) if first else None,
                    "records_first_token_differs": sum(r[v]["div"] == 0 for r in rs),
                    "records_same_tokens": sum(r[v]["div"] is None for r in rs)}
        summ["groups"][g] = e
    dr = [r["drift"] for r in ok if "drift" in r]
    if dr:
        keys = list(dr[0]["positions"])
        pos = {k: sum(d["positions"][k] for d in dr) for k in keys}
        summ["drift"] = {"records": len(dr),
                         "positions": pos,
                         "kl_mean": {k: (sum(d["kl_sum"][k] for d in dr) / pos[k] if pos[k] else None) for k in keys},
                         "kl_max": {k: max(d["kl_max"][k] for d in dr) for k in keys},
                         "flip_rate": {k: (sum(d["flips"][k] for d in dr) / pos[k] if pos[k] else None) for k in keys}}
    return summ


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base-urls", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--records", default="/path/to/work/arcagi/results/serving_probe/records_eval240")
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--gen", type=int, default=2600)
    p.add_argument("--k", type=int, default=48)
    p.add_argument("--drift-max-prompt", type=int, default=15000, help="drift check for prompts up to this length (0 = off)")
    p.add_argument("--boundary", action="store_true", help="hits on the decode-written block-boundary checkpoints")
    p.add_argument("--margin", type=int, default=MARGIN)
    p.add_argument("--tails", action="store_true", help="reply-tail edge cases: last-step targets (T2), drift (T1)")
    a = p.parse_args()
    bases = [u.rstrip("/").removesuffix("/v1") for u in a.base_urls.split(",") if u]
    info = get_json(f"{bases[0]}/v1/models")["data"][0]
    model, max_len = info["id"], int(info.get("max_model_len") or 131072)
    recs = records(Path(a.records), a.n)
    print(f"[decode ckpt probe] {len(recs)} records, {len(bases)} server(s), gen={a.gen} k={a.k} max_len={max_len}"
          f"{f' boundary mode, margin {a.margin}' if a.boundary else ' tails mode' if a.tails else ''}", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    done, lock = [], threading.Lock()
    with open(out / "decode_ckpt_probe.jsonl", "w") as f:
        target = tails_worker if a.tails else boundary_worker if a.boundary else worker
        extra = () if a.tails else (a.margin if a.boundary else a.drift_max_prompt,)
        th = [threading.Thread(target=target, args=(b, model, recs[i::len(bases)], a.gen, a.k, max_len, f, lock, done,
                                                    *extra))
              for i, b in enumerate(bases)]
        for t in th:
            t.start()
        for t in th:
            t.join()
    summ = summarize_tails(done) if a.tails else summarize(done)
    (out / "decode_ckpt_probe_summary.json").write_text(json.dumps(summ, indent=1))
    if a.tails:   # (--tails: its own summary lines)
        print(f"[decode ckpt probe] tails: records {summ['records']} errors {summ['errors']}")
        for e in [r["error"] for r in done if "error" in r][:3]:
            print(f"[decode ckpt probe] error: {e}")
        for g, e in summ["groups"].items():
            w, c = e["warm_vs_cold"], e["cold2_vs_cold"]
            print(f"[decode ckpt probe] {g}: {e['records']} rows | warm vs cold KL mean {w['kl_mean']} max {w['kl_max']} "
                  f"first token differs {w['records_first_token_differs']} | cold2 floor KL mean {c['kl_mean']} first "
                  f"token differs {c['records_first_token_differs']}")
        if "drift" in summ:
            print(f"[decode ckpt probe] drift (T1): {json.dumps(summ['drift'])}")
        return 0
    print(f"[decode ckpt probe] records {summ['records']} errors {summ['errors']}")
    errs = [r["error"] for r in done if "error" in r][:3]
    for e in errs:
        print(f"[decode ckpt probe] error: {e}")
    for g, e in summ["groups"].items():
        print(f"[decode ckpt probe] {g}: records {e['records']} prompt {e['prompt_mean']} warm cached "
              f"{e['warm_cached_mean']} blocks crossed in decode {e['blocks_crossed_mean']}")
        for v in ("warm_vs_cold", "cold2_vs_cold"):
            s = e[v]
            print(f"[decode ckpt probe]   {v}: positions {s['positions']} KL mean {s['kl_mean']} median "
                  f"{s['kl_median']} max {s['kl_max']} first-token KL {s['kl_first_token_mean']} first-token differs "
                  f"{s['records_first_token_differs']} same tokens {s['records_same_tokens']}")
    if "drift" in summ:
        d = summ["drift"]
        print(f"[decode ckpt probe] drift (prefill vs decode, by decoded position): records {d['records']}")
        for key in d["positions"]:
            print(f"[decode ckpt probe]   {key}: positions {d['positions'][key]} KL mean {d['kl_mean'][key]} "
                  f"max {d['kl_max'][key]} argmax flip rate {d['flip_rate'][key]}")
    return 0 if summ["errors"] < summ["records"] else 1


if __name__ == "__main__":
    sys.exit(main())
