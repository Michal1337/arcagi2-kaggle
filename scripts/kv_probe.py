"""Teacher-forced quality probe for serving changes that alter the model's outputs (the KV cache in
NVFP4, an FP8 LM head): the recorded conversations of a real run (scripts/record_proxy.py, which keeps
each request and the model's reply) are sent back to a server with prompt_logprobs, and the score is the
log-probability of the recorded tokens - the reply (the last assistant turn) and every assistant turn
in the context. The same requests against two servers give a paired per-token difference: how much
less likely the changed server finds what the reference model wrote, at real context lengths (a KV
error shows up as the context grows). Much more sensitive than game scores (run SD ~5 points).

    python scripts/kv_probe.py run --url http://127.0.0.1:PORT --requests DIR --out X.probe.jsonl [--max 60]
    python scripts/kv_probe.py compare A.probe.jsonl B.probe.jsonl   (B - A, per token)

Serve the probe without MTP and without prefix caching (prompt_logprobs needs every position's
logits; MTP does not change the target model's distribution).

OUR COPY (arcagi3 sub/speed b454f14, 2026-10-15): requests come from scripts/probe_records.py (our traces, same
format); run() also keeps every assistant token's log-probability ("asst_lps"); `compare` is token-level and tolerates
-inf (an LM-head subset makes the dropped ids impossible): it reports the mean difference over the tokens finite in
both, and counts the tokens one server finds impossible. The original sum-based comparison is `compare_sums`.

WHY `kl` (2026-10-18): the recorded-token score above is BIASED. The recorded text was sampled at temperature 0.6 by
one serving config (FP8 KV, W8A8 projections), so its mean log-probability rewards an arm for resembling that sampler
and for being sharper, not for being right: the original BF16 projections scored +0.68% "worse" than our FP8 copy,
Marlin W8A16 -0.86% "better", and INT K6/V5 (+0.03%) looked better than K5/V6 (+0.09%) while it lost ~4.6 points per
eval-120 run. `run --top N` stores the top-N distribution at every assistant position (sidecar OUT.top/<file>.npz;
vLLM puts the prompt token first, then ranks 1..N), and `kl REF ARM` scores ARM against a reference that is the most
exact config (BF16 projections, BF16 KV, full head): per position KL(ref || arm) over ref's top N plus the lumped tail
(an id missing from the arm's top N gets the arm's N-th log-probability: a lower bound on the KL), the top-1
agreement, and the confident flips (ref's top-1 > 0.5, arm's top-1 another id). The contexts still come from the
recorded runs; the comparison of whole distributions with the exact model is what removes the bias.

    python scripts/kv_probe.py run ... --top 10      (+ the OUT.top/ sidecar)
    python scripts/kv_probe.py kl REF.probe.jsonl ARM.probe.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path


def post_json(url: str, body: dict, timeout: float = 3600) -> dict:
    """POST a JSON body, return the JSON reply (stdlib: Eden's harness venv has no `requests`). Raises OSError /
    ValueError on transport, HTTP or JSON errors."""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

DROP = ("stream", "stream_options", "n", "logprobs", "top_logprobs", "max_completion_tokens")


def records(folder: Path, limit: int) -> list[tuple[str, dict]]:
    """Usable recorded requests (a reply that ended normally), spread evenly over the prompt lengths."""
    out = []
    for f in sorted(folder.glob("*.json")):
        try:
            rec = json.loads(f.read_text())
        except ValueError:
            continue
        msg = rec.get("message") or {}
        if rec.get("status") != 200 or rec.get("finish_reason") not in ("tool_calls", "stop"):
            continue
        if not (msg.get("content") or msg.get("tool_calls")):
            continue
        out.append((f.name, rec))
    out.sort(key=lambda x: (x[1].get("usage") or {}).get("prompt_tokens") or 0)
    if limit and len(out) > limit:
        step = len(out) / limit
        out = [out[int(i * step)] for i in range(limit)]
    return out


def teacher_request(rec: dict, top: int = 0) -> dict:
    """The recorded request with the recorded reply appended as the last assistant turn, rendered
    without a generation prompt, asking only for the prompt's log-probabilities."""
    body = {k: v for k, v in rec["body"].items() if k not in DROP}
    msg = rec["message"]
    turn = {"role": "assistant", "content": msg.get("content") or ""}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning")
    if reasoning:
        turn["reasoning_content"] = reasoning
    if msg.get("tool_calls"):
        turn["tool_calls"] = msg["tool_calls"]
    body["messages"] = [*body["messages"], turn]
    body.update(max_tokens=1, temperature=0.0, prompt_logprobs=top, add_generation_prompt=False)
    return body


def token_logprobs(entries: list) -> tuple[list[str], list[float]]:
    """(decoded tokens, their log-probabilities) from vLLM's prompt_logprobs: per position a dict of
    token id -> {logprob, rank, decoded_token}; the prompt's own token is the only entry, or (when it
    was not the top token) the entry whose rank is not 1."""
    toks, lps = [], []
    for e in entries:
        if not e:
            toks.append("")
            lps.append(0.0)
            continue
        vals = list(e.values())
        # prompt_logprobs=0: the prompt token, plus the top-1 when it differs (the entry whose rank is not 1); with
        # prompt_logprobs=N > 0 vLLM inserts the prompt token first, then ranks 1..N
        own = vals[0] if len(vals) != 2 else next((v for v in vals if v.get("rank") != 1), vals[0])
        toks.append(own.get("decoded_token") or "")
        lps.append(float(own["logprob"]))
    return toks, lps


def top_arrays(entries: list, positions: list[int], top: int):
    """(ids [T, top] int32, lps [T, top] float32) at the given positions from prompt_logprobs=top (each position's dict:
    the prompt token first, then ranks 1..top, the prompt token once if it is among them); missing ranks -> id -1,
    log-probability -30."""
    import numpy as np

    ids = np.full((len(positions), top), -1, dtype=np.int32)
    lps = np.full((len(positions), top), -30.0, dtype=np.float32)
    for j, pos in enumerate(positions):
        for k, v in (entries[pos] or {}).items():
            r = v.get("rank")
            if r is not None and 1 <= r <= top:
                ids[j, r - 1] = int(k)
                lps[j, r - 1] = max(float(v["logprob"]), -30.0)
    return ids, lps


def assistant_spans(toks: list[str]) -> list[tuple[int, int]]:
    """[start, end) of each assistant turn's content tokens (after "<|im_start|>assistant\\n", up to
    and including its "<|im_end|>")."""
    spans, i = [], 0
    while i < len(toks):
        if toks[i] == "<|im_start|>" and i + 1 < len(toks) and toks[i + 1].strip() == "assistant":
            j = i + 2
            while j < len(toks) and toks[j] in ("\n", "Ċ"):
                j += 1
            k = j
            while k < len(toks) and toks[k] != "<|im_end|>":
                k += 1
            spans.append((j, min(len(toks), k + 1)))
            i = k
        i += 1
    return spans


def run(a) -> None:
    recs = records(Path(a.requests), a.max)
    print(f"{len(recs)} recorded requests from {a.requests}", flush=True)
    done = set()
    out = Path(a.out)
    if out.exists():  # (resume)
        done = {json.loads(line)["file"] for line in out.read_text().splitlines() if line.strip()}
    top = getattr(a, "top", 0) or 0
    side = Path(str(out) + ".top")
    if top:
        side.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fo:
        for name, rec in recs:
            if name in done:
                continue
            t0 = time.time()
            try:
                entries = post_json(f"{a.url}/v1/chat/completions", teacher_request(rec, top)).get("prompt_logprobs")
            except (OSError, ValueError) as e:
                print(f"{name}: error {e}", flush=True)
                continue
            if not entries:
                print(f"{name}: no prompt_logprobs in the reply", flush=True)
                continue
            toks, lps = token_logprobs(entries)
            spans = assistant_spans(toks)
            if not spans:
                print(f"{name}: no assistant turn found", flush=True)
                continue
            s0, s1 = spans[-1]
            reply = lps[s0:s1]
            asst = [x for a0, a1 in spans for x in lps[a0:a1]]
            if top:
                import numpy as np

                ids, tlps = top_arrays(entries, [i for a0, a1 in spans for i in range(a0, a1)], top)
                np.savez_compressed(side / (name + ".npz"), ids=ids, lps=tlps)
            row = {
                "file": name,
                "prompt_tokens": len(toks),
                "reply_tokens": len(reply),
                "reply_lp": sum(reply),
                "asst_tokens": len(asst),
                "asst_lp": sum(asst),
                "reply_lps": [round(x, 5) for x in reply],
                "asst_lps": [round(x, 4) for x in asst],   # (our copy: every assistant token, for `compare`)
                "seconds": round(time.time() - t0, 1),
            }
            fo.write(json.dumps(row) + "\n")
            fo.flush()
            print(
                f"{name}: {len(toks)} tokens, reply {len(reply)} mean lp {sum(reply) / max(1, len(reply)):.4f}, "
                f"assistant {len(asst)} mean lp {sum(asst) / max(1, len(asst)):.4f} ({row['seconds']} s)",
                flush=True,
            )


def load(p: str) -> dict:
    return {r["file"]: r for r in map(json.loads, Path(p).read_text().splitlines()) if r}


def boot(diffs: list[float], weights: list[float], n: int = 2000) -> tuple[float, float]:
    """Token-weighted mean of per-request mean differences and its bootstrap SE over requests."""
    rng = random.Random(0)
    def wmean(ix):
        w = sum(weights[i] for i in ix)
        return sum(diffs[i] * weights[i] for i in ix) / max(1e-9, w)
    full = wmean(range(len(diffs)))
    reps = [wmean([rng.randrange(len(diffs)) for _ in diffs]) for _ in range(n)]
    return full, st.pstdev(reps)


IMPOSSIBLE = -9000.0


def ok(x: float) -> bool:
    return math.isfinite(x) and x > IMPOSSIBLE


def compare(a) -> None:
    """Token level, -inf tolerant (our copy): per request, the tokens possible on both servers give the mean
    difference (B - A); tokens one server finds impossible are counted, not averaged. vLLM's OpenAI layer reports an
    impossible token's log-probability as -9999.0, not -inf (probe A 2026-10-15: ~10 such tokens of the LM-head subset
    made its mean -3.4%) -- anything at or below IMPOSSIBLE counts as impossible."""
    A, B = load(a.a), load(a.b)
    common = sorted(set(A) & set(B), key=lambda f: A[f]["prompt_tokens"])
    print(f"{len(common)} requests in both ({a.a} -> {a.b}); per token, B - A (negative = B finds the recorded text "
          "less likely)")
    for key, label in (("reply_lps", "reply"), ("asst_lps", "all assistant turns")):
        d, w, imp_b, imp_a, big, tot, base = [], [], 0, 0, 0, 0, []
        for f in common:
            x, y = A[f].get(key), B[f].get(key)
            if not x or not y or len(x) != len(y):
                continue
            pairs = [(p, q) for p, q in zip(x, y) if ok(p) and ok(q)]
            imp_b += sum(1 for p, q in zip(x, y) if ok(p) and not ok(q))
            imp_a += sum(1 for p, q in zip(x, y) if not ok(p) and ok(q))
            if not pairs:
                continue
            d.append(sum(q - p for p, q in pairs) / len(pairs))
            w.append(len(pairs))
            big += sum(abs(q - p) > 1.0 for p, q in pairs)
            tot += len(pairs)
            base += [p for p, _ in pairs]
        if not d:
            print(f"  {label}: no comparable requests")
            continue
        m, se = boot(d, w)
        print(f"  {label:20} mean lp A {sum(base) / max(1, len(base)):.4f}  diff {m:+.5f} nats/token (se {se:.5f}), "
              f"{tot} tokens in {len(d)} requests, perplexity {math.exp(-m) - 1:+.3%}; moved > 1 nat {big} "
              f"({big / max(1, tot):.3%}); impossible on B only {imp_b}, on A only {imp_a}")
    third = max(1, len(common) // 3)
    for part in (common[:third], common[third:2 * third], common[2 * third:]):
        d, w = [], []
        for f in part:
            x, y = A[f].get("asst_lps"), B[f].get("asst_lps")
            if x and y and len(x) == len(y):
                pairs = [(p, q) for p, q in zip(x, y) if ok(p) and ok(q)]
                if pairs:
                    d.append(sum(q - p for p, q in pairs) / len(pairs))
                    w.append(len(pairs))
        if d:
            m, se = boot(d, w)
            print(f"  all assistant turns, contexts {A[part[0]]['prompt_tokens']:>7}-{A[part[-1]]['prompt_tokens']:<7} "
                  f"diff {m:+.5f} (se {se:.5f}), {len(d)} requests")


def kl_request(r_ids, r_lps, a_ids, a_lps):
    """Per position ([T, N] numpy arrays, ref then arm): KL(ref || arm) over ref's top N plus the lumped tail, top-1
    agreement, confident flip (ref's top-1 > 0.5 and the arm's top-1 another id), ref's top-N mass the arm's top N
    lacks. An id missing from the arm's top N gets the arm's N-th log-probability (its upper bound)."""
    import numpy as np

    match = r_ids[:, :, None] == a_ids[:, None, :]
    found = match.any(axis=2)
    a_at = np.take_along_axis(a_lps, match.argmax(axis=2), axis=1)
    a_at = np.where(found, a_at, a_lps[:, -1:])
    r64, a64 = r_lps.astype(np.float64), a_at.astype(np.float64)
    p_r, p_a = np.exp(r64), np.exp(a64)
    tail_r = np.clip(1.0 - p_r.sum(axis=1), 1e-12, 1.0)
    tail_a = np.clip(1.0 - p_a.sum(axis=1), 1e-12, 1.0)
    kl = (p_r * (r64 - a64)).sum(axis=1) + tail_r * np.log(tail_r / tail_a)
    agree = r_ids[:, 0] == a_ids[:, 0]
    flip = (p_r[:, 0] > 0.5) & ~agree
    missing = (p_r * ~found).sum(axis=1)
    return kl, agree, flip, missing


def kl_compare(a) -> None:
    """ARM (b) against the exact reference REF (a), both from `run --top N`: per token KL(ref || arm), top-1
    agreement, confident flips, missing mass -- token-weighted means, bootstrap SE over requests; KL by context
    thirds."""
    import numpy as np

    A, B = load(a.a), load(a.b)
    sa, sb = Path(a.a + ".top"), Path(a.b + ".top")
    common = sorted((f for f in set(A) & set(B) if (sa / (f + ".npz")).exists() and (sb / (f + ".npz")).exists()),
                    key=lambda f: A[f]["prompt_tokens"])
    rows = []
    for f in common:
        x, y = np.load(sa / (f + ".npz")), np.load(sb / (f + ".npz"))
        if x["ids"].shape != y["ids"].shape:
            continue
        kl, agree, flip, miss = kl_request(x["ids"], x["lps"], y["ids"], y["lps"])
        rows.append((f, len(kl), float(kl.mean()), float(agree.mean()), float(flip.mean()), float(miss.mean())))
    if not rows:
        print(f"kl: no comparable requests ({a.a} -> {a.b})")
        return
    w = [r[1] for r in rows]
    parts = []
    for i, label in ((2, "KL(ref||arm)"), (3, "top-1 agreement"), (4, "confident flips"), (5, "missing ref mass")):
        m, se = boot([r[i] for r in rows], w)
        parts.append(f"{label} {m:.5f} (se {se:.5f})")
    print(f"vs ref: {len(rows)} requests, {sum(w)} assistant tokens: " + "; ".join(parts))
    third = max(1, len(rows) // 3)
    for part in (rows[:third], rows[third:2 * third], rows[2 * third:]):
        if part:
            m, se = boot([r[2] for r in part], [r[1] for r in part])
            print(f"  contexts {A[part[0][0]]['prompt_tokens']:>7}-{A[part[-1][0]]['prompt_tokens']:<7} KL {m:.5f} "
                  f"(se {se:.5f}), {len(part)} requests")


def compare_sums(a) -> None:
    """arcagi3's original comparison (sums per request; breaks on -inf)."""
    A, B = load(a.a), load(a.b)
    common = sorted(set(A) & set(B), key=lambda f: A[f]["prompt_tokens"])
    print(f"{len(common)} requests in both ({a.a} -> {a.b}); per token, B - A (negative = B finds the recorded text less likely)")
    for key, n_key, label in (("reply_lp", "reply_tokens", "reply"), ("asst_lp", "asst_tokens", "all assistant turns")):
        d = [(B[f][key] - A[f][key]) / max(1, A[f][n_key]) for f in common if A[f][n_key] == B[f][n_key]]
        w = [A[f][n_key] for f in common if A[f][n_key] == B[f][n_key]]
        m, se = boot(d, w)
        base = sum(A[f][key] for f in common) / max(1, sum(A[f][n_key] for f in common))
        print(f"  {label:20} mean lp A {base:.4f}  diff {m:+.5f} nats/token (se {se:.5f}), {sum(w)} tokens, "
              f"perplexity {math.exp(-m) - 1:+.2%}")
    # by context length (thirds of the requests)
    third = max(1, len(common) // 3)
    for i, part in enumerate((common[:third], common[third:2 * third], common[2 * third:])):
        if not part:
            continue
        d = [(B[f]["reply_lp"] - A[f]["reply_lp"]) / max(1, A[f]["reply_tokens"]) for f in part
             if A[f]["reply_tokens"] == B[f]["reply_tokens"]]
        w = [A[f]["reply_tokens"] for f in part if A[f]["reply_tokens"] == B[f]["reply_tokens"]]
        m, se = boot(d, w)
        lo, hi = A[part[0]]["prompt_tokens"], A[part[-1]]["prompt_tokens"]
        print(f"  reply, contexts {lo:>7}-{hi:<7} diff {m:+.5f} (se {se:.5f}), {len(d)} requests")
    # large per-token changes in the reply (a token whose probability moved by more than e or 1/e)
    big = tot = 0
    for f in common:
        x, y = A[f]["reply_lps"], B[f]["reply_lps"]
        if len(x) == len(y):
            big += sum(abs(p - q) > 1.0 for p, q in zip(x, y))
            tot += len(x)
    print(f"  reply tokens whose log-probability moved by > 1 nat: {big} of {tot} ({big / max(1, tot):.3%})")


def sampler_probs(lps, temp: float = 0.6, top_p: float = 0.95):
    """[T, N] top-N log-probabilities (rank order, missing = -30) -> the serving sampler's distribution over those N:
    temperature, then top-p (the token that crosses top_p is kept), renormalized. top_k 20 keeps all of a top 10; the
    mass beyond rank N is dropped (at T 0.6 it shrinks further)."""
    import numpy as np

    x = lps.astype(np.float64) / temp
    q = np.exp(x - x.max(axis=1, keepdims=True)) * (lps > -29.5)
    q /= q.sum(axis=1, keepdims=True)
    q = q * ((np.cumsum(q, axis=1) - q) < top_p)
    return q / q.sum(axis=1, keepdims=True)


def tv_request(a_ids, a_lps, b_ids, b_lps, temp: float = 0.6, top_p: float = 0.95):
    """Per position: total variation between the two sampler distributions = the probability that two samplers sharing
    their random draw (maximal coupling) emit different tokens there."""
    import numpy as np

    qa, qb = sampler_probs(a_lps, temp, top_p), sampler_probs(b_lps, temp, top_p)
    match = (a_ids[:, :, None] == b_ids[:, None, :]) & (a_ids[:, :, None] >= 0)
    qb_at_a = (match * qb[:, None, :]).sum(axis=2)
    b_in_a = match.any(axis=1)
    return 0.5 * (np.abs(qa - qb_at_a).sum(axis=1) + (qb * ~b_in_a).sum(axis=1))


def temp_lps(lps, temp: float = 0.6):
    """[T, N] top-N log-probabilities at T 1 -> the same N at temperature `temp`, renormalized over the N (the mass
    beyond rank N, small at T 0.6, is dropped); missing ranks stay -30."""
    import numpy as np

    ok_ = lps > -29.5
    x = np.where(ok_, lps.astype(np.float64) / temp, -np.inf)
    m = x.max(axis=1, keepdims=True)
    out = x - (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))
    return np.where(ok_, out, -30.0).astype(np.float32)


def pair_compare(a) -> None:
    """Two configs directly (neither is a reference), from `run --top N` on the same requests: per assistant token the
    sampler-level divergence (TV at temperature 0.6 / top-p 0.95: x1000 = expected tokens per 1k where the two would
    sample differently), KL both ways at T 1, top-1 agreement, confident flips (either side > 0.5 on a top-1 the other
    does not share) -- token-weighted means, bootstrap SE over requests."""
    import numpy as np

    A, B = load(a.a), load(a.b)
    sa, sb = Path(a.a + ".top"), Path(a.b + ".top")
    rows = []
    for f in sorted(set(A) & set(B)):
        if not ((sa / (f + ".npz")).exists() and (sb / (f + ".npz")).exists()):
            continue
        x, y = np.load(sa / (f + ".npz")), np.load(sb / (f + ".npz"))
        if x["ids"].shape != y["ids"].shape:
            continue
        tv = tv_request(x["ids"], x["lps"], y["ids"], y["lps"])
        kl_ab, agree, flip_a, _ = kl_request(x["ids"], x["lps"], y["ids"], y["lps"])
        kl_ba, _, flip_b, _ = kl_request(y["ids"], y["lps"], x["ids"], x["lps"])
        x06, y06 = temp_lps(x["lps"]), temp_lps(y["lps"])
        kl6_ab, _, f6_a, _ = kl_request(x["ids"], x06, y["ids"], y06)
        kl6_ba, _, f6_b, _ = kl_request(y["ids"], y06, x["ids"], x06)
        rows.append((len(tv), float(tv.mean()), float((tv > 0.1).mean()), float(kl_ab.mean()), float(kl_ba.mean()),
                     float(agree.mean()), float((flip_a | flip_b).mean()), float(kl6_ab.mean()),
                     float(kl6_ba.mean()), float((f6_a | f6_b).mean())))
    if not rows:
        print(f"pair: no comparable requests ({a.a} vs {a.b})")
        return
    w = [r[0] for r in rows]
    parts = []
    for i, label, scale in ((1, "TV@T0.6 per 1k tokens", 1000), (2, "tokens with TV>0.1", 100), (3, "KL(a||b)", 1),
                            (4, "KL(b||a)", 1), (5, "top-1 agree", 100), (6, "confident flips", 100),
                            (7, "KL@0.6(a||b)", 1), (8, "KL@0.6(b||a)", 1), (9, "confident flips@0.6", 100)):
        m, se = boot([r[i] for r in rows], w)
        unit = "%" if scale == 100 else ""
        parts.append(f"{label} {m * scale:.4g}{unit} (se {se * scale:.2g})")
    print(f"{Path(a.a).name.split('.')[0]} vs {Path(a.b).name.split('.')[0]}: {len(rows)} requests, {sum(w)} tokens: "
          + "; ".join(parts))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--requests", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max", type=int, default=60)
    r.add_argument("--top", type=int, default=0, help="also store the top-N distribution per assistant token (kl)")
    for name in ("compare", "compare_sums", "kl", "pair"):
        c = sub.add_parser(name)
        c.add_argument("a")
        c.add_argument("b")
    a = p.parse_args()
    {"run": run, "compare": compare, "compare_sums": compare_sums, "kl": kl_compare, "pair": pair_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
