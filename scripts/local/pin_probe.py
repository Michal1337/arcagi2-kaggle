"""pin_probe.py CASES.jsonl PORT [--max-reply N] [--limit N] [--out FILE]: does the reply token pin change what the model
predicts? (plain python3, no packages; user 2026-10-31: "we need to understand if this is noise or a bug, or the model")

CASES.jsonl = an eval's reply-pin dump (eval.sh PIN_DUMP=1 -> runs/NAME/pin_cases.jsonl): per case the canonical prompt
ids, the splices (the model's own split of an earlier reply; pinned prompt = canonical with them) and the reply the
model then generated. For each case, the server at PORT (scripts/local/probe.sh: no prefix cache, no MTP, the pin off)
scores the reply's tokens (prompt_logprobs, teacher forcing) after the canonical prompt (A) and after the pinned one
(B): alone, A then B, and together in one batch. Per reply token: |log p(A) - log p(B)| and whether the top-1 token
differs, against the floor = the same canonical prompt alone vs in the batch (numerics only). A model that does not
care about its own split shows A vs B at the floor; a model issue shows A vs B clearly above it.
"""
import argparse
import json
import statistics
import threading
import urllib.request


def score(port, ids, n_reply, k):
    body = {"model": "flashnext", "prompt": ids, "max_tokens": 1, "temperature": 0, "prompt_logprobs": k}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    plp = json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["prompt_logprobs"]
    out = []
    for pos in range(len(ids) - n_reply, len(ids)):
        d = plp[pos] or {}
        actual = d.get(str(ids[pos]))
        top = max(d.items(), key=lambda kv: kv[1]["logprob"])[0] if d else None
        out.append((actual["logprob"] if actual else None, top))
    return out


def compare(x, y):
    diffs = [abs(a[0] - b[0]) for a, b in zip(x, y) if a[0] is not None and b[0] is not None]
    flips = sum(a[1] != b[1] for a, b in zip(x, y))
    return (statistics.mean(diffs) if diffs else 0.0), flips / max(1, len(x)), sum(a[0] or 0 for a in x) - sum(b[0] or 0 for b in y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("port", type=int)
    ap.add_argument("--max-reply", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows, failed = [], 0
    for i, line in enumerate(open(a.cases)):
        if a.limit and i >= a.limit:
            break
        c = json.loads(line)
        reply = c["reply"][:a.max_reply]
        if len(reply) < 4:
            continue
        canon = list(c["canon_prompt"])
        pinned = list(canon)
        for start, n, gen in sorted(c["splices"], reverse=True):
            pinned[start:start + n] = gen
        A, B = canon + reply, pinned + reply
        try:
            a_alone = score(a.port, A, len(reply), a.topk)
            b_alone = score(a.port, B, len(reply), a.topk)
            both = {}
            ts = [threading.Thread(target=lambda key, ids: both.__setitem__(key, score(a.port, ids, len(reply), a.topk)),
                                   args=(key, ids)) for key, ids in (("A", A), ("B", B))]
            [t.start() for t in ts]
            [t.join() for t in ts]
            floor = compare(a_alone, both["A"])
            eff = compare(a_alone, b_alone)
            eff_b = compare(both["A"], both["B"])
        except Exception as e:  # noqa: BLE001 -- e.g. a bare image placeholder refused: the case is skipped
            failed += 1
            print(f"case {i}: FAILED ({type(e).__name__}: {str(e)[:160]})", flush=True)
            continue
        rows.append(dict(rid=c.get("rid"), images=c.get("images", 0), reply=len(reply),
                         changed=sum(len(g) for _, _, g in c["splices"]),
                         floor_dlogp=floor[0], floor_flip=floor[1], pin_dlogp=eff[0], pin_flip=eff[1],
                         pin_dlogp_batch=eff_b[0], pin_flip_batch=eff_b[1], logp_canon_minus_pinned=eff[2]))
        r = rows[-1]
        print(f"case {len(rows):3d} img {r['images']} reply {r['reply']:4d}: floor |dlogp| {r['floor_dlogp']:.4f} flips {r['floor_flip']:.3f}"
              f" | pin |dlogp| {r['pin_dlogp']:.4f} flips {r['pin_flip']:.3f} (in batch {r['pin_dlogp_batch']:.4f})"
              f" | sum logp canon - pinned {r['logp_canon_minus_pinned']:+.2f}", flush=True)
    if not rows:
        print("no cases")
        return
    print()
    for label, sel in (("all", rows), ("text-only", [r for r in rows if not r["images"]]),
                       ("with image placeholders", [r for r in rows if r["images"]])):
        if not sel:
            continue
        m = lambda k: statistics.mean(r[k] for r in sel)
        above = sum(r["pin_dlogp"] > 3 * max(r["floor_dlogp"], 1e-4) for r in sel)
        print(f"{label}: {len(sel)} cases: floor |dlogp| {m('floor_dlogp'):.4f}, top-1 flips {m('floor_flip'):.3f} |"
              f" pinned vs canonical |dlogp| {m('pin_dlogp'):.4f} (in one batch {m('pin_dlogp_batch'):.4f}),"
              f" top-1 flips {m('pin_flip'):.3f} | above 3x their floor: {above} |"
              f" mean sum logp(reply) canon - pinned {m('logp_canon_minus_pinned'):+.3f}")
    print(f"failed cases: {failed}. (The reply was sampled after the pinned prompt: a positive canon - pinned sign is "
          "not evidence by itself; the size against the floor is.)")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
