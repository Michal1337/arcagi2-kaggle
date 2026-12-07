"""decode_ckpt_probe: /v1/completions reply parsing (token ids, top-k dicts sorted by log-probability, cached tokens)
and the hit-kind split (into the decoded tokens vs within the prompt)."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("d", ROOT / "scripts/decode_ckpt_probe.py")
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def test_parse_completion_and_compare():
    reply = {"choices": [{"finish_reason": "length", "logprobs": {
                "tokens": ["token_id:7", "token_id:9"],
                "top_logprobs": [{"token_id:8": -2.5, "token_id:7": -0.1}, {"token_id:9": -0.3, "token_id:7": -1.5}]}}],
             "usage": {"prompt_tokens": 5000, "prompt_tokens_details": {"cached_tokens": 4608}}}
    a = D.parse_completion(reply)
    assert a["gen"] == [7, 9] and a["cached"] == 4608 and a["prompt"] == 5000
    assert a["top"][0] == [[7, -0.1], [8, -2.5]]                 # sorted by log-probability
    c = D.compare(a, D.parse_completion(reply))
    assert c["div"] is None and c["positions"] == 2 and all(x == 0 for x in c["kl"])


def test_drift_aligns_prefill_positions_with_decode_steps():
    import math
    # prompt of 3 tokens + 2 decoded; prompt_logprobs[0] is None (vLLM), entries keyed by token-id strings
    reply = {"choices": [{"prompt_logprobs": [
        None, {"5": {"logprob": -0.1, "rank": 1}}, {"6": {"logprob": -0.2, "rank": 1}},
        {"7": {"logprob": -0.1, "rank": 1}, "8": {"logprob": -2.5, "rank": 2}},      # predicts decoded token 0
        {"9": {"logprob": -0.3, "rank": 1}, "7": {"logprob": -1.5, "rank": 2}}]}]}   # predicts decoded token 1
    ref = D.prompt_tops(reply, 3)
    assert ref == [{7: -0.1, 8: -2.5}, {9: -0.3, 7: -1.5}]
    gen = {"gen": [7, 7], "top": [[[7, -0.1], [8, -2.5]], [[7, -0.2], [9, -1.8]]]}
    d = D.drift(ref, gen)
    assert d["positions"]["0-512"] == 2 and d["flips"]["0-512"] == 1      # position 1: prefill argmax 9, decode chose 7
    expect = math.exp(-0.3) * (-0.3 - (-1.8)) + math.exp(-1.5) * (-1.5 - (-0.2))
    assert abs(d["kl_sum"]["0-512"] - expect) < 1e-9


def test_kinds():
    assert D.kind({"warm": {"cached": 0}, "prompt_len": 3000}) == "no hit"
    assert D.kind({"warm": {"cached": 4608}, "prompt_len": 3000}) == "hit into the decoded tokens"
    assert D.kind({"warm": {"cached": 2304}, "prompt_len": 3000}) == "hit within the prompt"


def test_boundaries_crossed_in_decode():
    assert D.boundaries(3000, 3000 + 2600) == [4608]                    # 4608 + 192 <= 5600
    assert D.boundaries(4608, 4608 + 2600) == [6912]                    # the prompt's own end is not a decode boundary
    assert D.boundaries(4500, 4500 + 2600) == [4608]                    # 6912 + 192 > 7100
    assert D.boundaries(4500, 4500 + 2700) == [4608, 6912]
    assert D.boundaries(4500, 4608 + 191) == []                         # no room for the margin
    assert D.boundaries(100, 2304 + 192, margin=192) == [2304]


def test_boundary_kinds():
    row = {"boundary": 4608, "prompt_len": 3000}
    assert D.kind(dict(row, warm={"cached": 4608})) == "hit on the decode-written block checkpoint"
    assert D.kind(dict(row, warm={"cached": 4736})) == "hit past the boundary"
    assert D.kind(dict(row, warm={"cached": 3072})) == "hit on an earlier decode checkpoint"
    assert D.kind(dict(row, warm={"cached": 2944})) == "hit within the prompt / none"
    assert D.kind(dict(row, warm={"cached": 0})) == "hit within the prompt / none"


def test_tails_worker_targets_the_last_step_and_drift(monkeypatch):
    """--tails: gen lengths put T inside the request's last steps; the drift prompt differs from P + G in one token."""
    import threading
    calls = []
    p = list(range(3000))                                                  # len(P) = 3000, gen 1200 -> T = 4224

    def fake_completion(base, model, prompt, max_tokens, top, ignore_eos=False):
        calls.append((len(prompt), max_tokens, ignore_eos, list(prompt)))
        if ignore_eos:
            return {"gen": [11] * max_tokens, "top": [], "prompt": len(prompt), "cached": 0}
        cached = 4224 if len(prompt) == 4225 else 2944                    # (the offset-1 row: hit at T)
        return {"gen": [5] * max_tokens, "top": [[[5, -0.1]]] * max_tokens, "prompt": len(prompt), "cached": cached}

    monkeypatch.setattr(D, "reset", lambda base: True)
    monkeypatch.setattr(D, "tokenize", lambda base, rec, model: p)
    monkeypatch.setattr(D, "completion", fake_completion)
    out, done = [], []

    class F:
        def write(self, s): out.append(s)
        def flush(self): pass

    D.tails_worker("u", "m", [("r1", {})], 1200, 4, 200000, F(), threading.Lock(), done)
    tails = [r for r in done if r.get("mode") == "tail"]
    assert [r["offset"] for r in tails] == [1, 2, 3] and all(r["target"] == 4224 for r in tails)
    assert [c[1] for c in calls if c[2]][:3] == [1225, 1226, 1227]        # N = T - len(P) + j
    drift = next(r for r in done if r.get("mode") == "drift")
    assert drift["prompt_tail"] == 2944 and drift["drift_at"] == 3600
    sent = calls[-1][3]
    assert len(sent) == 4200 and sent[3600] == 12 and sent[:3600] == p + [11] * 600   # one token changed halfway
    s = D.summarize_tails(done)
    assert s["groups"]["hit at the last-step tail T"]["records"] == 1
    assert s["groups"]["all tail rows"]["records"] == 3
    assert s["drift"] == {"records": 1, "resumed_at_or_past_prompt_tail": 1, "resumed_below": 0,
                          "mean_tokens_below_prompt_tail": 0}
