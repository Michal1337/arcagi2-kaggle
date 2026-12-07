"""prefix_cache_probe: reply parsing (token ids, cached tokens), the per-position comparison up to and including the first
greedy divergence, and the hit-kind split."""
import importlib.util
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("p", ROOT / "scripts/prefix_cache_probe.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)


def reply(gen, tops, cached=0, prompt=5000):
    content = [{"token": f"token_id:{g}", "logprob": t[0][1],
                "top_logprobs": [{"token": f"token_id:{i}", "logprob": lp} for i, lp in t]} for g, t in zip(gen, tops)]
    return {"choices": [{"logprobs": {"content": content}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached}}}


TOPS = [[(7, -0.1), (8, -2.5)], [(9, -0.3), (7, -1.5)], [(4, -0.2), (5, -1.9)]]


def test_parse_and_identical():
    a = P.parse(reply([7, 9, 4], TOPS, cached=4608))
    assert a["gen"] == [7, 9, 4] and a["cached"] == 4608 and a["top"][0] == [[7, -0.1], [8, -2.5]]
    c = P.compare(a, P.parse(reply([7, 9, 4], TOPS)))
    assert c["div"] is None and c["positions"] == 3 and all(x == 0 for x in c["kl"]) and all(x == 0 for x in c["dlp"])


def test_divergence_stops_after_first_differing_position():
    a = P.parse(reply([7, 9, 4], TOPS))
    tops_b = [TOPS[0], [(7, -0.2), (9, -1.8)], TOPS[2]]
    c = P.compare(a, P.parse(reply([7, 7, 4], tops_b)))
    assert c["div"] == 1 and c["positions"] == 2                    # position 1 counted, position 2 not
    assert c["kl"][0] == 0
    expect = math.exp(-0.3) * (-0.3 - (-1.8)) + math.exp(-1.5) * (-1.5 - (-0.2))
    assert abs(c["kl"][1] - expect) < 1e-9 and abs(c["dlp"][1] - 1.5) < 1e-9


def test_missing_token_gets_the_minimum_and_kinds():
    a = P.parse(reply([7], [TOPS[0]]))
    c = P.compare(a, P.parse(reply([7], [[(7, -0.1), (3, -4.0)]])))
    assert abs(c["kl"][0] - math.exp(-2.5) * (-2.5 - (-4.0))) < 1e-9
    assert P.kind({"warm": {"cached": 0}}) == "no hit"
    assert P.kind({"warm": {"cached": 4608}}) == "block-aligned"
    assert P.kind({"warm": {"cached": 4736}}) == "inside a block"
