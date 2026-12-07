"""scripts/kv_probe.py's top-N storage and KL comparison (the unbiased probe metric, 2026-10-18)."""
import importlib.util
import math
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("kv_probe", Path(__file__).resolve().parents[1] / "scripts" / "kv_probe.py")
kv_probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kv_probe)


def _entries(rows):
    """prompt_logprobs-style dicts: the prompt token first, then ranks 1..N (the prompt token once if among them)."""
    out = []
    for own, ranked in rows:
        d = {str(own[0]): {"logprob": own[1], "rank": own[2], "decoded_token": "x"}}
        for r, (tid, lp) in enumerate(ranked, 1):
            d.setdefault(str(tid), {"logprob": lp, "rank": r, "decoded_token": "x"})
        out.append(d)
    return out


def test_top_arrays_and_own_token():
    lp = [math.log(p) for p in (0.6, 0.3, 0.1)]
    ents = _entries([((7, lp[1], 2), [(5, lp[0]), (7, lp[1]), (9, lp[2])]),     # prompt token is rank 2
                     ((4, -6.0, 40), [(5, lp[0]), (7, lp[1]), (9, lp[2])])])    # prompt token outside the top 3
    _, lps = kv_probe.token_logprobs(ents)
    assert lps == [lp[1], -6.0]
    ids, tl = kv_probe.top_arrays(ents, [0, 1], 3)
    assert ids.tolist() == [[5, 7, 9], [5, 7, 9]]
    assert np.allclose(tl[0], lp)


def test_kl_identical_is_zero_and_closed_form():
    p = np.array([0.5, 0.3, 0.15])                       # top 3; tail 0.05
    q = np.array([0.4, 0.35, 0.15])                      # tail 0.10
    ids = np.array([[1, 2, 3]], dtype=np.int32)
    lp, lq = np.log(p)[None].astype(np.float32), np.log(q)[None].astype(np.float32)
    kl, agree, flip, miss = kv_probe.kl_request(ids, lp, ids, lp)
    assert abs(kl[0]) < 1e-9 and agree[0] and not flip[0] and miss[0] == 0
    kl, agree, flip, miss = kv_probe.kl_request(ids, lp, ids, lq)
    want = float((p * np.log(p / q)).sum() + 0.05 * math.log(0.05 / 0.10))
    assert abs(kl[0] - want) < 1e-6 and agree[0]


def test_kl_missing_id_and_flip():
    r_ids = np.array([[1, 2, 3]], dtype=np.int32)
    r_lp = np.log(np.array([[0.7, 0.2, 0.05]])).astype(np.float32)
    a_ids = np.array([[2, 1, 8]], dtype=np.int32)        # ref's id 3 is not in the arm's top 3; top-1 flipped
    a_lp = np.log(np.array([[0.5, 0.4, 0.02]])).astype(np.float32)
    kl, agree, flip, miss = kv_probe.kl_request(r_ids, r_lp, a_ids, a_lp)
    assert not agree[0] and flip[0] and abs(miss[0] - 0.05) < 1e-6
    # id 3 gets the arm's 3rd log-probability (0.02): KL over {1, 2, 3} + the tails (0.05 vs 1 - 0.92)
    want = 0.7 * math.log(0.7 / 0.4) + 0.2 * math.log(0.2 / 0.5) + 0.05 * math.log(0.05 / 0.02) \
        + 0.05 * math.log(0.05 / 0.08)
    assert abs(kl[0] - want) < 1e-6


def test_sampler_tv():
    ids = np.array([[1, 2, 3]], dtype=np.int32)
    lp = np.log(np.array([[0.5, 0.3, 0.2]])).astype(np.float32)
    assert abs(kv_probe.tv_request(ids, lp, ids, lp)[0]) < 1e-12              # same distribution: never diverge
    q = kv_probe.sampler_probs(lp, temp=1.0, top_p=0.75)                       # top-p keeps 0.5 + 0.3 (crosses 0.75)
    assert np.allclose(q, [[0.625, 0.375, 0.0]])
    b_ids = np.array([[4, 5, 6]], dtype=np.int32)                              # disjoint supports: always diverge
    assert abs(kv_probe.tv_request(ids, lp, b_ids, lp)[0] - 1.0) < 1e-12
    b_ids2 = np.array([[2, 1, 3]], dtype=np.int32)                             # swapped top-2 at T 1, no top-p cut
    tv = kv_probe.tv_request(ids, lp, b_ids2, lp, temp=1.0, top_p=1.0)[0]
    assert abs(tv - 0.2) < 1e-6                                                 # 0.5 * (|0.5-0.3| + |0.3-0.5|)


def test_temp_lps():
    lp = np.log(np.array([[0.5, 0.3, 0.2]])).astype(np.float32)
    t = kv_probe.temp_lps(lp, temp=0.6)
    p = np.array([0.5, 0.3, 0.2]) ** (1 / 0.6)
    assert np.allclose(np.exp(t[0]), p / p.sum(), atol=1e-6)
    assert np.allclose(kv_probe.temp_lps(lp, temp=1.0), lp - np.log(np.exp(lp).sum()), atol=1e-6)
    miss = np.array([[math.log(0.6), math.log(0.4), -30.0]], dtype=np.float32)
    assert kv_probe.temp_lps(miss)[0, 2] == -30.0 and abs(np.exp(kv_probe.temp_lps(miss)[0, :2]).sum() - 1) < 1e-6
