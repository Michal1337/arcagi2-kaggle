"""Exact top-k sampling without the full-vocabulary logits all-gather (TP > 1, last pipeline stage).

The L4 decode profile (2026-10-11, v8, TP2 x PP2): stage 2 all-gathers the target logits every step, [tokens, vocab/2]
from each GPU over PCIe (~2.5 ms of a ~46 ms step), and the sampler then keeps only the top 20 of 248k (the harness
samples with top_k 20, top_p 0.95, temperature 0.6). With ARC_TOPK_LOGITS=1 the V2 model runner's sample() asks the
LogitsProcessor for the vocab-parallel top K instead (its own get_top_k_tokens: each GPU's local top K, only
(value, id) pairs gathered, merged), K = the batch's largest top_k, and scatters them into a -inf full-vocabulary
float32 tensor that goes to the unchanged sampler / rejection sampler. Every token outside a request's top_k gets
probability 0 there anyway, and temperature, min_p (a ratio to the max) and top-p (over the top-k survivors) see the
same values, so the sampled distribution -- and with a seed the samples -- are the same. K + 32 are fetched: logits
are bf16 and vLLM's top-k keeps every token tied with the k-th value (an exact-k cut was off by up to 3e-2 in
probability on synthetic bf16 logits; with the margin the difference is float rounding).

Falls back to the full gather for a batch where any request needs the whole vocabulary: top_k off or above
ARC_TOPK_LOGITS_MAX (64), logprobs, penalties, logit bias, bad words, a thinking budget, custom logits processors,
structured output, trace replay / sampling masks / watermarking, or TP 1. Greedy requests need only the argmax.
A log line a minute: "TOPK_LOGITS sparse=N full=M" (steps per path).

    python3 topk_logits_patch.py SITE_PACKAGES      (idempotent; keeps a *.orig_topk backup)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# TOPK_LOGITS_PATCH"
REL = "vllm/v1/worker/gpu/model_runner.py"
OLD = ("        else:\n"
       "            sample_hidden_states = hidden_states[input_batch.logits_indices]\n"
       "            logits = self.model.compute_logits(sample_hidden_states)\n")
NEW = ("        else:\n"
       "            sample_hidden_states = hidden_states[input_batch.logits_indices]\n"
       "            _arc_k = _arc_topk_logits_k(self, input_batch, grammar_output)  " + MARK + "\n"
       "            if _arc_k and _ARC_TOPK[\"verify\"]:\n"
       "                logits = self.model.compute_logits(sample_hidden_states)\n"
       "                _arc_topk_verify(self, logits, sample_hidden_states, _arc_k, input_batch)\n"
       "            elif _arc_k:\n"
       "                logits = _arc_sparse_logits(self.model, sample_hidden_states, _arc_k)\n"
       "            else:\n"
       "                logits = self.model.compute_logits(sample_hidden_states)\n")
HELPER = '''

''' + MARK + ''': exact top-k sampling without the logits all-gather (kaggle/flashnext_patches/topk_logits_patch.py)
_ARC_TOPK = {"on": __import__("os").environ.get("ARC_TOPK_LOGITS") == "1",
             "max": int(__import__("os").environ.get("ARC_TOPK_LOGITS_MAX", "64")),
             "verify": __import__("os").environ.get("ARC_TOPK_LOGITS_VERIFY") == "1",
             "sparse": 0, "full": 0, "t0": 0.0, "first": True, "why": {},
             "v_rows": 0, "v_bad": 0, "v_maxdiff": 0.0}
_ARC_TOPK_TIE_MARGIN = 32


def _arc_topk_verify(runner, full, hidden_states, k, input_batch):
    """ARC_TOPK_LOGITS_VERIFY=1 (a test mode; sampling uses the full logits): per row, the tokens the sampler's top-k
    keeps from the gathered logits (every value >= the row's k-th largest, ties included) must all be in the sparse
    tensor with the same values, and the sparse tensor must keep no other token at or above that value."""
    import torch
    sparse = _arc_sparse_logits(runner.model, hidden_states, k)
    full = full[:, : sparse.shape[1]].float()
    st = runner.sampler.sampling_states
    idx = input_batch.expanded_idx_mapping.long()   # the request slot of every logits row (spec decode: several)
    rows = full.shape[0]
    temp = st.temperature.gpu[idx]
    kk = torch.where(temp == 0, torch.ones_like(idx), st.top_k.gpu[idx].long())
    kth = full.topk(k, dim=-1).values.gather(1, (kk - 1).clamp(min=0).unsqueeze(1))
    keep_full = full >= kth
    keep_sparse = sparse >= kth
    bad = (keep_full != keep_sparse).any(dim=1)
    diff = torch.where(keep_full, (full - sparse).abs(), torch.zeros_like(full)).amax(dim=1)
    s = _ARC_TOPK
    s["v_rows"] += rows
    s["v_bad"] += int(bad.sum().item())
    s["v_maxdiff"] = max(s["v_maxdiff"], float(diff.max().item()) if rows else 0.0)


def _arc_topk_logits_k(runner, input_batch, grammar_output):
    """K for the sparse path (the batch's largest top_k; 1 for greedy rows), or 0 = the full gather."""
    import time
    import numpy as np
    s = _ARC_TOPK
    if not s["on"]:
        return 0
    k, why = 0, "error"
    try:
        k, why = _arc_topk_k(runner, input_batch, grammar_output, np)
    finally:
        s["sparse" if k else "full"] += 1
        if not k:
            s["why"][why] = s["why"].get(why, 0) + 1
        if k and s["first"]:
            s["first"] = False
            logger.info("TOPK_LOGITS first sparse step: k=%d (+%d tie margin), verify=%s", k, _ARC_TOPK_TIE_MARGIN,
                        s["verify"])
        now = time.monotonic()
        if now - s["t0"] >= 30.0:
            if s["t0"]:
                logger.info("TOPK_LOGITS sparse=%d full=%d%s fallback %s", s["sparse"], s["full"],
                            f" verify rows={s['v_rows']} mismatched={s['v_bad']} max|dlogit|={s['v_maxdiff']:.3g}"
                            if s["verify"] else "", dict(sorted(s["why"].items(), key=lambda x: -x[1])[:6]))
            s.update(t0=now, sparse=0, full=0, why={})
    return k


def _arc_topk_k(runner, input_batch, grammar_output, np):
    """(K, "") for the sparse path, else (0, why)."""
    sampler = runner.sampler
    model = _arc_head_holder(runner.model)
    if grammar_output is not None:
        return 0, "grammar"
    if sampler is None or type(sampler).__name__ != "Sampler":
        return 0, f"sampler {type(sampler).__name__}"
    if getattr(sampler, "trace_replay_state", None) is not None or getattr(sampler, "return_sampling_mask", False):
        return 0, "trace/mask"
    lp, head = getattr(model, "logits_processor", None), getattr(model, "lm_head", None)
    if lp is None or head is None or not hasattr(lp, "get_top_k_tokens") or getattr(lp, "logits_as_input", False):
        return 0, f"no head ({type(runner.model).__name__})"
    if getattr(head, "tp_size", 1) <= 1:
        return 0, f"lm_head tp {getattr(head, 'tp_size', None)}"
    idx = input_batch.idx_mapping_np
    if idx is None or len(idx) == 0:
        return 0, "empty"
    for proc in sampler.logits_processors:
        name = type(proc).__name__
        if name == "LogitBiasState":
            if np.any(proc.use_logit_bias[idx]):
                return 0, "logit bias"
        elif name == "PenaltiesState":
            if np.any(proc.use_penalty[idx]):
                return 0, "penalties"
        elif name == "BadWordsState":
            if int(proc.num_bad_words.np[idx].max()) > 0:
                return 0, "bad words"
        else:                                   # a custom processor: may need any token
            return 0, f"processor {name}"
    tb = sampler.thinking_budget_state
    if getattr(tb, "enabled", True) and np.any(tb.use_thinking_budget[idx]):
        return 0, "thinking budget"
    if sampler.get_logprobs_dims(idx) is not None:
        return 0, "logprobs"
    st = sampler.sampling_states
    need = np.where(st.temperature.np[idx] == 0.0, 1, st.top_k.np[idx])
    k = int(need.max())
    return (k, "") if 0 < k <= _ARC_TOPK["max"] else (0, f"top_k {k}")


def _arc_head_holder(model):
    """The module that owns logits_processor + lm_head: the model, or (Qwen4ExpForConditionalGeneration, whose
    compute_logits forwards to it -- job 1827150) its language_model."""
    for _ in range(3):
        if model is None or (hasattr(model, "logits_processor") and hasattr(model, "lm_head")):
            return model
        model = getattr(model, "language_model", None)
    return model


def _arc_sparse_logits(model, hidden_states, k):
    """The global top k + 32 of every row (vocab-parallel, (value, id) pairs only) in a -inf full-vocabulary tensor.
    The 32 extra keep the bf16 ties at the k-th value: vLLM's top-k keeps every token tied with it."""
    import torch
    model = _arc_head_holder(model)
    lp = model.logits_processor
    ids, values = lp.get_top_k_tokens(model.lm_head, hidden_states, k + _ARC_TOPK_TIE_MARGIN)
    out = torch.full((hidden_states.shape[0], lp.org_vocab_size), float("-inf"), dtype=torch.float32,
                     device=hidden_states.device)
    return out.scatter_(1, ids, values.float())
'''


def main() -> int:
    p = Path(sys.argv[1]) / REL
    text = p.read_text()
    if MARK in text:
        print(f"{REL}: already patched")
        return 0
    if text.count(OLD) != 1:
        print(f"{REL}: anchor found {text.count(OLD)} times -- not patched")
        return 1
    if "\nlogger = " not in text:
        print(f"{REL}: no module logger -- not patched")
        return 1
    text = text.replace(OLD, NEW) + HELPER
    compile(text, str(p), "exec")
    shutil.copy2(p, p.with_suffix(p.suffix + ".orig_topk"))
    p.write_text(text)
    print(f"{REL}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
