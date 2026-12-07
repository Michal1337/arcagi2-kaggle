"""Balance the decode groups of a V2-runner + PP + async-scheduling server, and count them.

With the V2 model runner, pipeline parallelism and async scheduling, a request may decode only every pp_size
scheduler steps (`next_decode_eligible_step = current_step + pp_size`, the worker-side sampled-token ring cadence).
The scheduler takes every eligible running request into the current step, so the running decodes fall into
pp_size groups that alternate -- and their sizes are whatever the requests' arrival made them (16 sessions can run
as 13 + 3, or as one group of 16 with an empty step after it). A pipeline stage's time per step barely shrinks with
the batch at decode (weight reads dominate), so a lopsided split leaves the stages partly idle.

VLLM_PP_COHORT_BALANCE=1 (or, re-read every 5 s, the file VLLM_PP_COHORT_FLAG_FILE names exists -- a probe flips
it between windows on one server): a step takes at most ceil(running decodes / pp_size) decode requests; the rest
stay eligible for the next step, so the groups even out within a few steps. A decode delayed by a step is the same as a
decode the token budget already defers; the minimum pp_size spacing is untouched. Prefill chunks are not capped.
Always (with PP): one log line a minute, "PP_COHORT", with the histogram of decode requests per step.

    python3 pp_cohort_patch.py SITE_PACKAGES      (idempotent; keeps *.orig_cohort backups)
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARK = "# PP_COHORT"
HELPER = '''
''' + MARK + ''': decode-group balance under V2 + PP + async scheduling (kaggle/flashnext_patches/pp_cohort_patch.py)
import os as _pp_os
_PP_COHORT_BALANCE = _pp_os.environ.get("VLLM_PP_COHORT_BALANCE", "0") == "1"
_PP_COHORT_FLAG = _pp_os.environ.get("VLLM_PP_COHORT_FLAG_FILE", "")
_PP_COHORT = {"t0": time.monotonic(), "hist": defaultdict(int), "steps": 0, "dec": 0, "run": 0, "on": 0,
              "chk": 0.0, "flag": _PP_COHORT_BALANCE}


def _pp_cohort_on() -> bool:
    """Balance on: the env switch, or the flag file (checked every 5 s)."""
    if not _PP_COHORT_FLAG:
        return _PP_COHORT_BALANCE
    s = _PP_COHORT
    now = time.monotonic()
    if now - s["chk"] >= 5.0:
        s["chk"], s["flag"] = now, _pp_os.path.exists(_PP_COHORT_FLAG)
    return s["flag"]


def _pp_cohort_stats(n_dec: int, n_running_dec: int, on: bool) -> None:
    """Per step: decode requests scheduled; a log line a minute."""
    s = _PP_COHORT
    s["on"] += on
    s["hist"][n_dec] += 1
    s["steps"] += 1
    s["dec"] += n_dec
    s["run"] += n_running_dec
    now = time.monotonic()
    if now - s["t0"] >= 60.0:
        hist = " ".join(f"{k}:{v}" for k, v in sorted(s["hist"].items()))
        logger.info("PP_COHORT balance=%s steps=%d decodes/step mean=%.2f running decodes mean=%.2f hist {%s} "
                    "balanced steps %d", s["on"] == s["steps"], s["steps"], s["dec"] / max(1, s["steps"]),
                    s["run"] / max(1, s["steps"]), hist, s["on"])
        s.update(t0=now, hist=defaultdict(int), steps=0, dec=0, run=0, on=0)

'''
FILES = {
    "vllm/v1/core/sched/scheduler.py": [
        (
            "logger = init_logger(__name__)\n",
            "logger = init_logger(__name__)\n" + HELPER,
        ),
        (
            "        # First, schedule the RUNNING requests.\n"
            "        req_index = 0\n",
            "        # First, schedule the RUNNING requests.\n"
            "        req_index = 0\n"
            "        " + MARK + ": at most ceil(running decodes / pp_size) decodes this step\n"
            "        _pp = self.parallel_config.pipeline_parallel_size\n"
            "        _pp_on = self.use_pp and self.use_v2_model_runner\n"
            "        _pp_running_dec = sum(1 for r in self.running if not r.is_prefill_chunk) if _pp_on else 0\n"
            "        _pp_bal = _pp_on and _pp_cohort_on()\n"
            "        _pp_cap = -(-_pp_running_dec // _pp) if (_pp_bal and _pp_running_dec) else None\n"
            "        _pp_n_dec = 0\n",
        ),
        (
            "            if self.current_step < request.next_decode_eligible_step:\n"
            "                # V2+PP+async: enforce `pp_size` steps between same-req decodes\n"
            "                # to match worker-side sampled-tokens broadcast slot ring cadence.\n"
            "                req_index += 1\n"
            "                continue\n",
            "            if self.current_step < request.next_decode_eligible_step:\n"
            "                # V2+PP+async: enforce `pp_size` steps between same-req decodes\n"
            "                # to match worker-side sampled-tokens broadcast slot ring cadence.\n"
            "                req_index += 1\n"
            "                continue\n"
            "\n"
            "            if _pp_cap is not None and not request.is_prefill_chunk and _pp_n_dec >= _pp_cap:\n"
            "                " + MARK + ": this step's decode group is full; the request goes next step\n"
            "                req_index += 1\n"
            "                continue\n",
        ),
        (
            "            # Schedule the request.\n"
            "            scheduled_running_reqs.append(request)\n"
            "            prefill_scheduled |= request.is_prefill_chunk\n",
            "            # Schedule the request.\n"
            "            scheduled_running_reqs.append(request)\n"
            "            prefill_scheduled |= request.is_prefill_chunk\n"
            "            _pp_n_dec += not request.is_prefill_chunk  " + MARK + "\n",
        ),
        (
            "        # Next, schedule the WAITING requests.\n",
            "        if _pp_on:  " + MARK + "\n"
            "            _pp_cohort_stats(_pp_n_dec, _pp_running_dec, _pp_bal)\n"
            "\n"
            "        # Next, schedule the WAITING requests.\n",
        ),
    ],
}


def main() -> int:
    root = Path(sys.argv[1])
    texts = {}
    for rel, edits in FILES.items():
        p = root / rel
        text = p.read_text()
        if MARK in text:
            print(f"{rel}: already patched")
            continue
        for old, new in edits:
            if text.count(old) != 1:
                print(f"{rel}: anchor found {text.count(old)} times -- nothing patched:\n{old[:160]}")
                return 1
            text = text.replace(old, new)
        compile(text, str(p), "exec")
        texts[p] = text
    for p, text in texts.items():  # all anchors matched: write
        shutil.copy2(p, p.with_suffix(p.suffix + ".orig_cohort"))
        p.write_text(text)
        print(f"{p.relative_to(root)}: patched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
