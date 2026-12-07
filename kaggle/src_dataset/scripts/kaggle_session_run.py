"""Kaggle SUBMISSION driver for the freeform session harness.

Differences from scripts/eval_session.py (the eval driver):
  - challenges only, NO solutions file exists at rerun time; Task objects get
    dummy test outputs and nothing is ever scored here.
  - submission.json is updated ATOMICALLY after EVERY finished session by
    overlaying that task's attempts onto the pre-written input-grid fallback
    (crash/timeout-proof: whatever has finished is banked; the fallback
    stands for everything else).
  - SINGLE pass under a hard wall-clock deadline. Every task gets one session
    with the same flat budget; there is no retry sweep (no held-out outputs
    exist at rerun time, so "unverified" cannot be trusted as a retry signal,
    and the queue has no spare hours anyway). --tail-repeats (gate): a second,
    fresh session per finished task in the slots the drained queue leaves idle
    (TAIL REPEATS below). --budget-tokens: a per-session cap on generated
    tokens in both passes (TOKEN CAP below; off by default).
  - Start order: the challenge file's (user 2026-10-12: smallest-first dropped;
    --order cost restores it).
  - The binding constraint is TIME, not tokens: with N tasks at concurrency C
    and a W-hour deadline, the per-task wall cap must be <= 3600*W*C/N or the
    tail of the queue is truncated (LB #1: 3600s cap vs a 2688s fair share
    needed 15h of queue against the 11.2h deadline THEN IN FORCE; that cost
    ~65 tasks their attempt and the fix took the LB from 4.86 to 6.53).
    CURRENT budget: the kernel assumes 10 min of setup and 11h50m of
    SOLVING (deadline = kernel start + 12h). task_budget() is arcagi3's
    Scheduler "share" (src/arcagi3/agent/schedule.py): a task starting now
    gets the slot-time LEFT (16 x (deadline - now)) minus what the running
    tasks still hold (their ends - now), over the tasks not started yet,
    itself included -- 2840 s each at the start for 240 tasks, and the time
    early finishers leave behind flows to the tasks after them. The LB run
    of 2026-10-04 (fixed 2840 s cap) ended >= 1.1 h before its deadline
    because nobody could inherit that time. The first version (LB 43.06)
    split the window over every UNFINISHED task, running ones included, as
    if each still needed a full share from now on, under a 2840 s floor: it
    held time back early and left ~15 min unused at the end. In a replay of
    our two eval-120 runs' solve points on the rerun's shape (240 tasks, 16
    streams at 17 tok/s, 11h50m) arcagi3's formula solves 2-5 more of the
    240 (fixed 99 / old 107 / this 112 at eval difficulty; 66/70/72 at 1.5x
    the tokens; 42/42/46 at 2x).
    --schedule gate instead: arcagi3's Gate "priority" (arc/agent/gate.py) --
    every session open from the start, no per-task budget, the 16 model
    streams handed over at breaks (a context trim, or past --gate-quantum
    generated tokens) to tasks not started yet, then to the waiting task
    with the fewest tokens generated; a session banks its answers into
    submission.json whenever it gives its slot up. Same replay: 130 / 79 /
    48. Not the kernel's default until an A/B on the real model says so.

    That is affordable now only because overrun is fixed at the source.
    budget_seconds used to gate ENTRY to a turn while the turn itself was
    unbounded (64k max_completion_tokens at ~14 tok/s per stream = 4681s,
    longer than the whole budget), so tasks overran their cap 1.7-2.0x on
    L4x4; an overrunning queue drains late, the deadline clip squeezes the
    tail, and tasks start falling under the `left < 120` skip -- LB #1's
    failure mode, which cost ~65 tasks their attempt and 1.7 LB points.
    SessionConfig's TIME-BOUNDED TURNS now clamps each turn's token ask to
    what the remaining seconds can carry at the stream's OWN measured rate,
    with an asyncio.wait_for hard wall 60s behind it, so a task lands within
    ~60s of its cap instead of 1.7-2.0x past it.

    Two things stay deliberately uncovered at the static share, both judged
    acceptable (the figures below are the Qwen3.8-27B era's 2800 s):
      * Residual overrun has no slack to absorb it (every task hitting the
        60s hard wall would want 11.92h of an 11.67h window). The deadline
        clip is the backstop: budget_seconds <= left - 60, so the
        tail shortens instead of being dropped, and a run that ends on the
        wall still scores whatever it banked -- every finished session has
        already overlaid its attempts atomically.
      * At the OPTIMISTIC end of the projected 219-289 tok/s aggregate, 2800s
        reaches ~54.0k context => 16 x 54.0k = 864k against the 839,494-token
        fp8_e4m3 pool: 3% over, where vllm's LRU evicts a little at the margin.
        That is a graceful edge, not the 2x oversubscription (434k pool, 2.4%
        hit rate, 115 tok/s) that fp8_e4m3 was adopted to fix. At the
        pessimistic end, 16 x 40.9k = 655k, comfortably inside.

Run inside the kernel AFTER the vllm server is healthy:
  python kaggle_session_run.py --challenges <path> --sub <submission.json>
      --base-url http://127.0.0.1:8017/v1 --model qwen38_27b
      --deadline-ts <unix-ts>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from arc.agent.gate import schedule_tasks, task_cost  # noqa: E402
from arc.agent.llm import OpenAICompat  # noqa: E402
from arc.agent.session import SessionConfig, materialize_task, run_session  # noqa: E402
from arc.data import Pair, Task  # noqa: E402

# Qwen3.8 thinking-mode sampling (model card) at temperature 0.6 -- OUR FIXED SETTING for every run and
# submission (user 2026-10-11; Eden eval-120: 0.6 = 103.83 at 80k tokens/task vs 1.0's 101.17 / 97.00 at
# 84-89k); reasoning_effort xhigh via template kwargs; past reasoning is resent until a context trim drops it.
EXTRA_BODY = {
    "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True,
                             "reasoning_effort": "xhigh"},
    "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
    "presence_penalty": 0.0, "repetition_penalty": 1.0,
}


def load_tasks(challenges_path: str) -> dict:
    chal = json.load(open(challenges_path))
    tasks = {}
    for tid, t in chal.items():
        train = [Pair(p["input"], p["output"]) for p in t["train"]]
        # dummy outputs: never scored, never shown; test INPUTS drive attempts
        test = [Pair(p["input"], [[0]]) for p in t["test"]]
        tasks[tid] = Task(tid, train, test)
    return tasks


def atomic_overlay(sub_path: str, task_id: str, attempts_per_output: list) -> None:
    """Overlay one task's attempts onto submission.json (atomic replace).
    attempts_per_output: [[a1, a2], ...] aligned with the task's test list;
    None slots keep the existing (fallback) grid."""
    sub = json.load(open(sub_path))
    if task_id not in sub:
        return
    for i, att in enumerate(attempts_per_output):
        if i >= len(sub[task_id]):
            break
        a1, a2 = (att + [None, None])[:2]
        if a1 is not None:
            sub[task_id][i]["attempt_1"] = a1
            sub[task_id][i]["attempt_2"] = a2 if a2 is not None else a1
        elif a2 is not None:
            sub[task_id][i]["attempt_2"] = a2
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(sub_path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(sub, f)
    os.replace(tmp, sub_path)


# TAIL REPEATS (--tail-repeats, gate only; 2026-10-23, user: "the plan for today stays unchanged, some 2submit config
# into single submit on spare time"; 2026-10-28 on the single-submit harness: "single submit run twice, the 2nd pass on
# the most effective tasks first without handoff"): once every task has started and none waits for a slot, a free slot
# starts a SECOND session on a finished task -- a fresh one: its own _repeat workdir, nothing of the first session in
# its prompt (no handoff). gate.Ticket.repeat ranks after every original task, so a waiting original takes the slot
# back at the repeat's next break. Its accepted program replaces attempt 2 where it differs from attempt 1 (equal:
# attempt 2 stays); without an accepted program nothing changes. Both sessions single-submit = "1st+1st", the best
# two-run aggregation on Eden (10 pairs 2026-10-27: 110.97 vs a vote's 110.03); the first session's own attempt 2 (the
# harness's pick) is worth ~0 there. Which tasks first = points per token, by the first session's tokens (the only
# signal left: 239 of 240 single-submit sessions end on an accepted program) -- Eden 2026-10-28, every ordered pair of
# the 4 single-submit 6204cea9 runs (1440 task pairs; scratchpad pass2_order.py), the second session's gain per 100k of
# its tokens: 50-75k 0.125, 75-100k 0.096, 100-150k 0.089, 150-250k 0.087, 0-25k 0.065, 25-50k 0.052, >250k 0.033
# (with bae354a7's 2 runs, 3600 pairs: the same order). 50-250k = 79% of a full second pass's gain for 64% of its
# tokens. Within a band the MOST tokens first (2026-11-01, user: "todays findings are better": 12 single-submit 64k
# runs, 132 ordered pairs, a second pass under a token budget of 1.15-1.72 passes with the repeat skipped when it does
# not fit: +0.2 to +0.5 points per 120 tasks over the fewest-first order at every budget, more when the budget is
# tight; the >250k band stays last -- no local run went past ~230k, and 10-28 measured it least worth). A repeat
# whose first session took longer (its own generation seconds) than the time left is not started (it would be cut
# before its answer); none starts with < tail_min_left_s left. Repeats are SINGLE submit whatever the first pass ran
# (--submits 2): merge_repeat takes only the repeat's first answer, and a 2-submit repeat's second reading would cost
# ~10% more tokens for nothing (2026-11-01).
TAIL_ORDER = ((50_000, 250_000), (0, 25_000), (25_000, 50_000), (250_000, float("inf")))
TAIL_POLL_S = 10.0


def tail_candidates(first_tokens: dict, taken: set, first_secs: Optional[dict] = None,
                    left_s: float = float("inf")) -> list:
    """Finished tasks not repeated yet, in TAIL_ORDER (bands), the most tokens first within a band; with
    first_secs, only those whose first session's seconds fit in left_s."""
    def band(tok):
        return next((k for k, (lo, hi) in enumerate(TAIL_ORDER) if lo <= tok < hi), None)
    ranked = [(band(tok), -tok, tid) for tid, tok in first_tokens.items() if tid not in taken and band(tok) is not None
              and (first_secs is None or first_secs.get(tid, 0.0) <= left_s)]
    return [tid for _, _, tid in sorted(ranked)]


def merge_repeat(sub_path: str, task_id: str, first: list) -> int:
    """A repeat's accepted answers ([output k's grid or None, ...]) into submission.json: attempt_2 takes the
    answer where it differs from attempt_1 (atomic replace). Returns how many outputs changed."""
    sub = json.load(open(sub_path))
    if task_id not in sub:
        return 0
    n = 0
    for i, b in enumerate(first):
        if b is None or i >= len(sub[task_id]):
            continue
        if b != sub[task_id][i]["attempt_1"] and b != sub[task_id][i].get("attempt_2"):
            sub[task_id][i]["attempt_2"] = b
            n += 1
    if n:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(sub_path), suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(sub, f)
        os.replace(tmp, sub_path)
    return n


# TOKEN CAP (--budget-tokens, 2026-11-01, user: "add the flag"; SessionConfig.budget_tokens, checked at a turn's start,
# so a session overruns by at most one turn): a per-session cap on generated tokens, both passes (repeat_one inherits
# cfg). Local 500k reruns of every 200k-capped task (21 runs, 144 sessions): half of them finished under 200k the
# second time; the sessions that really ran past 200k won +0.44 points per run, 2-submit ones past 250k ~0 (abc82100
# never solved and e12f9a14, already half right from its 200k fallback, took 77% of the tokens past 200k). Kaggle
# budget simulation (13.85M tokens per 120 tasks, tasks 0 / 20 / 40% harder; 2-submit pass 1 + single-submit repeats,
# unpruned INT and s3): 300k = +0.2 / +0.7 / +0.4 per 120 tasks over no cap, the only cap that never lost (250k -0.1 to
# +0.6, 200k -1.0 to +0.2, 400k +0.1 to +0.2), and on both passes ahead of pass 1 only (+0.1 / +0.5 / +0.4) or the
# repeats only (+0.1 / +0.1 / 0); single submit gains nothing from a cap (-0.4 to +0.2). A capped session
# (end_reason budget_tokens) keeps what it has -- its first accepted answer (2-submit), else the harness's fallback --
# and is no repeat candidate (first_tokens: finished sessions only); repeating capped tasks first cost 0.1-0.5, last
# never ran inside the budget. 0 (default) = no cap, as before.


async def run_pass(tasks: dict, llm, cfg: SessionConfig, concurrency: int,
                   workdir_base: str, sub_path: str, deadline_ts: float,
                   label: str, schedule: str = "share", quantum: int = 0,
                   order: str = "file", tail_repeats: bool = False, tail_min_left_s: float = 1800.0) -> dict:
    """Run one pass; returns {task_id: had_verified_submission}. Sessions start
    in the challenge file's order (order="cost": smallest first, the old default;
    user 2026-10-12: drop smallest-first); each finished session immediately overlays its attempts (with
    the gate, also whenever it gives its slot up). cfg.budget_seconds is a
    per-task CAP under "share" (0 = none); see arc/agent/gate.py. tail_repeats (gate): see TAIL REPEATS."""
    verdict: dict = {}
    first_tokens: dict = {}   # finished original sessions: task_id -> tokens used (the tail's ranking)
    first_secs: dict = {}     # ... -> its seconds of generation (time_seconds: waits excluded; the tail's fit)

    async def one(task: Task, budget, gate, ticket):
        # (gate: budget None -- the gate's deadline rules)
        task_cfg = SessionConfig(**{**cfg.__dict__, "budget_seconds": budget})
        try:
            task_dir = materialize_task(workdir_base, task)
            res = await run_session(task, llm, task_cfg, workdir=task_dir, gate=gate, ticket=ticket,
                                    on_bank=lambda att: atomic_overlay(sub_path, task.task_id, att))
            atomic_overlay(sub_path, task.task_id, res.attempts)
            verdict[task.task_id] = res.solved_by_submit or res.any_train_verified
            if res.end_reason in ("solved_submit", "model_stopped"):   # (one the deadline or TOKEN CAP cut: none)
                first_tokens[task.task_id] = res.tokens_used
                first_secs[task.task_id] = res.time_seconds
            given = f"budget={budget:.0f}s" if budget is not None else \
                f"yields={res.n_yields} wait={res.t_wait:.0f}s"
            print(f"[{label}] {task.task_id}: end={res.end_reason} "
                  f"verified={res.any_train_verified} tok={res.tokens_used} "
                  f"turns={res.n_llm_calls} views={res.n_view_image} "
                  f"{given} used={res.time_seconds:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001 - one task never kills the run
            print(f"[{label}] {task.task_id}: task-level error {e!r}", flush=True)

    tally = {"started": 0, "accepted": 0, "changed": 0}

    async def repeat_one(task: Task, gate, ticket):
        rcfg = SessionConfig(**{**cfg.__dict__, "budget_seconds": None, "submits": 1})   # (single submit: TAIL REPEATS)
        try:
            task_dir = materialize_task(os.path.join(workdir_base, "_repeat"), task)
            res = await run_session(task, llm, rcfg, workdir=task_dir, gate=gate, ticket=ticket,
                                    on_bank=lambda att: None)
            changed = 0
            if res.solved_by_submit:
                tally["accepted"] += 1
                changed = merge_repeat(sub_path, task.task_id, [a[0] if a else None for a in res.attempts])
                tally["changed"] += changed
            print(f"[tail] {task.task_id}: end={res.end_reason} accepted={res.solved_by_submit} "
                  f"attempt_2 changed on {changed} output(s) tok={res.tokens_used} "
                  f"(first session {first_tokens.get(task.task_id, 0)}) used={res.time_seconds:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001 - a repeat never kills the run
            print(f"[tail] {task.task_id}: task-level error {e!r}", flush=True)

    async def tail(gate, originals_done):
        repeats, taken = [], set()
        while gate.remaining() >= tail_min_left_s:
            n = gate.idle_slots()
            if n:
                for tid in tail_candidates(first_tokens, taken, first_secs, gate.remaining())[:n]:
                    taken.add(tid)
                    tally["started"] += 1
                    print(f"[tail] {tid}: repeat starts (first session {first_tokens[tid]} tokens in "
                          f"{first_secs[tid]:.0f}s, {gate.remaining() / 3600:.2f}h left)", flush=True)
                    repeats.append(asyncio.ensure_future(
                        repeat_one(tasks[tid], gate, gate.register(tid, repeat=True))))
            if originals_done() and not tail_candidates(first_tokens, taken, first_secs, gate.remaining()):
                break
            await asyncio.sleep(TAIL_POLL_S)
        await asyncio.gather(*repeats)
        print(f"[tail] repeats started {tally['started']}, accepted {tally['accepted']}, "
              f"attempt_2 changed on {tally['changed']} output(s)", flush=True)

    ordered = sorted(tasks.values(), key=task_cost) if order == "cost" else list(tasks.values())
    await schedule_tasks(ordered, one, concurrency, deadline_ts, schedule, quantum,
                         cap=cfg.budget_seconds or 0.0,
                         tail=tail if tail_repeats and schedule == "gate" else None)
    for t in ordered:
        verdict.setdefault(t.task_id, False)  # (skipped for lack of time, or a task-level error)
    return verdict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenges", required=True)
    ap.add_argument("--sub", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8017/v1")
    ap.add_argument("--model", default="qwen38_27b")
    ap.add_argument("--deadline-ts", type=float, required=True)
    ap.add_argument("--outage-s", type=float, default=1800.0,
                    help="how long a model call waits out a server outage (refused connection / HTTP 5xx) before "
                         "the session fails; 0 = 3 retries (~7 s) like any other error")
    ap.add_argument("--limit", type=int, default=None,
                    help="dry-run cap on task count (public save-run)")
    ap.add_argument("--task-seconds", type=float, default=0.0,
                    help="Per-task CAP (0 = none). Each task gets its share of the "
                         "slot-time left when it starts -- (C x (deadline - now) - "
                         "what running tasks still hold) / tasks not started, see "
                         "task_budget() -- and never runs past the deadline.")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--schedule", choices=["share", "gate"], default="share",
                    help="share: a time budget per task at its start; gate: arcagi3's "
                         "priority gate (arc/agent/gate.py)")
    ap.add_argument("--order", choices=["file", "cost"], default="file",
                    help="start order: the challenge file's (default) or smallest first (cost)")
    ap.add_argument("--gate-quantum", type=int, default=40_000,
                    help="(gate) generated tokens after which a turn's end is a break "
                         "where a waiting task can take the slot (context trims always are; "
                         "< 0: no breaks at all -- a session keeps its slot to its end)")
    ap.add_argument("--tail-repeats", action="store_true",
                    help="(gate) once every task has started and none waits, free slots run a second, "
                         "single-submit session on finished tasks (TAIL REPEATS)")
    ap.add_argument("--tail-min-left-s", type=float, default=1800.0,
                    help="no repeat starts with less than this many seconds left before the deadline")
    ap.add_argument("--submits", type=int, choices=[1, 2], default=1,
                    help="the first pass's sessions: 1 = single submit, 2 = two submissions (SessionConfig.submits); "
                         "tail repeats are single submit either way")
    ap.add_argument("--budget-tokens", type=int, default=0,
                    help="per-session cap on generated tokens, both passes (SessionConfig.budget_tokens: checked at "
                         "each turn's start); a capped session keeps its answers and gets no tail repeat; "
                         "0 = none (TOKEN CAP: 300000 with --submits 2)")
    ap.add_argument("--context-tokens", type=int, default=64_000,
                    help="the prompt's limit: over it a session trims (the oldest whole turns "
                         "go, the newest 60% stay); a session's KV stays under ~this + one "
                         "reply, so the KV pool / this ~ how many sessions run at once")
    ap.add_argument("--max-model-len", type=int, default=139264,
                    help="the server's window (vllm --max-model-len): 64k context + the 32k "
                         "reply that crosses it + its tool output + the notes turn before the trim")
    args = ap.parse_args()

    tasks = load_tasks(args.challenges)
    if args.limit:
        keep = sorted(tasks, key=lambda t: task_cost(tasks[t]))[: args.limit]
        tasks = {t: tasks[t] for t in keep}
    print(f"tasks: {len(tasks)} | deadline in "
          f"{(args.deadline_ts - time.time())/3600:.2f}h", flush=True)

    # (v14) a server outage -- the kernel's watchdog restarting vLLM, ~12 min on L4 -- is waited out for up to
    # --outage-s instead of failing every session in ~7 s (v12's 1st try / v13 = 10.00), never past the deadline
    llm = OpenAICompat(base_url=args.base_url, api_key="local-dummy",
                       model=args.model, extra_body=EXTRA_BODY,
                       outage_s=args.outage_s, give_up_at=args.deadline_ts - 120)
    base_cfg = dict(context_tokens=args.context_tokens,
                    max_model_len=args.max_model_len,
                    budget_seconds=args.task_seconds, submits=args.submits,
                    budget_tokens=args.budget_tokens or None)

    wd = os.path.join(os.path.dirname(os.path.abspath(args.sub)), "session_workdir")
    cfg = SessionConfig(**base_cfg)
    verdict = asyncio.run(run_pass(tasks, llm, cfg, args.concurrency, wd,
                                   args.sub, args.deadline_ts, "run",
                                   args.schedule, args.gate_quantum, args.order,
                                   args.tail_repeats, args.tail_min_left_s))

    left_h = (args.deadline_ts - time.time()) / 3600
    print(f"done: {sum(verdict.values())}/{len(tasks)} verified; "
          f"{left_h:.2f}h left", flush=True)
    print("SESSION_RUN_DONE", flush=True)


if __name__ == "__main__":
    main()
