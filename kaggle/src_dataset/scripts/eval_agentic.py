"""Async driver for the agentic harness (docs/agentic_harness_plan.md 2.5).

Runs `arc.agent.harness.solve_task` over N tasks concurrently against one
shared LLM client (asyncio.Semaphore(--concurrency) — this is the "several
agent loops against one vllm server" compute model), scores pass@2 with the
SAME canonicalization as scripts/eval_full_pipeline.py / arc.evaluation
(exact nested-list equality, best-of-two), and writes per-task traces plus
the plan-section-4 aggregate metrics to --out.

Sandbox execution goes through one process-wide `SandboxPool` sized to
`--concurrency` (FIX 1: see arc.agent.sandbox's module docstring) rather than
spawning a subprocess per candidate/check/apply call — that per-call spawn
pattern is what exhausted the cluster's pid cgroup on the first real run.

`--save-traces DIR`, when given, writes one JSONL file per task id under DIR
with full-fidelity per-round records (raw completion text, extracted source,
per-demo verify results, the feedback sent to the next round, ledger state,
token counts, reject_reason) — the compact `trace` embedded in --out is
unchanged and stays the quick-look summary; --save-traces is for deep
debugging a specific task's transcript.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from arc.agent import sandbox  # noqa: E402
from arc.agent.harness import HarnessConfig, TaskResult, solve_task  # noqa: E402
from arc.agent.llm import LLM, MockLLM, OpenAICompat  # noqa: E402
from arc.data import Pair, Task  # noqa: E402
from arc.grid import grids_equal  # noqa: E402

try:
    from arc.agent.llm import AnthropicLLM
except ImportError:  # pragma: no cover - anthropic not installed
    AnthropicLLM = None  # type: ignore[assignment,misc]


def _load_tasks(challenges_path: str, solutions_path: str = None) -> dict:
    with open(challenges_path, "r", encoding="utf-8") as f:
        challenges = json.load(f)
    solutions = {}
    if solutions_path is None:
        candidate = challenges_path.replace("challenges", "solutions")
        solutions_path = candidate if candidate != challenges_path and os.path.exists(candidate) else None
    if solutions_path and os.path.exists(solutions_path):
        with open(solutions_path, "r", encoding="utf-8") as f:
            solutions = json.load(f)
    tasks = {}
    for task_id, payload in challenges.items():
        train = [Pair(p["input"], p["output"]) for p in payload["train"]]
        sols = solutions.get(task_id)
        test = [Pair(p["input"], sols[i] if sols else None) for i, p in enumerate(payload["test"])]
        tasks[task_id] = Task(task_id, train, test)
    return tasks


def _thinking_extra_body(mode: str) -> Optional[dict]:
    """--enable-thinking {on,off,default} -> the OpenAICompat `extra_body` to
    send. 'default' (the CLI default) sends nothing -- whatever the vllm
    server's own default chat_template_kwargs are, unchanged. 'off'/'on'
    explicitly set chat_template_kwargs.enable_thinking, the vllm/Qwen3.x
    lever for whether the chat template opens a <think> block at all."""
    if mode == "default":
        return None
    return {"chat_template_kwargs": {"enable_thinking": mode == "on"}}


def build_llm(args: argparse.Namespace) -> LLM:
    if args.provider == "mock":
        return MockLLM(["```python\ndef transform(grid):\n    return grid\n```"])
    if args.provider == "openai":
        return OpenAICompat(base_url=args.base_url,
                            api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), model=args.model,
                            extra_body=_thinking_extra_body(args.enable_thinking))
    if args.provider == "anthropic":
        if AnthropicLLM is None:
            raise SystemExit("anthropic package not installed (`pip install anthropic`)")
        return AnthropicLLM(api_key=os.environ.get("ANTHROPIC_API_KEY"), model=args.model)
    raise SystemExit(f"unknown provider: {args.provider}")


def score_pass_at_2(attempts, test_pairs) -> dict:
    """Identical rule to arc.evaluation.score_submission: a test output is
    solved iff EITHER attempt is an exact nested-list match."""
    solved = total = 0
    for atts, pair in zip(attempts, test_pairs):
        if pair.output is None:
            continue
        total += 1
        a1, a2 = (list(atts) + [None, None])[:2]
        hit = (a1 is not None and grids_equal(a1, pair.output)) or \
              (a2 is not None and grids_equal(a2, pair.output))
        solved += int(hit)
    return {"solved": solved, "total": total}


def _open_trace_writer(save_traces_dir: Optional[str], task_id: str):
    """None when tracing is off; otherwise an `on_round` callback (see
    arc.agent.harness.solve_task) that appends one JSON line per round to
    DIR/{task_id}.jsonl, plus the open file handle (caller must close it)."""
    if save_traces_dir is None:
        return None, None
    os.makedirs(save_traces_dir, exist_ok=True)
    path = os.path.join(save_traces_dir, f"{task_id}.jsonl")
    f = open(path, "w", encoding="utf-8")

    def _on_round(record: dict) -> None:
        f.write(json.dumps(record) + "\n")
        f.flush()

    return _on_round, f


async def _run_one(task: Task, llm: LLM, cfg: HarnessConfig, sem: asyncio.Semaphore,
                   pool: "sandbox.SandboxPool", save_traces_dir: Optional[str]) -> TaskResult:
    async with sem:
        on_round, trace_file = _open_trace_writer(save_traces_dir, task.task_id)
        try:
            return await solve_task(task, llm, cfg, sandbox_pool=pool, on_round=on_round)
        except Exception as e:  # noqa: BLE001 - one task's LLM/transport failure
            # must never kill the whole run (an uncaught APITimeoutError on
            # one task cost the first VL-30B r4 its entire summary): record
            # it as an errored task and let the other 29 finish.
            print(f"[{task.task_id}] task-level error: {e!r}", file=sys.stderr, flush=True)
            return TaskResult(task_id=task.task_id,
                              attempts=[[None, None] for _ in task.test],
                              failure_bucket=f"task_error: {type(e).__name__}")
        finally:
            if trace_file is not None:
                trace_file.close()


async def _run_all(tasks: dict, llm: LLM, cfg: HarnessConfig, concurrency: int,
                   pool: "sandbox.SandboxPool", save_traces_dir: Optional[str]) -> list:
    sem = asyncio.Semaphore(concurrency)
    return await asyncio.gather(
        *(_run_one(t, llm, cfg, sem, pool, save_traces_dir) for t in tasks.values()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", required=True, help="challenges JSON path")
    ap.add_argument("--solutions", default=None, help="solutions JSON (auto-derived if omitted)")
    ap.add_argument("--provider", choices=["openai", "anthropic", "mock"], default="mock")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base_url (vllm or api.openai.com)")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--k-rounds", type=int, default=6)
    ap.add_argument("--max-completion-tokens", type=int, default=24000,
                    help="per-call completion cap (finish_reason=='length' beyond this is "
                         "recorded as reject_reason='truncated', unless prompts.py's "
                         "truncation salvage recovers something anyway -- see RoundTrace.salvaged). "
                         "24000 (was 16000): a thinking-mode proposer's chat template opens a "
                         "<think> block before any code, and reasoning alone was burning the "
                         "16000 cap mid-think on 7/30 dev tasks")
    ap.add_argument("--budget-tokens", type=int, default=220_000,
                    help="per-task token budget; ~220000 gives k_rounds=6 rounds headroom "
                         "at up to --max-completion-tokens each")
    ap.add_argument("--budget-seconds", type=float, default=None)
    ap.add_argument("--loo", choices=["on", "off"], default="on",
                    help="on (default): LOO gate active, one demo held out and rotated each "
                         "round, only a candidate that ALSO reproduces the held-out demo is "
                         "admitted (docs/agentic_harness_plan.md 3.3). off: ALL demos visible "
                         "every round, admission is plain all-demo-verified + the literal "
                         "screen. Recorded on TaskResult.loo_mode and in the summary JSON so "
                         "runs of each mode stay distinguishable.")
    ap.add_argument("--enable-thinking", choices=["on", "off", "default"], default="default",
                    help="default (default): send nothing extra, the server's own "
                         "chat_template_kwargs default applies. on/off: force "
                         "chat_template_kwargs.enable_thinking via OpenAICompat's extra_body "
                         "passthrough (--provider openai only; ignored for mock/anthropic). "
                         "Recorded in the summary JSON.")
    ap.add_argument("--pool-workers", type=int, default=None,
                    help="SandboxPool worker process count; default 2x --concurrency "
                         "(queue headroom for a concurrent submission burst -- see "
                         "arc.agent.sandbox's module docstring FIX 2 / the dev-A r2 "
                         "postmortem). Rarely needs overriding.")
    ap.add_argument("--queue-timeout", type=float, default=sandbox.DEFAULT_QUEUE_TIMEOUT,
                    help="how long a sandbox job may wait UNSTARTED in the pool's queue "
                         "before resolving as a sandbox_error (queue backlog); distinct "
                         "from each job's own (per-call) execution timeout, which only "
                         "starts counting once a worker actually picks the job up.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-traces", default=None,
                    help="directory to write full per-round JSONL traces, one file per "
                         "task id (raw completion text, extracted source, per-demo verify "
                         "results, next-round feedback, ledger state, token counts, "
                         "reject_reason). Omit to skip -- the compact --out trace is always "
                         "written regardless.")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()

    tasks = _load_tasks(args.tasks, args.solutions)
    ids = sorted(tasks)[: args.limit] if args.limit else sorted(tasks)
    tasks = {tid: tasks[tid] for tid in ids}

    llm = build_llm(args)
    cfg = HarnessConfig(k_rounds=args.k_rounds, max_completion_tokens=args.max_completion_tokens,
                        budget_tokens=args.budget_tokens, budget_seconds=args.budget_seconds,
                        loo=(args.loo == "on"))

    # One process-wide worker pool. Default sized to 2x --concurrency, not
    # 1x (dev-A r2 fix, ride-along (d)): a pool sized to EXACTLY the
    # concurrency has no queue headroom for a burst of simultaneous
    # submissions (e.g. all N in-flight tasks' ledger-seeding checks landing
    # at once), which is exactly the condition that starved queued jobs
    # under the old submission-time deadline (see FIX 2 in
    # arc.agent.sandbox's module docstring). Startup runs a self-test
    # (BUG 3a) that raises loudly here -- before any real task is attempted
    # -- if the pool is systemically broken, instead of quietly producing a
    # run where every job "times out".
    pool_workers = args.pool_workers if args.pool_workers is not None else max(1, args.concurrency) * 2
    t0 = time.time()
    with sandbox.SandboxPool(n_workers=pool_workers, queue_timeout=args.queue_timeout) as pool:
        results = asyncio.run(_run_all(tasks, llm, cfg, args.concurrency, pool, args.save_traces))
        respawns = pool.respawn_count
        jobs_resolved_normally = pool.jobs_resolved_normally
        jobs_resolved_by_watchdog = pool.jobs_resolved_by_watchdog
    wall = time.time() - t0

    per_task = {}
    n_solved = n_total = n_any_verified = n_any_loo = 0
    n_sandbox_errors = n_truncated = n_salvaged = n_ledger_degraded = 0
    tokens_sum = 0
    rounds_hist: dict = {}
    for task_id, res in zip(tasks, results):
        score = score_pass_at_2(res.attempts, tasks[task_id].test)
        n_solved += score["solved"]
        n_total += score["total"]
        n_any_verified += int(res.any_all_demo_verified)
        n_any_loo += int(res.any_loo_verified)
        tokens_sum += res.tokens_used
        n_sandbox_errors += res.n_sandbox_errors
        n_truncated += res.n_truncated
        n_salvaged += res.n_salvaged
        n_ledger_degraded += int(res.ledger_health == "degraded")
        if res.rounds_to_first_verify is not None:
            key = str(res.rounds_to_first_verify)
            rounds_hist[key] = rounds_hist.get(key, 0) + 1

        bucket = res.failure_bucket
        if bucket == "verified":
            bucket = "solved" if score["total"] and score["solved"] == score["total"] else "verified_but_wrong"

        per_task[task_id] = {
            "attempts": res.attempts,
            "solved": score["solved"], "total": score["total"],
            "any_all_demo_verified": res.any_all_demo_verified,
            "any_loo_verified": res.any_loo_verified,
            "rounds_to_first_verify": res.rounds_to_first_verify,
            "rounds_used": res.rounds_used,
            "tokens_used": res.tokens_used,
            "time_seconds": res.time_seconds,
            "failure_bucket": bucket,
            "n_pool": len(res.pool),
            "n_sandbox_errors": res.n_sandbox_errors,
            "n_truncated": res.n_truncated,
            "n_salvaged": res.n_salvaged,
            "ledger_health": res.ledger_health,
            "loo_mode": res.loo_mode,
            "trace": [asdict(t) for t in res.trace],
        }

    n_tasks = len(tasks)
    n_pool_jobs = jobs_resolved_normally + jobs_resolved_by_watchdog
    watchdog_fraction = jobs_resolved_by_watchdog / n_pool_jobs if n_pool_jobs else 0.0
    summary = {
        "n_tasks": n_tasks,
        "pass_at_2": n_solved / n_total if n_total else 0.0,
        "solved_outputs": n_solved, "total_outputs": n_total,
        "frac_any_all_demo_verified": n_any_verified / n_tasks if n_tasks else 0.0,
        "frac_any_loo_verified": n_any_loo / n_tasks if n_tasks else 0.0,
        "rounds_to_first_verify_hist": rounds_hist,
        "avg_tokens_per_task": tokens_sum / n_tasks if n_tasks else 0.0,
        "wall_seconds": wall,
        # infra-contamination visibility (FIX 1/2): nonzero here means some
        # rounds' verification never ran, or some completions were cut off --
        # read the other metrics with that in mind, don't just trust pass@2.
        "n_sandbox_errors": n_sandbox_errors,
        "n_truncated": n_truncated,
        "n_salvaged": n_salvaged,
        "n_ledger_degraded": n_ledger_degraded,
        "sandbox_pool_respawns": respawns,
        # r6-lite run-mode bookkeeping, so a results.json is self-describing
        # without needing the invoking command line alongside it.
        "loo_mode": args.loo,
        "enable_thinking": args.enable_thinking,
        # pool health telemetry (BUG 3b): jobs the watchdog had to resolve
        # (post-pickup execution timeout OR queue-backlog) vs. jobs that
        # completed the normal way. A high watchdog_resolved_fraction means
        # the SANDBOX POOL is unhealthy, independent of whether individual
        # candidate programs were ever actually wrong.
        "jobs_resolved_normally": jobs_resolved_normally,
        "jobs_resolved_by_watchdog": jobs_resolved_by_watchdog,
        "watchdog_resolved_fraction": watchdog_fraction,
    }
    if watchdog_fraction > 0.05:
        print(f"\n{'!' * 78}\n"
             f"WARNING: {watchdog_fraction:.1%} of sandbox jobs ({jobs_resolved_by_watchdog}/"
             f"{n_pool_jobs}) were resolved by the watchdog (execution timeout or queue "
             f"backlog), not normal completion. This usually means the sandbox pool itself "
             f"is unhealthy (dead/slow/overloaded workers) -- see sandbox_pool_respawns, "
             f"jobs_resolved_by_watchdog, and n_sandbox_errors in the summary below before "
             f"trusting pass@2 on this run.\n{'!' * 78}\n", file=sys.stderr)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "tasks": per_task}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
