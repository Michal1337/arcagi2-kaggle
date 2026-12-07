"""Async driver for the FREEFORM session harness (arc.agent.session) — the
successor to scripts/eval_agentic.py's constrained-loop driver, with the same
concurrency model (N sessions against one shared LLM client behind an
asyncio.Semaphore), the same scoring (pass@2, exact nested-list equality,
best-of-two — reused from eval_agentic), and the same health-metrics
discipline in the summary JSON.

Differences that are the point:
  - file contract: every task gets workdir/<task_id>/task.json (train pairs
    + test inputs, NEVER solutions) via arc.agent.session.materialize_task,
    and its session — sandbox worker cwd included — is rooted there. The
    model's candidate programs are FILES in that dir (write_file/edit_file;
    test_program/submit take a path, default transform.py).
  - sandbox: one dedicated single-worker SessionPool PER SESSION (it verifies
    candidates; each run_python call is a new process of its own, pyrun.py),
    not one shared pool — live
    processes stay bounded by --concurrency, and each pool's health counters
    are aggregated into the summary.
  - NATIVE tool calling only: the model's own trained tool-call format,
    parsed server-side (serve vllm with --enable-auto-tool-choice
    --tool-call-parser hermes). There is no text/fenced-block fallback; a
    malformed native call is answered with a per-call parse-error result
    and counted (n_malformed_calls per task + summary total/fraction).
  - --preserve-thinking {on,off,default}: chat_template_kwargs passthrough
    (multi-turn thinking-model lever), same extra_body mechanism as
    eval_agentic's --enable-thinking.
  - --context-tokens N: the prompt's limit -- over it the session TRIMS: the
    oldest whole turns go, the newest 60% stay (arc.agent.session's CONTEXT
    TRIMS). Past reasoning is otherwise always resent. --max-model-len:
    the server's window, which caps each turn's reply after the prompt.
  - --solutions stays optional: without it the run is UNSCORED (attempts +
    telemetry only), for datasets whose answers we don't hold.

Building/running this driver does not call anything by itself — all model
traffic happens only when it is invoked against a live endpoint.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
import time
import traceback
from dataclasses import asdict, replace
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arc.agent.gate import schedule_tasks, task_cost  # noqa: E402
from arc.agent.llm import LLM, MockLLM, OpenAICompat  # noqa: E402
from arc.agent.session import (SessionConfig, SessionResult, materialize_task,  # noqa: E402
                               run_session)
from arc.data import Task  # noqa: E402
from eval_agentic import _load_tasks, score_pass_at_2  # noqa: E402

try:
    from arc.agent.llm import AnthropicLLM
except ImportError:  # pragma: no cover - anthropic not installed
    AnthropicLLM = None  # type: ignore[assignment,misc]


# Qwen3.8 model-card sampling recommendations, per mode. The shipped
# generation_config.json carries only the THINKING-mode values (temp 1.0 /
# top_p 0.95 / top_k 20) and vllm applies it to every request -- so a
# think-off run that sends no sampling params runs the instruct mode on
# thinking-mode sampling, with presence_penalty 0 instead of the recommended
# 1.5. Qwen documents 1.5 precisely because non-thinking mode otherwise
# repetition-loops (fair-slice postmortem: a session emitting byte-identical
# rewrites three times in a row).
_SAMPLING_PRESETS = {
    # temperature 0.6, not the card's 1.0: OUR FIXED SETTING (user 2026-10-11) -- Eden eval-120, same harness:
    # 0.6 scored 103.83 / 100 solved at 80k tokens/task vs 1.0's 101.17 and 97.00 at 84-89k (greedy 101.67)
    "thinking": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 0.0, "repetition_penalty": 1.0},
    "instruct": {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "min_p": 0.0,
                 "presence_penalty": 1.5, "repetition_penalty": 1.0},
}


def _resolve_sampling_preset(sampling_mode: str, enable_mode: str) -> Optional[dict]:
    """--sampling {auto,thinking,instruct,server} -> the sampling-param dict
    to merge into extra_body (None for 'server': send nothing, the model's
    generation_config.json defaults apply -- the pre-fix behavior). 'auto'
    derives the mode from --enable-thinking: off -> instruct; on OR default ->
    thinking (Qwen3.x hybrid templates default enable_thinking to true)."""
    if sampling_mode == "server":
        return None
    if sampling_mode == "auto":
        sampling_mode = "instruct" if enable_mode == "off" else "thinking"
    return dict(_SAMPLING_PRESETS[sampling_mode])


def _merged_thinking_extra_body(preserve_mode: str, enable_mode: str,
                                reasoning_effort: str = "default",
                                sampling_mode: str = "auto",
                                temperature: Optional[float] = None) -> Optional[dict]:
    """Merge --preserve-thinking / --enable-thinking / --reasoning-effort into
    chat_template_kwargs, plus the mode-aware sampling preset, into one
    extra_body ('default' everywhere + 'server' sampling -> None: the
    server's own defaults apply, unchanged -- same convention as
    eval_agentic)."""
    kwargs = {}
    if preserve_mode != "default":
        kwargs["preserve_thinking"] = preserve_mode == "on"
    if enable_mode != "default":
        kwargs["enable_thinking"] = enable_mode == "on"
    if reasoning_effort != "default":
        kwargs["reasoning_effort"] = reasoning_effort
    body: dict = {}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    sampling = _resolve_sampling_preset(sampling_mode, enable_mode)
    if sampling is not None:
        body.update(sampling)
    if temperature is not None:          # --temperature overrides the preset's (0 = greedy)
        body["temperature"] = temperature
    return body or None


def build_llm(args: argparse.Namespace) -> LLM:
    if args.provider == "mock":
        # Offline smoke path: write the identity program to transform.py,
        # then submit it by path (exercises the whole write/read/verify/
        # register/select pipeline), then a DONE reply ends the session
        # (soft landing: a bare toolless reply would only be nudged).
        identity = "def transform(grid):\n    return grid"
        return MockLLM([{"tool_calls": [{"name": "write_file",
                                         "arguments": {"path": "transform.py",
                                                       "content": identity}}]},
                        {"tool_calls": [{"name": "submit", "arguments": {}}]},
                        {"content": "DONE"}])
    if args.provider == "openai":
        return OpenAICompat(base_url=args.base_url,
                            api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"), model=args.model,
                            extra_body=_merged_thinking_extra_body(args.preserve_thinking,
                                                                   args.enable_thinking,
                                                                   args.reasoning_effort,
                                                                   args.sampling,
                                                                   args.temperature))
    if args.provider == "anthropic":
        if AnthropicLLM is None:
            raise SystemExit("anthropic package not installed (`pip install anthropic`)")
        return AnthropicLLM(api_key=os.environ.get("ANTHROPIC_API_KEY"), model=args.model)
    raise SystemExit(f"unknown provider: {args.provider}")


def _write_trace(save_traces_dir: str, res: SessionResult) -> None:
    """Full-fidelity per-task trace: the complete conversation (intro, every
    assistant turn incl. tool calls, every tool result), the registry with
    program sources and verification records, and the tool-event stream."""
    os.makedirs(save_traces_dir, exist_ok=True)
    path = os.path.join(save_traces_dir, f"{res.task_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(asdict(res), f, indent=2, default=str)


async def _run_one(task: Task, llm: LLM, cfg: SessionConfig, sem,
                   workdir_base: Optional[str], save_traces_dir: Optional[str],
                   gate=None, ticket=None) -> SessionResult:
    async with (sem or contextlib.nullcontext()):
        try:
            task_dir = materialize_task(workdir_base, task) if workdir_base else None
            res = await run_session(task, llm, cfg, workdir=task_dir, gate=gate, ticket=ticket)
        except Exception as e:  # noqa: BLE001 - one task's infra failure must
            # never kill the whole run (eval_agentic's VL-30B r4 lesson).
            print(f"[{task.task_id}] task-level error: {e!r}", file=sys.stderr, flush=True)
            res = SessionResult(task_id=task.task_id,
                                attempts=[[None, None] for _ in task.test],
                                end_reason="task_error",
                                error_text="".join(traceback.format_exception(
                                    type(e), e, e.__traceback__)).rstrip("\n"),
                                failure_bucket=f"task_error: {type(e).__name__}")
        if save_traces_dir is not None:
            try:
                _write_trace(save_traces_dir, res)
            except Exception as e:  # noqa: BLE001 - a broken trace write is not worth the task
                print(f"[{task.task_id}] trace write failed: {e!r}", file=sys.stderr, flush=True)
        return res


async def _run_all(tasks: dict, llm: LLM, cfg: SessionConfig, concurrency: int,
                   workdir_base: Optional[str], save_traces_dir: Optional[str],
                   schedule: str = "fixed", window: Optional[float] = None,
                   quantum: int = 0) -> list:
    """fixed: every task gets cfg.budget_seconds, `concurrency` at once, in id order. share / gate: the
    Kaggle runner's schedules (arc/agent/gate.py) over one window of `window` seconds from now, smallest
    task first -- an A/B of the two at the submission's shape."""
    if schedule == "fixed":
        sem = asyncio.Semaphore(concurrency)
        return await asyncio.gather(
            *(_run_one(t, llm, cfg, sem, workdir_base, save_traces_dir) for t in tasks.values()))

    async def one(task, budget, gate, ticket):
        return await _run_one(task, llm, replace(cfg, budget_seconds=budget), None,
                              workdir_base, save_traces_dir, gate=gate, ticket=ticket)

    order = sorted(tasks.values(), key=task_cost)
    done = await schedule_tasks(order, one, concurrency, time.time() + window, schedule, quantum)
    by_id = {t.task_id: r for t, r in zip(order, done)}
    return [by_id[tid] or SessionResult(task_id=tid, attempts=[[None, None] for _ in tasks[tid].test],
                                        end_reason="not_started", failure_bucket="budget_exceeded")
            for tid in tasks]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", required=True, help="challenges JSON path")
    ap.add_argument("--solutions", default=None,
                    help="solutions JSON (auto-derived if omitted; missing -> UNSCORED run)")
    ap.add_argument("--provider", choices=["openai", "anthropic", "mock"], default="mock")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible base_url (vllm or api.openai.com)")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--budget-seconds", type=float, default=2800.0,
                    help="THE per-task budget: wall-clock seconds, enforced SILENTLY (the "
                         "model is never told). Time, not tokens -- tokens are counted "
                         "(tokens_used), never capped. 2800 = the Kaggle fair share.")
    ap.add_argument("--budget-tokens", type=int, default=0,
                    help="per-task budget in GENERATED tokens instead of time (0 = off): checked at each turn's "
                         "start (a started turn finishes), and --budget-seconds is ignored then (no time "
                         "limit) - a score independent of the server's speed")
    ap.add_argument("--submits", type=int, choices=[1, 2], default=1,
                    help="1 = single submit (the first accepted program ends the session; slot 2 is the "
                         "selection's); 2 = v18's two submissions (SessionConfig.submits)")
    ap.add_argument("--schedule", choices=["fixed", "share", "gate"], default="fixed",
                    help="fixed: --budget-seconds per task. share / gate: the Kaggle runner's "
                         "schedules over ONE window (--window-seconds), smallest task first: share = "
                         "a budget per task at its start, gate = arcagi3's priority gate "
                         "(arc/agent/gate.py). --budget-seconds is ignored then.")
    ap.add_argument("--window-seconds", type=float, default=None,
                    help="(share / gate) the run's deadline, seconds from its start")
    ap.add_argument("--gate-quantum", type=int, default=40_000,
                    help="(gate) generated tokens after which a turn's end is a break")
    ap.add_argument("--max-completion-tokens", type=int, default=32768,
                    help="per-turn generation cap -- headroom so long thinks can finish "
                         "and reach their tool call, not a pressure knob; total spend is "
                         "governed by --budget-seconds. --max-model-len is sized for it")
    ap.add_argument("--max-turns", type=int, default=0,
                    help="per-task LLM-call cap, enforced SILENTLY; 0 (default) = none -- the time budget "
                         "is the limit (200 until 2026-10-19 ended 0 of 4,282 v12 sessions)")
    ap.add_argument("--toolless-ends", choices=["on", "off"], default="off",
                    help="on: the second consecutive toolless reply ends the session (843554f3); off (default): "
                         "every toolless reply gets the nudge, only DONE or time end it (SessionConfig.toolless_ends)")
    ap.add_argument("--preserve-thinking", choices=["on", "off", "default"], default="default",
                    help="chat_template_kwargs.preserve_thinking passthrough (--provider "
                         "openai only). NOTE the Qwen3.8 template defaults this to TRUE "
                         "and ALWAYS keeps reasoning for turns after the last user "
                         "message regardless -- in tool sessions (one intro user message) "
                         "the kwarg is therefore nearly inert; the harness resends past "
                         "reasoning until a context trim drops it.")
    ap.add_argument("--enable-thinking", choices=["on", "off", "default"], default="default",
                    help="default: the server template's own default applies. on/off: force "
                         "chat_template_kwargs.enable_thinking (the Qwen3.x think-mode "
                         "switch) via the same extra_body passthrough; merged with "
                         "--preserve-thinking when both are non-default.")
    ap.add_argument("--reasoning-effort", choices=["xhigh", "medium", "low", "default"],
                    default="xhigh",
                    help="Qwen3.8 thinking-depth dial (chat_template_kwargs.reasoning_effort; "
                         "template default is xhigh). Only meaningful with thinking enabled. "
                         "default: omit, the template's own default applies.")
    ap.add_argument("--sampling", choices=["auto", "thinking", "instruct", "server"],
                    default="auto",
                    help="sampling-parameter preset per the Qwen3.8 model card. auto "
                         "(default): derive from --enable-thinking (off -> instruct preset "
                         "temp 0.7/top_p 0.80/presence 1.5; on/default -> thinking preset "
                         "temp 0.6 (ours; the card says 1.0)/top_p 0.95/presence 0). server: send nothing and inherit "
                         "the model's generation_config.json (which ships ONLY thinking-mode "
                         "values -- wrong for think-off runs).")
    ap.add_argument("--temperature", type=float, default=None,
                    help="overrides the --sampling preset's temperature (0 = greedy); default: the preset's")
    ap.add_argument("--context-tokens", type=int, default=64_000,
                    help="the prompt's limit: over it the session trims -- the oldest "
                         "whole turns go, the newest 60%% stay. A session's KV stays under "
                         "~this + one reply, so it sets how many sessions fit the pool.")
    ap.add_argument("--max-model-len", type=int, default=139_264,
                    help="the server's window (vllm --max-model-len); each turn's reply is "
                         "capped to what fits after the prompt. 139,264 = 64k context + the "
                         "32k reply that crosses it + its tool output + the notes turn before "
                         "the trim")
    ap.add_argument("--exec-timeout", type=float, default=30.0,
                    help="run_python post-pickup execution deadline (seconds)")
    ap.add_argument("--verify-timeout", type=float, default=10.0,
                    help="test_program/submit verification deadline (seconds)")
    ap.add_argument("--workdir", default=None,
                    help="base dir for the one-problem-one-file contract "
                         "(workdir/<task_id>/task.json, train+test inputs only, never "
                         "solutions). Default: 'session_workdir' next to --out.")
    ap.add_argument("--final-feedback", choices=["on", "off"], default="off",
                    help="after each session, one more turn without tools asking the model what in the "
                         "harness helped or hindered (outside the session's budget; per-task record "
                         "'feedback' + the trace). arcagi3's final feedback, adapted.")
    ap.add_argument("--preview-images", choices=["on", "off"], default="off",
                    help="on: the training pairs' pictures in a message right after the task text "
                         "(SessionConfig.preview_images)")
    ap.add_argument("--trim-fixed", choices=["on", "off"], default="off",
                    help="on: the system prompt, task message, trim note and tools count against "
                         "trim_keep x context (a trim lands at trim_keep of the limit) (SessionConfig.trim_fixed)")
    ap.add_argument("--grid-runs", choices=["on", "off"], default="on",
                    help="off: no runs list under the sparse task grids (SessionConfig.grid_runs)")
    ap.add_argument("--trim-keep", type=float, default=0.6,
                    help="what a context trim keeps: the newest whole turns up to this fraction of "
                         "--context-tokens (default 0.6)")
    ap.add_argument("--drop-notes-turn", action="store_true",
                    help="at the trim after a notes request, the request and a notes-only answer leave the "
                         "context (default: kept; with it 64k scored 90 vs 97/120 on Eden)")
    ap.add_argument("--drop-notes-turn-all", action="store_true",
                    help="at the trim after a notes request, the request and its whole answering turn leave the "
                         "context, whatever that turn called (SessionConfig.drop_notes_turn_all)")
    ap.add_argument("--notes-turn-only", nargs="?", const="on", choices=["on", "off"], default="on",
                    help="on (default): the pre-trim notes request says the conversation is compacted after this "
                         "turn and only the notes tool runs in it; other calls are answered 'not run'; off = the "
                         "a5377572 request (SessionConfig.notes_turn_only)")
    ap.add_argument("--notes-turn-all-tools", choices=["on", "off"], default="off",
                    help="on: the pre-trim request says the notes are a MUST and every other call of that turn runs "
                         "too; off (default, = v12): --notes-turn-only decides (SessionConfig.notes_turn_all_tools)")
    ap.add_argument("--summary-last", choices=["on", "off"], default="on",
                    help="on (default): after a trim, one fixed line, the kept turns, then the state summary (notes "
                         "unless kept, files, programs checked, accepted answers); off = the 843554f3 trim note "
                         "before the kept turns (SessionConfig.summary_last)")
    ap.add_argument("--trim-note-notes", choices=["on", "off"], default="off",
                    help="off (default): the note after a trim leaves out notes.md when a kept notes(text=...) "
                         "turn already wrote exactly it; on = always in the note (SessionConfig.trim_note_notes)")
    ap.add_argument("--no-auto-capture", action="store_true",
                    help="disable the silent server-side verify+register of every "
                         "written transform .py version (tier 'auto'); with it off, "
                         "the registry only sees what the model routes through "
                         "test_program/submit")
    ap.add_argument("--task-ids", default=None,
                    help="comma-separated task ids to run (each must exist in --tasks); "
                         "applied before --limit. For curated slices -- e.g. the fair "
                         "slice -- instead of sorted-prefix selection.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-traces", default=None,
                    help="directory for full per-task session traces (one JSON per task: "
                         "complete conversation, registry with sources + verification "
                         "records, tool events). Omit to skip.")
    ap.add_argument("--out", default="results_session.json")
    args = ap.parse_args()

    if args.schedule != "fixed" and not args.window_seconds:
        sys.exit("--schedule share/gate needs --window-seconds")
    tasks = _load_tasks(args.tasks, args.solutions)
    if args.task_ids:
        want = [t.strip() for t in args.task_ids.split(",") if t.strip()]
        missing = sorted(set(want) - set(tasks))
        if missing:
            sys.exit(f"--task-ids not present in --tasks: {missing}")
        tasks = {tid: tasks[tid] for tid in want}
    ids = sorted(tasks)[: args.limit] if args.limit else sorted(tasks)
    tasks = {tid: tasks[tid] for tid in ids}

    llm = build_llm(args)
    cfg = SessionConfig(exec_timeout=args.exec_timeout, verify_timeout=args.verify_timeout,
                        max_completion_tokens=args.max_completion_tokens,
                        budget_seconds=None if args.budget_tokens else args.budget_seconds,
                        budget_tokens=args.budget_tokens or None,
                        submits=args.submits,
                        max_turns=args.max_turns or None,
                        toolless_ends=(args.toolless_ends == "on"),
                        auto_capture=not args.no_auto_capture,
                        context_tokens=args.context_tokens,
                        max_model_len=args.max_model_len,
                        preview_images=(args.preview_images == "on"),
                        grid_runs=(args.grid_runs == "on"),
                        trim_fixed=(args.trim_fixed == "on"),
                        drop_notes_turn=args.drop_notes_turn,
                        drop_notes_turn_all=args.drop_notes_turn_all,
                        trim_note_notes=(args.trim_note_notes == "on"),
                        notes_turn_only=(args.notes_turn_only == "on"),
                        notes_turn_all_tools=(args.notes_turn_all_tools == "on"),
                        summary_last=(args.summary_last == "on"),
                        trim_keep=args.trim_keep,
                        final_feedback=(args.final_feedback == "on"))
    workdir_base = args.workdir
    if workdir_base is None:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        workdir_base = os.path.join(out_dir, "session_workdir")

    t0 = time.time()
    results = asyncio.run(_run_all(tasks, llm, cfg, args.concurrency,
                                   workdir_base, args.save_traces,
                                   args.schedule, args.window_seconds, args.gate_quantum))
    wall = time.time() - t0

    per_task = {}
    n_solved = n_total = n_any_verified = n_solved_by_submit = 0
    n_trims = n_task_errors = 0
    tokens_sum = llm_calls_sum = tool_calls_sum = malformed_sum = 0
    pool_respawns = jobs_normal = jobs_watchdog = 0
    end_reasons: dict = {}
    for task_id, res in zip(tasks, results):
        score = score_pass_at_2(res.attempts, tasks[task_id].test)
        n_solved += score["solved"]
        n_total += score["total"]
        n_any_verified += int(res.any_train_verified)
        n_solved_by_submit += int(res.solved_by_submit)
        n_trims += sum(t["kind"] in ("trim", "cut") for t in res.trims)
        n_task_errors += int(res.end_reason == "task_error")
        tokens_sum += res.tokens_used
        llm_calls_sum += res.n_llm_calls
        tool_calls_sum += res.n_tool_calls
        malformed_sum += res.n_malformed_calls
        pool_respawns += res.pool_respawns
        jobs_normal += res.pool_jobs_resolved_normally
        jobs_watchdog += res.pool_jobs_resolved_by_watchdog
        end_reasons[res.end_reason] = end_reasons.get(res.end_reason, 0) + 1

        bucket = res.failure_bucket
        if bucket == "verified" and score["total"]:
            bucket = "solved" if score["solved"] == score["total"] else "verified_but_wrong"

        per_task[task_id] = {
            "attempts": res.attempts,
            "solved": score["solved"], "total": score["total"],
            "any_train_verified": res.any_train_verified,
            "solved_by_submit": res.solved_by_submit,
            "end_reason": res.end_reason,
            "failure_bucket": bucket,
            "tokens_used": res.tokens_used,
            "time_seconds": res.time_seconds,
            "t_llm": round(res.t_llm, 2), "t_tools": round(res.t_tools, 2),
            "t_images": round(res.t_images, 2), "t_select": round(res.t_select, 2),
            "t_pool_start": round(res.t_pool_start, 2),
            "n_llm_calls": res.n_llm_calls,
            "n_tool_calls": res.n_tool_calls,
            "n_run_python": res.n_run_python,
            "n_write_file": res.n_write_file,
            "n_edit_file": res.n_edit_file,
            "n_test_program": res.n_test_program,
            "n_submit": res.n_submit,
            "n_malformed_calls": res.n_malformed_calls,
            "n_registered": len(res.registry),
            "n_auto_captures": res.n_auto_captures,
            "n_view_image": res.n_view_image,
            "n_notes": res.n_notes,
            "n_run_programs": res.n_run_programs,
            "n_trim_requests": res.n_trim_requests, "n_trim_notes": res.n_trim_notes,
            "n_yields": res.n_yields, "t_wait": round(res.t_wait, 1),
            "n_trims": sum(t["kind"] in ("trim", "cut") for t in res.trims),
            "pool_respawns": res.pool_respawns,
        }
        if res.error_text:
            per_task[task_id]["error_text"] = res.error_text
        if res.feedback is not None:
            per_task[task_id]["feedback"] = res.feedback

    n_tasks = len(tasks)
    n_pool_jobs = jobs_normal + jobs_watchdog
    watchdog_fraction = jobs_watchdog / n_pool_jobs if n_pool_jobs else 0.0
    scored = n_total > 0
    summary = {
        "n_tasks": n_tasks,
        "scored": scored,
        "pass_at_2": (n_solved / n_total) if scored else None,
        "solved_outputs": n_solved, "total_outputs": n_total,
        "frac_any_train_verified": n_any_verified / n_tasks if n_tasks else 0.0,
        "n_solved_by_submit": n_solved_by_submit,
        "end_reasons": end_reasons,
        "avg_tokens_per_task": tokens_sum / n_tasks if n_tasks else 0.0,
        "avg_llm_calls_per_task": llm_calls_sum / n_tasks if n_tasks else 0.0,
        "avg_tool_calls_per_task": tool_calls_sum / n_tasks if n_tasks else 0.0,
        # malformed-call rate: how well the model speaks its own trained
        # tool-call format (each malformed call was answered with a per-call
        # parse-error result; the session continued).
        "n_malformed_calls": malformed_sum,
        "malformed_call_fraction": (malformed_sum / tool_calls_sum) if tool_calls_sum else 0.0,
        "n_trims": n_trims,
        "n_task_errors": n_task_errors,
        "wall_seconds": wall,
        "preserve_thinking": args.preserve_thinking,
        "context_tokens": args.context_tokens,
        "max_model_len": args.max_model_len,
        "enable_thinking": args.enable_thinking,
        "reasoning_effort": args.reasoning_effort,
        "sampling": args.sampling,
        "sampling_params": {**(_resolve_sampling_preset(args.sampling, args.enable_thinking) or {}),
                            **({"temperature": args.temperature} if args.temperature is not None else {})},
        # pool health telemetry, aggregated over every session's dedicated
        # pool (same reading as eval_agentic: a high watchdog fraction means
        # the SANDBOX side is unhealthy, independent of model quality).
        "sandbox_pool_respawns": pool_respawns,
        "jobs_resolved_normally": jobs_normal,
        "jobs_resolved_by_watchdog": jobs_watchdog,
        "watchdog_resolved_fraction": watchdog_fraction,
    }
    if watchdog_fraction > 0.05:
        print(f"\n{'!' * 78}\n"
              f"WARNING: {watchdog_fraction:.1%} of sandbox jobs ({jobs_watchdog}/{n_pool_jobs}) "
              f"were resolved by the watchdog (execution timeout or queue backlog), not "
              f"normal completion. This usually means the sandbox side is unhealthy -- see "
              f"sandbox_pool_respawns in the summary before trusting "
              f"pass@2 on this run.\n{'!' * 78}\n", file=sys.stderr)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "tasks": per_task}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
