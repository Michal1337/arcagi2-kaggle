"""The agentic solve loop (docs/agentic_harness_plan.md 3.1-3.5).

Per round: propose (one LLM call, perception + code in the same completion —
see the module note below) -> sandbox-verify on demos -> feedback or pool
admission. LOO gate (3.3, HarnessConfig.loo=True by default): every round
holds out one demo (rotating), shows the model only the rest, and only
admits a candidate that ALSO reproduces the held-out demo — that's the real
anti-hardcoding gate, not just a filter after the fact. `loo=False` (r6-lite,
CLI: --loo off) turns this off entirely: every demo is visible every round
and admission is plain all-demo-verified — useful for isolating what LOO
itself costs/buys, and recorded on TaskResult.loo_mode so runs stay
distinguishable. A static literal screen and an MDL (AST size) score are the
other two 3.3 defenses. One fresh restart at the K/2 checkpoint if no generic
structural belief has verified by then (see _seed_ledger). The loop also
stops the INSTANT any round clears the "solved" bar (LOO-verified when LOO
is active, else all-demo-verified) — no post-solve rounds; see the
stop-on-solve comment at the bottom of the round loop.

Deviation from the plan doc, noted here rather than buried: "perceive" is not
a separate LLM call. The plan's stage list (3.1) reads as roles within one
round, and folding perception into the propose/revise completion (ask for
reasoning, then code) keeps the loop at exactly one LLM call per round, which
is both the token-cheap choice under the 2.5 compute model and the only
design that matches a single MockLLM script entry per round (see tests).
"""

from __future__ import annotations

import ast
import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

from ..data import Task
from ..grid import Grid
from . import prompts, sandbox, select
from .ledger import BeliefLedger
from .llm import LLM, BudgetExceeded, TokenBudget

PairList = List[Tuple[Grid, Grid]]

# Generic structural hypotheses checked once via sandbox replay at task start
# (the ledger's initial "perception" — see the restart note above). Facts
# that hold seed belief-pinning in round-1 prompts without needing the model
# to author check() code itself.
_BELIEF_BANK: List[Tuple[str, str]] = [
    ("output shape equals input shape",
     "def check(inp, out):\n    return out.shape == inp.shape\n"),
    ("output shape is the input shape transposed",
     "def check(inp, out):\n    return out.shape == inp.shape[::-1]\n"),
    ("output uses only colors present in the input",
     "def check(inp, out):\n"
     "    return set(out.reshape(-1).tolist()) <= set(inp.reshape(-1).tolist())\n"),
    ("output uses exactly the same set of colors as the input",
     "def check(inp, out):\n"
     "    return set(out.reshape(-1).tolist()) == set(inp.reshape(-1).tolist())\n"),
    ("output has the same total cell count (area) as the input",
     "def check(inp, out):\n    return out.size == inp.size\n"),
    ("output height and width are each an integer multiple of the input's",
     "def check(inp, out):\n"
     "    return out.shape[0] % inp.shape[0] == 0 and out.shape[1] % inp.shape[1] == 0\n"),
]


def _seed_ledger(ledger: BeliefLedger, demos: PairList, timeout: float,
                 pool: "Optional[sandbox.SandboxPool]" = None) -> None:
    for fact, src in _BELIEF_BANK:
        ledger.add(fact, src)
    ledger.verify_all(demos, timeout=timeout, pool=pool)


def screen_literals(program_src: str, outputs: Sequence[Grid], min_len: int = 6) -> bool:
    """True iff `program_src` embeds one of `outputs` verbatim as a literal
    (whitespace-insensitive) — the cheap static anti-hardcoding check (plan
    3.3). Checked against a couple of textual encodings a copy-pasted grid
    would take; `min_len` guards tiny grids from matching by coincidence.
    """
    compact = re.sub(r"\s+", "", program_src)
    for out in outputs:
        rows_csv = ",".join("".join(str(v) for v in row) for row in out)
        py_repr = re.sub(r"\s+", "", repr(out))
        for variant in (rows_csv, py_repr):
            if len(variant) >= min_len and variant in compact:
                return True
    return False


def mdl_score(program_src: str) -> int:
    """MDL proxy: total AST node count. Unparsable source ranks worst (never
    preferred over any valid candidate) rather than crashing selection."""
    try:
        tree = ast.parse(program_src)
    except SyntaxError:
        return 10 ** 9
    return sum(1 for _ in ast.walk(tree))


@dataclass
class HarnessConfig:
    k_rounds: int = 6
    demo_timeout: float = 10.0
    # 24000 (r6-lite, was 16000, was originally 2000): dev-A's first cluster
    # run truncated 84/180 rounds at max_tokens=2000 (64 read as parse_errors
    # -- not enough headroom for reasoning + a full program); the 16000 that
    # replaced it still lost 7/30 dev tasks to MID-THINK truncation once the
    # proposer switched to a thinking-mode model whose chat template opens a
    # <think> block before any code -- the reasoning alone can burn the
    # whole cap before the final ```python block after </think> is ever
    # reached. CLI: --max-completion-tokens.
    max_completion_tokens: int = 24000
    # ~220000 (r6-lite, was 150000): enough for k_rounds=6 rounds at up to
    # 24000 completion tokens each plus prompt overhead, without being
    # effectively unbounded.
    budget_tokens: Optional[int] = 220_000
    budget_seconds: Optional[float] = None
    literal_screen_min_len: int = 6
    # LOO (3.3) on by default: every round holds out one demo (rotating) and
    # only admits a candidate that ALSO reproduces it -- the real
    # anti-hardcoding gate. off -> ALL demos visible every round
    # (held_out_idx=None always), candidates admitted on all-demo-verified +
    # the literal screen alone. CLI: --loo {on,off}.
    loo: bool = True


@dataclass
class CandidateResult:
    program_src: str
    round_idx: int
    held_out_idx: Optional[int]
    per_demo: List[Tuple[bool, object]]      # (matched, output_or_error) per demo
    all_demo_verified: bool                  # matched every demo AND not literal-flagged
    loo_verified: bool                       # all_demo_verified AND held_out_idx is not None
    literal_screen_flagged: bool
    mdl: int


@dataclass
class RoundTrace:
    round_idx: int
    is_restart: bool
    held_out_idx: Optional[int]
    prompt_tokens: int
    completion_tokens: int
    n_demos_matched: int
    n_demos: int
    all_demo_verified: bool
    loo_verified: bool
    admitted: bool
    # "parse_error" | "truncated" | "sandbox_error" | "timeout" | "literal_screen" | "mismatch" | None
    # "truncated": completion was cut off (finish_reason == 'length') before a
    #   parseable program could be recovered -- distinct from "parse_error"
    #   (the model replied in full but never produced a fenced code block).
    # "sandbox_error": the SANDBOX infra failed (queue/thread/spawn/worker
    #   error, or a queued job never got picked up before the queue-wait
    #   cap), not the candidate program -- distinct from "mismatch" (the
    #   program ran and disagreed with a demo). Conflating the two is exactly
    #   what poisoned the dev-A cluster run: a dead sandbox (and, separately,
    #   deadlines that started at SUBMISSION instead of pickup -- see
    #   sandbox.py's module docstring FIX 2) recorded n_demos_matched=0 on
    #   every round, indistinguishable from a genuinely bad program, so the
    #   revise-on-feedback loop kept "fixing" code that was never actually
    #   run.
    # "timeout": the candidate DID start running (unlike sandbox_error) but
    #   exceeded its execution deadline -- this one genuinely IS the
    #   program's fault (an infinite loop, unbounded recursion, or just too
    #   slow), so it is kept distinct from both "sandbox_error" (not the
    #   program's fault) and "mismatch" (the program ran to completion and
    #   disagreed with a demo, not a timeout) -- each calls for different
    #   feedback to the model.
    reject_reason: Optional[str]
    # True iff `src` this round came from prompts.salvage_truncated_code
    # rather than prompts.extract_code's normal rules (r6-lite) -- i.e. the
    # completion WAS cut off (finish_reason == 'length') but a program was
    # still recovered from it. Independent of reject_reason: a salvaged
    # program still goes through the normal verify path and can end up
    # admitted, or rejected as an ordinary 'mismatch'/'timeout' -- salvage
    # only ever prevents a round from being written off as pure loss.
    salvaged: bool = False


@dataclass
class TaskResult:
    task_id: str
    attempts: List[List[Optional[Grid]]]     # one [attempt1, attempt2] per test input
    pool: List[CandidateResult] = field(default_factory=list)
    trace: List[RoundTrace] = field(default_factory=list)
    tokens_used: int = 0
    time_seconds: float = 0.0
    rounds_used: int = 0
    any_all_demo_verified: bool = False
    any_loo_verified: bool = False
    rounds_to_first_verify: Optional[int] = None
    # coarse, ground-truth-free taxonomy; eval_agentic.py refines "verified"
    # into "solved" / "verified_but_wrong" once it knows the answer.
    failure_bucket: str = "never_verified"
    # infra-contamination visibility (see RoundTrace.reject_reason above):
    # a nonzero n_sandbox_errors means some rounds' verification never
    # actually ran, so this task's other metrics should be read with that
    # in mind rather than trusted at face value.
    n_sandbox_errors: int = 0
    n_truncated: int = 0
    # rounds where `src` came from salvage rather than a clean extract_code
    # parse (r6-lite) -- see RoundTrace.salvaged. A nonzero count here means
    # some of this task's programs came from a more aggressive, less
    # carefully-gated recovery than usual; still worth knowing at the
    # summary level even though a salvaged program that verifies is exactly
    # as trustworthy as any other (it went through the same sandbox replay).
    n_salvaged: int = 0
    # "ok" | "degraded" (BUG 3c): "degraded" means every belief-bank check
    # attempted during ledger seeding came back sandbox_error -- the ledger
    # is empty because the sandbox couldn't run ANY check, not because none
    # of the generic structural facts happen to hold for this task. Without
    # this flag the two situations are indistinguishable from an empty
    # ledger alone (see ledger.py's BeliefLedger.health).
    ledger_health: str = "ok"
    # "on" | "off" (r6-lite, HarnessConfig.loo) -- which admission gate this
    # run used, recorded on the result itself (not just inferred from the
    # config the caller happened to pass) so runs of different --loo modes
    # stay distinguishable downstream (eval_agentic.py's summary JSON, saved
    # traces, ad hoc analysis) without needing to thread cfg through too.
    loo_mode: str = "on"


async def solve_task(task: Task, llm: LLM, cfg: HarnessConfig = HarnessConfig(),
                     sandbox_pool: "Optional[sandbox.SandboxPool]" = None,
                     on_round: Optional[Callable[[dict], None]] = None,
                     budget: "Optional[TokenBudget]" = None) -> TaskResult:
    """Run the loop for one task.

    `sandbox_pool`, when given, routes every sandbox call (ledger seeding,
    candidate verification, test-input apply) through that persistent
    SandboxPool instead of spawning an ephemeral subprocess per call -- see
    sandbox.py's module docstring (FIX 1). None (the default) preserves the
    old spawn-per-call behavior, which is fine for tests and small runs but
    is exactly what exhausts the pid cgroup under real concurrency.

    `on_round`, when given, is called once per round (including
    parse_error/truncated/sandbox_error rounds) with a JSON-serializable
    dict: round_idx, raw_completion (the full completion text), program_src
    (or None), verify_results (per-demo {"matched", "error"}), feedback_text
    (sent to the NEXT round), ledger_state, prompt_tokens, completion_tokens,
    reject_reason. Intended for full-fidelity trace dumps (e.g.
    scripts/eval_agentic.py's --save-traces) without bloating the compact
    TaskResult.trace this function always returns.

    `budget`, when given, is the per-task TokenBudget to charge (the caller
    owns its lifetime and sizing) instead of one built here from
    cfg.budget_tokens -- the Kaggle submission kernel injects a
    BankedTokenBudget so all concurrent tasks draw from one shared global
    token bank. None (default) preserves today's per-task-cap behavior.
    """
    t0 = time.monotonic()
    demos: PairList = [(p.input, p.output) for p in task.train]
    # `budget`, when the caller injects one (e.g. the Kaggle submission
    # kernel's BankedTokenBudget, which draws from a shared global token
    # bank), is used verbatim; otherwise fall back to the per-task cap from
    # cfg (unchanged default behavior for tests / eval_agentic).
    if budget is None:
        budget = TokenBudget(cfg.budget_tokens)
    ledger = BeliefLedger()
    # sandbox calls are synchronous (subprocess join / pool submit-and-wait)
    # -- run them off-thread so a slow/killed candidate never blocks OTHER
    # tasks' progress on the same event loop (plan 2.5: "sandbox execution
    # ... never blocks the event loop").
    await asyncio.to_thread(_seed_ledger, ledger, demos, cfg.demo_timeout, sandbox_pool)

    pool: List[CandidateResult] = []
    trace: List[RoundTrace] = []
    last_src: Optional[str] = None
    last_feedback: Optional[str] = None
    rounds_to_first_verify: Optional[int] = None
    failure_bucket = "never_verified"
    rounds_used = 0
    n_sandbox_errors = 0
    n_truncated = 0
    n_salvaged = 0

    def budget_seconds_left() -> bool:
        return cfg.budget_seconds is None or (time.monotonic() - t0) < cfg.budget_seconds

    def _emit(round_idx: int, raw_completion: str, program_src: Optional[str],
              verify_results: List[dict], feedback_text: Optional[str],
              reject_reason: Optional[str], usage: dict) -> None:
        if on_round is None:
            return
        on_round({
            "round_idx": round_idx,
            "raw_completion": raw_completion,
            "program_src": program_src,
            "verify_results": verify_results,
            "feedback_text": feedback_text,
            "ledger_state": [b.fact for b in ledger.beliefs],
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "reject_reason": reject_reason,
        })

    for round_idx in range(cfg.k_rounds):
        if not budget_seconds_left():
            failure_bucket = "budget_exceeded"
            break
        rounds_used = round_idx + 1

        is_restart = False
        if round_idx == cfg.k_rounds // 2 and not ledger.beliefs:
            last_src = None
            last_feedback = None
            is_restart = True

        # LOO flag (r6-lite): off -> ALL demos visible every round, no
        # held-out demo, ever (see HarnessConfig.loo). On (default) ->
        # unchanged rotating-holdout behavior, itself only possible with
        # >=2 demos in the first place.
        held_out_idx = round_idx % len(demos) if (cfg.loo and len(demos) >= 2) else None
        visible = [d for i, d in enumerate(demos) if i != held_out_idx] if held_out_idx is not None else demos

        messages = prompts.build_prompt(task.task_id, visible, ledger.render(),
                                        feedback_text=last_feedback, prior_src=last_src)
        try:
            text, usage, finish_reason = await llm.chat(messages, cfg.max_completion_tokens, budget=budget)
        except BudgetExceeded:
            failure_bucket = "budget_exceeded"
            break

        src = prompts.extract_code(text)
        # Truncation salvage (r6-lite): extract_code found nothing AND the
        # API told us it cut the completion off -- try harder, in order,
        # before writing the round off as pure loss (see prompts.py's
        # module note above salvage_truncated_code for why these two extra
        # heuristics can recover something extract_code's stricter rules
        # can't). A recovered program flows into the SAME verify path as any
        # other round below -- reject_reason ends up whatever the normal
        # admit/mismatch/timeout/literal-screen logic decides, never forced;
        # only `salvaged=True` on the trace marks how `src` was obtained.
        salvaged = False
        if src is None and finish_reason == "length":
            src = prompts.salvage_truncated_code(text)
            if src is not None:
                salvaged = True
                n_salvaged += 1

        if src is None:
            # finish_reason == 'length' means the API told us it cut the
            # completion off -- extract_code (which recovers an unterminated
            # trailing fence) and salvage_truncated_code (last-resort, see
            # above) STILL found nothing usable, so this is a real
            # truncation loss, not just a model that forgot the ``` syntax.
            # Keep it out of "parse_error" so the two failure modes (model
            # mistake vs. token-budget mistake) are distinguishable in the
            # trace -- they call for different fixes.
            reject_reason = "truncated" if finish_reason == "length" else "parse_error"
            if reject_reason == "truncated":
                n_truncated += 1
                last_feedback = ("Your previous reply was cut off before a complete "
                                 "```python code block could be recovered (you likely "
                                 "hit the token limit). Reply again with ONLY the "
                                 "```python fenced code block for transform(grid) "
                                 "FIRST -- keep any explanation brief and after it.")
            else:
                last_feedback = ("Your reply did not contain a ```python fenced code block "
                                 "defining transform(grid). Reply again with the code.")
            trace.append(RoundTrace(round_idx, is_restart, held_out_idx,
                                    usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                                    0, len(demos), False, False, False, reject_reason))
            _emit(round_idx, text, None, [], last_feedback, reject_reason, usage)
            continue

        try:
            results = await asyncio.to_thread(
                sandbox.run_candidate, src, [i for i, _ in demos], timeout=cfg.demo_timeout, pool=sandbox_pool)
        except Exception as e:  # noqa: BLE001 - the pool/dependency raising is infra, not a program bug;
            # SandboxPool itself is designed to never raise here (submit() catches broadly and
            # returns a {"sandbox_error": ...} payload instead), but a custom/mocked pool or an
            # unanticipated failure mode should still land as sandbox_error, not crash the task.
            results = [(False, f"sandbox_error: pool raised: {e!r}")] * len(demos)

        sandbox_err = next((val for ok, val in results
                           if not ok and isinstance(val, str) and val.startswith("sandbox_error:")), None)
        if sandbox_err is not None:
            # The sandbox infra failed (queue/thread/spawn/worker error, or
            # the job never got picked up before the queue-wait cap -- see
            # sandbox.py's module docstring FIX 2), NOT the candidate
            # program -- do not let this masquerade as "0/N demos matched"
            # (a false "your program is wrong" signal into the revise loop
            # is exactly the dev-A contamination this branch exists to
            # prevent). Keep the program so the next round can retry
            # verifying it instead of losing the model's work.
            n_sandbox_errors += 1
            last_feedback = ("Verification failed due to an internal sandbox error, not "
                             "a problem with your code. Your program will be re-verified "
                             "next round; you don't need to change it unless you see a "
                             "reason to.")
            trace.append(RoundTrace(round_idx, is_restart, held_out_idx,
                                    usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                                    0, len(demos), False, False, False, "sandbox_error",
                                    salvaged=salvaged))
            _emit(round_idx, text, src,
                 [{"matched": False, "error": sandbox_err} for _ in demos],
                 last_feedback, "sandbox_error", usage)
            last_src = src
            continue

        # Distinct from sandbox_error (above): the candidate DID start
        # running -- it just exceeded its post-pickup execution deadline
        # (sandbox.py's `SandboxPool` FIX 2). That IS the program's fault
        # (infinite loop / unbounded recursion / genuinely too slow), so it
        # must never be bucketed as "sandbox_error" (not the program's
        # fault) NOR as an ordinary "mismatch" (which implies the program
        # ran to completion and simply disagreed with a demo).
        timeout_err = next((val for ok, val in results
                           if not ok and isinstance(val, str) and val.startswith("timeout:")), None)

        per_demo: List[Tuple[bool, object]] = []
        for (ok, val), (_, expected) in zip(results, demos):
            per_demo.append((bool(ok and val == expected), val))
        n_matched = sum(1 for m, _ in per_demo if m)
        all_verified = n_matched == len(demos)
        flagged = screen_literals(src, [o for _, o in demos], min_len=cfg.literal_screen_min_len)

        cand = CandidateResult(
            program_src=src, round_idx=round_idx, held_out_idx=held_out_idx, per_demo=per_demo,
            all_demo_verified=all_verified and not flagged,
            loo_verified=all_verified and not flagged and held_out_idx is not None,
            literal_screen_flagged=flagged, mdl=mdl_score(src))
        pool.append(cand)

        admitted = cand.all_demo_verified
        if admitted:
            if rounds_to_first_verify is None:
                rounds_to_first_verify = round_idx
            failure_bucket = "verified"

        reject_reason = None
        if not admitted:
            if flagged:
                reject_reason = "literal_screen"
            elif timeout_err is not None:
                reject_reason = "timeout"
            else:
                reject_reason = "mismatch"
        trace.append(RoundTrace(round_idx, is_restart, held_out_idx,
                                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0),
                                n_matched, len(demos), all_verified, cand.loo_verified,
                                admitted, reject_reason, salvaged=salvaged))

        last_src = src
        if admitted:
            last_feedback = None
        elif reject_reason == "timeout":
            # Honest, distinct feedback: this is a real problem with the
            # program's own performance/logic, not an infra hiccup -- do not
            # reuse the sandbox_error "you don't need to change anything"
            # framing, and do not show a demo-by-demo cell diff (there isn't
            # a meaningful one -- the run never finished).
            last_feedback = (
                f"Your program did not finish within the {cfg.demo_timeout:g}s time limit "
                "while checking the training examples (it may have an infinite loop, "
                "unbounded recursion, or just be too slow). This is a real problem with "
                "your program's performance or logic -- please fix it (add a base case, "
                "avoid an unbounded loop, use a more efficient approach, etc.), not an "
                "infrastructure issue.")
        else:
            last_feedback = prompts.build_feedback(demos, per_demo)
        _emit(round_idx, text, src,
             [{"matched": bool(m), "error": (v if isinstance(v, str) else None)} for m, v in per_demo],
             last_feedback, reject_reason, usage)

        # Stop-on-solve (r6-lite): break IMMEDIATELY once THIS round's
        # candidate clears the bar the current LOO config treats as
        # "solved" -- LOO-verified when LOO is actually active for this task
        # (cfg.loo and >=2 demos, i.e. holding one out is even possible),
        # else plain all-demo-verified (LOO off, per HarnessConfig.loo, or
        # the single-demo edge case where holding out the one demo would
        # leave nothing to synthesize from -- see select.py's docstring on
        # why that case is already treated as its own, weaker-but-only-
        # available tier). Replaces the old "wait for two admitted
        # candidates" rule: traces showed that rule burning a whole extra
        # LLM call re-deriving a redundant second program after an already
        # clean round-0 solve. Attempt-2 diversity now comes entirely from
        # select.py's existing pool-ranking fallback, never from extra
        # rounds spent chasing it.
        loo_active = cfg.loo and len(demos) >= 2
        solved_this_round = admitted and (cand.loo_verified if loo_active else True)
        if solved_this_round:
            break

    attempts = [await asyncio.to_thread(select.assemble_attempts, pool, p.input,
                                        timeout=cfg.demo_timeout, sandbox_pool=sandbox_pool)
               for p in task.test]

    return TaskResult(
        task_id=task.task_id, attempts=attempts, pool=pool, trace=trace,
        tokens_used=budget.used, time_seconds=time.monotonic() - t0, rounds_used=rounds_used,
        any_all_demo_verified=any(c.all_demo_verified for c in pool),
        any_loo_verified=any(c.loo_verified for c in pool),
        rounds_to_first_verify=rounds_to_first_verify, failure_bucket=failure_bucket,
        n_sandbox_errors=n_sandbox_errors, n_truncated=n_truncated, n_salvaged=n_salvaged,
        ledger_health=ledger.health, loo_mode=("on" if cfg.loo else "off"))
