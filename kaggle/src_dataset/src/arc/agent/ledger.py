"""Per-task belief ledger: verified sub-facts pinned into later prompts.

Schema's belief-by-belief accumulation (docs/agentic_harness_plan.md 3.1/3.4).
A belief is a human-readable fact plus a tiny `check(inp, out) -> bool`
program; it is never trusted directly — `verify_all` replays every check
through the sandbox (same killable-subprocess path as candidate programs) and
drops any belief that doesn't hold on EVERY demo pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ..grid import Grid
from . import sandbox

# A tautology: mathematically must come back True for every demo pair,
# through any working sandbox. Used by `verify_all` as a canary (BUG 3c) --
# see its docstring. Deliberately reuses the exact same `sandbox.run_check`
# path as every real belief, so it is only ever a signal about the sandbox's
# health, never about anything belief-specific.
_CANARY_CHECK_SRC = "def check(inp, out):\n    return True\n"


@dataclass
class Belief:
    fact: str        # human-readable statement, e.g. "output dims == input dims"
    check_src: str    # source of `def check(inp, out): ...` (inp/out are numpy arrays)


class BeliefLedger:
    def __init__(self) -> None:
        self.beliefs: List[Belief] = []
        # "ok" | "degraded" (dev-A r2 fix, BUG 3c): set by `verify_all`.
        # `beliefs` ending up empty is ambiguous on its own -- it means
        # either "the sandbox couldn't run any check" (an infra failure the
        # r2 run never surfaced) or "none of the generic structural facts
        # in _BELIEF_BANK happen to hold for this task" (a legitimate,
        # informative empty ledger). `health` disambiguates the two.
        self.health: str = "ok"

    def add(self, fact_str: str, check_fn_source: str) -> None:
        self.beliefs.append(Belief(fact_str, check_fn_source))

    def verify_all(self, demos: Sequence[Tuple[Grid, Grid]],
                   timeout: float = sandbox.DEFAULT_TIMEOUT,
                   pool: "Optional[sandbox.SandboxPool]" = None) -> None:
        """Keep only beliefs whose check returns True on every demo pair.
        `pool`, when given, routes each check through that persistent
        SandboxPool instead of spawning an ephemeral subprocess (see
        sandbox.py's module docstring) -- only `pool.run_check` is required,
        the same duck-type contract `sandbox.run_check` has always had, so
        any pool-like object usable elsewhere in the harness works here too.

        Sets `self.health` (BUG 3c): a genuinely dead/degraded sandbox can't
        be told apart from "none of these beliefs hold" by inspecting
        `beliefs` alone (both leave it empty) -- but it CAN be told apart by
        also running a tautological canary check (`return True`) through
        the exact same path. A working sandbox always returns True for it;
        if it doesn't, no result from this seeding pass can be trusted, and
        `health` is set to "degraded" rather than leaving a silently-empty
        ledger indistinguishable from a legitimate one.
        """
        survivors = []
        for belief in self.beliefs:
            results = sandbox.run_check(belief.check_src, demos, timeout=timeout, pool=pool)
            if len(results) == len(demos) and all(results):
                survivors.append(belief)
        self.beliefs = survivors
        if demos:
            canary = sandbox.run_check(_CANARY_CHECK_SRC, demos, timeout=timeout, pool=pool)
            self.health = "ok" if len(canary) == len(demos) and all(canary) else "degraded"
        else:
            self.health = "ok"

    def render(self) -> str:
        """Prompt block of pinned facts; empty string when nothing verified yet."""
        if not self.beliefs:
            return ""
        lines = ["Verified facts about this task (hold for every example — build on them):"]
        lines += [f"- {b.fact}" for b in self.beliefs]
        return "\n".join(lines)

    def reset(self) -> None:
        self.beliefs = []
