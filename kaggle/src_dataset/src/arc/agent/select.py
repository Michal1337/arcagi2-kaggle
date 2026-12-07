"""Survivor ranking + two-attempt assembly (docs/agentic_harness_plan.md 3.5).

Rank: LOO-verified > all-demo-verified (only) > MDL ascending > earlier round.
The LOO/all-demo split matters for single-demo tasks, where holding out the
one demo would leave nothing to synthesize from — those candidates are only
ever all-demo-verified, and rank below genuine LOO survivors from multi-demo
tasks (LOO is strictly stronger evidence against memorization). The same
split covers HarnessConfig.loo=False (r6-lite, CLI --loo off): every
candidate a task produces in that mode has held_out_idx=None, so
loo_verified is always False and all_demo_verified is the only tier that
ever admits anything for that task's pool -- no code branch needed here,
`rank_survivors`'s existing all_demo_verified filter already IS the
"all_demo_verified tier replaces loo tier" behavior in that mode.

No import of harness.py at runtime (it imports this module) — CandidateResult
is used structurally here; the TYPE_CHECKING import is for type hints only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Sequence

from ..grid import Grid
from . import sandbox

if TYPE_CHECKING:
    from .harness import CandidateResult


def _n_matched(c: "CandidateResult") -> int:
    return sum(1 for ok, _ in c.per_demo if ok)


def _verified_rank_key(c: "CandidateResult"):
    return (0 if c.loo_verified else 1, c.mdl, c.round_idx)


def _partial_rank_key(c: "CandidateResult"):
    return (-_n_matched(c), c.mdl, c.round_idx)


def rank_survivors(pool: Sequence["CandidateResult"]) -> List["CandidateResult"]:
    """Best-first ranking of admitted (all-demo-verified, not literal-flagged)
    candidates; empty if none verified."""
    verified = [c for c in pool if c.all_demo_verified and not c.literal_screen_flagged]
    return sorted(verified, key=_verified_rank_key)


# A SLOT THE VERIFIED PROGRAMS LEAVE EMPTY (2026-10-20, user: "implement this, no reason not to"): when every
# program that reproduces all training pairs gives the same test output (or none runs), the free slot takes the
# best partial program (most pairs matched, then MDL, then earlier) whose output differs -- an empty slot scores
# nothing. Never a literal-flagged program or one that reproduces no training pair (an identity draft would hand in
# the test input); at most PARTIAL_FILL_TRIES distinct partial programs are run, so the selection stays quick.
PARTIAL_FILL_TRIES = 8


def _apply(program_src: str, grid: Grid, timeout: float,
          sandbox_pool: "Optional[sandbox.SandboxPool]" = None) -> Optional[Grid]:
    ok, out = sandbox.run_candidate(program_src, [grid], timeout=timeout, pool=sandbox_pool)[0]
    return out if ok else None


def assemble_attempts(pool: Sequence["CandidateResult"], test_input: Grid,
                      timeout: float = sandbox.DEFAULT_TIMEOUT,
                      fallback: Optional[Grid] = None,
                      sandbox_pool: "Optional[sandbox.SandboxPool]" = None,
                      first: Sequence[str] = (),
                      first_timeout: Optional[float] = None) -> List[Optional[Grid]]:
    """Two pass@2 attempts for one test input.

    Attempt 1 = best-ranked verified candidate's output; attempt 2 = the next
    candidate whose output DIFFERS (so two equivalent programs don't waste
    both slots). When nothing verified, falls back to the "second-best
    partial" candidates (most demos matched, MDL tiebreak) — closest thing to
    plan 3.5's fallback chain without a hybrid TTT pipeline wired in yet.
    `fallback` (the hybrid TTT aug-vote answer, when available) fills a
    remaining empty slot before giving up to None. `sandbox_pool` (named to
    not collide with `pool`, the candidate list above), when given, routes
    the apply-to-test-input call through that persistent SandboxPool instead
    of spawning an ephemeral subprocess (see sandbox.py's module docstring).
    `first`: program sources that lead the ranking, in the order given -- the
    session harness's submitted answers (the submit tool's contract: "deliver
    a program file as an answer"); the ranked candidates fill what is left.
    `first_timeout` (when given) is the deadline for those submitted programs: a search
    that passed the quick train check may need longer on a bigger test input.
    A slot the verified programs leave empty is filled from the partial ones (PARTIAL_FILL_TRIES).
    """
    verified = rank_survivors(pool)
    ranked = verified or sorted(pool, key=_partial_rank_key)
    led: set = set()
    if first:
        lead: List["CandidateResult"] = []
        for src in dict.fromkeys(first):
            cand = next((c for c in pool if c.program_src == src), None)
            if cand is not None:
                lead.append(cand)
        led = {c.program_src for c in lead}
        ranked = lead + [c for c in ranked if c.program_src not in led]

    attempts: List[Optional[Grid]] = []
    seen: List[Grid] = []
    for cand in ranked:
        t = first_timeout if (first_timeout and cand.program_src in led) else timeout
        out = _apply(cand.program_src, test_input, t, sandbox_pool)
        if out is None or out in seen:
            continue
        seen.append(out)
        attempts.append(out)
        if len(attempts) == 2:
            break

    if verified and len(attempts) < 2:
        done = {c.program_src for c in ranked}
        partial: List["CandidateResult"] = []
        for c in sorted(pool, key=_partial_rank_key):
            if c.program_src not in done and not c.literal_screen_flagged and _n_matched(c) > 0:
                done.add(c.program_src)
                partial.append(c)
        for cand in partial[:PARTIAL_FILL_TRIES]:
            out = _apply(cand.program_src, test_input, timeout, sandbox_pool)
            if out is None or out in seen:
                continue
            seen.append(out)
            attempts.append(out)
            if len(attempts) == 2:
                break

    if len(attempts) < 2 and fallback is not None and fallback not in attempts:
        attempts.append(fallback)
    while len(attempts) < 2:
        attempts.append(None)
    return attempts[:2]
