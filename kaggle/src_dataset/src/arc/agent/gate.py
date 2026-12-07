"""Time for many tasks sharing a few model streams until one deadline.

Two policies, both from arcagi3 (src/arcagi3/agent/schedule.py and gate.py), adapted to ARC-AGI-2 tasks:

share -- each task gets a time budget when it starts (task_budget): the slot-time left minus what running
    tasks still hold, over the tasks not started yet. A task that ends early leaves its time to later ones.

gate  -- arcagi3's Gate "priority": every task's session is open from the start and there are no per-task
    budgets, only the deadline. A session holds one of `slots` model streams while it works and offers it back
    at a natural break: a context trim (its prompt is computed again anyway) or a turn ending past `quantum`
    generated tokens since it got the slot. A free slot goes to a task that has not started yet (in the order
    given: the runner's start order, every task gets a first turn), else to the waiting task that has generated the
    FEWEST tokens -- a task's chance to solve with more work falls with the work it already spent, so the
    least-served one is the best bet (arcagi3 ranks by a level-value model; ARC-AGI-2 tasks have no levels).
    A session that gives its slot up may never get it back: it banks its answers first (session.py). No
    model call starts after the deadline. quantum < 0 turns the breaks off: every session keeps its slot to its
    own end, tasks start in the given order as slots free up, tail repeats still follow the originals.

Replay of our two eval-120 runs' solve points on the Kaggle rerun's shape (240 tasks, 16 streams at 17 tok/s,
11h50m; scratchpad sched_replay.py, 2026-10-05), tasks solved: share 112 / 72 / 46 at 1x / 1.5x / 2x the
tokens per solve, gate (fewest-tokens-first, 40k quantum) 130 / 79 / 48; continuing waiting tasks
first-come instead (no value ranking) 109 / 78 / 49 at 40k but 38-55 at 10-20k: stuck tasks then eat the
time. Sessions trim first at ~52k generated tokens (median) and every ~23k after, so the quantum, not the
trims, ends most first turns.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional, Sequence

WRAP_UP_S = 60.0  # kept before the deadline for the last sessions' answer assembly


def task_cost(task) -> int:
    """The start order's key (smallest first: cheap solves bank before the deadline pressure mounts)."""
    cells = sum(len(g) * len(g[0]) for p in task.train for g in (p.input, p.output))
    return cells + sum(len(p.input) * len(p.input[0]) for p in task.test)


def task_budget(left: float, concurrency: int, n_not_started: int, held: float, cap: float = 0.0) -> float:
    """Seconds for a task starting now (arcagi3's Scheduler "share"): the slot-time left (concurrency x left)
    minus what the running tasks still hold (`held` = the sum of their ends - now), over the tasks not started
    yet, this one included -- work-conserving: time an early finisher leaves flows to the tasks after it. Never
    past the deadline (WRAP_UP_S kept for the session's wrap-up), never over `cap` (0 = no cap)."""
    share = (concurrency * left - held) / max(1, n_not_started)
    if cap > 0:
        share = min(share, cap)
    return min(share, left - WRAP_UP_S)


@dataclass
class Ticket:
    """One task in the gate."""
    index: int                # its place in the start order
    task_id: str
    spent: int = 0            # completion tokens it generated
    quantum_used: int = 0     # ... since it last got a slot
    started: bool = False
    holding: bool = False
    waiting: bool = False
    finished: bool = False
    turns: int = 0            # times it got a slot
    wait_seq: int = 0         # when it began waiting (ties: the longest waiting first)
    waited_s: float = 0.0
    repeat: bool = False      # a tail repeat (a second session on a finished task): after every original task


class Gate:
    def __init__(self, slots: int, deadline: float, quantum: int = 0, clock: Callable[[], float] = time.time,
                 poll_s: float = 5.0):
        """deadline: epoch seconds after which no model call starts. quantum: generated tokens after which a
        turn's end is a break (0: context trims only; < 0: no breaks -- a session never gives its slot up)."""
        self.slots, self.free, self.deadline, self.quantum = slots, slots, deadline, quantum
        self.now, self.poll_s = clock, poll_s
        self.tickets: List[Ticket] = []
        self.cond = asyncio.Condition()
        self.seq = 0

    # ---- the session's calls --------------------------------------------------------------------------
    def register(self, task_id: str, repeat: bool = False) -> Ticket:
        t = Ticket(len(self.tickets), task_id, repeat=repeat)
        self.tickets.append(t)
        return t

    def idle_slots(self) -> int:
        """Free slots no original task can use now: every original has started and none is waiting (the tail's
        repeats may take them), less the repeats already registered that have not got a slot yet."""
        orig = [t for t in self.tickets if not t.repeat]
        if any(not t.started or t.waiting for t in orig if not t.finished):
            return 0
        pending = sum(1 for t in self.tickets if t.repeat and not t.started and not t.finished)
        return max(0, self.free - pending)

    def remaining(self) -> float:
        return self.deadline - self.now()

    def charge(self, t: Ticket, tokens: int) -> None:
        t.spent += tokens
        t.quantum_used += tokens

    def should_yield(self, t: Ticket, trimmed: bool) -> bool:
        """At a break -- the context was just trimmed, or the quantum is used up -- with at least one turn
        since t got its slot: does a waiting task go before t? Never with quantum < 0: a session keeps its slot
        to its own end (user 2026-10-28: the second pass shows time to spare, and a session that waits loses its
        prefix-cache state)."""
        if self.quantum < 0 or not t.holding or t.quantum_used <= 0:
            return False
        if not (trimmed or (self.quantum > 0 and t.quantum_used >= self.quantum)):
            return False
        best = self._next()
        return best is not None and self._key(best) < self._key(t)

    async def acquire(self, t: Ticket) -> bool:
        """Wait until t holds a slot; False: the deadline passed first."""
        async with self.cond:
            if t.holding:
                return True
            self.seq += 1
            t.waiting, t.wait_seq = True, self.seq
            t0 = self.now()
            try:
                while True:
                    left = self.deadline - self.now()
                    if left <= 0:
                        return False
                    if self.free > 0 and self._next() is t:
                        break
                    try:
                        await asyncio.wait_for(self.cond.wait(), timeout=min(left, self.poll_s))
                    except asyncio.TimeoutError:
                        pass
            finally:
                t.waiting = False
                t.waited_s += self.now() - t0
            self.free -= 1
            t.holding, t.started, t.quantum_used = True, True, 0
            t.turns += 1
            self.cond.notify_all()  # (with slots still free, the next-best waiting task goes now)
            return True

    async def release(self, t: Ticket) -> None:
        async with self.cond:
            if t.holding:
                t.holding = False
                self.free += 1
                self.cond.notify_all()

    async def done(self, t: Ticket) -> None:
        t.finished = True
        await self.release(t)

    # ---- internals ------------------------------------------------------------------------------------
    @staticmethod
    def _key(t: Ticket) -> tuple:
        """Who goes first: tasks not started yet (in order), then the fewest tokens generated, then the
        longest waiting; a tail repeat after every original task (a waiting original takes the slot at the
        repeat's next break, should_yield)."""
        if t.repeat:
            return (2, t.spent, t.wait_seq)
        return (0, t.index, 0) if not t.started else (1, t.spent, t.wait_seq)

    def _next(self) -> Optional[Ticket]:
        waiting = [x for x in self.tickets if x.waiting and not x.finished]
        return min(waiting, key=self._key) if waiting else None


async def schedule_tasks(tasks: Sequence, run_one: Callable[..., Awaitable], concurrency: int, deadline: float,
                         policy: str = "share", quantum: int = 0, cap: float = 0.0,
                         clock: Callable[[], float] = time.time,
                         tail: Optional[Callable[[Gate, Callable[[], bool]], Awaitable]] = None) -> list:
    """Run run_one(task, budget_seconds, gate, ticket) for every task, in the order given (the runner's start order), until
    `deadline` (epoch seconds); returns its results in that order, None for a task skipped for lack of time.
    share: `concurrency` at once, each with task_budget() seconds (gate/ticket None). gate: all at once with
    budget None, sharing a Gate of `concurrency` slots that closes WRAP_UP_S before the deadline; `tail`
    (gate only): tail(gate, originals_done) runs beside the sessions and may register repeat tickets
    (kaggle_session_run --tail-repeats); originals_done() turns True when every original session returned."""
    if policy == "gate":
        gate = Gate(concurrency, deadline - WRAP_UP_S, quantum, clock)
        tickets = [gate.register(getattr(t, "task_id", str(i))) for i, t in enumerate(tasks)]
        if tail is None:
            return list(await asyncio.gather(*(run_one(t, None, gate, k) for t, k in zip(tasks, tickets))))
        sessions = asyncio.gather(*(run_one(t, None, gate, k) for t, k in zip(tasks, tickets)))
        filler = asyncio.ensure_future(tail(gate, sessions.done))
        results = list(await sessions)
        await filler
        return results
    if policy != "share":
        raise ValueError(f"policy {policy!r}: share or gate")
    sem = asyncio.Semaphore(concurrency)
    not_started = [len(tasks)]
    ends: dict = {}  # running task -> when its budget ends

    async def one(i: int, task):
        async with sem:
            now = clock()
            left = deadline - now
            held = sum(max(0.0, e - now) for e in ends.values())
            budget = task_budget(left, concurrency, not_started[0], held, cap)
            not_started[0] -= 1
            if left < 120 or budget < 60:
                return None
            ends[i] = now + budget
            try:
                return await run_one(task, budget, None, None)
            finally:
                ends.pop(i, None)

    return list(await asyncio.gather(*(one(i, t) for i, t in enumerate(tasks))))
