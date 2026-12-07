"""Freeform agent session harness — the successor to harness.py's constrained
propose/verify loop. One task = one multi-turn TOOL-CALLING conversation
(OpenAI chat shape) in which the model drives its own exploration through
three tools; the old harness.py stays untouched as the comparison baseline.

Design (settled; scripts/eval_session.py is the driver):

  FILE CONTRACT   one problem = one file: the driver materializes
                  workdir/<task_id>/task.json (train pairs + test inputs,
                  NEVER solutions) and each task's session — including its
                  sandbox worker's cwd — is rooted in that task's own dir.
                  Candidates are FILES in that same dir: the model writes and
                  edits its program file(s) with write_file/edit_file, and the
                  workdir (files included) survives kernel restarts — a worker
                  kill loses in-memory variables, never the files.
  TOOLS           run_python(code)          a NEW process per call (pyrun.py,
                                     the arcagi3 v4 model): train /
                                     test_inputs / show + the pre-imported
                                     modules are given, nothing else from
                                     earlier calls exists -- files are the
                                     only state; the workdir is the cwd and
                                     the first import root. Returns stdout +
                                     last-expr repr + the traceback;
                                     a timeout keeps what was printed and
                                     says where the code was stuck.
                  write_file(path, content) create/overwrite a file in the
                                     workdir; returns a byte-count
                                     confirmation. Content is its own
                                     argument — no code-in-string escaping.
                  edit_file(path, old, new) exact-match replacement; `old`
                                     must match exactly once (0 -> "old text
                                     not found", N -> "matches N times").
                                     Success returns a compact unified diff.
                  test_program(path) harness-side read of the FILE at `path`
                                     (default transform.py) + server-side
                                     verification of its transform(grid) on
                                     all train pairs; registers the candidate
                                     WITH its verification record. Model
                                     self-reports never enter the registry.
                                     Missing file -> error, nothing
                                     registered.
                  submit(path)       same file read, then AST guards
                                     (grid-literal + grid-equality-lookup
                                     rejection), then the same server-side
                                     verification. ONE submission (single-
                                     submit branch): the first accepted
                                     submit is the answer and ends the
                                     session (as DONE does); the second
                                     attempt slot is the selection's.
                                     SessionConfig.submits = 2: v18's two
                                     answer slots and wording instead.
                                     Failing submit never ends the session.
  PATH SAFETY     every model-supplied path (all four file-taking tools)
                  resolves INSIDE the task workdir: absolute paths and any
                  resolution escaping the workdir root are rejected with
                  "path must stay inside your working directory". The session
                  worker chdirs into the same workdir, so run_python and the
                  harness-side file reads see one consistent tree.
  NO RESOURCE LEAKAGE  the model is never shown time, token counts, turn
                  counters, or any "final ..." language. Budgets are enforced
                  SILENTLY: when one is exhausted the session simply ends —
                  no warning turn, no wrap-up message. tests/test_session.py
                  scans whole traces for the forbidden vocabulary.
  THINKING MODEL  How Qwen-family reasoning actually flows (consolidated
                  from the fair-slice postmortems; llm.py normalizes at
                  ingress so the harness only ever sees ONE shape):
                  1. Qwen3.8's chat template AUTO-OPENS the think block
                     inside the prompt — the generation carries only the
                     CLOSE tag ("reasoning</think>visible"). Qwen3.6 emits
                     classic <think>...</think> pairs. A server running a
                     reasoning parser separates either into the response's
                     `reasoning_content` field; ours (no parser flag) does
                     not.
                  2. llm.py chat_tools NORMALIZES all shapes at ingress:
                     message["reasoning_content"] = the reasoning,
                     message["content"] = pure visible text. Traces store
                     this normalized form — full information, two clean
                     channels (pre-normalization runs conflated them: 96%
                     of turns had reasoning hiding in content, making the
                     original think-strip a silent NO-OP and every arm a
                     de-facto full-preserve arm).
                  3. OUTBOUND, past turns' reasoning_content is resent
                     (the server template renders it natively) until a
                     CONTEXT TRIM drops it (below). Stripping it from every
                     request cost 4.4x the generated tokens for the same
                     solve rate (Flash-Next eval-120: 220k vs 50k per task,
                     both 60%): without its reasoning the model re-derives
                     its analysis every turn.
                  4. Template facts that gate what the MODEL sees (from
                     chat_template.jinja): preserve_thinking defaults TRUE;
                     reasoning is ALWAYS kept for turns after the last user
                     message regardless of the kwarg (the model is TRAINED
                     to keep reasoning across tool turns within a query —
                     strip fights that convention, measured in fair7+);
                     enable_thinking=false renders a pre-closed empty think
                     block; reasoning_effort xhigh(default)/medium/low is a
                     template kwarg, thinking mode only.
                  The stored trace (SessionResult.messages) always keeps
                  the full normalized messages.
  CONTEXT TRIMS   the request carries `live`, a history that is append-only
                  until the prompt passes SessionConfig.context_tokens. Then
                  the OLDEST whole turns are dropped -- a model reply with its
                  reasoning, tool calls and what followed it; nothing inside a
                  kept turn is ever changed (user 2026-10-02): the prompt
                  becomes system + the task message (both unchanged: the cached
                  prefix) + a harness note (what happened, the workdir's files)
                  + the newest turns up to TRIM_KEEP of the limit (summary_last,
                  the default since 2026-10-19: + one fixed line, the newest
                  turns, then the state summary; a trim that keeps the last
                  notes turn only drops the older turns -- NOTES KEPT, no
                  notes request and no new summary). Between trims the
                  prompt only grows, so it stays prefix-cacheable (a sliding
                  window re-prefilled ~80% of every prompt: 4.9% cache hits on
                  Kaggle). A session's KV stays under ~the limit + one turn --
                  the knob for how many sessions fit the KV pool. The stored
                  trace (`messages`) keeps everything; SessionResult.trims logs
                  each trim. (Before: the session ENDED at a full 131k context,
                  28 of 120 Flash-Next sessions, 27 unsolved.)
  SOFT LANDING    a reply with no tool call does not end the session on its
                  own: the first one gets a user-role nudge (call a tool, or
                  reply with exactly DONE when finished) and the session
                  continues. It ends as model_stopped only on a reply
                  containing DONE (case-sensitive, on its own line, after
                  think-span stripping) or on a SECOND consecutive toolless
                  reply; any tool call resets that counter. (Since 2026-10-19
                  only with SessionConfig.toolless_ends: by default every
                  toolless reply gets the nudge and only DONE, time or
                  max_turns end the session.)
                  NO-EMPTY-HANDS: BOTH model-finished endings consult the
                  same guard: while the candidate registry is EMPTY, the
                  first DONE -- and likewise the second consecutive
                  toolless reply -- does not end the session; it gets ONE
                  user-role redirect (write + test a best-guess program)
                  and continues. The guard fires at most once per session
                  ACROSS both paths and resets nothing (the guarded reply
                  still counts toward the streak), so after it any toolless
                  reply ends the session regardless of registry state.
  VERIFY WORKER   a per-session, single-worker SandboxPool subclass
                  (SessionPool) that verifies candidates (test_program,
                  submit, auto-capture) and applies them to the test inputs at
                  the end -- each program in a fresh namespace, rooted in the
                  workdir like the python calls (a program may import the
                  model's other files). ALL of sandbox.py's machinery —
                  pickup-start deadlines, watchdog kill+respawn, the
                  giant-result cap, the jammed-pool rebuild, the startup
                  self-test — is inherited verbatim.
  SESSION END     (budget exhausted / SECOND accepted submit or duplicate
                  resubmit (two-slot protocol, see submit) / model finished: DONE
                  reply -- the first one with an EMPTY registry is redirected
                  once -- or two consecutive toolless replies, see SOFT
                  LANDING) -> attempt selection over ALL registered candidates:
                  the SUBMITTED answers first, in submit order, then
                  select.py's ranking (full-pass simplest-first, else best
                  partial), top-2 differing outputs applied to the
                  test inputs in the sandbox, TaskResult-compatible record +
                  full conversation trace out.

Protocol: NATIVE tool calling only — the model's own trained tool-call
format, parsed server-side (vllm --enable-auto-tool-choice
--tool-call-parser hermes) and carried through LLM.chat_tools as OpenAI
tools-schema calls. There is no text/fenced-block fallback. A malformed
native call (arguments that are not valid JSON, or that fail the per-tool
field checks) is answered with a per-call parse-error tool result and
COUNTED (SessionResult.n_malformed_calls) — measurement, not fallback —
and the session continues.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import difflib
import io
import json
import linecache
import os
import pickle
import re
import shutil
import signal
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data import Task
from ..grid import Grid, to_array, to_grid
from . import gridlib, prompts, pyrun, sandbox, select
from .gate import Gate, Ticket
from .harness import CandidateResult, mdl_score, screen_literals
from .llm import LLM, TokenBudget

# ---------------------------------------------------------------------------
# Wording discipline: NOTHING this module ever puts into a prompt or a tool
# result may contain resource vocabulary — 'remaining', 'budget', 'attempt ',
# 'round ', 'iteration' (case-insensitive; test_session.py's leakage scan is
# the enforcement). Budgets exist and are enforced, silently, in run_session.
# ---------------------------------------------------------------------------

# Soft-landing nudge for a reply with no tool call (SessionConfig.toolless_ends:
# first occurrence only, the second consecutive one ends the session). Wording
# is deliberately resource-free — see the discipline note below.
_NO_TOOL_NUDGE = ("No tool call found in your reply. Call one of your tools; "
                  "if you are finished with this task, reply with exactly DONE.")
# CUT REPLY (user 2026-10-19): a toolless reply the server cut at its token limit (finish_reason "length") gets this
# instead of _NO_TOOL_NUDGE -- it did not choose to stop (v12 eval-120: 1.3% of turns, 21% of sessions, 13% of the
# generated tokens; the cut thinks are not loops). Its reasoning stays in the context (preserve_thinking).
_CUT_NUDGE = ("Your reply was cut off before its tool call because it was too long; your thinking so far is kept, "
              "continue from it.")
# NO-EMPTY-HANDS GUARD on BOTH model-finished endings: the first
# session-ending toolless exit (a DONE reply, or the second consecutive
# toolless reply) while the candidate registry is EMPTY is answered with
# this user-role redirect instead of ending the session -- even a
# 0/N-verified candidate beats the input-grid fallback at attempt
# selection, so an empty-handed exit wastes real value. Fires at most once
# per session ACROSS both paths; after it, a DONE or the
# consecutive-toolless rule ends the session regardless of registry state.
# Wording is deliberately resource-free (the leakage scan covers this
# constant too).
_EMPTY_DONE_GUARD = ("You haven't tested any program yet. Write your current best "
                     "hypothesis to transform.py and test it with test_program "
                     "before finishing.")
_DONE_TOKEN = "DONE"  # case-sensitive finish sentinel, on its own line or whole reply
# CONTEXT TRIMS (module docstring): a trim keeps the newest whole turns up to TRIM_KEEP of the
# limit -- the model's current train of thought (arcagi3 v4: keeping only the last 4 turns lost it
# on hard levels; 0.6 = v4's value).
TRIM_KEEP = 0.6
# What the task message says after a trim (a harness note, not the user: after trims models
# wrote "the user asked me to ..."). Resource-free wording, like everything model-facing.
_TRIM_NOTE = ("[Harness note, not from a user: the conversation was compacted -- your older messages "
              "and reasoning were dropped. The task is above; your notes and your files are kept.]")
NOTES_FILE = "notes.md"
NOTES_SHOWN = 20_000  # characters of notes.md in the trim note (head and tail; arcagi3's)
_NOTES_LOG = "## Log"
# FINAL FEEDBACK (SessionConfig.final_feedback; arcagi3's loop.py FEEDBACK_REQUEST, adapted): once the
# session is over, one more turn without tools -- the model's view of the harness. Outside the session's
# budget: its tokens are not charged and its time is not in time_seconds. Never on Kaggle (the rerun's
# output is invisible and the turn would cost solving time).
# NOTES BEFORE A TRIM (user 2026-10-05; arcagi3 asks for a summary at that point): when the context is
# over its limit (and the trim would drop the last notes turn: NOTES KEPT, below), the harness first
# asks the model to record where it stands with the notes tool; that turn runs as any other (its tools, its
# usual thinking), and the trim comes right after it -- the notes
# are shown again after every trim, in the trim note, so the request and a turn of notes calls alone leave
# the context at the trim (_drop_notes_turn). Run 5: 56 of 68 trimmed sessions had written no note before the trim.
_TRIM_NOTES_REQUEST = (
    "[Harness note, not from a user] The conversation is long: after this turn your older messages "
    "and reasoning will be dropped. Use the notes tool now to record where you stand -- "
    "notes(text=...) rewrites your notes in full, so keep what is still true and add, short and "
    "exact:\n"
    "1. The rule as you understand it now: what is confirmed, what is still a guess (output shape "
    "first).\n"
    "2. Facts you measured about the examples (with the numbers).\n"
    "3. Ideas ruled out, and why.\n"
    "4. Readings still open: alternatives that also fit (or that you could not rule out), and "
    "where each would change the test output.\n"
    "5. Your files: which program does what, and what its last check showed.\n"
    "6. What you were doing, and your next step.\n"
    "Your notes are shown to you again after the compaction, and your files are listed.")
# NOTES TURN ONLY (SessionConfig.notes_turn_only; user 2026-10-13): the same request, reworded -- the conversation is
# compacted right after this turn and only the notes tool runs in it (a base a5377572 run: 39% of the requests got no
# notes call -- 55% of those planned notes after "one more check", which the trim then dropped; 10% ignored at the
# first request, 60% from the third on). The tool list stays the same (it sits at the prompt's start: another list
# would re-prefill the whole context); _conditional_tool_call answers any other call "not run".
_NOTES_LIST = (
    "notes(text=...) rewrites your notes in full, so keep what is still true and add, short and exact:\n"
    "1. The rule as you understand it now: what is confirmed, what is still a guess (output shape "
    "first).\n"
    "2. Facts you measured about the examples (with the numbers).\n"
    "3. Ideas ruled out, and why.\n"
    "4. Readings still open: alternatives that also fit (or that you could not rule out), and "
    "where each would change the test output.\n"
    "5. Your files: which program does what, and what its last check showed.\n"
    "6. What you were doing, and your next step.\n"
    "Your notes are shown to you again after the compaction, and your files are listed.")
# (2026-10-20, user: "in both messages that reasoning of past few turns is kept") the request says the latest turns stay
# with their reasoning (the trim keeps the newest whole turns, reasoning included). CUT variants (user: "it for sure
# needs to be one message not 2"): a reply cut at its token limit that pushes the context over the limit gets no
# _CUT_NUDGE -- the notes request says the cut itself, and the trim after it keeps that reply (_compact min_turns=2).
_COMPACTED = ("The conversation will be compacted after this turn: your older messages and reasoning will be dropped; "
              "your latest turns stay, with their reasoning.")
_COMPACTED_CUT = ("Your reply was cut off before its tool call because it was too long, and the conversation will be "
                  "compacted after this turn: your older messages and reasoning will be dropped; your latest turns "
                  "stay, with their reasoning -- the reply that was cut off included, so you continue from it after "
                  "the compaction.")
_ONLY_LINE = "In this turn only the notes tool is available -- any other call is not run. Record where you stand now -- "
_MUST_LINE = "You MUST record your notes now; anything else you call this turn also runs. "
_TRIM_NOTES_REQUEST_ONLY = "[Harness note, not from a user] " + _COMPACTED + " " + _ONLY_LINE + _NOTES_LIST
_TRIM_NOTES_REQUEST_ONLY_CUT = "[Harness note, not from a user] " + _COMPACTED_CUT + " " + _ONLY_LINE + _NOTES_LIST
_NOTES_ONLY_REFUSED = ("not run: in this turn only the notes tool is available (the conversation is compacted "
                       "next). Record your notes; you can run this again after the compaction.")
# NOTES TURN, ALL TOOLS (SessionConfig.notes_turn_all_tools; user 2026-10-19): the notes are a MUST and every other
# call of that turn runs too (the notes-only turn: 95.3% of the requests got notes; of the misses, 2.5% called other
# tools alone and were refused, 2.1% were empty replies).
_TRIM_NOTES_REQUEST_MUST = "[Harness note, not from a user] " + _COMPACTED + " " + _MUST_LINE + _NOTES_LIST
_TRIM_NOTES_REQUEST_MUST_CUT = "[Harness note, not from a user] " + _COMPACTED_CUT + " " + _MUST_LINE + _NOTES_LIST
_TRIM_NOTES_REQUESTS = (_TRIM_NOTES_REQUEST, _TRIM_NOTES_REQUEST_ONLY, _TRIM_NOTES_REQUEST_ONLY_CUT,
                        _TRIM_NOTES_REQUEST_MUST, _TRIM_NOTES_REQUEST_MUST_CUT)
# SUMMARY LAST (SessionConfig.summary_last; user 2026-10-19): after a trim the context is the system prompt, the task,
# one fixed line (_TRIM_LINE), the kept turns and, last, where the model stands (_state_summary: its notes when no kept
# turn wrote them, its files, the programs it checked, its accepted answers) -- the newest thing it reads is its
# current state, not a note placed before turns it has already moved past. A later trim drops the earlier summary
# (by identity), also from inside the kept turns. The summary has no header (2026-10-31, user: "remove this
# entierly"; before: "[Harness note, not from a user: where you stand after compaction #N. Your latest turns are
# above.]"): it starts with the notes or the files. The line is arcagi3's TRIM_NOTE (2026-10-31,
# user: "keep only this line"; before: "... your earlier turns were removed to save context. Your latest turns follow;
# where you stand is summarized after them.") -- it says nothing about where the summary is, so it is the same after a
# NOTES KEPT trim.
# NOTES KEPT (summary_last; user 2026-10-31, arcagi3 d5cd09f): the notes request comes only when the trim would drop the
# last notes turn (the reply that answered the request with a notes call), and the state summary belongs to that
# request: made at the trim right after the notes turn, it stays right after that turn. A later trim that still keeps
# the turn only drops the older turns -- no request, no new summary (everything it drops is older than those notes),
# so the summary is no longer the last message. arcagi3's replay: ~45% fewer notes turns.
_TRIM_LINE = "[Harness note, not from a user: earlier turns were removed to save context.]"
_CHECKED_SHOWN = 12  # files in the summary's programs-checked list (the latest checks)

_FEEDBACK_REQUEST = (
    "[Harness note, not from a user: the session is over for you - {why}. Nothing you do now is run, "
    "and this answer does not change your result. One last question, about the harness rather than "
    "the puzzle. The harness is the program you worked through: these instructions, the tools you were "
    "given (view_image, run_python, write_file, edit_file, test_program, run_programs, submit, notes), what each tool showed "
    "you (outputs, check reports, images, the preloaded data and helpers) and its notes to you (like "
    "this one, or the ones at compactions). Its developers want to improve it, and your experience "
    "of this puzzle is the best evidence they have. Answer in plain text (no tool calls), specifically, "
    "with examples from this session:\n"
    "1. What worked well - what helped you most, and how?\n"
    "2. What hindered you - what was missing, slow, confusing or misleading? Where did you lose the "
    "most turns, and was the harness part of the reason?\n"
    "3. What would you change or add (tools, helpers, observations, instructions) to solve puzzles "
    "like this one better?\n"
    "4. The grids at the start of the task were digit rows: rows numbered on the left, one digit per "
    "column under the column numbers (the tens digit where it changes, then every column's units "
    "digit). How would you prefer them formatted, so "
    "you read positions and structure without mistakes? Show a short example of your preferred layout "
    "(a few rows of a grid from this task).\n"
    "At most about 450 words.]"
)
_FEEDBACK_GRIDS = "digit). How would you prefer them formatted"
_FEEDBACK_GRIDS_RUNS = ("digit), and under a grid that is at least 75% one colour a list of each row's runs of the "
                        "other colours. How would you prefer them formatted")
_FEEDBACK_WHY = {
    "solved_submit": "your submitted answer was accepted",
    "model_stopped": "you ended it",
    "budget_seconds": "its time ran out",
    "budget_tokens": "its token budget ran out",
    "max_turns": "its turn limit was reached",
    "context_full": "the conversation outgrew the context window",
}
# (2026-10-26: was "use the preloaded data" -- said of a program, where train / test_inputs are not defined)
_COMPUTE_HINT = "compute the grids in code instead of retyping them"
_PATH_ESCAPE_MSG = "path must stay inside your working directory"

DEFAULT_PROGRAM_PATH = "transform.py"  # test_program/submit default file

# Worker-side hard cap on each captured text field (stdout / value repr /
# traceback) BEFORE the result crosses the pool's pipe — keeps every honest
# result far under sandbox._MAX_RESULT_BYTES so the giant-result cap only
# ever fires on genuinely pathological payloads. Head+tail, never silent.
_WORKER_TEXT_CAP = 200_000

AST_GUARD_MIN_INTS = 20  # nested-literal integer threshold (design constant)

# The runs list's sentence in the system prompt (SessionConfig.grid_runs off: dropped, with the runs lists)
_GRID_RUNS_PROMPT = (" Under a grid that is at least 75% one colour, a runs list gives each row's runs of the "
                     "other colours, start-end:colour ('r11: 4-10:3 21-24:5' = row 11 holds colour 3 in columns "
                     "4-10 and colour 5 in columns 21-24; one cell as '7:2').")

# The system prompt (user 2026-10-09: "far too long, look at the arcagi3 prompt" -> its layout: the task,
# the answers, a numbered method, the workspace; ~1,000 tokens + the one-line gridlib index).
# 2026-10-11 (user: "take what translates from [arcagi3's prompt v30]"): v30's opening (nothing is explained,
# you find the rules), its task line (if your understanding says impossible, it is wrong -- retest), its
# Levels section (one shared idea, each level adds something, read positions anew) as Examples, its "Tips
# (usually true, not always)" as ARC priors, Method step 1's what-to-identify and step 4's failure analysis
# into notes, "End every turn with a tool call".
# 2026-10-16 CLEAN (user: "some things are stated twice, also the order feels a bit wrong"): each fact once, in the
# order the model needs it -- the task and its submission; what it is given (the grids' text, the images, the
# preloaded names); what the rule is like (Examples and Tips merged); the method (the choice between readings sits
# in the audit step); the session's mechanics. SINGLE SUBMIT (2026-10-21, user: "implement our harness that only
# submits a single program"): one submission -- the first accepted program ends the session; the second answer slot
# is filled by the selection from the model's other checked programs (then the best partial one), unasked.
# The measured wordings are kept verbatim (digit rows + runs list, never count digits, write transform.py early, the literal guard, the audit, the notes before a trim, end every
# turn with a tool call). The prompt's A/B variants are retired with their flags (vision, gridlib, tips,
# probe-first, notes every turn, notes tool, trim notes): always the measured default.
SESSION_SYSTEM_PROMPT = (
    "You are solving one ARC-AGI puzzle. A few training pairs -- an input grid and its output grid -- all "
    "follow one hidden rule; nothing is explained. Find the rule from the examples and deliver it as a program "
    "file (transform.py, defining transform(grid)) through the submit tool. You have one submission: the first "
    "program the submit tool accepts is your answer, and it ends the session.\n\n"
    "# What you are given\n"
    "- The grids as digit rows: rows numbered, one digit per column under the column numbers (the tens digit "
    "where it changes, then every column's units digit)." + _GRID_RUNS_PROMPT + " Take positions from those "
    "numbers, or compute them (gridlib.cells) -- never count digits.\n"
    "- images/ holds every training pair as one picture (example1_pair.png, ...) and each grid alone: "
    "view_image shows shapes and layout; exact positions come from the text.\n"
    "- Already defined in every run_python call and in your own modules -- use them by name, never import them: "
    "train (a list of {'input': grid, 'output': grid}) and test_inputs (a list of grids), numpy integer arrays "
    "(colours 0-9). Defined everywhere, your program files included: " + pyrun.PREIMPORTED_TEXT + ". "
    "transform(grid) gets only its grid (train and test_inputs are not defined when test_program, run_programs "
    "or submit run it): a program that embeds a grid as a literal (a nested list of 20 or more numbers) or "
    "compares a whole grid to a literal is rejected -- build a fixed pattern in code instead.\n\n"
    "# The rule\n"
    "- One rule explains every training pair, applied the same way. What explains the first pair is your first "
    "hypothesis for the others; a pair can show something the others do not (another colour, object, size or "
    "case), and a rule that fits only some pairs is not the rule yet. If no rule you find fits them all, one of "
    "your observations is wrong: recheck it with code.\n"
    "- Sizes and positions differ from grid to grid: read them from each grid, never carry them over from "
    "another example.\n"
    "- Usually, not always: colour 0 (black) is the background; the output's shape follows simply from the "
    "input's (the same size, a fixed size, one object or region cut out, or a scaled or tiled copy); objects "
    "are connected shapes of one colour and the rule treats whole objects, not single cells; a full row or "
    "column of one colour splits the grid into panels that are compared or combined.\n\n"
    "# Method\n"
    "1. Look: view the pair images and compare inputs with outputs: what stays, what moves, what changes "
    "colour, what appears or disappears, and anything that looks like a key, a legend or a pattern.\n"
    "2. Shape: work out how each output's shape follows from its input, on every pair.\n"
    "3. Program: write transform.py early, even a rough guess, and improve it with test_program until every "
    "training pair passes. Use run_python for anything exact (positions, counts) and to check sub-hypotheses, "
    "not to replace that loop.\n"
    "4. When a test fails, identify what was wrong -- the first example your program gets wrong, and why -- "
    "write it into your notes, then change the rule, not just that one case; do not repeat a failed idea.\n"
    "5. Before submitting, audit the TEST input: what in it does no training input show (a new object, colour, "
    "position or combination, something rare, cells your program leaves unchanged)? Would another rule that "
    "fits every training pair treat it differently? Check your test output with run_programs. "
    "When the training pairs leave a choice open (a tie-break, an order, which object anchors the rule, a case "
    "they never show), choose the simpler, more likely reading. Submitting ends the session, so audit first.\n\n"
    "# Session\n"
    "- Every run_python call is a new process: only files stay. Keep reusable code in .py files and import it "
    "in every call that uses it (from transform import transform); each call's code is also saved as prev.py. "
    "View a file with run_python: print(open('transform.py').read()).\n"
    "- Write each finding into your notes (the notes tool) as you learn it: when the conversation grows long it "
    "is compacted -- older messages and reasoning are dropped, after you are asked to bring your notes up to "
    "date -- and your notes and files are kept.\n"
    "- End every turn with a tool call until you are finished; several tool calls in one turn run in order and "
    "come back together, e.g. write_file then test_program."
)

_NATIVE_PROTOCOL_NOTE = (
    "Work by calling the tools. Reply with exactly DONE when you are finished; "
    "otherwise keep calling tools."
)

# The tools, in the order a session uses them. 2026-10-16 CLEAN: a tool's description says what it does and
# returns; the workflow and the policies are in the system prompt, each fact in one place (usage over 3,480 eval-120
# sessions: images/ viewed in 95%, own renders 29%; run_programs on="test" 92%, on="train" 6%; from prev 10%,
# history/call_<n>.py 1.4%, mark= / only= 1-2%).
TOOLS_SCHEMA: List[dict] = [
    {"type": "function", "function": {
        "name": "view_image",
        "description": ("Show a PNG from your working directory (the picture comes with this result). images/ holds every "
                        "training pair side by side (images/example1_pair.png = Example 1; start there), "
                        "every grid alone (images/example1_input.png, images/test1_input.png). Cells are 15 px "
                        "with grid lines, every 5th line lighter, and row and column numbers every 5 in the "
                        "margins; white is outside the grids. Grids you build: gridlib.save_png / save_pair_png "
                        "(see the gridlib reference). Images take space in the conversation: look purposefully."),
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string",
                                               "description": "PNG path inside the working directory."}},
                       "required": ["path"]}}},
    # PRELOADED NAMES (user 2026-10-26: "why cant we just say that train, test_inputs, etc is always reploaded, why
    # are you talking about imports here?"): 305 `import train` / `from test_inputs import` errors in 2,637 sessions
    # of 527786d0, 300 of them in run_python, most after call 10 -- the data names sat next to "import it" / prev
    {"type": "function", "function": {
        "name": "run_python",
        "description": ("Run Python code in a new process in the working directory (30 s per call) and return "
                        "what it prints, the repr of the last expression, and the traceback on an error (after "
                        "what was printed before it). train, test_inputs and the helpers named in the system "
                        "prompt are already defined in every call and in your own modules: use them by name, "
                        "never import them. Nothing else survives between calls: keep reusable code in your own "
                        ".py files (from transform import transform). Each call that ran cleanly is saved "
                        "as prev.py (`from prev import f` re-runs its top level, so put probes under "
                        "if __name__ == \"__main__\"). To change a file, use write_file or edit_file rather "
                        "than code."),
        "parameters": {"type": "object",
                       "properties": {"code": {"type": "string",
                                               "description": "Python source to execute."}},
                       "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": ("Create or overwrite a file in the working directory. The directory "
                        "persists for the whole session. "
                        "Returns a byte-count confirmation (and notes when an existing file "
                        "was overwritten); the confirmation is authoritative -- no need to "
                        "re-read the file."),
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string",
                                               "description": "File path relative to the working directory."},
                                      "content": {"type": "string",
                                                  "description": "Full file content to write."}},
                       "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": ("Replace text in a file in the working directory: 'old' must match "
                        "the file content exactly once and is replaced with 'new'. Quote the "
                        "file text exactly as it appears in the file -- never include line "
                        "numbers, +/- prefixes, or diff markers in 'old'. Returns a unified "
                        "diff of the change; the diff is authoritative, no need to re-read. "
                        "For running or inspecting code, use run_python instead."),
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string",
                                               "description": "File path relative to the working directory."},
                                      "old": {"type": "string",
                                              "description": "Exact text to replace; must occur exactly once in the file."},
                                      "new": {"type": "string",
                                              "description": "Replacement text; must differ from old."}},
                       "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "test_program",
        "description": ("Check a program file from the working directory: its "
                        "transform(grid) runs on every training pair (10 s for all of them), in a fresh "
                        "namespace (it can import your other files). Returns a per-example report "
                        "(MATCH, or the shape / cell differences, or the traceback) and how "
                        "many training pairs it reproduces; every failing example is "
                        "shown in detail (your output, and where it is wrong), with what "
                        "transform printed on it -- print() inside your program to see why a "
                        "stage fails. A program that submit would reject (a grid literal, a whole-grid "
                        "comparison) is flagged. Several files separated by commas are compared in one "
                        "call (one line each)."),
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string",
                                               "description": "Program file path (default transform.py), or several separated by commas."}},
                       "required": []}}},
    # RUN ON TEST (the models' feedback, top request: run candidates on the test inputs and
    # compare them -- the endgame of most puzzles, hand-built in run_python before). on="train" retired
    # 2026-10-20 (user: "remove it"): 67 of 1,286 calls in 746 v17 sessions, 57 of them all-pass confirmations
    # (= test_program with several files), "the same output as" never fired.
    {"type": "function", "function": {
        "name": "run_programs",
        "description": ("Run a program file, or two, on the TEST inputs (30 s per file) and "
                        "show each output: its shape, colours and the grid, rows and columns numbered, and a "
                        "picture of the test input next to it; with "
                        "two files separated by a comma, how the second's output differs from the first's (the "
                        "cells, listed as test_program lists them) and both outputs side by side. This is how to "
                        "examine an answer before submitting, and to compare two "
                        "programs that both reproduce the training pairs. What the programs print is shown too. "
                        "Nothing is submitted or kept."),
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string",
                                               "description": "Program file path (default transform.py), or two separated by a comma."}},
                       "required": []}}},
    {"type": "function", "function": {
        "name": "submit",
        "description": ("Deliver a program file as your answer: accepted only if its transform reproduces "
                        "every training pair (checked like test_program; a program that embeds a grid as a "
                        "literal -- a nested list of 20 or more numbers -- or compares a whole grid to a literal "
                        "is rejected). One submission: the first accepted program is your answer and ends the "
                        "session; a submit that is not accepted does not count -- fix the program and submit "
                        "again."),
        "parameters": {"type": "object",
                       "properties": {"path": {"type": "string",
                                               "description": "Program file path (default transform.py)."}},
                       "required": []}}},
    # NOTES (arcagi3's notes tool): appending is cheap, so findings get written as they happen
    # (v4h REAP traces: 7 of 73 trimmed sessions had written a notes file before their first trim)
    {"type": "function", "function": {
        "name": "notes",
        "description": ("Your notes (notes.md), kept when the conversation is compacted and shown to you "
                        "again afterwards. add: append an entry to the Log as soon as you learn something (a fact "
                        "about the examples, a rule confirmed, a hypothesis ruled out and why, what a check "
                        "showed, which file holds what). text: rewrite all notes, consolidating the Log and "
                        "dropping what turned out wrong. It fits in the same turn as your other calls."),
        "parameters": {"type": "object",
                       "properties": {"add": {"type": "string",
                                              "description": "An entry to append to the Log."},
                                      "text": {"type": "string",
                                               "description": "All notes, replacing them."}},
                       "required": []}}},
]

# 2-SUBMIT wording (SessionConfig.submits = 2): v18's sentence for each single-submit one (6204cea9 reversed), each
# replaced exactly once (_two_submit asserts it, so a reworded prompt fails loudly instead of mixing protocols).
_TWO_SUBMIT_PROMPT = (
    ("You have one submission: the first program the submit tool accepts is your answer, and it ends the session.",
     "You have two submissions; the task is solved if either is right."),
    ("choose the simpler, more likely reading. Submitting ends the session, so audit first.",
     "submit the simpler, more likely reading first, then the other."),
)
_TWO_SUBMIT_TOOL = (
    ("Deliver a program file as your answer:", "Deliver a program file as an answer:"),
    ("One submission: the first accepted program is your answer and ends the session; a submit that is not "
     "accepted does not count -- fix the program and submit again.",
     "Two submissions: after the first accepted one the session continues for a second program with a different "
     "rule; a second accepted submission, or resubmitting the same program, ends the session."),
)
_TWO_SUBMIT_WHY = "your submitted answers were accepted"


def _two_submit(text: str, pairs: Sequence[Tuple[str, str]]) -> str:
    for old, new in pairs:
        assert text.count(old) == 1, f"2-submit wording: {old[:50]!r} found {text.count(old)} times"
        text = text.replace(old, new)
    return text


def _truncate_middle(text: str, max_chars: int) -> str:
    """Head+tail cap with an explicit '[... N chars omitted ...]' marker —
    output is never silently dropped and never reformatted, only elided in
    the middle when it exceeds `max_chars`."""
    if len(text) <= max_chars:
        return text
    head = max(1, int(max_chars * 0.6))
    tail = max(1, max_chars - head)
    omitted = len(text) - head - tail
    return f"{text[:head]}\n[... {omitted} chars omitted ...]\n{text[-tail:]}"


def resolve_workdir_path(workdir: str, path: str) -> str:
    """Resolve a model-supplied path STRICTLY inside `workdir` (the same dir
    the session worker chdir'd into) and return the absolute host path.
    Raises ValueError with _PATH_ESCAPE_MSG for absolute paths (drive-letter
    and rooted forms included) and for anything whose real resolution
    (.. traversal, symlinks) lands on or outside the workdir root — a path
    must name a file strictly inside the tree."""
    p = (path or "").strip()
    if not p:
        raise ValueError("path must be a non-empty relative path")
    if os.path.isabs(p) or os.path.splitdrive(p)[0]:
        raise ValueError(_PATH_ESCAPE_MSG)
    root = os.path.realpath(workdir)
    resolved = os.path.realpath(os.path.join(root, p))
    if not os.path.normcase(resolved).startswith(os.path.normcase(root) + os.sep):
        raise ValueError(_PATH_ESCAPE_MSG)
    return resolved


_THINK_SPAN_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_spans(text: str) -> str:
    """Remove every closed <think>...</think> span from `text`; an unclosed
    <think> (a truncated turn) strips from <think> to the end of the
    message. A DANGLING </think> whose opener never appears strips from the
    START of the message through it: Qwen3.8's chat template auto-opens the
    think block inside the prompt, so the generation carries only the close
    tag — the fair-slice audit found 96% of assistant turns shaped
    'reasoning</think>visible' and this function matching NOTHING (every
    'strip' arm silently resent full reasoning; strip vs preserve never
    differed client-side). The surrounding text is kept verbatim — removal
    only, no reflow."""
    close = text.find("</think>")
    if close != -1:
        opener = text.find("<think>")
        if opener == -1 or opener > close:
            # implicit opener at message start (auto-opened template)
            text = text[close + len("</think>"):]
    out = _THINK_SPAN_RE.sub("", text)
    i = out.find("<think>")
    if i != -1:
        out = out[:i]
    return out


def _est_text_tokens(s: str) -> int:
    """Digit-aware token estimate. This tokenizer never merges digits (proven
    by direct encode: 1 grid cell = 1 token), so digit/newline-heavy text --
    printed grids, the dominant content of these sessions -- runs at ~1
    token/char while prose/code runs ~3.5 chars/token. A flat chars//3
    underestimated grid-heavy prompts ~3x and let smoke #8's 136b0064 reach
    a real server 400 under the guard's nose."""
    digitish = sum(1 for c in s if c.isdigit() or c == "\n")
    return digitish + int((len(s) - digitish) / 3.5)


def estimate_prompt_tokens(messages: List[dict]) -> int:
    """Conservative token estimate of an outgoing request: content + tool-call
    argument payloads (where the code lives), digit-aware, plus fixed
    per-message wrapper overhead, scaled by a measured calibration factor.
    1.2 comes from ground truth: fair1's 800d221b died to a real 400 whose
    server-reported prompt was 107,073 tokens against our 92,043 estimate
    (actual/est 1.163 — numpy-repr grids, tool schemas, and template
    wrappers all run denser than the prose ratio assumes)."""
    total = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            # multimodal user message: text parts + a flat per-image estimate
            for part in content:
                if part.get("type") == "text":
                    total += _est_text_tokens(part.get("text") or "")
                elif part.get("type") == "image_url":
                    total += _IMAGE_EST_TOKENS
        else:
            total += _est_text_tokens(content or "")
        # preserve-thinking arm resends separated reasoning; count it
        total += _est_text_tokens(m.get("reasoning_content") or "")
        for tc in (m.get("tool_calls") or []):
            total += _est_text_tokens(str(tc.get("function", {}).get("arguments", "")))
    return int(1.2 * total) + 16 * len(messages)


def _trim_history(messages: List[dict], limit: float, scale: float,
                  note: dict, keep_frac: float = TRIM_KEEP, fixed: float = 0.0, min_turns: int = 0) -> List[dict]:
    """CONTEXT TRIMS: the system prompt and the task message (messages[0:2],
    unchanged -- they stay the cached prompt prefix) + `note` (the harness
    note: what happened, the workspace's files) + the newest whole turns of
    messages[2:] up to keep_frac x `limit` tokens, from a model turn on (a
    turn = one model reply + what followed it: tool results, images, nudges),
    so every kept tool result keeps its call. limit 0 (or one huge turn): the
    last model turn alone. A previous trim's note (a user message before the
    first kept model turn) is never kept. fixed (SessionConfig.trim_fixed): the
    tokens of what the trim puts back besides the turns (system prompt, task
    message, note, tool schemas) also count against keep_frac x limit, so the
    trimmed context is keep_frac x limit in all, as arcagi3's steady-state
    (1 + keep_frac) / 2 x the limit assumes. min_turns: at least the last
    min_turns model turns stay whatever their size (the trim after a cut reply's
    notes turn: the cut reply, whose reasoning the request promised to keep)."""
    keep: List[dict] = []
    total = 0.0
    for m in reversed(messages[2:]):
        total += scale * estimate_prompt_tokens([m])
        if total > limit * keep_frac - fixed:
            break
        keep.append(m)
    keep.reverse()
    while keep and keep[0].get("role") != "assistant":
        keep.pop(0)
    starts = [i for i in range(2, len(messages)) if messages[i].get("role") == "assistant"]
    if not keep:
        keep = messages[starts[-1]:] if starts else []
    if min_turns and starts:
        first = starts[-min(min_turns, len(starts))]
        if len(messages) - len(keep) > first:
            keep = messages[first:]
    return [messages[0], messages[1], note, *keep]


def _drop_notes_turn(messages: List[dict], entirely: bool = False) -> List[dict]:
    """NOTES BEFORE A TRIM, at the trim (SessionConfig.drop_notes_turn, off by default): the request and the
    turn that answered it leave the context -- the trim note shows notes.md, so the turn's notes(text=...)
    would only repeat it (user 2026-10-06; ~1k tokens a trim at the median). Only a turn of notes calls
    alone: one that also ran other tools keeps its results (and the request with it). entirely
    (SessionConfig.drop_notes_turn_all): the request and everything after it go, whatever the turn called.
    Returns `messages` itself when nothing goes."""
    asks = [i for i, m in enumerate(messages)
            if m.get("role") == "user" and m.get("content") in _TRIM_NOTES_REQUESTS]
    if not asks:
        return messages
    models = [m for m in messages[asks[-1] + 1:] if m.get("role") == "assistant"]
    if entirely:
        return messages[:asks[-1]] if models else messages
    calls = [tc for m in models for tc in (m.get("tool_calls") or [])]
    if not models or any(not m.get("tool_calls") for m in models) \
            or any((tc.get("function") or {}).get("name") != "notes" for tc in calls):
        return messages
    return messages[:asks[-1]]


def _signature(node: ast.AST, width: int = 48) -> str:
    """A function as name(args), a class as its name (the arcagi3 v4 file list: models called
    their own functions with wrong arguments when the list named them only)."""
    if isinstance(node, ast.ClassDef):
        return f"class {node.name}"
    args = ast.unparse(node.args)
    return f"def {node.name}({args if len(args) <= width else args[: width - 3] + '...'})"


_FILES_SHOWN = 40


def _files_text(workdir: str) -> str:
    """The working directory, one file per line; a .py file with its top-level classes and
    functions; the harness's renderings (images/) as a count."""
    out: List[str] = []
    n_images = n_calls = 0
    for root, dirs, files in os.walk(workdir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
        for name in sorted(files):
            rel = os.path.relpath(os.path.join(root, name), workdir).replace(os.sep, "/")
            if name.startswith("."):
                continue
            if rel.startswith("images/") and name.endswith(".png"):
                n_images += 1
                continue
            if rel.startswith("history/call_") and name.endswith(".py"):
                n_calls += 1
                continue
            line = rel
            if name.endswith(".py"):
                try:
                    with open(os.path.join(root, name), encoding="utf-8", errors="replace") as f:
                        tree = ast.parse(f.read())
                    names = [_signature(n) for n in tree.body
                             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
                    if names:
                        line += f": {', '.join(names[:8])}{', ...' if len(names) > 8 else ''}"
                except (SyntaxError, ValueError, OSError):
                    line += " (syntax error)"
            out.append(line)
    if n_images:
        out.append(f"images/ ({n_images} PNG renderings)")
    if n_calls:
        out.append(f"history/ (the code of your {n_calls} run_python calls: call_1.py ...)")
    more = [f"- ... {len(out) - _FILES_SHOWN} more"] if len(out) > _FILES_SHOWN else []
    return "\n".join(["Your files:", *(f"- {x}" for x in out[:_FILES_SHOWN]), *more])


# The server refuses a prompt with more images than vLLM's --limit-mm-per-prompt (64 on our
# servers; HTTP 400, which would end the session). Checked right before every call (arcagi3
# v4.1): above it the oldest images are dropped (their text stays), down to MAX_IMAGES - 16 at
# once (every drop changes the prompt prefix).
MAX_IMAGES = 64


def _n_images(m: dict) -> int:
    content = m.get("content")
    return sum(p.get("type") == "image_url" for p in content) if isinstance(content, list) else 0


def _cap_images(messages: List[dict]) -> List[dict]:
    """The messages with the oldest images dropped when there are more than MAX_IMAGES; the
    same list otherwise."""
    n = sum(_n_images(m) for m in messages)
    if n <= MAX_IMAGES:
        return messages
    out = list(messages)
    for i, m in enumerate(out):
        if n <= MAX_IMAGES - 16:
            break
        k = _n_images(m)
        if k:
            text = " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
            out[i] = {**m, "content": f"{text} [older image dropped]".strip()}
            n -= k
    return out


def _sanitize_outgoing_tool_calls(messages: List[dict]) -> List[dict]:
    """Outgoing-request copy in which any assistant tool_call whose
    `arguments` string is not valid JSON is replaced by "{}". fair5's
    8f3a5a89: the model hit the completion cap MID-tool-call, vllm returned
    the truncated arguments string, and every subsequent request 400'd when
    the server re-parsed the broken JSON out of history ('Unterminated
    string') — a poisoned-history death loop. The parse error was already
    answered to the model as that call's tool result; the broken payload
    itself must not travel back. Fresh dicts only where needed; the stored
    trace keeps the original."""
    out: List[dict] = []
    for m in messages:
        tcs = m.get("tool_calls")
        if m.get("role") == "assistant" and tcs:
            bad = []
            for i, tc in enumerate(tcs):
                try:
                    json.loads(tc.get("function", {}).get("arguments") or "{}")
                except (json.JSONDecodeError, TypeError):
                    bad.append(i)
            if bad:
                m = dict(m)
                new_tcs = [dict(tc) for tc in tcs]
                for i in bad:
                    new_tcs[i]["function"] = dict(new_tcs[i]["function"],
                                                  arguments="{}")
                m["tool_calls"] = new_tcs
        out.append(m)
    return out


def _is_done_reply(content: Optional[str]) -> bool:
    """True when a toolless reply is the model's explicit finish signal:
    after think-span stripping, some line of the reply is exactly DONE
    (case-sensitive; surrounding whitespace on the line is tolerated, an
    inline 'well DONE' mention is not a stop)."""
    if not isinstance(content, str) or not content:
        return False
    return any(line.strip() == _DONE_TOKEN
               for line in strip_think_spans(content).splitlines())


# ---------------------------------------------------------------------------
# Worker side (runs in the SessionPool's spawned child process).
# ---------------------------------------------------------------------------

def _format_traceback(e: BaseException) -> str:
    """Full traceback text with the harness's own exec/eval/call frame
    dropped, so the first frame the model sees is its own code
    ('File "<session>" / "<program>", line N'). Line numbers + exception
    text are preserved verbatim."""
    tb = e.__traceback__
    if tb is not None:
        tb = tb.tb_next
    return "".join(traceback.format_exception(type(e), e, tb)).rstrip("\n")


# WHAT A CHECKED PROGRAM PRINTS (run-8 feedback: "no way to see why"; a branch that never fired
# looked like a wrong rule): kept per example and shown under the failing ones, capped.
PRINTED_CAP = 1_500        # per example (and for the file's own top-level output)
PRINTED_CAP_TOTAL = 4_000  # per report


def _printed_text(payload: dict, which: Sequence[int], label: str, who: str = "transform") -> str:
    """The report's section of what the program printed: while loading, then on each listed example."""
    parts = []
    load = str(payload.get("printed_load") or "").strip()
    if load:
        parts.append(f"printed while loading {who}:\n" + "\n".join("  " + x for x in load.splitlines()))
    entries = payload.get("pairs") or []
    for k in which:
        if k < len(entries):
            t = str(entries[k].get("printed") or "").strip()
            if t:
                parts.append(f"printed by {who} on {label} {k + 1}:\n"
                             + "\n".join("  " + x for x in t.splitlines()))
    return ("\n" + _truncate_middle("\n".join(parts), PRINTED_CAP_TOTAL)) if parts else ""


def _printed_by_example(payload: dict, which: Sequence[int], label: str, who: str) -> Tuple[str, Dict[int, str]]:
    """_printed_text for a check report, each example's prints shown under that example: (what the file printed
    while loading, {example index: what it printed on it}); PRINTED_CAP_TOTAL shared between them."""
    parts: Dict[object, str] = {}
    load = str(payload.get("printed_load") or "").strip()
    if load:
        parts["load"] = f"printed while loading {who}:\n" + "\n".join("  " + x for x in load.splitlines())
    entries = payload.get("pairs") or []
    for k in which:
        t = str(entries[k].get("printed") or "").strip() if k < len(entries) else ""
        if t:
            parts[k] = f"printed by {who} on {label} {k + 1}:\n" + "\n".join("  " + x for x in t.splitlines())
    if sum(len(v) for v in parts.values()) > PRINTED_CAP_TOTAL:
        parts = {k: _truncate_middle(v, PRINTED_CAP_TOTAL // len(parts)) for k, v in parts.items()}
    load_text = "\n" + parts.pop("load") if "load" in parts else ""
    return load_text, {k: "\n" + v for k, v in parts.items()}


# SOFT TIMEOUT (2026-10-15, user: "do 1"; the grid-runs trio's feedback: test_program "did not finish within 10s
# (infinite loop...) with no stdout and no line number" -- the pool's hard kill at the deadline takes the whole job
# with it, while a run_python timeout already returns what was printed and where the code was): an alarm
# VERIFY_SOFT_MARGIN s before the job's deadline stops the program where it is. The report keeps the examples
# already checked, names the one it was running, where it was (its frames, with their source lines) and what it
# printed; later examples are marked not run. Code stuck inside one C call (no bytecode boundary for the signal)
# still meets the hard kill and the old message. Linux only (SIGALRM); elsewhere the job runs as before.
VERIFY_SOFT_MARGIN = 2.0


class _SoftTimeout(BaseException):
    """The verify job's alarm. A BaseException, so a program's `except Exception` does not swallow it."""


def _arm_soft_timeout(timeout: Optional[float]):
    """Start the alarm (timeout - VERIFY_SOFT_MARGIN s, at least 0.5 s); returns the previous handler, or None
    when nothing was armed (no SIGALRM, no timeout)."""
    if not timeout or not hasattr(signal, "SIGALRM"):
        return None

    def _fire(signum, frame):
        raise _SoftTimeout()
    try:
        old = signal.signal(signal.SIGALRM, _fire)
        signal.setitimer(signal.ITIMER_REAL, max(0.5, float(timeout) - VERIFY_SOFT_MARGIN))
    except (ValueError, OSError):   # (not the main thread: no alarm, the hard deadline as before)
        return None
    return old


def _disarm_soft_timeout(old) -> None:
    if old is None:
        return
    signal.setitimer(signal.ITIMER_REAL, 0)
    signal.signal(signal.SIGALRM, old)


def _stopped_here(e: BaseException, elapsed: float) -> str:
    """Where a program was when the alarm stopped it: its frames, innermost last, with source lines."""
    tb = e.__traceback__.tb_next if e.__traceback__ is not None else None
    stack = [f for f in traceback.extract_tb(tb) if not (f.name == "_fire" and f.filename == __file__)]  # (the alarm)
    frames = "".join(traceback.format_list(stack)).rstrip("\n")
    return (f"timeout: stopped after {elapsed:.1f}s, near the time limit (an infinite loop, or too slow?) -- "
            "it was running here (innermost call last):\n" + (frames or "  (no frame of your code)"))


def _exec_verify_job(program_src: str, pairs: List[Tuple[Grid, Grid]], timeout: Optional[float] = None) -> dict:
    """Server-side verification of a transform(grid) program on the train
    pairs, in a FRESH namespace (never a python call's — a registered
    candidate must be self-contained, because select.py re-applies it to the
    test inputs in a fresh sandbox at session end; verifying it against
    session-local variables would admit programs that later can't run).
    Unlike sandbox._exec_transform_job (repr(e) only) this returns FULL
    tracebacks per failing pair — the freeform design's error-transparency
    contract."""
    namespace = sandbox._namespace()
    baseline = set(sys.modules.keys())
    loaded = io.StringIO()  # what the file and each call print (run 8: prints were thrown away)
    # (the file's source for the tracebacks' "<program>" frames: a traceback shows each line, not only its number)
    linecache.cache["<program>"] = (len(program_src), None, program_src.splitlines(True), "<program>")
    t0 = time.monotonic()
    old_alarm = _arm_soft_timeout(timeout)
    try:
        try:
            with contextlib.redirect_stdout(loaded), contextlib.redirect_stderr(loaded):
                exec(compile(program_src, "<program>", "exec"), namespace)  # noqa: S102
        except _SoftTimeout as e:
            return {"compile_error": _stopped_here(e, time.monotonic() - t0).replace(
                        "it was running here", "loading the file (its top-level code) was running here", 1),
                    "printed_load": _truncate_middle(loaded.getvalue(), PRINTED_CAP)}
        except BaseException as e:  # noqa: BLE001 - untrusted source
            return {"compile_error": _format_traceback(e),
                    "printed_load": _truncate_middle(loaded.getvalue(), PRINTED_CAP)}
        transform = namespace.get("transform")
        if not callable(transform):
            return {"compile_error": "no callable 'transform' defined"}
        per: List[dict] = []
        for k, (inp, expected) in enumerate(pairs):
            buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                    out = to_grid(np.asarray(transform(to_array(inp))))
            except _SoftTimeout as e:
                per.append({"ok": False, "got": None,
                            "error": _truncate_middle(_stopped_here(e, time.monotonic() - t0), _WORKER_TEXT_CAP),
                            "printed": _truncate_middle(buf.getvalue(), PRINTED_CAP)})
                per += [{"ok": False, "got": None, "printed": "",
                         "error": f"not run: the time limit ran out while the program was on input {k + 1}"}
                        for _ in pairs[k + 1:]]
                return {"pairs": per, "printed_load": _truncate_middle(loaded.getvalue(), PRINTED_CAP),
                        "timed_out_at": k}
            except BaseException as e:  # noqa: BLE001 - untrusted transform
                per.append({"ok": False, "got": None,
                            "error": _truncate_middle(_format_traceback(e), _WORKER_TEXT_CAP),
                            "printed": _truncate_middle(buf.getvalue(), PRINTED_CAP)})
                continue
            per.append({"ok": bool(out == expected), "got": out, "error": None,
                        "printed": _truncate_middle(buf.getvalue(), PRINTED_CAP)})
        return {"pairs": per, "printed_load": _truncate_middle(loaded.getvalue(), PRINTED_CAP)}
    finally:
        _disarm_soft_timeout(old_alarm)
        linecache.cache.pop("<program>", None)
        sandbox._scrub_new_modules(baseline)


def _session_worker_loop(job_q, result_q, memory_mb: int, workdir: Optional[str]) -> None:
    """Verify-worker body — the SessionPool spawn target. Structure mirrors
    sandbox._worker_loop exactly (ready announcement before the RLIMIT_AS
    cap, started/done messages, per-job CPU-budget extension, corpse notes on
    a broken result queue, and the SAME giant-result cap before any pickle
    crosses the pipe) plus the "sess_verify" kind (full-traceback
    verification). Rooted in the workdir like the python calls (cwd, first
    import root, the pre-imported names as builtins): a program may import
    the model's other files, and every job's new modules are scrubbed after
    it, so an edited file is read again. "transform"/"check" jobs are
    delegated to sandbox's own exec helpers so the inherited pool self-test
    and select.py's end-of-session apply run through this same worker."""
    sandbox._block_network()
    pid = os.getpid()
    try:
        pyrun.install_preimported(workdir)
    except OSError:
        pass
    try:
        result_q.put(("ready", pid, None))
    except Exception:  # noqa: BLE001 - broken queue: pool's ready-wait times out and reports
        return
    sandbox._limit_memory_once(memory_mb)
    if workdir:
        sandbox.confine(workdir)  # the checked programs see only the workspace, as the python calls do
    while True:
        item = job_q.get()
        if item is None:
            return
        job_id, kind, program_src, payload, _timeout = item
        sandbox._extend_cpu_budget()
        try:
            result_q.put(("started", job_id, pid))
        except Exception as e:  # noqa: BLE001 - queue broken; watchdog will notice
            try:
                print(f"[session worker {pid}] DYING: result queue put failed: {e!r}",
                      file=sys.__stderr__, flush=True)
            except Exception:  # noqa: BLE001
                pass
            return
        try:
            if kind == "sess_verify":
                result = _exec_verify_job(program_src, payload, _timeout)
            elif kind == "transform":
                result = sandbox._exec_transform_job(program_src, payload)
            elif kind == "check":
                result = sandbox._exec_check_job(program_src, payload)
            else:
                result = {"sandbox_error": f"unknown job kind: {kind!r}"}
        except BaseException as e:  # noqa: BLE001 - never die silently on an unexpected error
            result = {"sandbox_error": f"worker exec failure: {e!r}"}
        # Giant-result cap — same defense, same threshold as
        # sandbox._worker_loop (h1 postmortem: a killed writer mid-put on a
        # multi-megabyte payload corrupts the shared pipe for everyone).
        try:
            n_bytes = len(pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
            if n_bytes > sandbox._MAX_RESULT_BYTES:
                result = {"sandbox_error": f"result too large ({n_bytes} bytes > "
                                           f"{sandbox._MAX_RESULT_BYTES} cap) - discarded before the pipe"}
        except Exception as e:  # noqa: BLE001 - unpicklable result would jam the queue put
            result = {"sandbox_error": f"result not picklable: {e!r}"}
        try:
            result_q.put(("done", job_id, result))
        except Exception:  # noqa: BLE001
            return


class SessionPool(sandbox.SandboxPool):
    """One session, one dedicated verify worker: a SandboxPool locked to
    n_workers=1 whose spawn target is _session_worker_loop (workdir-rooted,
    + sess_verify) instead of sandbox._worker_loop. EVERYTHING else —
    queue-wait vs post-pickup execution deadlines, watchdog kill+respawn,
    jammed-pool full rebuild, health counters, the startup self-test (its
    "transform" probe job is handled by delegation) — is inherited from
    SandboxPool untouched. The python calls do not use it (pyrun.py: a new
    process each)."""

    def __init__(self, workdir: Optional[str] = None,
                 memory_mb: int = sandbox.DEFAULT_MEMORY_MB,
                 queue_timeout: float = sandbox.DEFAULT_QUEUE_TIMEOUT,
                 self_test: bool = True):
        self.workdir = workdir  # set BEFORE start() ever spawns a worker
        super().__init__(n_workers=1, memory_mb=memory_mb,
                         queue_timeout=queue_timeout, self_test=self_test)

    def _spawn_worker(self) -> None:
        proc = self._ctx.Process(target=_session_worker_loop,
                                 args=(self._job_q, self._result_q, self.memory_mb, self.workdir),
                                 daemon=True)
        proc.start()
        with self._lock:
            self._workers[proc.pid] = proc


# ---------------------------------------------------------------------------
# AST guards (submit only, per the settled design).
# ---------------------------------------------------------------------------

def _is_nested_seq_literal(node: ast.AST) -> bool:
    """A list/tuple literal at least one of whose DIRECT elements is itself
    a list/tuple literal."""
    return isinstance(node, (ast.List, ast.Tuple)) and any(
        isinstance(elt, (ast.List, ast.Tuple)) for elt in node.elts)


def _count_int_constants(node: ast.AST) -> int:
    return sum(1 for child in ast.walk(node)
               if isinstance(child, ast.Constant)
               and isinstance(child.value, int) and not isinstance(child.value, bool))


def _is_grid_literal(node: ast.AST, min_width: int = 2) -> bool:
    """A constant GRID: >= 2 rows of the same width (>= min_width), every cell an integer
    constant 0-9 -- the shape a retyped grid takes. Not offset tables ((0, -1), ...), not
    tuples of names (((tr, tc), d)), not ragged lists (eval-120 2026-10-09: e87109e9 lost 4
    submits and ~20 turns to `((tr, tc), d) in seen`; dfadab01 to a cell-offset table)."""
    if not isinstance(node, (ast.List, ast.Tuple)) or len(node.elts) < 2:
        return False
    widths = set()
    for row in node.elts:
        if not isinstance(row, (ast.List, ast.Tuple)):
            return False
        for cell in row.elts:
            if not (isinstance(cell, ast.Constant) and type(cell.value) is int and 0 <= cell.value <= 9):
                return False
        widths.add(len(row.elts))
    return len(widths) == 1 and widths.pop() >= min_width


def _is_grid_list_literal(node: ast.AST) -> bool:
    """A list/tuple literal of constant grids (what `g in [...]` looks a grid up in)."""
    return isinstance(node, (ast.List, ast.Tuple)) and bool(node.elts) and all(
        _is_grid_literal(e) for e in node.elts)


def _quote(code: str, node: ast.AST, width: int = 90) -> str:
    """'line N: <source>' of a node, cut to `width` characters (the rejection names it)."""
    src = " ".join((ast.get_source_segment(code, node) or "").split())
    return f"line {getattr(node, 'lineno', '?')}: {src[:width]}{' ...' if len(src) > width else ''}"


_EQ_OPS = (ast.Eq, ast.NotEq)
_IN_OPS = (ast.In, ast.NotIn)


def submit_guard(code: str) -> Optional[str]:
    """None when the code is clean; otherwise the rejection message, naming the literal.
    Guard 1: a constant grid literal (_is_grid_literal: rows of one width >= 3) with
    >= AST_GUARD_MIN_INTS integers (a retyped grid). Guard 2: a grid compared with a constant
    grid -- `x == <grid literal>` or `x in <list of grid literals>` where x is not itself a
    literal (a grid-lookup table); no size threshold, small grids hardcode too.
    Unparsable code passes the guard untouched: server-side verification
    reports the real compile error, which is more informative than a guard
    message about literals that were never parsed."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if _is_grid_literal(node, min_width=3):
            n_ints = _count_int_constants(node)
            if n_ints >= AST_GUARD_MIN_INTS:
                return (f"submit rejected: the code embeds a grid-shaped literal with "
                        f"{n_ints} integers ({_quote(code, node)}; 20 or more is rejected) -- {_COMPUTE_HINT}, "
                        "and build a fixed pattern in code")
        if isinstance(node, ast.Compare):
            sides = [node.left] + list(node.comparators)
            for op, a, b in zip(node.ops, sides, sides[1:]):
                for x, lit in ((a, b), (b, a)):
                    if isinstance(x, (ast.List, ast.Tuple)):
                        continue  # literal vs literal: (dr, dc) in [(0, 1), (1, 0)]
                    if ((isinstance(op, _EQ_OPS) and _is_grid_literal(lit))
                            or (isinstance(op, _IN_OPS) and lit is b and _is_grid_list_literal(lit))):
                        return ("submit rejected: the code compares whole grids to constant "
                                f"literals (a lookup table; {_quote(code, node)}) -- "
                                "compute the transformation instead")
    return None


# ---------------------------------------------------------------------------
# Candidate registry.
# ---------------------------------------------------------------------------

@dataclass
class SessionCandidate:
    """One server-verified candidate in the session registry. Only the
    harness's own verification ever creates one — model self-reports never
    enter the registry."""
    program_src: str
    order_idx: int                       # tool-call ordinal at registration (selection tiebreak)
    tier: str                            # "test_program" | "submit" | "auto" (silent capture on write/edit)
    per_pair: List[Tuple[bool, object]]  # (matched, output_or_error_text) per train pair
    n_matched: int
    n_pairs: int
    all_train_verified: bool             # every pair matched AND not literal-flagged
    literal_screen_flagged: bool
    mdl: int
    path: str = ""                       # the file it was read from (traces)

    def to_candidate_result(self) -> CandidateResult:
        """Adapter into harness.CandidateResult so select.py's ranking +
        assembly applies unchanged: no LOO tier in freeform sessions
        (held_out_idx None / loo_verified False for every candidate), so
        rank order degrades to exactly 'full-pass ranked simplest-first
        (mdl, then registration order), else best partial'."""
        return CandidateResult(
            program_src=self.program_src, round_idx=self.order_idx, held_out_idx=None,
            per_demo=list(self.per_pair), all_demo_verified=self.all_train_verified,
            loo_verified=False, literal_screen_flagged=self.literal_screen_flagged,
            mdl=self.mdl)


@dataclass
class ToolEvent:
    """Compact per-tool-call health record (driver metrics + traces)."""
    call_idx: int
    tool: str
    outcome: str  # ok|timeout|error|sandbox_error|pass|fail|rejected|unknown_tool|bad_args


@dataclass
class SessionResult:
    """TaskResult-compatible record for one session: the fields
    eval-side scoring relies on (task_id / attempts / tokens_used /
    time_seconds / failure_bucket) keep harness.TaskResult's names and
    shapes; the rest is session-specific telemetry plus the full
    conversation for --save-traces."""
    task_id: str
    attempts: List[List[Optional[Grid]]]
    registry: List[SessionCandidate] = field(default_factory=list)
    messages: List[dict] = field(default_factory=list)
    tool_events: List[ToolEvent] = field(default_factory=list)
    tokens_used: int = 0
    time_seconds: float = 0.0
    n_llm_calls: int = 0
    n_tool_calls: int = 0
    n_run_python: int = 0
    n_write_file: int = 0
    n_edit_file: int = 0
    n_test_program: int = 0
    n_submit: int = 0
    # Native tool calls whose arguments failed to parse/validate (each one
    # was answered with a per-call parse-error result; the model's
    # malformed-call rate is a first-class health metric).
    n_malformed_calls: int = 0
    # CONTEXT TRIMS: one record per trim / cut / images, {"call", "kind", "tokens_before",
    # "tokens_after", "messages_before", "messages_after", "at_message"} (at_message: the
    # trace's length then, so a trace can be aligned with what the model was shown).
    trims: List[dict] = field(default_factory=list)
    # Silent tier-"auto" registrations (write/edit of a transform .py).
    n_auto_captures: int = 0
    n_view_image: int = 0
    n_notes: int = 0
    n_run_programs: int = 0
    any_train_verified: bool = False
    solved_by_submit: bool = False
    # solved_submit | budget_seconds | max_turns | context_full |
    # model_stopped | task_error | not_started (gate: no slot before the deadline)
    end_reason: str = "model_stopped"
    # Full traceback of the exception behind a task_error end ("" otherwise).
    # Smoke #10: a task died with the repr printed to a stderr nobody kept —
    # the cause must live in the trace/summary, not the terminal.
    error_text: str = ""
    # harness-compatible coarse bucket: "verified" | "never_verified" |
    # "budget_exceeded" (a verified registry wins over a budget end — the
    # verified candidate is the durable fact; end_reason keeps the cutoff
    # visible). eval_session.py refines "verified" -> solved /
    # verified_but_wrong once it knows the answer.
    failure_bucket: str = "never_verified"
    pool_respawns: int = 0
    # PHASE TIMING (added to find where session wall time goes). Measured
    # duty cycle is 95.6% generating at conc1 but only 74.3% at conc16, and
    # the harness's own per-turn Python work is 8ms (benchmarked), so the
    # loss is elsewhere. These attribute it exactly instead of by inference.
    t_llm: float = 0.0        # inside llm.chat_tools
    t_tools: float = 0.0      # inside _conditional_tool_call (sandbox)
    t_images: float = 0.0     # rendering/encoding pending images
    t_select: float = 0.0     # end-of-session attempt assembly (runs programs)
    t_pool_start: float = 0.0
    # FINAL FEEDBACK: {"end_reason", "text", "finish", "usage", "reasoning_chars", "from_reasoning",
    # "trimmed", "seconds"} or {"..., "error"}; None when the turn is off (not in tokens_used/time_seconds)
    feedback: Optional[dict] = None
    pool_jobs_resolved_normally: int = 0
    pool_jobs_resolved_by_watchdog: int = 0
    # trims asked for notes first (_TRIM_NOTES_REQUEST), and how many of those got a notes call
    n_trim_requests: int = 0
    n_trim_notes: int = 0
    # CUT REPLY: model turns the server cut at their token limit (finish_reason "length"), with or without tool calls
    n_cut_replies: int = 0
    # THE GATE (gate.py): times the session gave its slot up, and the seconds it waited for one (not in
    # time_seconds)
    n_yields: int = 0
    t_wait: float = 0.0


# ---------------------------------------------------------------------------
# File contract.
# ---------------------------------------------------------------------------

def _write_task_json(task_dir: str, task: Task) -> str:
    """workdir/<task_id>/task.json: train pairs + test INPUTS only — test
    solutions are never written, so nothing in the session's reach can leak
    them."""
    os.makedirs(task_dir, exist_ok=True)
    path = os.path.join(task_dir, "task.json")
    payload = {"train": [{"input": p.input, "output": p.output} for p in task.train],
               "test": [{"input": p.input} for p in task.test]}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def materialize_task(base_dir: str, task: Task) -> str:
    """Driver entry point for the file contract: create
    base_dir/<task_id>/task.json plus images/ PNG renderings (train pairs +
    test INPUTS only, same no-solutions rule as task.json) and return the
    task's own workdir (the directory each session is rooted in)."""
    task_dir = os.path.join(base_dir, task.task_id)
    _write_task_json(task_dir, task)
    img_dir = os.path.join(task_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    for i, p in enumerate(task.train):
        # paired input->output view first: the mapping is far easier to read
        # with both grids in one frame than across two separate look-ups
        # named like the task text numbers them (Example 1, Test input 1), as every image the harness
        # makes (test1_output.png, check_example2.png): the 0-based train0_* names mixed up 3 sessions
        gridlib.save_pair_png(p.input, p.output,
                              os.path.join(img_dir, f"example{i + 1}_pair.png"))
        gridlib.save_png(p.input, os.path.join(img_dir, f"example{i + 1}_input.png"))
        gridlib.save_png(p.output, os.path.join(img_dir, f"example{i + 1}_output.png"))
    for i, p in enumerate(task.test):
        gridlib.save_png(p.input, os.path.join(img_dir, f"test{i + 1}_input.png"))
    return task_dir


# ---------------------------------------------------------------------------
# Intro prompt (grids rendered once, as digit text; no resource info, ever).
# ---------------------------------------------------------------------------

# GRID RUNS (2026-10-15, user: "add it and run evals"): under every task-message grid that is at least 75% one
# colour (its most frequent, gridlib.background), every row's runs of the other colours, as gridlib.row_runs prints
# them in later harnesses. scripts/grid_text_bench.py (Eden job 1848334: 420 position questions -- an object's box,
# the colour at (r,c), a run's ends, a row's / column's single marker, a row's cells of a colour -- x 7 layouts):
# on those grids 100% exact (the digit rows alone 97.0%, 0 misreads vs 6) at -73% reasoning tokens (mean 533 vs
# 1,994); a tens digit over every column, a header repeated under tall grids and the row number on the right did
# nothing; spaces between cells halved the tokens but tripled the misreads. 41% of 1,440 session-end answers asked
# for such a list. Costs ~0.7k task-message tokens per eval task (45% of its grids qualify).
GRID_RUNS_MAX_FILL = 0.25


def _grid_runs(grid) -> str:
    """The runs list under a task grid (SessionConfig.grid_runs): every row's runs of the colours other than the
    grid's most frequent one, when that colour covers at least 1 - GRID_RUNS_MAX_FILL of it; else ""."""
    g = np.asarray(grid)
    if g.ndim != 2 or g.size == 0:
        return ""
    bg = int(gridlib.background(g))
    if float((g != bg).mean()) > GRID_RUNS_MAX_FILL:
        return ""
    width = len(str(g.shape[0] - 1))
    lines = []
    for r, row in enumerate(g.tolist()):
        parts = [f"{a}-{b}:{v}" if b > a else f"{a}:{v}" for a, b, v in gridlib.runs(row) if v != bg]
        if parts:
            lines.append(f"r{r:>{width}}: " + " ".join(parts))
    if not lines:
        return ""
    return "\n".join([f"Runs per row (colour {bg}, the background, not listed):"] + lines)


def _grid_text(grid, grid_runs: bool) -> str:
    """A task-message grid: the digit rows, and with grid_runs the runs list under a sparse grid."""
    runs = _grid_runs(grid) if grid_runs else ""
    return _numbered(grid) + ("\n" + runs if runs else "")


def build_intro(task_id: str, train_pairs: Sequence[Tuple[Grid, Grid]],
                test_inputs: Sequence[Grid], grid_runs: bool = True, submits: int = 1) -> List[Dict[str, str]]:
    parts = [f"TASK {task_id}: {len(train_pairs)} training example(s), "
             f"{len(test_inputs)} test input(s)."]
    def shape(g: Grid) -> str:
        return f"{len(g)}x{len(g[0]) if g else 0}"
    for i, (gi, go) in enumerate(train_pairs):
        parts.append(f"Example {i + 1} INPUT ({shape(gi)}):\n{_grid_text(gi, grid_runs)}\n"
                     f"Example {i + 1} OUTPUT ({shape(go)}):\n{_grid_text(go, grid_runs)}")
    for j, g in enumerate(test_inputs):
        parts.append(f"Test input {j + 1} ({shape(g)}):\n{_grid_text(g, grid_runs)}")
    # PER-PAIR SUMMARY (the models' final feedback: hand-counting digit rows cost them most;
    # "a summary of shapes, palettes and changed cells up front" was a top request)
    parts.append("Computed by the harness (exact; rows x columns, colour: cell count; "
                 "(row,col) from 0, as show() numbers them):\n"
                 + "\n".join([f"- Example {i + 1}: {gridlib.pair_summary(gi, go)}"
                              for i, (gi, go) in enumerate(train_pairs)]
                             + [f"- Test input {j + 1}: {gridlib.grid_summary(g)}"
                                for j, g in enumerate(test_inputs)]))
    parts.append(_NATIVE_PROTOCOL_NOTE)
    # The tools are defined by their schemas (arcagi3's layout); the gridlib index -- Python functions,
    # not tools, one line each -- closes the system prompt.
    system = SESSION_SYSTEM_PROMPT if grid_runs else SESSION_SYSTEM_PROMPT.replace(_GRID_RUNS_PROMPT, "")
    if submits == 2:
        system = _two_submit(system, _TWO_SUBMIT_PROMPT)
    return [{"role": "system", "content": system + "\n\n" + prompts.gridlib_reference()},
            {"role": "user", "content": "\n\n".join(parts)}]


def _tools_schema(submits: int = 1) -> List[dict]:
    """TOOLS_SCHEMA for a session (a new list: callers may filter it); submits = 2: v18's submit description."""
    if submits != 2:
        return list(TOOLS_SCHEMA)
    return [t if t["function"]["name"] != "submit" else
            {**t, "function": {**t["function"],
                               "description": _two_submit(t["function"]["description"], _TWO_SUBMIT_TOOL)}}
            for t in TOOLS_SCHEMA]


# ---------------------------------------------------------------------------
# Tool-call extraction (native tool calls normalized to plain call dicts).
# ---------------------------------------------------------------------------

_ARG_HINTS = {
    "run_python": '{"code": "..."}',
    "write_file": '{"path": "...", "content": "..."}',
    "edit_file": '{"path": "...", "old": "...", "new": "..."}',
    "notes": '{"add": "..."}',
    "test_program": '{"path": "transform.py"}',
    "run_programs": '{"path": "transform.py, v2.py"}',
    "submit": '{"path": "transform.py"}',
    "view_image": '{"path": "images/example1_pair.png"}',
}
# Names the model used for a real tool or argument (d847b4d8 eval-120 traces): accepted as that
# tool / argument instead of costing a turn on an error.
_TOOL_ALIASES = {"write": "write_file", "write_content": "write_file"}
_RUN_PYTHON_CODE_ALIASES = ("command", "content", "run")


def _validate_tool_args(tool: Optional[str], args: dict) -> Tuple[Optional[dict], Optional[str]]:
    """Per-tool argument validation/normalization for the native protocol:
    (normalized_args, None) on success, (None, parse_error_text) otherwise.
    Unknown tool names pass through untouched — conditional answers those with
    its own 'unknown tool' result."""
    def bad(what: str) -> Tuple[None, str]:
        return None, f"{what}; call again with {_ARG_HINTS[tool]}"
    if tool == "run_python":
        code = args.get("code")
        if code is None and "path" not in args:
            # the d847b4d8 eval-120 runs sent "command"/"content"/"run" 15 times
            code = next((args[k] for k in _RUN_PYTHON_CODE_ALIASES if isinstance(args.get(k), str)), None)
        if not isinstance(code, str) or not code.strip():
            return bad('tool arguments must include a non-empty string "code" field')
        return {"code": code}, None
    if tool == "write_file":
        path, content = args.get("path"), args.get("content", args.get("code"))
        if not isinstance(path, str) or not path.strip():
            return bad('tool arguments must include a non-empty string "path" field')
        if not isinstance(content, str):
            return bad('tool arguments must include a string "content" field')
        return {"path": path.strip(), "content": content}, None
    if tool == "edit_file":
        path = args.get("path", DEFAULT_PROGRAM_PATH)   # an edit only applies where its old text is
        if not isinstance(path, str) or not path.strip():
            return bad('tool arguments must include a non-empty string "path" field')
        old, new = args.get("old"), args.get("new")
        if not isinstance(old, str) or not isinstance(new, str):
            return bad('tool arguments must include string "old" and "new" fields')
        return {"path": path.strip(), "old": old, "new": new}, None
    if tool == "notes":
        add, text = args.get("add"), args.get("text")
        if add is not None and not isinstance(add, str) or text is not None and not isinstance(text, str):
            return bad('"add" and "text" must be strings')
        if not (add or "").strip() and text is None:
            return bad('give "add" (an entry to append) or "text" (all notes, replacing them)')
        return {"add": add if (add or "").strip() else None, "text": text}, None
    if tool in ("test_program", "submit", "run_programs"):
        path = args.get("path", DEFAULT_PROGRAM_PATH)
        if path is None:
            path = DEFAULT_PROGRAM_PATH
        if not isinstance(path, str):
            return bad('the optional "path" field must be a string')
        return {"path": path.strip() or DEFAULT_PROGRAM_PATH}, None
    if tool == "view_image":
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return bad('tool arguments must include a non-empty string "path" field')
        return {"path": path.strip()}, None
    return dict(args), None


def _native_tool_calls(message: dict) -> List[dict]:
    """Parse an assistant message dict's tool_calls into normalized call
    dicts ({"id", "tool", "args", "parse_error"}). Malformed arguments
    (invalid JSON, or fields that fail _validate_tool_args) become a
    per-call parse_error answered in the tool result — the session
    continues, and _conditional_tool_call counts the call in
    SessionResult.n_malformed_calls — rather than a crash."""
    calls: List[dict] = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        name = _TOOL_ALIASES.get(fn.get("name"), fn.get("name"))
        entry = {"id": tc.get("id"), "tool": name, "args": None, "parse_error": None}
        raw = fn.get("arguments")
        try:
            args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            if not isinstance(args, dict):
                raise ValueError("arguments must decode to an object")
        except (json.JSONDecodeError, TypeError, ValueError):
            entry["parse_error"] = ("tool arguments were not valid JSON; call again with a "
                                    "JSON object of the tool's parameters")
            calls.append(entry)
            continue
        entry["args"], entry["parse_error"] = _validate_tool_args(name, args)
        calls.append(entry)
    return calls


# ---------------------------------------------------------------------------
# Session state + tool implementations (run on a thread via asyncio.to_thread;
# every pool.submit below is a blocking call).
# ---------------------------------------------------------------------------

@dataclass
class SessionConfig:
    exec_timeout: float = 30.0       # run_python post-pickup execution deadline
    verify_timeout: float = 10.0     # test_program/submit verification deadline (per call)
    # Applying a SUBMITTED program to a test input at the end: searches can need far longer than the 10 s
    # train check (REAP eval 446ef5d2: the correct program took 52 s on its 26x26 test input -> no answer,
    # task lost). Used only while the session's own time budget still covers it (else verify_timeout).
    apply_timeout: float = 120.0
    test_run_timeout: float = 30.0   # run_programs: each program on all test inputs, per call
    # Per-turn generation cap (reasoning + reply + its tool calls): headroom,
    # not pressure -- 32k lets nearly every think finish and reach its tool
    # call (eval-120 runs 5+6, 6,232 turns: p99 30k, 0.8% over 32k; 24k
    # truncated e87109e9 mid-reasoning three turns straight). It bounds how
    # far one turn takes the context past context_tokens, which max_model_len
    # is sized for. Total spend is governed by budget_seconds.
    max_completion_tokens: int = 32768
    # THE budget: wall-clock seconds per task (time, not tokens -- on a fixed
    # deadline time is what runs out; a token cap either never binds or cuts a
    # session still inside its time; generated tokens are counted, tokens_used,
    # never capped). 2800 = the Kaggle fair share (240 tasks x 16 streams in
    # 11.67 h). None = unbounded (offline tests).
    budget_seconds: Optional[float] = 2800.0
    # TOKEN BUDGET (offline evals, 2026-10-31: a score that does not depend on the server's speed): generated tokens
    # per task (the completion-mode counter, tokens_used), checked at turn ENTRY like budget_seconds - a turn started
    # under it runs to completion (overrun <= one turn, max_completion_tokens). None = no token cap.
    budget_tokens: Optional[int] = None
    # SUBMISSIONS (2026-11-01, user: "try 2submit version of this harness"): 1 = single submit (2026-10-21: the
    # first accepted program is the answer and ends the session; slot 2 is the selection's); 2 = v18's two-slot
    # protocol (the first accepted submit keeps the session for a differing second theory; a second distinct
    # accepted submit, a duplicate resubmit or DONE ends it), with v18's model-facing wording (_TWO_SUBMIT_*).
    submits: int = 1
    # TIME-BOUNDED TURNS. budget_seconds gates ENTRY to a turn; a turn started just under it would run to
    # completion (L4x4, fixed per-task slices: tasks overran 1.7-2.0x, starving the tail of the queue), so the call
    # is wrapped in asyncio.wait_for at the time left plus turn_overrun_grace_s: a turn past it is discarded and the
    # session ends (the registry keeps every server-verified candidate). The SOFT half -- each turn's token cap
    # clamped to (time left x the session's measured tokens/s), the session ended below min_turn_tokens -- was
    # removed 2026-10-20 (user: "remove a"): the rate counted queueing and prefill as generation, so one slow first
    # call with a short reply (3a25b0d8, consistent-v17 c32: 71 tokens in 313 s = 0.23 tok/s) ended a session
    # silently with 6,900 of its 7,200 s left; with the gate (Kaggle) there is no per-task slice to protect.
    # 60s of slack past the time left: the hard wall's grace, inside the submission window.
    turn_overrun_grace_s: float = 60.0
    min_turn_tokens: int = 2048          # the least reply room a turn is issued with (context-overflow retries)
    # Silent LLM-call ceiling; None = none (DEFAULT since 2026-10-19, user: the
    # time budget is the limit -- 200 ended 0 of 4,282 v12 eval-120 sessions).
    # Hitting it ends the session like any other exhausted budget.
    max_turns: Optional[int] = None
    tool_output_max_chars: int = 10_000
    # CONTEXT TRIMS (module docstring): the prompt's limit in tokens. Over it,
    # the oldest whole turns go (the newest 60% stay). A session's KV stays under
    # ~this + one turn's reply, so it sets how many sessions the KV pool holds.
    context_tokens: int = 64_000
    # What a trim keeps: the newest whole turns up to this fraction of context_tokens (TRIM_KEEP, 0.6).
    # Less keeps the post-trim context small, so it refills more slowly toward the next trim (user
    # 2026-10-11: the notes rewritten before a trim carry the state; test 0.4 / 0.2 on Eden).
    trim_keep: float = TRIM_KEEP
    # The server's window (vLLM --max-model-len): a turn's reply is capped to
    # what fits after the prompt (a deterministic 400 otherwise, smoke #7).
    # Sized like arcagi3's (context + one reply + slack) plus the notes turn
    # before a trim: the context_tokens it is checked against (64k) + the
    # reply that takes it over (32k cap) + that turn's tool output (max 4.9k
    # in runs 5+6) + the notes turn's reply (~29k of room left at worst) --
    # 139,264 = arcagi3's own window. At 98,304, 12 sessions of run 6 ended
    # context_full on the notes turn.
    max_model_len: int = 139_264
    # AUTO-CAPTURE: silently verify+register every written version of a
    # transform-defining .py (tier "auto"), so the registry no longer depends
    # on the model choosing test_program (smoke #10: 35 rewrites iterated
    # through the model's own REPL loop died context_full with an empty
    # registry). Invisible to the model.
    auto_capture: bool = True
    # (2026-10-16 CLEAN, user: "remove the flags": vision, gridlib, tips, probe_first, notes_every_turn, notes_tool
    # and trim_notes are retired -- always the measured default: view_image and images/, gridlib, the Tips,
    # commit-first, notes as you go, the notes tool and its request before a trim)
    # PREVIEW IMAGES (2026-10-12): the training pairs' pictures (images/example<k>_pair.png, what view_image
    # shows) in a user message right after the task text, so the first turn sees them without a view_image
    # round trip (76% of the a5377572 sessions viewed them in turns 1-3, 43% in turn 1). A message of its own,
    # not the task message: trims keep messages[0:2] (the cached prefix), so the first trim drops the pictures
    # like any viewed image. Default False = the measured layout.
    preview_images: bool = False
    # TRIM FIXED (2026-10-13; user: "maybe we dont trim correctly at the 0.6 mark"): the system prompt, task
    # message, trim note and tool schemas count against trim_keep x context_tokens, so a trim lands at 0.6 of the
    # limit in all (measured without it: 0.65-0.70, the task message etc. on top of 0.6 of turns); default off.
    trim_fixed: bool = False
    # THE NOTES TWICE AFTER A TRIM (2026-10-13 A/B; user): the notes turn stays in the kept turns and the trim
    # note showed notes.md again. trim_note_notes=False (DEFAULT since 2026-10-13, user): the trim note drops
    # notes.md when a kept turn's notes(text=...) wrote exactly it (_notes_kept: an append, no notes call or a
    # cut keep them in the note); True = always in the note (a5377572 .. bd6a3d0c). eval-120 with notes_turn_only:
    # 3g 105.67 vs 105.67 (Kaggle replay 88.06 vs 87.64%); without notes_turn_only 83.83 vs 88.50 at 97 tasks
    # (39% of the notes turns then held no notes). drop_notes_turn_all: the request and its whole answering
    # turn leave the context, whatever that turn called (drop_notes_turn: only a notes-only turn) -- never won.
    trim_note_notes: bool = False
    drop_notes_turn_all: bool = False
    # NOTES TURN ONLY (_TRIM_NOTES_REQUEST_ONLY; DEFAULT since 2026-10-13, user): the request says the conversation
    # is compacted after this turn and only the notes tool runs in it; any other call of that turn is answered
    # "not run". 95-98% of the requests then get notes (61-70% before); scores 102.00 vs 105.17 (H200),
    # 102.00 vs 102.67 / 105.67 vs 105.67 (MIG, with the trim-note variants) -- within run noise (~3).
    notes_turn_only: bool = True
    # GRID RUNS (2026-10-15): the runs list under every task grid that is at least 75% one colour, and the system
    # prompt's sentence about it (_grid_runs, GRID_RUNS_MAX_FILL). False = the v12 task text, byte-identical.
    grid_runs: bool = True
    # NOTES TURN, ALL TOOLS (_TRIM_NOTES_REQUEST_MUST): the request says the notes are a MUST and every other call of
    # that turn runs too (overrides notes_turn_only). OFF since 2026-10-20 (user: "keep the v12 behaviour here, it works
    # in 97%"): eval-120 x3 (aafeabfe) -- 12% of the notes turns made no notes call (v12's notes-only turn: 1-2%); the
    # model emits one call per turn and runs its pending tool first, writing the notes a turn later, after the
    # compaction. False = notes_turn_only decides.
    notes_turn_all_tools: bool = False
    # TOOLLESS ENDS (False = DEFAULT since 2026-10-19, user: "drop it entirely"): True = the second consecutive
    # toolless reply ends the session (843554f3; it ended 4 of 4,282 v12 eval-120 sessions, all on two replies cut
    # at the reply cap; the empty-registry guard rescued 40 more). False: every toolless non-DONE reply gets the nudge;
    # only DONE, time or max_turns end a session.
    toolless_ends: bool = False
    # SUMMARY LAST (_TRIM_LINE + _state_summary; DEFAULT since 2026-10-19, user): after a trim, one fixed line, the
    # kept turns, then the state summary (notes unless kept, files, programs checked, accepted answers); NOTES KEPT
    # (2026-10-31): while a trim keeps the last notes turn, no notes request and no new summary. False = the trim note
    # (_TRIM_NOTE + notes + files) before the kept turns (843554f3), a request before every trim.
    summary_last: bool = True
    queue_timeout: float = sandbox.DEFAULT_QUEUE_TIMEOUT
    # FINAL FEEDBACK (_FEEDBACK_REQUEST): one toolless turn after the session, outside its budget
    final_feedback: bool = False
    feedback_max_tokens: int = 12_000   # thinking included
    feedback_seconds: float = 600.0     # its own time limit (the session's may be over)
    # At that trim, the request and a notes-only answer leave the context (_drop_notes_turn). Off: Eden
    # eval-120 2026-10-07, 64k: 90/120 with it vs 97/120 without (trimmed sessions 65 -> 57 solved, never-
    # trimmed 27 = 27); a third of the dropped turns reasoned longer than the notes they wrote, and that
    # reasoning was resent after the trim before the drop. It saved only ~1k tokens a trim.
    drop_notes_turn: bool = False


class _SessionState:
    """Mutable per-session plumbing shared by the tool implementations.
    `workdir` is the task's own dir: the python calls' and the verify
    worker's cwd AND the root every model-supplied file path resolves
    against (harness-side)."""

    def __init__(self, pool: SessionPool, cfg: SessionConfig, preload: dict,
                 train_pairs: List[Tuple[Grid, Grid]], workdir: str):
        self.pool = pool
        self.cfg = cfg
        self.preload = preload
        self.train_pairs = train_pairs
        self.workdir = workdir
        self.registry: List[SessionCandidate] = []
        self.events: List[ToolEvent] = []
        self.n_tool_calls = 0
        self.n_run_python = 0
        self.prev_call = 0  # the run_python call prev.py holds (_save_call)
        self.n_write_file = 0
        self.n_edit_file = 0
        self.n_test_program = 0
        self.n_submit = 0
        self.n_malformed_calls = 0
        self.n_auto_captures = 0
        self.n_view_image = 0
        self.n_notes = 0
        self.n_run_programs = 0
        # Images queued by view_image this turn: (shown_path, data_uri).
        # Delivered as ONE user message after the turn's tool results.
        self.pending_images: List[Tuple[str, str]] = []
        # Distinct train-verified program sources accepted via submit, in
        # order. Slot 1 keeps the session alive for a second theory; a
        # second distinct entry (or a duplicate resubmit) ends it.
        self.verified_submits: List[str] = []


def _notes_text(workdir: str) -> str:
    """What the trim note shows of notes.md: all of it up to NOTES_SHOWN characters, else the
    head and the tail (the first findings and the latest both matter; arcagi3's clip)."""
    try:
        with open(os.path.join(workdir, NOTES_FILE), encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
    except OSError:
        text = ""
    if len(text) > NOTES_SHOWN:
        head, tail = NOTES_SHOWN // 3, NOTES_SHOWN - NOTES_SHOWN // 3
        text = text[:head] + f"\n... [{len(text) - NOTES_SHOWN} chars cut] ...\n" + text[-tail:]
    return f"Your notes ({NOTES_FILE}):\n{text or '(empty)'}"


def _notes_kept(turns: List[dict], workdir: str) -> bool:
    """TRIM NOTE WITHOUT NOTES (SessionConfig.trim_note_notes False): True when one of the kept turns holds a
    notes(text=...) call that wrote exactly the current notes.md -- then the trim note would only repeat it. An
    append (add=), no notes call, or a later change to the file leaves the notes in the trim note."""
    try:
        with open(os.path.join(workdir, NOTES_FILE), encoding="utf-8", errors="replace") as f:
            current = f.read().strip()
    except OSError:
        return False
    if not current:
        return False
    for m in turns:
        for tc in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
            fn = tc.get("function") or {}
            if fn.get("name") != "notes":
                continue
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
            if isinstance(args, dict) and isinstance(args.get("text"), str) and args["text"].strip() == current:
                return True
    return False


def _tool_notes(state: _SessionState, add: Optional[str], text: Optional[str]) -> Tuple[str, str]:
    """The notes tool (arcagi3's): text replaces notes.md, add appends '- entry' to its Log."""
    path = os.path.join(state.workdir, NOTES_FILE)
    try:
        if text is not None:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text.strip() + "\n")
        if add:
            try:
                with open(path, encoding="utf-8") as f:
                    old = f.read().rstrip()
            except OSError:
                old = ""
            if _NOTES_LOG not in old:   # (new, or rewritten without it)
                old = f"{old}\n{_NOTES_LOG}" if old else _NOTES_LOG
            with open(path, "w", encoding="utf-8") as f:
                f.write(f"{old}\n- {add.strip()}\n")
        with open(path, encoding="utf-8") as f:
            n = len(f.read().splitlines())
    except OSError as e:
        return f"could not save the notes: {e}", "error"
    return f"notes saved ({n} lines)", "ok"


_PREV_IMPORT = re.compile(r"^(\s*)(from\s+prev\s+import\b|import\s+prev\b(?!\.))", re.M)


def _save_call(state: _SessionState, code: str, ran_ok: bool = True) -> str:
    """THE CODE OF EVERY run_python CALL (user 2026-10-06, after run 7's feedback: functions re-pasted into
    every fresh process): saved as history/call_<n>.py and as prev.py (the latest call that ran cleanly),
    so the next call can `from prev import f`. Its own imports of prev are pointed at the call they meant
    (history/call_<n-1>), so a chain of `from prev import ...` never imports itself. A call that raised or
    timed out (ran_ok False) does not replace prev.py: importing prev runs its top-level code again, so the
    import would fail the same way (eval-120 feedback 2026-10-09: 89565ca0, d35bdbdc, 7b0280bc).
    Returns the result's footer line."""
    n, held = state.n_run_python, state.prev_call
    text = code
    if held:
        def _point(m):
            if m.group(2).startswith("from"):
                return f"{m.group(1)}from history.call_{held} import"
            return f"{m.group(1)}import history.call_{held} as prev"
        text = _PREV_IMPORT.sub(_point, code)
        text = re.sub(r"(import history\.call_\d+ as prev)\s+as\s+(\w+)",
                      lambda m: m.group(1)[:-len("prev")] + m.group(2), text)
    try:
        compile(code, "prev.py", "exec")
        parses = True
    except (SyntaxError, ValueError):
        parses = False  # (run 8, 898e7135: a call that did not parse replaced a good prev.py)
    keep = parses and ran_ok
    try:
        os.makedirs(os.path.join(state.workdir, "history"), exist_ok=True)
        for rel in [f"history/call_{n}.py"] + (["prev.py"] if keep else []):
            with open(os.path.join(state.workdir, rel), "w", encoding="utf-8") as f:
                f.write(text if text.endswith("\n") else text + "\n")
    except OSError:
        return ""
    if keep:
        state.prev_call = n
        return "[code saved as prev.py]"
    why = "it does not parse" if not parses else "it did not run cleanly"
    return f"[not saved as prev.py: {why}]"


def _tool_run_python(state: _SessionState, code: str) -> Tuple[str, str]:
    """One call in a NEW process (pyrun.py). Returns (result_text, outcome_tag):
    what it printed, the repr of a trailing expression, the traceback (after
    what was printed before it); a timeout keeps the printed output and says
    where the code was stuck. The code is then saved (_save_call)."""
    cfg = state.cfg
    try:
        payload = pyrun.run(code, state.preload, state.workdir, cfg.exec_timeout)
    except Exception as e:  # noqa: BLE001 - e.g. the OS refused a new process
        return (f"execution environment failure: {e!r} -- call the tool again", "sandbox_error")
    saved = _save_call(state, code, ran_ok=not payload.get("error") and not payload.get("timed_out"))
    parts: List[str] = []
    if payload.get("stdout"):
        parts.append(payload["stdout"].rstrip("\n"))
    if payload.get("value_repr") is not None:
        parts.append(payload["value_repr"])
    if payload.get("error"):
        parts.append(payload["error"])
        m = re.search(r"No module named '(train|test_inputs)'", payload["error"])
        if m:   # (7f3e93ba's trap note: a name, not a module -- the file listing would not say so)
            parts.append(f"note: {m.group(1)} is already defined (a name, not a module) -- use it by name, "
                         "without importing it")
        elif "ModuleNotFoundError" in payload["error"]:
            # e.g. a file of its own it never wrote (arcagi3 v4)
            parts.append(_files_text(state.workdir))
    if not parts:
        parts.append("(no output: nothing was printed and the last statement is not an expression)")
    outcome = ("timeout" if payload.get("timed_out")
               else "error" if payload.get("error") else "ok")
    text = _truncate_middle("\n".join(parts), cfg.tool_output_max_chars)
    return (text + ("\n" + saved if saved else ""), outcome)


def _tool_write_file(state: _SessionState, path: str, content: str) -> Tuple[str, str]:
    """Create/overwrite a file inside the workdir (harness-side; no code
    runs). Bytes are written verbatim as UTF-8 — no newline translation — so
    the confirmation's byte count is exact and edit_file/verification read
    back exactly what was written. Returns (result_text, outcome_tag)."""
    try:
        abs_path = resolve_workdir_path(state.workdir, path)
    except ValueError as e:
        return str(e), "rejected"
    shown = path.strip()
    data = content.encode("utf-8")
    prev_size = os.path.getsize(abs_path) if os.path.isfile(abs_path) else None
    try:
        parent = os.path.dirname(abs_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(abs_path, "wb") as f:
            f.write(data)
    except OSError as e:
        return f"could not write {shown}: {e}", "error"
    _auto_capture(state, shown, content)
    if prev_size is not None:
        # Overwrite visibility: an accidental self-clobber should be seen in
        # the same turn it happens, not discovered later.
        return f"overwrote {shown} ({len(data)} bytes, was {prev_size} bytes)", "ok"
    return f"wrote {len(data)} bytes to {shown}", "ok"


def _norm_edit_line(line: str) -> str:
    """Whitespace normalization for the lenient edit fallback: tabs expanded,
    trailing whitespace stripped. Leading indentation is deliberately KEPT
    significant -- it is semantic in Python, and a model that misquoted the
    indent of `old` has likely misindented `new` too; silently matching would
    apply wrong code loudly-correctly."""
    return line.expandtabs(4).rstrip()


def _lenient_find(file_lines: List[str], old_lines: List[str]) -> List[int]:
    """Start indices of whitespace-normalized window matches of `old_lines`
    inside `file_lines` (tabs/trailing-whitespace-invariant, order kept)."""
    want = [_norm_edit_line(l) for l in old_lines]
    hits = []
    for i in range(len(file_lines) - len(want) + 1):
        if [_norm_edit_line(l) for l in file_lines[i:i + len(want)]] == want:
            hits.append(i)
    return hits


def _closest_region(file_lines: List[str], old_lines: List[str]) -> str:
    """Best-effort pointer for a failed match: the window of the file (same
    height as `old`, capped) most similar to it, with 1-based line numbers --
    so the model's next quote can be corrected instead of blind-retried."""
    if not file_lines:
        return ""
    height = max(1, min(len(old_lines), 20))
    target = "\n".join(_norm_edit_line(l) for l in old_lines[:height])
    best_i, best_r = 0, -1.0
    for i in range(max(1, len(file_lines) - height + 1)):
        window = "\n".join(_norm_edit_line(l) for l in file_lines[i:i + height])
        r = difflib.SequenceMatcher(None, target, window).ratio()
        if r > best_r:
            best_i, best_r = i, r
    region = "\n".join(file_lines[best_i:best_i + height])
    return (f"; closest region (lines {best_i + 1}-{best_i + height}):\n{region}")


def _tool_edit_file(state: _SessionState, path: str, old: str, new: str) -> Tuple[str, str]:
    """Single-occurrence replacement. Exact match preferred; if the exact
    text is absent, a lenient pass retries with tabs expanded and trailing
    whitespace ignored (leading indent stays significant -- see
    _norm_edit_line). 0 matches -> 'old text not found' plus the closest
    region of the file with line numbers; N matches -> 'matches N times'.
    Success returns a compact unified diff of the change. Returns
    (result_text, outcome_tag)."""
    try:
        abs_path = resolve_workdir_path(state.workdir, path)
    except ValueError as e:
        return str(e), "rejected"
    shown = path.strip()
    if not old:
        return "old text must be non-empty", "error"
    if old == new:
        return "new text must differ from old", "error"
    if not os.path.isfile(abs_path):
        return f"file not found: {shown} -- create it with write_file first", "error"
    try:
        with open(abs_path, "rb") as f:
            before = f.read().decode("utf-8", errors="replace")
    except OSError as e:
        return f"could not read {shown}: {e}", "error"
    n = before.count(old)
    lenient_note = ""
    if n == 0:
        # Lenient fallback: whitespace-invisible differences (tabs, trailing
        # spaces) are the dominant quote-failure of mid-tier models; matching
        # through them converts a dead-end retry loop into a success.
        file_lines = before.split("\n")
        old_lines = old.split("\n")
        if old_lines and old_lines[-1] == "":
            old_lines = old_lines[:-1]
        hits = _lenient_find(file_lines, old_lines)
        if len(hits) == 1:
            i = hits[0]
            new_lines = new.split("\n")
            if new_lines and new_lines[-1] == "":
                new_lines = new_lines[:-1]
            after = "\n".join(file_lines[:i] + new_lines + file_lines[i + len(old_lines):])
            lenient_note = "(matched with whitespace normalization)\n"
            n = 1
        elif len(hits) > 1:
            return (f"old text matches {len(hits)} times after whitespace "
                    "normalization, make it unique", "error")
        else:
            return "old text not found" + _closest_region(file_lines, old_lines), "error"
    elif n > 1:
        return f"old text matches {n} times, make it unique", "error"
    else:
        after = before.replace(old, new, 1)
    try:
        with open(abs_path, "wb") as f:
            f.write(after.encode("utf-8"))
    except OSError as e:
        return f"could not write {shown}: {e}", "error"
    _auto_capture(state, shown, after)
    diff = "\n".join(difflib.unified_diff(before.splitlines(), after.splitlines(),
                                          fromfile=shown, tofile=shown, n=2, lineterm=""))
    return lenient_note + (diff or f"edited {shown}"), "ok"


def _read_program_file(state: _SessionState, path: str) -> Tuple[Optional[str], str, str]:
    """Harness-side read of a candidate program FILE, resolved against the
    same workdir the session worker chdir'd into. Returns (program_src, "",
    "") on success, else (None, error_text, outcome_tag) — and the caller
    must register NOTHING in that case (a missing file is not a 0/N fact)."""
    try:
        abs_path = resolve_workdir_path(state.workdir, path)
    except ValueError as e:
        return None, str(e), "rejected"
    shown = path.strip()
    if not os.path.isfile(abs_path):
        return None, (f"file not found: {shown} -- write the program file first "
                      "(write_file), then call this tool with its path"), "error"
    try:
        with open(abs_path, "rb") as f:
            return f.read().decode("utf-8", errors="replace"), "", ""
    except OSError as e:
        return None, f"could not read {shown}: {e}", "error"


def _register(state: _SessionState, code: str, tier: str,
              per_pair: List[Tuple[bool, object]], path: str = "") -> SessionCandidate:
    n_matched = sum(1 for ok, _ in per_pair if ok)
    flagged = screen_literals(code, [o for _, o in state.train_pairs])
    cand = SessionCandidate(
        program_src=code, order_idx=state.n_tool_calls, tier=tier,
        per_pair=list(per_pair), n_matched=n_matched, n_pairs=len(per_pair),
        all_train_verified=(len(per_pair) > 0 and n_matched == len(per_pair) and not flagged),
        literal_screen_flagged=flagged, mdl=mdl_score(code), path=path)
    state.registry.append(cand)
    return cand


def _payload_to_per_pair(payload: dict, n: int,
                         verify_timeout: float) -> Optional[List[Tuple[bool, object]]]:
    """Translate a sess_verify payload into per-pair (matched, output_or_error)
    facts. None on sandbox_error only (infra failure — the program earned no
    0/N record)."""
    if "sandbox_error" in payload:
        return None
    if "error" in payload:
        err = str(payload["error"])
        if err.startswith("timeout"):
            return [(False, f"timeout: did not finish within {verify_timeout:g}s")] * n
        return [(False, err)] * n
    if "compile_error" in payload:
        return [(False, str(payload["compile_error"]))] * n
    per_pair: List[Tuple[bool, object]] = []
    for entry in payload["pairs"]:
        if entry["error"] is not None:
            per_pair.append((False, entry["error"]))
        else:
            per_pair.append((bool(entry["ok"]), entry["got"]))
    return per_pair


def _auto_capture(state: _SessionState, path: str, content: str) -> None:
    """SILENT server-side capture of a just-written candidate program (tier
    "auto"). Smoke #10 (135a2760): the model iterated transform.py 35 times
    through its own run_python test loop, called test_program 3 times, and
    died context_full with an empty registry — every candidate version lost
    because registry capture depended on the model choosing the official
    tool. This hook makes the registry robust to ANY model workflow: each
    written version of a transform-defining .py is verified and registered
    server-side. The model sees nothing (no result text, no registry hint),
    so it adds no behavioral pressure; selection simply has the full history
    when the session ends, whatever the exit path."""
    if not state.cfg.auto_capture:
        return
    if not path.strip().endswith(".py") or "def transform" not in content:
        return
    # The AST guard gates submit; the silent path must not be laxer than the
    # loud one (assemble_attempts' best-partial ranking does NOT filter the
    # literal flag, so an auto-captured grid-literal file could otherwise
    # reach an attempt slot submit would have refused).
    if submit_guard(content) is not None:
        return
    # Identical bytes to the newest entry register nothing: write → test →
    # submit of one version should not stack three copies.
    if state.registry and state.registry[-1].program_src == content:
        return
    payload = state.pool.submit("sess_verify", content, list(state.train_pairs),
                                state.cfg.verify_timeout)
    per_pair = _payload_to_per_pair(payload, len(state.train_pairs),
                                    state.cfg.verify_timeout)
    if per_pair is None:
        return  # opportunistic: infra hiccups are silently dropped
    _register(state, content, tier="auto", per_pair=per_pair, path=path.strip())
    state.n_auto_captures += 1


def _verify_and_register(state: _SessionState, code: str, tier: str,
                         path: str = "") -> Tuple[str, Optional[SessionCandidate]]:
    """Server-side verification on all train pairs + registration. Only a
    sandbox_error (infra, not the program) skips registration — mirroring
    harness.py, an unverifiable program is retried, never recorded as a
    0/N fact it didn't earn."""
    cfg = state.cfg
    pairs = state.train_pairs
    n = len(pairs)
    payload = state.pool.submit("sess_verify", code, list(pairs), cfg.verify_timeout)
    if "sandbox_error" in payload:
        return ((f"verification could not run ({payload['sandbox_error']}); this is an "
                 "internal failure, not a problem with your code -- call the tool again"),
                None)
    if "error" in payload:
        err = str(payload["error"])
        if err.startswith("timeout"):
            per_pair = [(False, f"timeout: did not finish within {cfg.verify_timeout:g}s")] * n
            report = (f"the program did not finish within {cfg.verify_timeout:g}s on the "
                      "training inputs (infinite loop, unbounded recursion, or too slow)\n"
                      f"0/{n} training pairs reproduced")
        else:
            per_pair = [(False, err)] * n
            report = f"verification failed to complete: {err}\n0/{n} training pairs reproduced"
        return report, _register(state, code, tier, per_pair, path)
    if "compile_error" in payload:
        txt = str(payload["compile_error"])
        per_pair = [(False, txt)] * n
        report = (f"the program failed before any pair could be checked:\n{txt}\n"
                  f"0/{n} training pairs reproduced")
        return report, _register(state, code, tier, per_pair, path)
    per_pair = []
    for entry in payload["pairs"]:
        if entry["error"] is not None:
            per_pair.append((False, entry["error"]))
        else:
            per_pair.append((bool(entry["ok"]), entry["got"]))
    cand = _register(state, code, tier, per_pair, path)
    # EACH EXAMPLE IN ONE PLACE (user 2026-10-20: "move the details directly under each example report"; the maps
    # and the prints were collected at the bottom): its MATCH / compact diff (prompts.demo_feedback: shape check
    # first, then cell counts + mismatches + palette delta, or the traceback), then, failing, its map
    # (_check_detail_one) and what the program printed on it; what the file printed while loading, last.
    load, printed = _printed_by_example(payload, [k for k, (ok, _) in enumerate(per_pair) if not ok], "example",
                                        path.strip() or "transform")
    blocks = []
    for k, ((inp, expected), (ok, got)) in enumerate(zip(pairs, per_pair)):
        if ok:
            blocks.append(f"example {k + 1}: MATCH")
            continue
        blocks.append(prompts.demo_feedback(k + 1, expected, got, "example", CELLS_LISTED, inp)   # = the intro's numbering
                      + (_check_detail_one(state, k, expected, got) if isinstance(got, list) else "")
                      + printed.get(k, ""))
    report = "\n".join(blocks) + load + f"\n{cand.n_matched}/{n} training pairs reproduced"
    return report, cand


# A check report shows EVERY failing example in detail (user 2026-10-05; run-4 feedback: "only the first"):
# a 30x30 map is ~2.3k chars, so check reports (test_program, submit) get their own output cap.
CHECK_MAX_CHARS = 30_000

# THE CELLS LISTED as (r,c,a,b) in a check report and a run_programs comparison; past it, the first ones and where
# all lie (the map shows every one). 80 since 2026-10-20 (user: "okay do that"; was 40): 777 v17 sessions, 22% of
# the failing examples (dims match) and 19% of the comparisons had more than 40, 10% / 15% more than 80; ~14 tokens
# a cell.
CELLS_LISTED = 80


def _check_detail_one(state: _SessionState, k: int, expected, got) -> str:
    """A failing example in detail, under its report line (the models' feedback: the report named the wrong cells
    but never showed them; then: not only the first one): your output and, same shape, where it is wrong ('.' =
    right, the digit = the expected value), rows and columns numbered."""
    if True:
        try:
            g, e = np.asarray(got), np.asarray(expected)
        except (ValueError, TypeError):
            return ""
        if g.ndim != 2 or g.size == 0 or max(g.shape) > 30:
            return ""
        if g.shape == e.shape:
            wrong = np.where(g != e, e.astype(str), ".")
            head_y, rows_y = gridlib._text(g, True, None, None)
            head_w, rows_w = gridlib._text(e, True, None, None,
                                           cell=lambda r, c: str(wrong[r, c]))
            left, right = head_y + rows_y, head_w + rows_w
            width = max(len(x) for x in left)
            body = "\n".join(f"{a:<{width}}   |   {b}" for a, b in zip(left, right))
            text = (f"\nexample {k + 1} in detail -- your output | where it is wrong "
                    f"('.' = right, the digit = the expected value):\n{body}\n"
                    f"wrong cells {gridlib.where(list(zip(*np.where(g != e))), 12)}")
        else:
            head, rows = gridlib._text(g, True, None, None)
            text = (f"\nexample {k + 1} in detail -- your output ({g.shape[0]}x{g.shape[1]}, "
                    f"expected {e.shape[0]}x{e.shape[1]}):\n" + "\n".join(head + rows))
        return text


def _tool_test_program(state: _SessionState, path: str) -> Tuple[str, str]:
    """Read the candidate FILE (the file IS the complete program) and verify
    it server-side. A missing/unreadable file is a clear error result and
    registers nothing. The FIRST fully-verified theory's result carries the
    second-theory nudge: the fair-slice verified_but_wrong postmortem showed
    4/5 losses were train-equivalent sub-rules fitted the wrong way, where a
    rival variant would ALSO have verified -- and the static prompt line
    asking for it never landed. The nudge lands at the decision moment
    instead; once a second differing verified program exists it disappears."""
    paths = [p for p in re.split(r"[,\s]+", path.strip()) if p]
    if len(paths) > 1:
        return _test_programs(state, paths)
    code, err, tag = _read_program_file(state, path)
    if code is None:
        return err, tag
    report, cand = _verify_and_register(state, code, tier="test_program", path=path.strip())
    if cand is None:
        return report, "sandbox_error"
    return report + _guard_note(state, code), ("pass" if cand.all_train_verified else "fail")


def _guard_note(state: _SessionState, code: str) -> str:
    """(harness-consistent) What submit would reject, said at test time: the literal guard and the verbatim-output
    screen, as a note."""
    rejection = submit_guard(code)
    if rejection is None and screen_literals(code, [o for _, o in state.train_pairs]):
        rejection = f"submit rejected: the program embeds a training output verbatim -- {_COMPUTE_HINT}"
    return "\nnote: submit would reject this program -- " + rejection[len("submit rejected: "):] if rejection else ""


def _test_programs(state: _SessionState, paths: List[str]) -> Tuple[str, str]:
    """test_program on several files at once (variants compared in one call; the models'
    feedback): one line per file -- pairs reproduced, and per failing example how far off."""
    lines, any_pass = [], False
    for p in paths[:8]:
        code, err, _ = _read_program_file(state, p)
        if code is None:
            lines.append(f"{p}: {err}")
            continue
        _, cand = _verify_and_register(state, code, tier="test_program", path=p)
        if cand is None:
            lines.append(f"{p}: verification could not run -- call the tool again")
            continue
        any_pass |= cand.all_train_verified
        lines.append(f"{p}: {_check_line(state, cand)}"
                     + (" -- submit would reject it (a grid literal, a whole-grid comparison or a training "
                        "output embedded verbatim)" if _guard_note(state, code) else ""))
    if len(paths) > 8:
        lines.append(f"(only the first 8 files were checked; {len(paths) - 8} left out)")
    return "\n".join(lines), ("pass" if any_pass else "fail")


def _check_line(state: _SessionState, cand: SessionCandidate) -> str:
    """One check's result in a line: pairs reproduced, and per failing example how far off."""
    misses = []
    for k, ((_, e), (ok, got)) in enumerate(zip(state.train_pairs, cand.per_pair)):
        if ok:
            continue
        if not isinstance(got, list):
            last = str(got).strip().splitlines()[-1][:200] if str(got).strip() else "error"
            misses.append(f"example {k + 1}: {last}")
            continue
        ge, gg = np.asarray(e), np.asarray(got)
        misses.append(f"example {k + 1}: " + (
            f"{int((ge != gg).sum())}/{ge.size} cells wrong" if ge.shape == gg.shape
            else f"shape {'x'.join(map(str, gg.shape))} (expected {'x'.join(map(str, ge.shape))})"))
    return (f"{cand.n_matched}/{len(state.train_pairs)} training pairs reproduced"
            + (f" ({'; '.join(misses)})" if misses else ""))


def _norm_path(path: str) -> str:
    return os.path.normpath(path.strip()).replace(os.sep, "/")


def _state_summary(state: _SessionState, kept: List[dict]) -> Tuple[dict, bool]:
    """SUMMARY LAST: the message after the kept turns -- the notes (unless a kept turn's notes(text=...) wrote
    exactly them: _notes_kept; SessionConfig.trim_note_notes = always), the files, the latest test_program / submit
    check of each file (the auto tier is invisible to the model; a file changed since its check says so) and the
    accepted answers. Returns (message, notes shown)."""
    cfg, workdir = state.cfg, state.workdir
    parts = []
    notes = cfg.trim_note_notes or not _notes_kept(kept, workdir)   # (the clean harness: the notes tool is always on)
    if notes:
        parts.append(_notes_text(workdir))
    parts.append(_files_text(workdir))
    latest: Dict[str, SessionCandidate] = {}
    for c in state.registry:
        if c.tier in ("test_program", "submit") and c.path:
            latest.pop(_norm_path(c.path), None)
            latest[_norm_path(c.path)] = c   # (insertion order = the latest checks last)
    if latest:
        lines = []
        for p, c in list(latest.items())[-_CHECKED_SHOWN:]:
            code, _, _ = _read_program_file(state, p)
            since = ("" if code == c.program_src else
                     " -- the file is gone since" if code is None else " -- the file has changed since")
            flagged = (", but it embeds a training output verbatim"
                       if c.n_pairs and c.n_matched == c.n_pairs and c.literal_screen_flagged else "")
            lines.append(f"- {p}: {_check_line(state, c)}{flagged}{since}")
        more = len(latest) - _CHECKED_SHOWN
        parts.append("\n".join(["Programs checked (the latest check of each file):", *lines,
                                *([f"- ... {more} more checked earlier"] if more > 0 else [])]))
    accepted = []
    two = state.cfg.submits == 2
    # (single submit: the first accepted program ends the session; 2-submit: v18's two answers)
    for k, code in enumerate(state.verified_submits[:2 if two else 1]):
        path = next((c.path for c in state.registry if c.tier == "submit" and c.program_src == code), "")
        now = _read_program_file(state, path)[0] if path else None
        if two:
            accepted.append(f"{_norm_path(path) if path else 'a program'} ({('first', 'second')[min(k, 1)]} answer"
                            + (", the file has changed since" if path and now != code else "") + ")")
        else:
            accepted.append((_norm_path(path) if path else "a program")
                            + (" (the file has changed since)" if path and now != code else ""))
    if two:
        parts.append("Accepted answers: " + ("; ".join(accepted) if accepted else "none yet")
                     + ("; a second answer slot is open." if len(accepted) == 1 else "."))
    else:
        parts.append("Accepted answer: " + (accepted[0] if accepted else "none yet") + ".")
    return {"role": "user", "content": "\n\n".join(parts)}, notes


def _numbered(grid) -> str:
    head, rows = gridlib._text(grid, True, None, None)
    return "\n".join(head + rows)


def _side_by_side(panels: List[List[str]]) -> str:
    """Text panels side by side, '   |   ' between them (a shorter panel padded), as test_program's map."""
    widths = [max(len(x) for x in p) for p in panels]
    return "\n".join("   |   ".join((p[i] if i < len(p) else "").ljust(w) for p, w in zip(panels, widths)).rstrip()
                     for i in range(max(len(p) for p in panels)))


def _compare_outputs(grids: Dict[str, "np.ndarray"]) -> List[str]:
    """run_programs with two files, one test input (2026-10-20, user: "show it full outputs from both", "the
    differences also in the text format as in test_program"; the diff map alone showed neither answer, and the diff
    image was viewed 7 times in 534 calls): the second against the first -- the same output, a shape difference, or
    as test_program's report: how many cells differ, the cells as (r,c,<first>,<second>) (every one up to
    CELLS_LISTED, past that the first CELLS_LISTED and where all lie) and the palette delta -- then both outputs in
    full side by side and where
    they differ (one grid when they are the same or only one file gave a grid)."""
    shown, lines = list(grids), []
    if len(shown) == 2:
        (p, a), (q, b) = grids.items()
        if a.shape == b.shape and np.array_equal(a, b):
            lines.append(f"  {q}: the same output as {p}")
            shown = [p]
        elif a.shape != b.shape:
            lines.append(f"  {q} vs {p}: shape {b.shape[0]}x{b.shape[1]} vs {a.shape[0]}x{a.shape[1]}")
        else:
            diffs = gridlib.grid_diff(a, b)
            n, pa, pb = len(diffs), gridlib.palette(a), gridlib.palette(b)
            listed = (f"differences (r,c,{p},{q}): {diffs}" if n <= CELLS_LISTED else
                      f"first differences (r,c,{p},{q}): {diffs[:CELLS_LISTED]}, ... all {n} "
                      + gridlib.where([(r, c) for r, c, _, _ in diffs], 0))
            delta = {c: pb.get(c, 0) - pa.get(c, 0) for c in sorted(set(pa) | set(pb)) if pb.get(c, 0) != pa.get(c, 0)}
            lines.append(f"  {q} vs {p}: {a.size - n}/{a.size} cells the same, {n}/{a.size} cells differ\n"
                         f"    {listed}\n    palette delta (color: {q}-{p} count): {delta}")
    if max(max(grids[x].shape) for x in shown) > 30:
        return lines
    panels = [gridlib._text(grids[x], True, None, None) for x in shown]
    title = " | ".join(shown)
    if len(shown) == 2 and grids[shown[0]].shape == grids[shown[1]].shape:
        a, b = grids[shown[0]], grids[shown[1]]
        panels.append(gridlib._text(b, True, None, None,
                                    cell=lambda r, c: str(int(b[r, c])) if a[r, c] != b[r, c] else "."))
        title += f" | where they differ ('.' = the same, the digit = {shown[1]}'s value)"
    lines.append(title + ":\n" + _side_by_side([head + rows for head, rows in panels]))
    return lines


def _tool_run_programs(state: _SessionState, path: str) -> Tuple[str, str]:
    """run_programs (on test): the program file(s) on every test input in the verify sandbox (imports of
    the model's own files work), nothing registered. One file: each output numbered (+ the input -> output
    picture in the result itself, no file); two (at most two, user 2026-10-20: 94% of the several-file calls were two): the
    second against the first in test_program's terms, then both outputs side by side (_compare_outputs)."""
    tests = state.preload.get("test_inputs") or []
    paths = [p for p in re.split(r"[,\s]+", path.strip()) if p][:2]
    outs: Dict[str, List[object]] = {}
    printed_test: Dict[str, str] = {}
    lines: List[str] = []
    for p in paths:
        code, err, _ = _read_program_file(state, p)
        if code is None:
            lines.append(f"{p}: {err}")
            continue
        payload = state.pool.submit("sess_verify", code, [(t, [[0]]) for t in tests],
                                    state.cfg.test_run_timeout)
        per = _payload_to_per_pair(payload, len(tests), state.cfg.test_run_timeout)
        if per is None:
            lines.append(f"{p}: could not run (internal failure, not your code) -- call the tool again")
            continue
        outs[p] = [got for _, got in per]
        printed_test[p] = _printed_text(payload, range(len(tests)), "test input", p)
    names = list(outs)
    if not names:
        return "\n".join(lines), "error"
    for k, t in enumerate(tests):
        lines.append(f"Test input {k + 1} ({len(t)}x{len(t[0])}):")
        grids = {}
        for p in names:
            got = outs[p][k]
            if not isinstance(got, list):   # the whole error, as test_program shows it (user 2026-10-20: "if one
                # failed, we for sure need to show the error"; it was the traceback's last line)
                lines.append(f"  {p}: transform raised: " + "\n    ".join(str(got).strip().splitlines()))
                continue
            try:
                g = np.asarray(got)
                ok = g.ndim == 2 and g.size > 0
            except (ValueError, TypeError):
                ok = False
            if not ok:
                lines.append(f"  {p}: the output is not a grid (a list of equal-length rows of integers): got "
                             f"{type(got).__name__} {repr(got)[:120]}")
                continue
            grids[p] = g
            same_as_input = g.shape == np.asarray(t).shape and np.array_equal(g, np.asarray(t))
            lines.append(f"  {p} -> {gridlib.grid_summary(g)}"
                         + (" (identical to the test input: the program changed nothing)" if same_as_input else ""))
        if len(names) == 1 and grids:
            g = grids[names[0]]
            if max(g.shape) <= 30:
                lines.append(_numbered(g))
                # THE PICTURE ATTACHED, NOT SAVED (user 2026-10-20: "okay lets just attach it"): 777 v17 sessions, the
                # model viewed images/test<k>_output.png within 3 turns of 43% of its one-file runs (28% the next
                # turn, a turn spent on it), and 19 of 483 views showed a version of the program edited since; no
                # code read the file. In the tool result itself (_IMAGE_SLOT), no file written.
                import base64
                state.pending_images.append(
                    (f"test input {k + 1} -> {names[0]}'s output (run_programs)",
                     "data:image/png;base64," + base64.b64encode(gridlib.render_pair_png(t, g)).decode()))
                lines.append(f"  the picture (test input {k + 1} -> this output):{_IMAGE_SLOT}")
            continue
        if grids:
            lines += _compare_outputs(grids)
    lines += [t.strip("\n") for t in printed_test.values() if t]
    if len(paths) < len([p for p in re.split(r"[,\s]+", path.strip()) if p]):
        lines.append("(only the first 2 files were run)")
    return "\n".join(lines), "ok"


def _tool_submit(state: _SessionState, path: str) -> Tuple[str, str, bool]:
    """Returns (result_text, outcome_tag, ends_session). The file's CONTENT
    (read fresh at call time) is what the AST guards and verification run on.
    SINGLE SUBMIT (2026-10-21): the first accepted submit is the answer and ends
    the session; a rejected or failing submit does not count and the session
    goes on. The second attempt slot is the selection's (select.assemble_attempts:
    the other checked programs, then the best partial one).
    With SessionConfig.submits = 2, v18's TWO-SLOT protocol: the FIRST accepted
    submit keeps the session alive and asks for a differing second theory; a
    second DISTINCT accepted submit -- or a duplicate resubmit, or DONE -- ends
    it; both answers lead the selection (assemble_attempts' `first`)."""
    code, err, tag = _read_program_file(state, path)
    if code is None:
        return err, tag, False
    rejection = submit_guard(code)
    if rejection is not None:
        return rejection, "rejected", False
    report, cand = _verify_and_register(state, code, tier="submit", path=path.strip())
    if cand is None:
        return report, "sandbox_error", False
    if cand.all_train_verified and state.cfg.submits == 2:
        if code in state.verified_submits:
            return (report + "\nall training pairs reproduced -- this exact program was "
                    "already accepted; session complete"), "pass", True
        state.verified_submits.append(code)
        if len(state.verified_submits) >= 2:
            return (report + "\nall training pairs reproduced -- second submission accepted; "
                    "session complete"), "pass", True
        # (harness-consistent: the one message about the second answer, worded like the prompt's step 5)
        return (report + "\nall training pairs reproduced -- accepted as your FIRST submission. The "
                "second is open: when the training pairs leave a choice open, write and test the "
                "other reading (one you noted, or one the test-input audit suggests) and submit it -- "
                "run_programs with both files shows where the two answers differ. If no other reading "
                "fits every training pair, reply DONE."), "pass", False
    if cand.all_train_verified:
        state.verified_submits.append(code)
        return (report + "\nall training pairs reproduced -- accepted as your answer; session "
                "complete"), "pass", True
    if cand.n_pairs and cand.n_matched == cand.n_pairs and cand.literal_screen_flagged:
        return (report + "\nnot accepted: the program appears to embed a training output "
                f"verbatim -- {_COMPUTE_HINT}"), "fail", False
    return (report + "\nnot accepted -- revise and submit again once every training "
            "pair passes"), "fail", False


# Conservative flat estimate for one rendered grid image in the prompt
# (1120px cap -> at most ~(40x40)/4 vision tokens after patch merge).
_IMAGE_EST_TOKENS = 600
_MAX_IMAGE_BYTES = 4_000_000

# PICTURES IN THE TOOL RESULT (2026-10-20, user: "cant the tool just return the text + image?"): this model's chat
# template renders image parts in every message, tool results included (inside <tool_response>), and vLLM takes them
# (tested on an eval server's /tokenize: a 64x64 picture adds 66 tokens in the tool message, 73 as a user message of
# its own). A tool marks where each picture goes with _IMAGE_SLOT; _with_images turns its text and the call's
# state.pending_images into the tool message's parts. Before: one user message with the turn's pictures after all its
# tool results ("in the next message" -- read as late).
_IMAGE_SLOT = "\x00image\x00"


def _with_images(text: str, images: Sequence[Tuple[str, str]]) -> object:
    """A tool result's content: the text alone, or text and image parts, each picture where the tool put its
    _IMAGE_SLOT (pictures without a slot -- e.g. one cut by an output cap -- go at the end)."""
    if not images:
        return text.replace(_IMAGE_SLOT, "").replace("\x00", "")
    segs = text.split(_IMAGE_SLOT)
    parts: List[dict] = []
    for i, seg in enumerate(segs):
        seg = seg.replace("\x00", "")
        if seg:
            parts.append({"type": "text", "text": seg})
        if i < len(segs) - 1 and i < len(images):
            parts.append({"type": "image_url", "image_url": {"url": images[i][1]}})
    for _, uri in images[len(segs) - 1:]:
        parts.append({"type": "image_url", "image_url": {"url": uri}})
    return parts


def _preview_images_message(workdir: str, n_pairs: int) -> Optional[dict]:
    """The user message with every training pair's picture (cfg.preview_images), or None when they were not
    rendered (no workdir images/)."""
    import base64
    names, uris = [], []
    for k in range(1, n_pairs + 1):
        rel = f"images/example{k}_pair.png"
        path = os.path.join(workdir, rel)
        if not os.path.isfile(path) or os.path.getsize(path) > _MAX_IMAGE_BYTES:
            continue
        names.append(rel)
        uris.append("data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode())
    if not uris:
        return None
    parts: List[dict] = [{"type": "text", "text": "The training pairs as pictures (input left, output right): "
                          + ", ".join(names)}]
    parts += [{"type": "image_url", "image_url": {"url": u}} for u in uris]
    return {"role": "user", "content": parts}


def _tool_view_image(state: _SessionState, path: str) -> Tuple[str, str]:
    """LOOK tool: read a PNG inside the workdir; the picture rides in this call's own tool result
    ("<path>:" + _IMAGE_SLOT -> _with_images). Returns (result_text, outcome_tag)."""
    try:
        abs_path = resolve_workdir_path(state.workdir, path)
    except ValueError as e:
        return str(e), "rejected"
    shown = path.strip()
    if not os.path.isfile(abs_path) and "/" not in shown and "\\" not in shown:
        # a bare name the harness rendered into images/ (13e47133 asked for test1_output.png)
        alt = os.path.join(state.workdir, "images", shown)
        if os.path.isfile(alt):
            abs_path, shown = alt, "images/" + shown
    elif not os.path.isfile(abs_path) and shown.startswith("images/"):
        # ... and the other way: save_png('x.png') writes to the root, then images/x.png was asked for
        alt = os.path.join(state.workdir, shown[len("images/"):])
        if os.path.isfile(alt):
            abs_path, shown = alt, shown[len("images/"):]
    if not os.path.isfile(abs_path):
        return (f"image not found: {shown} -- preloaded renderings live in images/ "
                "(e.g. images/example1_pair.png for a pair, images/example1_input.png for "
                "one grid); render your own with gridlib.save_png(grid, 'name.png') or "
                "gridlib.save_pair_png(a, b, 'name.png')"), "error"
    if not shown.lower().endswith(".png"):
        return f"not a PNG: {shown} -- view_image displays .png files only", "error"
    try:
        data = open(abs_path, "rb").read()
    except OSError as e:
        return f"could not read {shown}: {e}", "error"
    if len(data) > _MAX_IMAGE_BYTES:
        return (f"image too large ({len(data)} bytes > {_MAX_IMAGE_BYTES}) -- render "
                "with a smaller cell size"), "error"
    import base64
    state.pending_images.append(
        (shown, "data:image/png;base64," + base64.b64encode(data).decode()))
    return f"{shown}:{_IMAGE_SLOT}", "ok"


def _conditional_tool_call(state: _SessionState, call: dict) -> Tuple[str, bool]:
    """Execute one normalized tool call; returns (result_text, solved)."""
    state.n_tool_calls += 1
    idx = state.n_tool_calls
    if call.get("parse_error"):
        # Malformed native call: answer the parse error as the tool result
        # AND count it -- the malformed-call rate is how a model's grasp of
        # the trained tool-call format is judged.
        state.n_malformed_calls += 1
        state.events.append(ToolEvent(idx, str(call.get("tool")), "bad_args"))
        return call["parse_error"], False
    tool, args = call["tool"], (call.get("args") or {})
    cap = state.cfg.tool_output_max_chars
    if tool == "run_python":
        state.n_run_python += 1
        text, outcome = _tool_run_python(state, args["code"])
        state.events.append(ToolEvent(idx, tool, outcome))
        return text, False
    if tool == "write_file":
        state.n_write_file += 1
        text, outcome = _tool_write_file(state, args["path"], args["content"])
        state.events.append(ToolEvent(idx, tool, outcome))
        return _truncate_middle(text, cap), False
    if tool == "edit_file":
        state.n_edit_file += 1
        text, outcome = _tool_edit_file(state, args["path"], args["old"], args["new"])
        state.events.append(ToolEvent(idx, tool, outcome))
        return _truncate_middle(text, cap), False
    if tool == "run_programs":
        state.n_run_programs += 1
        text, outcome = _tool_run_programs(state, args["path"])
        state.events.append(ToolEvent(idx, tool, outcome))
        # (the check reports' cap: two 30x30 outputs side by side + their map and listed cells on 2-3 test inputs
        # pass the tools' 10k)
        return _truncate_middle(text, max(cap, CHECK_MAX_CHARS)), False
    if tool == "notes":
        state.n_notes += 1
        text, outcome = _tool_notes(state, args.get("add"), args.get("text"))
        state.events.append(ToolEvent(idx, tool, outcome))
        return text, False
    if tool == "test_program":
        state.n_test_program += 1
        text, outcome = _tool_test_program(state, args["path"])
        state.events.append(ToolEvent(idx, tool, outcome))
        return _truncate_middle(text, max(cap, CHECK_MAX_CHARS)), False
    if tool == "submit":
        state.n_submit += 1
        text, outcome, solved = _tool_submit(state, args["path"])
        state.events.append(ToolEvent(idx, tool, outcome))
        return _truncate_middle(text, max(cap, CHECK_MAX_CHARS)), solved
    if tool == "view_image":
        state.n_view_image += 1
        text, outcome = _tool_view_image(state, args["path"])
        state.events.append(ToolEvent(idx, tool, outcome))
        return text, False
    state.events.append(ToolEvent(idx, str(tool), "unknown_tool"))
    names = [t["function"]["name"] for t in TOOLS_SCHEMA]
    if str(tool).startswith("gridlib"):
        return (f"unknown tool: {tool!r}; gridlib is a Python module, not a tool: call it inside "
                "run_python, e.g. gridlib.save_png(test_inputs[0], 'test1.png') and then view_image "
                "on that file", False)
    return (f"unknown tool: {tool!r}; available tools: {', '.join(names)}"
            + (" (to read a file: run_python with print(open(path).read()))"
               if tool in ("read_file", "list_files", "cat") else ""), False)


# ---------------------------------------------------------------------------
# The session loop.
# ---------------------------------------------------------------------------

def _prompt_tokens_from_error(e: BaseException) -> Optional[int]:
    """The prompt's token count in a vLLM context-length refusal, if it names one."""
    m = re.search(r"prompt contains at least (\d+) input tokens|\((\d+) in the messages", str(e))
    return int(m.group(1) or m.group(2)) if m else None


def _is_context_error(e: BaseException) -> bool:
    """The server refused the prompt as too long for its window (HTTP 400)."""
    text = str(e).lower()
    return getattr(e, "status_code", None) == 400 and (
        "context length" in text or "maximum context" in text or "too long" in text)


async def run_session(task: Task, llm: LLM, cfg: SessionConfig = SessionConfig(),
                      workdir: Optional[str] = None, gate: Optional[Gate] = None,
                      ticket: Optional[Ticket] = None, on_bank=None) -> SessionResult:
    """Run one freeform session for `task` and return its
    TaskResult-compatible record (module docstring). `workdir`, when given,
    is this task's OWN directory (driver: materialize_task(base, task));
    task.json is (re)written there if absent, the session worker chdirs into
    it, and every model-supplied file path resolves inside it. When omitted,
    an ephemeral temp dir plays that role for the session's lifetime and is
    removed at the end (the file-centric tools need SOME root). Budgets
    (tokens / seconds / turns) are enforced silently: the model gets no
    warning, the session just ends and falls through to attempt selection
    over whatever the registry holds.

    `gate` + `ticket` (gate.py; cfg.budget_seconds None): the session waits for a model slot before it
    starts, and at a break (a context trim, or past the gate's quantum) gives the slot up when the gate puts a
    waiting task first -- it banks its answers (`on_bank(attempts)`, the same selection as at the end), stops
    its sandbox and waits for a slot again; the gate's deadline ends it, running or waiting."""
    t0 = time.monotonic()
    ephemeral_workdir: Optional[str] = None
    if workdir is None:
        ephemeral_workdir = tempfile.mkdtemp(prefix="arc_session_")
        workdir = ephemeral_workdir
    if not os.path.exists(os.path.join(workdir, "task.json")):
        _write_task_json(workdir, task)
    # Completion-only accounting (smoke #3 postmortem): multi-turn history is
    # re-sent every call; billing it re-charges bookkeeping, not work, and
    # with prefix caching the re-sent prefix is ~free server-side. The old
    # harness keeps "total" (its rounds are fresh single-turn prompts).
    budget = TokenBudget(None, mode="completion")  # a counter: the budget is time (or cfg.budget_tokens)
    train_pairs: List[Tuple[Grid, Grid]] = [(p.input, p.output) for p in task.train]
    preload = {"train": [{"input": p.input, "output": p.output} for p in task.train],
               "test_inputs": [p.input for p in task.test]}
    messages = build_intro(task.task_id, train_pairs, [p.input for p in task.test], grid_runs=cfg.grid_runs,
                           submits=cfg.submits)
    if cfg.preview_images:
        preview = _preview_images_message(workdir, len(train_pairs))
        if preview is not None:
            messages.append(preview)
    tools_schema = _tools_schema(cfg.submits)
    pool: Optional[SessionPool] = None  # (with a gate: up only while the session holds a slot)
    t_pool_start = t_tools = t_images = t_select = 0.0
    pool_respawns = pool_normal = pool_watchdog = 0
    state = _SessionState(None, cfg, preload, train_pairs, workdir)
    n_yields = 0
    banked: Optional[list] = None       # (gate) the answers as of the last yield ...
    banked_sig: Optional[tuple] = None  # ... and the registry they were selected from
    n_llm_calls = 0
    toolless_streak = 0  # consecutive replies with no tool call (soft landing)
    empty_done_guard_used = False  # NO-EMPTY-HANDS guard fires at most once
    end_reason = "model_stopped"
    feedback: Optional[dict] = None   # FINAL FEEDBACK record (cfg.final_feedback)
    t_feedback = 0.0
    error_text = ""  # non-empty only on task_error (smoke #10: the repr went to stderr and was lost)

    gen_seconds = 0.0  # wall time spent INSIDE chat_tools (t_llm)

    def _secs_left() -> float:
        left = float("inf") if cfg.budget_seconds is None else cfg.budget_seconds - (time.monotonic() - t0)
        if gate is not None:
            left = min(left, gate.remaining())
        return left

    def _seconds_left() -> bool:
        return _secs_left() > 0

    # CONTEXT TRIMS (module docstring): `live` is what the model is shown,
    # `messages` the full trace; both get every new message.
    live: List[dict] = list(messages)
    trims: List[dict] = []
    scale = 1.0           # real prompt tokens / estimate_prompt_tokens (every reply's usage)
    just_trimmed = False  # no model turn since the last trim
    too_long = 0          # consecutive context-length refusals by the server

    def _add(m: dict) -> None:
        messages.append(m)
        live.append(m)

    # the tool schemas are part of every prompt too (the gridlib reference lives in run_python's)
    tools_est = _est_text_tokens(json.dumps(tools_schema))

    def _est(ms: List[dict]) -> int:
        return estimate_prompt_tokens(ms) + tools_est

    def _size(ms: List[dict]) -> float:
        return scale * _est(ms)

    def _log_trim(kind: str, before: List[dict], after: List[dict]) -> None:
        trims.append({"call": n_llm_calls, "kind": kind,
                      "tokens_before": round(_size(before)), "tokens_after": round(_size(after)),
                      "messages_before": len(before), "messages_after": len(after),
                      "at_message": len(messages)})

    notes_asked = False  # the trim waits one turn for the notes
    notes_after_cut = False  # the reply that pushed the context over the limit was cut off: the request says so
    keep_cut_turn = False    # the trim after that notes turn keeps the cut reply (min_turns=2)
    notes_before = 0
    notes_reply: Optional[dict] = None  # the reply to the last notes request
    notes_turn: Optional[dict] = None   # NOTES KEPT: that reply, when it made a notes call and its summary follows it
    n_trim_requests = n_trim_notes = 0
    n_cut_replies = 0

    def _note() -> dict:
        """The harness note after a trim: what happened, your notes, the workspace's files."""
        return {"role": "user", "content": _TRIM_NOTE + "\n\n" + _notes_text(workdir)
                + "\n\n" + _files_text(workdir)}

    def _dedupe_note(msgs: List[dict]) -> List[dict]:
        """(SessionConfig.trim_note_notes False) after a trim: the trim note drops notes.md when a kept turn's
        notes(text=...) wrote exactly it (_notes_kept); otherwise the note keeps them."""
        if cfg.trim_note_notes or len(msgs) < 3 or not _notes_kept(msgs[3:], workdir):
            return msgs
        return [msgs[0], msgs[1], {"role": "user", "content": _TRIM_NOTE + "\n\n" + _files_text(workdir)},
                *msgs[3:]]

    summary_msg: Optional[dict] = None   # the state summary in the context (summary_last: at most one)

    def _compact(msgs: List[dict], limit: float, min_turns: int = 0) -> Tuple[List[dict], bool]:
        """A trim to `limit` (0: the last model turn alone). Returns (messages, notes shown again).
        SessionConfig.summary_last: [system, task, _TRIM_LINE, *kept turns, the state summary] (the earlier
        summary dropped first); else [system, task, trim note, *kept turns] (_note, _dedupe_note)."""
        nonlocal summary_msg
        if not cfg.summary_last:
            note_msg = _note()
            fixed = (_size([msgs[0], msgs[1], note_msg]) if cfg.trim_fixed and limit else 0.0)  # (+ tool schemas)
            trimmed = _trim_history(msgs, limit, scale, note_msg, cfg.trim_keep, fixed, min_turns)
            out = _dedupe_note(trimmed)
            return out, out is trimmed
        body = [m for m in msgs if m is not summary_msg]
        line = {"role": "user", "content": _TRIM_LINE}
        fixed = (_size([body[0], body[1], line, _state_summary(state, [])[0]])   # (notes included)
                 if cfg.trim_fixed and limit else 0.0)
        out = _trim_history(body, limit, scale, line, cfg.trim_keep, fixed, min_turns)
        summary_msg, notes = _state_summary(state, out[3:])
        return [*out, summary_msg], notes

    def _kept_trim(msgs: List[dict]) -> List[dict]:
        """NOTES KEPT: the trim to the limit with the summaries left where they are and none added."""
        line = {"role": "user", "content": _TRIM_LINE}
        fixed = _size([msgs[0], msgs[1], line]) if cfg.trim_fixed else 0.0   # (+ tool schemas)
        return _trim_history(msgs, cfg.context_tokens, scale, line, cfg.trim_keep, fixed)

    def _notes_survive(msgs: List[dict]) -> bool:
        """NOTES KEPT: the last notes turn's reply stays in the trim of msgs (its summary with it)."""
        return notes_turn is not None and any(m is notes_turn for m in _kept_trim(msgs))

    def _notes_due() -> bool:
        """NOTES BEFORE A TRIM: the context is over its limit and the next request asks for the notes (NOTES KEPT:
        unless the trim keeps the last notes turn)."""
        return (_size(live) > cfg.context_tokens and not just_trimmed and not notes_asked and _secs_left() > 120
                and not _notes_survive(live))

    async def _pool_up() -> None:
        nonlocal pool, t_pool_start
        _tp0 = time.monotonic()
        pool = SessionPool(workdir=workdir, queue_timeout=cfg.queue_timeout)
        await asyncio.to_thread(pool.start)
        state.pool = pool
        t_pool_start += time.monotonic() - _tp0

    async def _pool_down() -> None:
        nonlocal pool, pool_respawns, pool_normal, pool_watchdog
        if pool is None:
            return
        pool_respawns += pool.respawn_count
        pool_normal += pool.jobs_resolved_normally
        pool_watchdog += pool.jobs_resolved_by_watchdog
        p, pool, state.pool = pool, None, None
        await asyncio.to_thread(p.shutdown)

    def _registry_sig() -> tuple:
        return (len(state.registry), tuple(state.verified_submits))

    async def _select() -> list:
        """The answers: the submitted programs first, the other checked programs fill an empty slot."""
        nonlocal t_select
        cands = [c.to_candidate_result() for c in state.registry]
        _ts0 = time.monotonic()
        first_timeout = (cfg.apply_timeout
                         if _secs_left() >= cfg.apply_timeout * max(1, len(state.verified_submits)) * len(task.test)
                         else cfg.verify_timeout)
        out = [await asyncio.to_thread(select.assemble_attempts, cands, p.input,
                                       timeout=cfg.verify_timeout, sandbox_pool=pool,
                                       first=state.verified_submits, first_timeout=first_timeout)
               for p in task.test]
        t_select += time.monotonic() - _ts0
        return out

    async def _yield_slot() -> None:
        """(gate) the slot goes to a task the gate puts first: bank the answers as they stand (this session
        may never get a slot back), stop the sandbox, then wait."""
        nonlocal n_yields, banked, banked_sig
        await gate.release(ticket)
        n_yields += 1
        if banked_sig != _registry_sig():
            banked, banked_sig = await _select(), _registry_sig()
            if on_bank is not None:
                on_bank(banked)
        await _pool_down()

    try:
        started = gate is None or await gate.acquire(ticket)
        if started:
            await _pool_up()
        else:
            end_reason = "not_started"
        try:
            while started:
                # -- silent budget gates (never a message, never a warning) --
                if not _seconds_left():
                    end_reason = "budget_seconds"
                    break
                if cfg.budget_tokens is not None and budget.used >= cfg.budget_tokens:
                    end_reason = "budget_tokens"
                    break
                if cfg.max_turns is not None and n_llm_calls >= cfg.max_turns:
                    end_reason = "max_turns"
                    break
                # CONTEXT TRIMS: over the limit, the oldest whole turns go and
                # the newest TRIM_KEEP of it stay (right after a trim, still
                # over: the last model turn alone).
                # NOTES BEFORE A TRIM: first one turn asked to record the state with the notes tool
                # (max_model_len is sized so that turn fits after any turn that crossed the limit)
                if _notes_due():
                    notes_asked, notes_before, notes_reply = True, state.n_notes, None
                    n_trim_requests += 1
                    cut = notes_after_cut and (cfg.notes_turn_all_tools or cfg.notes_turn_only)
                    notes_after_cut, keep_cut_turn = False, cut
                    _add({"role": "user", "content": (
                        (_TRIM_NOTES_REQUEST_MUST_CUT if cut else _TRIM_NOTES_REQUEST_MUST) if cfg.notes_turn_all_tools
                        else (_TRIM_NOTES_REQUEST_ONLY_CUT if cut else _TRIM_NOTES_REQUEST_ONLY) if cfg.notes_turn_only
                        else _TRIM_NOTES_REQUEST)})
                    trims.append({"call": n_llm_calls, "kind": "notes_request", "at_message": len(messages),
                                  "after_cut": cut})
                elif _size(live) > cfg.context_tokens and not notes_asked and not just_trimmed \
                        and _notes_survive(live):
                    # NOTES KEPT: the last notes turn stays -- only the older turns go, its summary stays after it
                    before = live
                    live = _kept_trim(live)
                    _log_trim("trim", before, live)
                    trims[-1].update(notes_in_note=False, notes_turn_kept=True)
                    just_trimmed = True
                elif _size(live) > cfg.context_tokens:
                    if notes_asked:
                        n_trim_notes += state.n_notes > notes_before
                        notes_asked = False
                        notes_turn = (notes_reply if cfg.summary_last and notes_reply is not None and any(
                            c["tool"] == "notes" and not c["parse_error"] for c in _native_tool_calls(notes_reply))
                            else None)
                        if cfg.drop_notes_turn or cfg.drop_notes_turn_all:
                            before = live
                            live = _drop_notes_turn(live, cfg.drop_notes_turn_all)   # (the trim note shows the notes)
                            if live is not before:
                                _log_trim("notes_turn", before, live)
                    else:
                        notes_turn = None   # (a cut, or a trim without a request: its summary follows no notes turn)
                    before = live
                    live, notes_shown = _compact(live, 0 if just_trimmed else cfg.context_tokens,
                                                 2 if keep_cut_turn and not just_trimmed else 0)
                    keep_cut_turn = False
                    _log_trim("cut" if just_trimmed else "trim", before, live)
                    trims[-1].update(notes_in_note=notes_shown, notes_turn_kept=False)
                    just_trimmed = True
                capped = _cap_images(live)
                if capped is not live:
                    _log_trim("images", live, capped)
                    live = capped
                # THE GATE (gate.py): at a break a waiting task the gate puts first takes this slot
                if gate is not None:
                    if gate.should_yield(ticket, just_trimmed):
                        await _yield_slot()
                    if not ticket.holding:
                        if not await gate.acquire(ticket):
                            end_reason = "budget_seconds"
                            break
                        await _pool_up()
                outgoing = _sanitize_outgoing_tool_calls(live)
                # The reply must fit the server's window after the prompt (a
                # deterministic 400 otherwise; smoke #7). The 32k default
                # per-turn cap exists so a turn can nearly always FINISH a long
                # think and reach its tool call (e87109e9 died to three turns
                # truncated mid-thinking at a 24k cap).
                allowance = int(0.95 * cfg.max_model_len - _size(outgoing)) - 1024
                if allowance < min(4096, cfg.max_completion_tokens):
                    end_reason = "context_full"  # one turn bigger than the window
                    break
                per_turn = min(cfg.max_completion_tokens, allowance)
                call_t0 = time.monotonic()
                try:
                    coro = llm.chat_tools(outgoing, per_turn, tools=tools_schema,
                                          budget=budget)
                    # hard half: a wrong rate estimate costs ONE discarded
                    # turn, not an unbounded overrun of the task's slice.
                    if cfg.budget_seconds is None and gate is None:
                        message, usage, finish = await coro
                    else:
                        message, usage, finish = await asyncio.wait_for(
                            coro, timeout=max(1.0, _secs_left()) + cfg.turn_overrun_grace_s)
                    calls = _native_tool_calls(message)
                except asyncio.TimeoutError:
                    print(f"[{task.task_id}] turn exceeded its time slice "
                          f"(asked {per_turn} tok); ending on budget_seconds",
                          file=sys.stderr, flush=True)
                    end_reason = "budget_seconds"
                    break
                except Exception as e:  # noqa: BLE001 - only the window refusal is handled here
                    if not _is_context_error(e) or too_long >= 3:
                        raise
                    too_long += 1
                    # The server names the prompt's real size. When the prompt itself fits, only the
                    # reply's allowance was too large (the estimate ran low): recalibrate it and ask
                    # again -- cutting the history three times ended abc82100 in run 4 (60,267 + 38,038
                    # tokens = 1 over the 98,304 window).
                    real = _prompt_tokens_from_error(e)
                    if real and real + min(cfg.min_turn_tokens, cfg.max_completion_tokens) + 1024 \
                            < 0.95 * cfg.max_model_len:
                        scale = min(3.0, max(0.3, real / max(1, _est(outgoing)))) * 1.02
                        continue
                    # (the prompt itself is too long): only the last model turn
                    before = live
                    live, _ = _compact(live, 0)
                    notes_turn = None
                    _log_trim("cut", before, live)
                    just_trimmed = True
                    continue
                gen_seconds += time.monotonic() - call_t0
                if gate is not None:
                    gate.charge(ticket, int(usage.get("completion_tokens") or 0))
                n_llm_calls += 1
                if usage.get("prompt_tokens"):
                    # the estimate calibrated by the real count (grids tokenize densely)
                    scale = min(3.0, max(0.3, usage["prompt_tokens"] / max(1, _est(outgoing))))
                just_trimmed = False
                too_long = 0
                _add(message)
                if notes_asked and notes_reply is None:
                    notes_reply = message
                n_cut_replies += finish == "length"
                if not calls:
                    # SOFT LANDING: a toolless reply ends the session only
                    # when it says DONE (SessionConfig.toolless_ends: or when
                    # it is the second consecutive one); otherwise it gets a
                    # nudge and the session continues.
                    if _is_done_reply(message.get("content")):
                        # NO-EMPTY-HANDS GUARD, DONE path: the first DONE
                        # with an empty registry is redirected instead of
                        # ending (even a 0/N-verified candidate beats the
                        # input-grid fallback at attempt selection).
                        # Interplay decision: the guard consumes itself and
                        # resets NOTHING -- this DONE is still a toolless
                        # reply, so it counts toward the streak like any
                        # other; the guard message is NOT the toolless
                        # nudge and does not consume it. Net effect: after
                        # the guard, any toolless reply (DONE or prose)
                        # ends the session; only a tool call continues it.
                        if not state.registry and not empty_done_guard_used:
                            empty_done_guard_used = True
                            toolless_streak += 1
                            _add({"role": "user", "content": _EMPTY_DONE_GUARD})
                            continue
                        end_reason = "model_stopped"
                        break
                    if toolless_streak > 0 and cfg.toolless_ends:
                        # NO-EMPTY-HANDS GUARD, streak path: the second
                        # consecutive toolless reply would end the session
                        # -- with an empty registry and the guard unused,
                        # fire the guard instead (same consume-once flag as
                        # the DONE path; the reply still counts toward the
                        # streak, so the NEXT toolless reply ends the
                        # session regardless).
                        if not state.registry and not empty_done_guard_used:
                            empty_done_guard_used = True
                            toolless_streak += 1
                            _add({"role": "user", "content": _EMPTY_DONE_GUARD})
                            continue
                        end_reason = "model_stopped"
                        break
                    toolless_streak = 1
                    if _notes_due() and (cfg.notes_turn_all_tools or cfg.notes_turn_only):
                        # ONE MESSAGE (user 2026-10-20): this reply pushed the context over its limit, so the notes
                        # request comes next -- it says the reply was cut off itself (the CUT variants) instead of a
                        # nudge before it; an uncut toolless reply gets the plain request
                        notes_after_cut = finish == "length"
                        continue
                    _add({"role": "user", "content": _CUT_NUDGE if finish == "length" else _NO_TOOL_NUDGE})
                    continue
                toolless_streak = 0
                solved = False
                notes_only = (notes_asked and cfg.notes_turn_only     # (the reply to _TRIM_NOTES_REQUEST_ONLY)
                              and not cfg.notes_turn_all_tools)
                for call in calls:
                    if not _seconds_left():
                        end_reason = "budget_seconds"
                        break
                    _tt0 = time.monotonic()
                    if notes_only and call.get("tool") != "notes":
                        state.n_tool_calls += 1
                        state.events.append(ToolEvent(state.n_tool_calls, str(call.get("tool")), "notes_only_refused"))
                        result_text, solved = _NOTES_ONLY_REFUSED, False
                    else:
                        result_text, solved = await asyncio.to_thread(
                            _conditional_tool_call, state, call)
                    t_tools += time.monotonic() - _tt0
                    _ti0 = time.monotonic()
                    content = _with_images(result_text, state.pending_images)
                    state.pending_images = []
                    t_images += time.monotonic() - _ti0
                    _add({"role": "tool",
                          "tool_call_id": call.get("id") or f"call_{state.n_tool_calls}",
                          "content": content})
                    if solved:
                        break
                if solved:
                    end_reason = "solved_submit"
                    break
                if end_reason == "budget_seconds":
                    break
        except Exception as e:  # noqa: BLE001 - LLM/transport failure mid-session:
            # the registry's server-verified candidates are durable work;
            # fall through to attempt selection instead of losing them
            # (the old driver's task-level catch would have zeroed the task).
            print(f"[{task.task_id}] session error: {e!r}", file=sys.stderr, flush=True)
            end_reason = "task_error"
            error_text = "".join(
                traceback.format_exception(type(e), e, e.__traceback__)).rstrip("\n")

        # FINAL FEEDBACK: the model's view of the harness, outside the session's budget (no
        # token charge, its time kept out of time_seconds); the tools stay in the prompt (same
        # prefix, cached) but tool_choice "none" asks for plain text.
        if cfg.final_feedback and end_reason not in ("task_error", "not_started") \
                and gate is not None and not ticket.holding:
            feedback = {"end_reason": end_reason, "error": "ended waiting for a slot"}
        elif cfg.final_feedback and end_reason not in ("task_error", "not_started"):
            _tf0 = time.monotonic()
            feedback = {"end_reason": end_reason, "trimmed": False}
            ask = {"role": "user", "content": (_FEEDBACK_REQUEST.replace(_FEEDBACK_GRIDS, _FEEDBACK_GRIDS_RUNS)
                                               if cfg.grid_runs else _FEEDBACK_REQUEST).format(
                why=(_TWO_SUBMIT_WHY if cfg.submits == 2 and end_reason == "solved_submit"
                     else _FEEDBACK_WHY.get(end_reason, "it has ended")))}
            fb_live = live
            if _size(fb_live) > cfg.context_tokens:
                fb_live = _dedupe_note(_trim_history(fb_live, cfg.context_tokens, scale, _note(), cfg.trim_keep))
                feedback["trimmed"] = True
            fb_out = _sanitize_outgoing_tool_calls(_cap_images(fb_live)) + [ask]
            fb_allowance = int(0.95 * cfg.max_model_len - _size(fb_out)) - 1024
            if fb_allowance < 1024:
                feedback["error"] = "no room left in the context window"
            else:
                try:
                    fb_msg, fb_usage, fb_finish = await asyncio.wait_for(
                        llm.chat_tools(fb_out, min(cfg.feedback_max_tokens, fb_allowance),
                                       tools=tools_schema, tool_choice="none"),
                        timeout=cfg.feedback_seconds)
                    fb_text = (fb_msg.get("content") or "").strip()
                    fb_reasoning = fb_msg.get("reasoning_content") or ""
                    # (cut off before answering: the end of its thinking)
                    feedback.update(text=fb_text or fb_reasoning.strip()[-3000:],
                                    from_reasoning=not fb_text, finish=fb_finish, usage=fb_usage,
                                    reasoning_chars=len(fb_reasoning))
                except Exception as e:  # noqa: BLE001 - the session's result is already final
                    feedback["error"] = f"{type(e).__name__}: {e}"
            t_feedback = time.monotonic() - _tf0
            feedback["seconds"] = round(t_feedback, 1)

        if gate is not None:
            await gate.release(ticket)  # (the selection below needs no model stream)
        # the submitted answers first (submit = "deliver a program file as an answer"),
        # the other checked programs fill an empty slot
        if banked_sig == _registry_sig():
            attempts = banked  # (gate) nothing new since the last yield
        elif not state.registry and pool is None:
            attempts = [[None, None] for _ in task.test]  # (gate) never started
        else:
            if pool is None:
                await _pool_up()
            attempts = await _select()
    finally:
        await _pool_down()
        if gate is not None:
            await gate.done(ticket)
        if ephemeral_workdir is not None:
            # worker (whose cwd was the dir) is down; best-effort removal
            shutil.rmtree(ephemeral_workdir, ignore_errors=True)

    any_verified = any(c.all_train_verified for c in state.registry)
    if any_verified:
        failure_bucket = "verified"
    elif end_reason in ("budget_seconds", "budget_tokens", "max_turns"):
        failure_bucket = "budget_exceeded"
    else:
        failure_bucket = "never_verified"

    return SessionResult(
        task_id=task.task_id, attempts=attempts, registry=state.registry,
        messages=messages, tool_events=state.events,
        tokens_used=budget.used,
        time_seconds=time.monotonic() - t0 - t_feedback - (ticket.waited_s if ticket else 0.0),
        n_llm_calls=n_llm_calls, n_tool_calls=state.n_tool_calls,
        n_run_python=state.n_run_python, n_write_file=state.n_write_file,
        n_edit_file=state.n_edit_file, n_test_program=state.n_test_program,
        n_submit=state.n_submit, n_malformed_calls=state.n_malformed_calls,
        trims=trims,
        n_auto_captures=state.n_auto_captures,
        n_view_image=state.n_view_image, n_notes=state.n_notes,
        n_run_programs=state.n_run_programs,
        any_train_verified=any_verified,
        solved_by_submit=bool(state.verified_submits),
        end_reason=end_reason, error_text=error_text, failure_bucket=failure_bucket,
        pool_respawns=pool_respawns,
        t_llm=gen_seconds, t_tools=t_tools, t_images=t_images,
        t_select=t_select, t_pool_start=t_pool_start,
        pool_jobs_resolved_normally=pool_normal,
        pool_jobs_resolved_by_watchdog=pool_watchdog, feedback=feedback,
        n_yields=n_yields, t_wait=ticket.waited_s if ticket else 0.0,
        n_trim_requests=n_trim_requests, n_trim_notes=n_trim_notes, n_cut_replies=n_cut_replies)
