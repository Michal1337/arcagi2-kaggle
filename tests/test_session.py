"""Offline tests for the FREEFORM session harness (arc.agent.session), all
MockLLM-driven -- no network, no real model, no live endpoints. The old
constrained-loop tests (test_agent_harness.py) are untouched; harness.py is
the comparison baseline and stays as-is.

Coverage map (mission spec, file-centric candidate flow):
  (a) happy path: run_python exploration (each call a NEW process) ->
      write_file -> failing test_program -> edit_file (unified diff) ->
      passing test_program -> passing submit -> attempts
  (b) AST guards: 30-integer grid literal + lookup-table program rejected
      (submit reads the FILE content and guards that)
  (c) silent budget kill mid-session still yields attempts from the registry
  (d) fresh-process python: nothing but files survives a call; workdir files
      import like modules (an edited file is read again), the pre-imported
      names reach the model's own modules, a missing module lists the files
  (e) malformed native tool calls: invalid-JSON arguments / missing fields
      become per-call parse-error results answered to the model (the
      session continues) and are COUNTED (n_malformed_calls); unknown tool
      names get their own answer and outcome. Native tool calling is the
      ONLY protocol -- there is no text/fenced-block fallback.
  (f) error passthrough: full tracebacks, timeout message, output cap
  (g) no-resource-leakage scan over the happy-path + kill-path traces
  (h) file tools: edit errors (non-unique / unmatched / identical old-new),
      path safety on all four file-taking tools, missing program file ->
      error with registry unchanged
  (i) soft landing: a toolless reply gets ONE nudge and the session
      continues; it ends only on a DONE reply (case-sensitive, own line,
      think spans stripped first) or a second CONSECUTIVE toolless reply
      (any tool call resets the streak)
  (j) thinking: ingress normalizes every shape into reasoning_content; past
      reasoning is resent (the trace keeps both channels) until a trim
  (k) no-empty-hands guard on BOTH exits: the first session-ending toolless
      exit (a DONE reply OR the second consecutive toolless reply) with an
      EMPTY candidate registry gets ONE user-role redirect (write + test a
      program) instead of ending; the guard fires at most once ACROSS both
      paths, after which either exit ends the session regardless; with a
      non-empty registry both exits end immediately, no guard message
  (l) context trims: under the limit the history is append-only; over it the
      the oldest whole turns go, the newest 60% stay (the task restated
      with the files and the checked programs); the trace keeps everything
  (m) silent auto-capture: every written/edited transform-defining .py is
      verified+registered server-side (tier "auto") with result text
      unchanged; deduped on identical bytes; screened by the submit AST
      guard; disabled via SessionConfig.auto_capture=False; task_error
      records the full traceback in error_text
"""

import asyncio
import json
import re
import os
import sys
import time

import pytest

# the session harness that runs (Eden eval_session.py, the Kaggle kernels) is the Kaggle source
# dataset's copy; the repo's src/arc is a stub since the src/ restructure
_HARNESS = os.path.join(os.path.dirname(__file__), "..", "kaggle", "src_dataset")
sys.path.insert(0, os.path.join(_HARNESS, "src"))
sys.path.insert(0, os.path.join(_HARNESS, "scripts"))

from arc.agent import gridlib  # noqa: E402
from arc.agent.llm import BudgetExceeded, MockLLM, OpenAICompat, TokenBudget  # noqa: E402
from arc.agent.session import (MAX_IMAGES,  # noqa: E402
                               SESSION_SYSTEM_PROMPT, TOOLS_SCHEMA, SessionConfig,
                               _EMPTY_DONE_GUARD, _NATIVE_PROTOCOL_NOTE, _NO_TOOL_NUDGE,
                               _TRIM_NOTE, _cap_images, _is_done_reply, _native_tool_calls,
                               _trim_history, _truncate_middle,
                               build_intro, estimate_prompt_tokens, materialize_task,
                               resolve_workdir_path, run_session, strip_think_spans,
                               submit_guard)
from arc.data import Pair, Task  # noqa: E402

import eval_session  # noqa: E402

TRANSPOSE = "import numpy as np\ndef transform(grid):\n    return np.asarray(grid).T"
IDENTITY_FILE = "import numpy as np\n\ndef transform(grid):\n    return grid\n"
TEST_ANSWER = [[9, 2], [1, 3]]  # transpose of the fixture's test input


def _task_transpose(task_id="synthetic_transpose"):
    train = [
        Pair([[1, 2], [3, 4]], [[1, 3], [2, 4]]),
        Pair([[5, 6], [7, 8]], [[5, 7], [6, 8]]),
    ]
    test = [Pair([[9, 1], [2, 3]], TEST_ANSWER)]
    return Task(task_id, train, test)


def _cfg(**overrides) -> SessionConfig:
    base = dict(exec_timeout=8.0, verify_timeout=8.0, max_turns=10, budget_seconds=None)
    base.update(overrides)
    return SessionConfig(**base)


def _tool_results(result, saved_footer: bool = True, raw: bool = False):
    """Native-protocol tool-result messages, in order (saved_footer=False: run_python results
    without their "[code saved: ...]" line). A result with pictures (text and image parts) comes as its
    text with "[image]" where each picture sits; raw=True: the messages as sent."""
    tr = [m for m in result.messages if m.get("role") == "tool"]
    if raw:
        return tr
    tr = [{**m, "content": "".join(p.get("text", "") if p.get("type") == "text" else "[image]" for p in m["content"])}
          if isinstance(m.get("content"), list) else m for m in tr]
    if saved_footer:
        return tr
    return [{**m, "content": re.sub(r"\n?\[(code saved as|not saved as) [^\]]*\]$", "", m["content"])}
            if isinstance(m.get("content"), str) else m for m in tr]


def _call(name, say=None, **args):
    """One scripted native tool-call turn; kwargs are the tool arguments."""
    entry = {"tool_calls": [{"name": name, "arguments": args}]}
    if say is not None:
        entry["content"] = say
    return entry


# ---------------------------------------------------------------------------
# (a) happy path -- module-scoped so the (g) leakage scan reuses the trace
# instead of paying for a second session/pool spin-up. The candidate lives in
# transform.py: written once, verified failing, repaired with edit_file,
# verified passing, submitted.
# ---------------------------------------------------------------------------

TRANSPOSE_B = ("import numpy as np\ndef transform(grid):\n"
               "    return np.asarray(grid).transpose()")  # distinct src, same rule


@pytest.fixture(scope="module")
def happy():
    # The CANONICAL single-submit trace: probes -> write -> failing test -> edit ->
    # passing test -> a second checked program (a rival reading) -> submit (the answer) ->
    # session complete. Slot 2 is the selection's: the other checked programs.
    task = _task_transpose("synthetic_happy")
    script = [
        _call("run_python", say="Inspecting the data.", code="n = len(train)\nx = 7\nprint(n)"),
        _call("run_python", code="x * 6"),
        _call("write_file", path="transform.py", content=IDENTITY_FILE),
        _call("test_program"),  # default path -> identity fails
        _call("edit_file", path="transform.py",
              old="    return grid", new="    return np.asarray(grid).T"),
        _call("test_program"),  # repaired file passes
        _call("write_file", path="b.py", content=TRANSPOSE_B),
        _call("test_program", path="b.py"),
        _call("submit"),        # the answer accepted -- session ends
    ]
    mock = MockLLM(script)
    result = asyncio.run(run_session(task, mock, _cfg()))
    return result, mock


def test_happy_path_solves_and_produces_attempts(happy):
    result, mock = happy
    assert result.solved_by_submit
    assert result.end_reason == "solved_submit"
    assert result.failure_bucket == "verified"
    assert result.any_train_verified
    assert mock.calls == 9
    assert result.n_write_file == 2 and result.n_edit_file == 1
    assert result.n_submit == 1   # (single submit: the first accepted one ends the session)

    # loud tier: 3 test_program + 1 submit; PLUS one silent "auto" capture per
    # distinct written/edited transform version (identity, transpose, variant)
    tiers = [c.tier for c in result.registry]
    assert tiers == ["auto", "test_program", "auto", "test_program", "auto", "test_program", "submit"]
    assert result.n_auto_captures == 3
    loud = [c for c in result.registry if c.tier != "auto"]
    assert loud[0].n_matched == 0 and not loud[0].all_train_verified
    # the registered program is the FILE content at call time, verbatim
    assert loud[0].program_src == IDENTITY_FILE
    assert loud[1].all_train_verified
    assert "np.asarray(grid).T" in loud[1].program_src
    assert loud[2].tier == "test_program" and loud[2].program_src == TRANSPOSE_B and loud[2].all_train_verified
    assert loud[3].tier == "submit" and loud[3].all_train_verified and loud[3].program_src == loud[1].program_src
    # the auto captures verified the same facts, silently, at write/edit time
    assert result.registry[0].program_src == IDENTITY_FILE
    assert not result.registry[0].all_train_verified
    assert result.registry[2].all_train_verified

    # top candidate applied to the test input in the sandbox
    assert result.attempts[0][0] == TEST_ANSWER
    # the other checked program (b.py) produces the SAME output -> the duplicate
    # output must not fill slot 2 (select.py's differs-only rule)
    assert result.attempts[0][1] is None


def test_happy_path_each_python_call_is_a_new_process(happy):
    result, _ = happy
    tr = _tool_results(result, saved_footer=False)
    assert tr[0]["content"] == "2"                                 # print(len(train)) from call 1
    assert "NameError: name 'x' is not defined" in tr[1]["content"]  # x died with call 1's process


def test_happy_path_write_and_edit_results(happy):
    result, _ = happy
    tr = _tool_results(result)
    # write_file: exact byte-count confirmation
    n_bytes = len(IDENTITY_FILE.encode("utf-8"))
    assert tr[2]["content"] == f"wrote {n_bytes} bytes to transform.py"
    # edit_file: a compact unified diff of the change, with a real hunk
    diff = tr[4]["content"]
    assert "--- transform.py" in diff and "+++ transform.py" in diff
    assert "@@" in diff
    assert "-    return grid" in diff
    assert "+    return np.asarray(grid).T" in diff


def test_happy_path_verification_reports(happy):
    result, _ = happy
    tr = _tool_results(result)
    # failing identity program: per-pair diff + honest 0/2 summary
    assert "cells differ" in tr[3]["content"] or "shape mismatch" in tr[3]["content"]
    assert "0/2 training pairs reproduced" in tr[3]["content"]
    # passing test_program: per-pair MATCH + 2/2 summary; first verified
    # theory carries the second-theory nudge
    assert tr[5]["content"].count("MATCH") == 2
    assert "2/2 training pairs reproduced" in tr[5]["content"]
    assert "Before submitting" not in tr[5]["content"]   # (harness-consistent: no nudge at test time)
    assert "2/2 training pairs reproduced" in tr[7]["content"]   # b.py, the rival reading, checked
    assert "Before submitting" not in tr[7]["content"]
    # single submit: the first accepted submit is the answer and completes the session
    assert "accepted as your answer; session complete" in tr[8]["content"]
    assert "FIRST submission" not in tr[8]["content"] and "second" not in tr[8]["content"]
    assert len(tr) == 9


# ---------------------------------------------------------------------------
# (b) AST guards
# ---------------------------------------------------------------------------

GRID_LITERAL_30 = ("def transform(grid):\n"
                   "    key = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 0, 1, 2], [3, 4, 5, 6, 7, 8],\n"
                   "           [9, 0, 1, 2, 3, 4], [5, 6, 7, 8, 9, 0]]\n"
                   "    return key\n")

LOOKUP_TABLE = ("def transform(grid):\n"
                "    g = grid.tolist()\n"
                "    if g == [[1, 2], [3, 4]]:\n"
                "        return [[1, 3], [2, 4]]\n"
                "    return g\n")


def test_ast_guard_rejects_grid_literal():
    msg = submit_guard(GRID_LITERAL_30)
    assert msg is not None
    assert "compute the grids in code instead of retyping them" in msg and "train" not in msg
    assert "30" in msg  # the count is named, not vague


def test_ast_guard_rejects_lookup_table():
    msg = submit_guard(LOOKUP_TABLE)
    assert msg is not None
    assert "compute the transformation instead" in msg and "preloaded" not in msg



def test_import_of_a_preloaded_name_gets_a_note_not_the_file_list():
    """2026-10-26 (305 `import train` / `from test_inputs import` errors in 2,637 sessions of 527786d0): the result
    says train / test_inputs are names, not modules, instead of the file listing; a missing file of the model's own
    still gets the listing; the run_python description says to use them by name."""
    task = _task_transpose("synthetic_preload")
    mock = MockLLM([
        _call("run_python", code="from train import pairs"),
        _call("run_python", code="import numpy as np, test_inputs"),
        _call("run_python", code="import helpers"),
        _call("run_python", code="print(len(train), len(test_inputs))"),
        {"content": "DONE"},
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(exec_timeout=20.0, max_turns=12)))
    tr = _tool_results(result, saved_footer=False)
    assert "ModuleNotFoundError" in tr[0]["content"]
    assert "note: train is already defined (a name, not a module) -- use it by name" in tr[0]["content"]
    assert "Your files:" not in tr[0]["content"]
    assert "note: test_inputs is already defined" in tr[1]["content"]
    assert "Your files:" in tr[2]["content"] and "already defined" not in tr[2]["content"]
    assert tr[3]["content"] == "2 1"
    desc = next(t["function"]["description"] for t in TOOLS_SCHEMA if t["function"]["name"] == "run_python")
    assert "use them by name, never import them" in desc and "Preloaded, also in the modules" not in desc

def test_ast_guard_allows_clean_and_small_literals():
    assert submit_guard(TRANSPOSE) is None
    # a small nested literal (4 ints, no whole-grid comparison) is below the
    # 20-integer threshold -- legitimate constants stay usable
    assert submit_guard("def transform(grid):\n    k = [[0, 1], [1, 0]]\n    return grid") is None
    # unparsable code passes the guard: server-side verification owns the
    # (more informative) compile-error report
    assert submit_guard("def transform(grid:\n    oops") is None


def test_submit_rejection_keeps_session_alive_and_registry_empty():
    task = _task_transpose("synthetic_guard_e2e")
    mock = MockLLM([_call("write_file", path="lookup.py", content=GRID_LITERAL_30),
                    _call("submit", path="lookup.py"),   # guard runs on the FILE content
                    {"content": "DONE"},                 # empty registry -> no-empty-hands guard
                    {"content": "DONE"}])                # second DONE ends regardless
    result = asyncio.run(run_session(task, mock, _cfg()))

    tr = _tool_results(result)
    assert "compute the grids in code instead of retyping them" in tr[1]["content"]
    assert result.registry == []            # a rejected submit never registers
    assert mock.calls == 4                  # the session CONTINUED after the rejection
    assert result.end_reason == "model_stopped"
    assert result.attempts == [[None, None]]


# ---------------------------------------------------------------------------
# (c) silent budget kill -- module-scoped for the (g) scan.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def killed():
    # NOTE: the id must itself stay clean of the forbidden vocabulary -- the
    # (g) scan covers the whole trace, task id included (it IS shown to the
    # model in the intro).
    # (the turn backstop: deterministic, unlike the clock; the time budget's
    # own silent end is covered by the TIME-BOUNDED TURNS tests)
    task = _task_transpose("synthetic_silent_kill")
    mock = MockLLM([_call("write_file", path="transform.py", content=TRANSPOSE),
                    _call("test_program"),
                    {"content": "continuing"}])
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=2)))
    return result, mock


def test_silent_budget_kill_still_yields_attempts(killed):
    result, _ = killed
    assert result.end_reason == "max_turns"
    # the verified registry is the durable fact; the budget end is telemetry
    assert result.failure_bucket == "verified"
    # write auto-captured the (already-correct) program, then test_program
    # registered it loudly -- both verified
    assert [c.tier for c in result.registry] == ["auto", "test_program"]
    assert all(c.all_train_verified for c in result.registry)
    assert result.attempts[0][0] == TEST_ANSWER
    # SILENT: nothing was appended after the kill -- the trace ends at the
    # last tool result, with no warning/wrap-up message of any kind
    assert [m["role"] for m in result.messages] == [
        "system", "user", "assistant", "tool", "assistant", "tool"]


# ---------------------------------------------------------------------------
# (d) kernel restart: worker killed by the pool watchdog -> namespace gone ->
# reset message -> the workdir FILES survive -> session solves from the file
# written before the kill (the advertised durability).
# ---------------------------------------------------------------------------

def test_python_call_is_a_new_process_files_persist_and_import():
    task = _task_transpose("synthetic_fresh_process")
    show_test = "from transform import transform\nprint(transform(np.array(test_inputs[0])).tolist())"
    mock = MockLLM([
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("run_python", code="x = 42"),
        _call("run_python", code="print(x)"),          # a new process: x is gone
        _call("run_python", code=show_test),           # the workdir is the first import root
        _call("edit_file", path="transform.py", old="np.asarray(grid).T",
              new="np.asarray(grid)[::-1]"),
        _call("run_python", code=show_test),           # the EDITED file, not a cached module
        _call("write_file", path="helper.py",          # gridlib without importing it
              content="def ncolors(g):\n    return len(gridlib.palette(g))\n"),
        _call("run_python", code="from helper import ncolors\nprint(ncolors(train[0]['input']))"),
        _call("run_python", code="from notes_lib import f"),  # never written
        _call("run_python", code="print(Counter('aab')['a'], ndimage.label(np.ones((2, 2)))[1])"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(exec_timeout=20.0, max_turns=20)))

    tr = _tool_results(result, saved_footer=False)
    assert tr[1]["content"] == "(no output: nothing was printed and the last statement is not an expression)"
    assert "NameError" in tr[2]["content"]
    assert tr[3]["content"] == "[[9, 2], [1, 3]]"
    assert tr[5]["content"] == "[[2, 3], [9, 1]]"
    assert tr[7]["content"] == "4"
    assert "ModuleNotFoundError" in tr[8]["content"]
    assert "Your files:" in tr[8]["content"]
    assert "- transform.py: def transform(grid)" in tr[8]["content"]
    assert tr[9]["content"] == "2 1"
    assert result.solved_by_submit
    assert result.attempts[0][0] == TEST_ANSWER


SLOW_ON_TEST = ("import numpy as np, time\n"
                "def transform(grid):\n"
                "    g = np.asarray(grid)\n"
                "    if g[0, 0] == 9:   # only the test input: a search that outgrows the train check\n"
                "        time.sleep(3)\n"
                "    return g.T\n")


@pytest.mark.parametrize("apply_timeout, expect_answer", [(10.0, True), (1.0, False)])
def test_submitted_program_gets_the_longer_test_apply_deadline(apply_timeout, expect_answer):
    """REAP eval 446ef5d2: the submitted (correct) program needed 52 s on the test input, the final apply
    used the 10 s train-check deadline -> no answer. Submitted programs now get apply_timeout there."""
    task = _task_transpose("synthetic_slow_test_apply")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=SLOW_ON_TEST),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(verify_timeout=1.5, apply_timeout=apply_timeout)))
    assert result.solved_by_submit
    assert (result.attempts[0][0] == TEST_ANSWER) is expect_answer


def test_notes_tool_appends_to_a_log_and_rewrites(tmp_path):
    """NOTES (arcagi3's tool): add appends '- entry' under '## Log' (created when missing), text
    replaces notes.md; an empty call is a parse error with the argument hint."""
    from types import SimpleNamespace

    from arc.agent.session import _notes_text, _tool_notes, _validate_tool_args
    state = SimpleNamespace(workdir=str(tmp_path))
    assert _tool_notes(state, "ex1: transpose", None) == ("notes saved (2 lines)", "ok")
    _tool_notes(state, "ex2: transpose too", None)
    assert (tmp_path / "notes.md").read_text() == "## Log\n- ex1: transpose\n- ex2: transpose too\n"
    _tool_notes(state, None, "# Rule\noutput = input.T")
    _tool_notes(state, "test input checked", None)
    assert (tmp_path / "notes.md").read_text() == "# Rule\noutput = input.T\n## Log\n- test input checked\n"
    assert _notes_text(str(tmp_path)).startswith("Your notes (notes.md):\n# Rule")
    assert _notes_text(str(tmp_path / "nowhere")) == "Your notes (notes.md):\n(empty)"
    assert _validate_tool_args("notes", {})[1].startswith('give "add"')
    assert _validate_tool_args("notes", {"add": "x"}) == ({"add": "x", "text": None}, None)


def test_final_feedback_turn_is_outside_the_session_budget():
    """FINAL FEEDBACK (arcagi3's, adapted): once the session is over, one toolless turn asks the model
    about the harness -- tool_choice "none", not charged to tokens_used, kept out of the conversation;
    the answers are those of the same session without it. Off by default."""
    task = _task_transpose("synthetic_feedback")
    script = [_call("write_file", path="transform.py", content=TRANSPOSE), _call("submit")]   # (ends the session)
    base = asyncio.run(run_session(task, MockLLM(list(script)), _cfg()))
    reply = "The check reports helped most; the image renders were hard to count."
    mock = MockLLM(list(script) + [{"content": reply, "reasoning_content": "looking back"}])
    res = asyncio.run(run_session(task, mock, _cfg(final_feedback=True)))

    assert base.feedback is None
    assert res.feedback["text"] == reply and res.feedback["end_reason"] == base.end_reason
    assert res.feedback["from_reasoning"] is False and "error" not in res.feedback
    assert mock.tool_choices[-1] == "none" and set(mock.tool_choices[:-1]) == {None}
    assert "about the harness" in mock.prompts[-1][-1]["content"]
    assert "your submitted answer was accepted" in mock.prompts[-1][-1]["content"]
    assert res.tokens_used == base.tokens_used
    assert res.attempts == base.attempts
    assert not any("about the harness" in str(m.get("content")) for m in res.messages)


def test_task_data_reaches_the_models_modules_but_not_the_checked_program():
    """train / test_inputs / show are builtins of a python call, so a helper module the model
    writes sees them (v4h: 21 NameErrors on `train` inside the model's own analysis modules);
    the checked program never gets them, and its check report says why."""
    task = _task_transpose("synthetic_module_task_data")
    reads_train = ("import numpy as np\n"
                   "def transform(grid):\n"
                   "    return np.asarray(train[0]['output'])\n")
    mock = MockLLM([
        _call("write_file", path="analyze.py",
              content="def report():\n    show(train[0]['input'])\n    return len(test_inputs)\n"),
        _call("run_python", code="from analyze import report\nprint(report())"),
        _call("run_python", code="print(type(train[0]['input']).__name__, type(test_inputs[0]).__name__)"),
        _call("write_file", path="cheat.py", content=reads_train),
        _call("test_program", path="cheat.py"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(exec_timeout=20.0, max_turns=20)))

    tr = _tool_results(result, saved_footer=False)
    assert tr[1]["content"] == "   01\n0  12\n1  34\n1"    # show() numbers rows and columns
    assert tr[2]["content"] == "ndarray ndarray"                # arrays, as transform receives them
    tr = [tr[0], tr[1]] + tr[3:]
    assert "name 'train' is not defined" in tr[3]["content"]
    assert "transform(grid) gets the grid and nothing else" in tr[3]["content"]
    assert result.solved_by_submit
    assert result.attempts[0][0] == TEST_ANSWER


# ---------------------------------------------------------------------------
# (e) malformed native tool calls: answered per-call, counted, never fatal.
# Native tool calling is the ONLY protocol (no text/fenced-block fallback).
# ---------------------------------------------------------------------------

def test_native_tool_calls_malformed_arguments_unit():
    msg = {"role": "assistant", "tool_calls": [
        {"id": "a", "function": {"name": "run_python",
                                 "arguments": '{"code": "print(1)"}'}},
        {"id": "b", "function": {"name": "run_python", "arguments": "{oops"}},
        {"id": "c", "function": {"name": "edit_file",
                                 "arguments": '{"path": "f.py"}'}},
        {"id": "d", "function": {"name": "run_python",
                                 "arguments": '{"code": "  "}'}}]}
    calls = _native_tool_calls(msg)
    assert calls[0]["args"] == {"code": "print(1)"} and calls[0]["parse_error"] is None
    assert calls[1]["args"] is None and "JSON" in calls[1]["parse_error"]
    assert calls[2]["args"] is None and '"old" and "new"' in calls[2]["parse_error"]
    assert calls[3]["args"] is None and '"code"' in calls[3]["parse_error"]
    # the hint names the exact argument shape to retry with
    assert '{"code": "..."}' in calls[3]["parse_error"]
    assert _native_tool_calls({"role": "assistant", "content": "prose"}) == []


def test_malformed_native_calls_are_answered_and_counted():
    task = _task_transpose("synthetic_malformed")
    mock = MockLLM([
        {"tool_calls": [{"name": "run_python", "arguments": "not valid json"}]},
        {"tool_calls": [{"name": "run_python", "arguments": {}}]},   # missing "code"
        {"tool_calls": [{"name": "frobnicate", "arguments": {}}]},   # unknown tool
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    tr = _tool_results(result)
    # each malformed call is ANSWERED with a per-call parse-error result and
    # the session continues to a solve -- measurement, never a crash
    assert "not valid JSON" in tr[0]["content"]
    assert '"code"' in tr[1]["content"]
    assert tr[2]["content"].startswith("unknown tool: 'frobnicate'")
    # parse failures are counted; an unknown tool name is its own outcome
    assert result.n_malformed_calls == 2
    assert [e.outcome for e in result.tool_events[:3]] == [
        "bad_args", "bad_args", "unknown_tool"]
    assert result.solved_by_submit
    assert _nudges(result) == []      # a malformed call is still a tool call


def test_tool_and_argument_aliases_unit():
    """Names the model used for a real tool or argument in the d847b4d8 eval-120 traces are
    accepted instead of costing a turn on an error."""
    def one(name, **args):
        c = _native_tool_calls({"role": "assistant", "tool_calls": [
            {"id": "a", "function": {"name": name, "arguments": json.dumps(args)}}]})[0]
        return c["tool"], c["args"], c["parse_error"]
    for key in ("command", "content", "run"):
        assert one("run_python", **{key: "print(1)"}) == ("run_python", {"code": "print(1)"}, None)
    # content + path is a write_file sent to the wrong tool: not run as code
    tool, args, err = one("run_python", content="print(1)", path="a.py")
    assert args is None and '"code"' in err
    assert one("write", path="a.py", content="x = 1") == ("write_file", {"path": "a.py", "content": "x = 1"}, None)
    assert one("write_content", path="a.py", content="x") == ("write_file", {"path": "a.py", "content": "x"}, None)
    assert one("write_file", path="a.py", code="x = 1") == ("write_file", {"path": "a.py", "content": "x = 1"}, None)
    assert one("edit_file", old="a", new="b") == ("edit_file", {"path": "transform.py", "old": "a", "new": "b"}, None)
    assert one("write_file", path="a.py")[2].startswith('tool arguments must include a string "content"')


def test_unknown_gridlib_tool_points_to_run_python():
    task = _task_transpose("synthetic_gridlib_tool")
    mock = MockLLM([
        _call("gridlib.save_png", path="x.png"),
        _call("read_file", path="transform.py"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    tr = _tool_results(result)
    assert tr[0]["content"].startswith("unknown tool: 'gridlib.save_png'; gridlib is a Python module, not a "
                                       "tool: call it inside run_python")
    assert "print(open(path).read())" in tr[1]["content"]
    assert result.solved_by_submit


def test_object_one_liners_name_the_real_keys():
    """The short prompt's objects() line once listed a 'cells' key the dicts do not have:
    KeyError 'cells' in 96 of 480 d847b4d8 sessions. Since the typed gridlib (f1196c38, 2026-10-22) the keys are named
    once, in the reference's Object / Blob type lines, and objects() / blobs() return those types."""
    from arc.agent.prompts import _GRIDLIB_ONE_LINE, gridlib_reference
    g = [[0, 1, 1], [0, 0, 2], [3, 0, 2]]
    ref = gridlib_reference().splitlines()

    def fields(name):
        line = next(ln for ln in ref if ln.strip().startswith(f"{name} = {{"))
        return set(re.findall(r"(\w+): ", line.strip()[len(name) + 4:-1] + ", "))
    keys = set(gridlib.objects(g)[0].keys())
    assert keys == {"color", "mask", "bbox", "size"} == fields("Object")
    assert set(gridlib.blobs(g)[0].keys()) == keys | {"colors", "patch"} == fields("Blob")
    assert any("gridlib.objects(" in ln and "-> List[Object]" in ln for ln in ref)
    assert any("gridlib.blobs(" in ln and "-> List[Blob]" in ln for ln in ref)
    assert "cells" not in _GRIDLIB_ONE_LINE["objects"]


# ---------------------------------------------------------------------------
# (f) error passthrough + output cap
# ---------------------------------------------------------------------------

def test_error_passthrough_traceback_timeout_and_output_cap():
    task = _task_transpose("synthetic_errors")
    mock = MockLLM([
        _call("run_python", code="y = 1\nraise ValueError('boom')"),
        _call("run_python", code="print('started')\nwhile True:\n    pass"),
        _call("run_python", code="print('A' * 30000)"),
        {"content": "DONE"},                      # empty registry -> no-empty-hands guard
        {"content": "DONE"},                      # second DONE -> session ends
    ])
    # (a new process per call: the deadline includes its start, seconds under spawn)
    result = asyncio.run(run_session(
        task, mock, _cfg(exec_timeout=8.0, tool_output_max_chars=2000)))

    tr = _tool_results(result)
    # full traceback: exception text AND the offending line number
    assert "ValueError: boom" in tr[0]["content"]
    assert "line 2" in tr[0]["content"]
    assert '<session>' in tr[0]["content"]
    # infinite loop: what it printed before, the timeout, and where it was stuck
    assert tr[1]["content"].startswith("started\ntimed out after 8s")
    assert 'it was running:\n  File "<session>", line' in tr[1]["content"]
    assert result.tool_events[1].outcome == "timeout"
    # output cap: head+tail kept with an explicit omission marker
    assert "chars omitted" in tr[2]["content"]
    assert "AAAA" in tr[2]["content"]
    assert len(tr[2]["content"]) < 2200
    assert result.end_reason == "model_stopped"
    assert result.attempts == [[None, None]]  # nothing registered, honestly empty


def test_truncate_middle_head_tail_marker():
    text = "H" * 500 + "M" * 500 + "T" * 500
    out = _truncate_middle(text, 300)
    assert "chars omitted" in out
    assert out.startswith("H")
    assert out.endswith("T")
    assert len(out) < 400
    assert _truncate_middle("short", 300) == "short"


# ---------------------------------------------------------------------------
# (h) file tools: edit error contract, path safety, missing program file
# ---------------------------------------------------------------------------

def test_edit_file_error_contract():
    task = _task_transpose("synthetic_edit_errors")
    mock = MockLLM([
        _call("write_file", path="dup.py", content="x = 1\nx = 1\n"),
        _call("edit_file", path="dup.py", old="x = 1", new="x = 2"),      # 2 matches
        _call("edit_file", path="dup.py", old="zzz", new="w"),            # 0 matches
        _call("edit_file", path="dup.py", old="x = 1\n", new="x = 1\n"),  # old == new
        _call("edit_file", path="ghost.py", old="a", new="b"),            # no such file
        {"content": "DONE"},   # empty registry -> guard, then a second DONE ends
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    tr = _tool_results(result)
    assert tr[1]["content"] == "old text matches 2 times, make it unique"
    assert tr[2]["content"].startswith("old text not found")
    assert "closest region (lines" in tr[2]["content"]  # diagnostic miss
    assert tr[3]["content"] == "new text must differ from old"
    assert tr[4]["content"].startswith("file not found: ghost.py")
    assert result.registry == []  # file tools never register anything
    assert result.n_edit_file == 4


def test_edit_file_lenient_whitespace_fallback():
    """Tabs/trailing-space mismatches in `old` match via the lenient pass;
    leading-indent differences do NOT (semantic in Python)."""
    task = _task_transpose("synthetic_lenient")
    file_body = "def f():\n\tx = 1  \n\treturn x\n"
    mock = MockLLM([
        _call("write_file", path="w.py", content=file_body),
        # model quotes with 4 spaces instead of tab and no trailing spaces
        _call("edit_file", path="w.py", old="    x = 1\n    return x",
              new="    x = 2\n    return x"),
        # leading-indent mismatch (extra level) must NOT match leniently
        _call("edit_file", path="w.py", old="        x = 2", new="        x = 3"),
        {"content": "DONE"},   # empty registry -> guard, then a second DONE ends
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    tr = _tool_results(result)
    assert tr[1]["content"].startswith("(matched with whitespace normalization)")
    assert "-\tx = 1" in tr[1]["content"] or "x = 2" in tr[1]["content"]  # diff present
    assert tr[2]["content"].startswith("old text not found")


def test_intro_advertises_file_viewing_and_rewrites():
    task = _task_transpose("synthetic_intro_recipe")
    mock = MockLLM([{"content": "DONE"}, {"content": "DONE"}])  # guard, then end
    result = asyncio.run(run_session(task, mock, _cfg()))
    intro = "\n".join(m["content"] for m in result.messages
                      if m.get("role") in ("system", "user") and m.get("content"))
    assert "Write each finding into your notes (the notes tool)" in intro   # externalized-state nudge
    assert "only files stay" in intro and "saved as prev.py" in intro
    tools = json.dumps(TOOLS_SCHEMA)
    assert "no need to re-read" in tools          # confirmations are authoritative (write_file/edit_file)


def test_write_file_overwrite_is_visible():
    task = _task_transpose("synthetic_overwrite")
    mock = MockLLM([
        _call("write_file", path="w.py", content="a = 1\n"),
        _call("write_file", path="w.py", content="a = 2\nb = 3\n"),
        {"content": "DONE"},   # empty registry -> guard, then a second DONE ends
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    tr = _tool_results(result)
    assert tr[0]["content"] == "wrote 6 bytes to w.py"
    assert tr[1]["content"] == "overwrote w.py (12 bytes, was 6 bytes)"


def test_path_safety_rejects_absolute_and_escaping_paths(tmp_path):
    task = _task_transpose("synthetic_path_guard")
    abs_inside = str(tmp_path / "wd" / "abs_inside.py")  # absolute is rejected even inside
    mock = MockLLM([
        _call("write_file", path="/abs/evil.py", content="x"),
        _call("write_file", path="../escape.py", content="x"),
        _call("edit_file", path="../escape.py", old="a", new="b"),
        _call("edit_file", path=abs_inside, old="a", new="b"),
        _call("test_program", path="../t.py"),
        _call("test_program", path="/abs/t.py"),
        _call("submit", path="../t.py"),
        _call("submit", path=abs_inside),
        {"content": "DONE"},   # empty registry -> guard, then a second DONE ends
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(), workdir=str(tmp_path / "wd")))

    tr = _tool_results(result)
    assert len(tr) == 8
    for msg in tr:
        assert msg["content"] == "path must stay inside your working directory"
    assert result.registry == []
    assert result.attempts == [[None, None]]
    assert not (tmp_path / "escape.py").exists()  # nothing leaked outside the root


def test_resolve_workdir_path_contract(tmp_path):
    root = str(tmp_path)
    ok = resolve_workdir_path(root, "sub/prog.py")
    assert ok == os.path.realpath(os.path.join(root, "sub", "prog.py"))
    for bad in ["../x.py", "a/../../x.py", "/abs/x.py", str(tmp_path / "abs_inside.py"), "."]:
        with pytest.raises(ValueError, match="working directory"):
            resolve_workdir_path(root, bad)
    with pytest.raises(ValueError):  # empty/whitespace path is never a file
        resolve_workdir_path(root, "  ")


def test_missing_program_file_then_subdir_candidate():
    task = _task_transpose("synthetic_missing_file")
    mock = MockLLM([
        _call("test_program"),                 # nothing written yet -> default missing
        _call("submit", path="nope.py"),       # missing file on submit too
        _call("write_file", path="sub/prog.py", content=TRANSPOSE),
        _call("test_program", path="sub/prog.py"),  # non-default nested path verifies
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    tr = _tool_results(result)
    assert tr[0]["content"].startswith("file not found: transform.py")
    assert tr[1]["content"].startswith("file not found: nope.py")
    # neither missing-file call registered anything; the real write did
    # (silent auto capture at write time), then test_program loudly
    assert [c.tier for c in result.registry] == ["auto", "test_program"]
    assert all(c.all_train_verified for c in result.registry)
    assert "2/2 training pairs reproduced" in tr[3]["content"]
    assert result.end_reason == "model_stopped"  # a passing test_program never ends a session
    assert result.attempts[0][0] == TEST_ANSWER


# ---------------------------------------------------------------------------
# (i) soft landing: toolless replies nudge, DONE (or a second consecutive
# toolless reply) ends. A tool call resets the consecutive-toolless streak.
# ---------------------------------------------------------------------------

def _nudges(result):
    return [m for m in result.messages
            if m.get("role") == "user" and "No tool call found" in (m.get("content") or "")]


def test_toolless_reply_nudges_then_tool_call_continues():
    task = _task_transpose("synthetic_soft_landing")
    mock = MockLLM([
        {"content": "Let me describe the pattern in prose first."},  # toolless -> nudged
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    # the session SURVIVED the toolless turn and went on to solve; single
    # submit: the accepted submit ends the session
    assert result.solved_by_submit and result.end_reason == "solved_submit"
    assert mock.calls == 3
    # the nudge is a user message immediately after the toolless assistant turn
    roles = [m["role"] for m in result.messages]
    assert roles[2] == "assistant" and roles[3] == "user"
    assert result.messages[3]["content"] == _NO_TOOL_NUDGE
    assert len(_nudges(result)) == 1


def test_two_consecutive_toolless_replies_end_session():
    # ends as before when the registry is NON-empty (the empty-registry
    # streak exit is intercepted once by the no-empty-hands guard -- (k))
    task = _task_transpose("synthetic_double_toolless")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=IDENTITY_FILE),
        _call("test_program"),                  # registers a 0/2 candidate
        {"content": "musing one"},
        {"content": "musing two"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(toolless_ends=True)))

    assert result.end_reason == "model_stopped"
    assert mock.calls == 4
    assert len(_nudges(result)) == 1        # nudged once, never twice in a row
    assert _guard_messages(result) == []    # non-empty registry: no guard
    # the trace ends at the second toolless reply -- no message after it
    assert result.messages[-1]["role"] == "assistant"


def test_toolless_replies_never_end_the_session_by_default():
    """toolless_ends=False (DEFAULT since 2026-10-19, user): every toolless non-DONE reply gets the nudge -- the
    second, the third -- and the session goes on; only DONE (or time, or max_turns when set) ends it. No streak
    path for the empty-registry guard either: prose with nothing tested is nudged, not guarded."""
    assert SessionConfig().toolless_ends is False and SessionConfig().max_turns is None
    task = _task_transpose("synthetic_toolless_go_on")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=IDENTITY_FILE),
        _call("test_program"),                  # registers a 0/2 candidate
        {"content": "musing one"},
        {"content": "musing two"},
        {"content": "musing three"},
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),                        # (single submit: accepted -> the session ends)
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert result.solved_by_submit and result.end_reason == "solved_submit" and mock.calls == 7
    assert len(_nudges(result)) == 3 and _guard_messages(result) == []
    # an empty registry: the prose is nudged, the guard waits for a DONE
    mock_e = MockLLM([{"content": "musing one"}, {"content": "musing two"},
                      {"tool_calls": [{"name": "write_file",
                                       "arguments": {"path": "transform.py", "content": TRANSPOSE}},
                                      {"name": "test_program", "arguments": {}}]},
                      {"content": "DONE"}])
    res_e = asyncio.run(run_session(task, mock_e, _cfg()))
    assert mock_e.calls == 4 and res_e.end_reason == "model_stopped"
    assert len(_nudges(res_e)) == 2 and _guard_messages(res_e) == []
    assert res_e.attempts[0][0] == TEST_ANSWER
    # a model that only ever writes prose runs into the time limit or max_turns, never a toolless end
    mock_p = MockLLM([{"content": "prose forever"}])
    res_p = asyncio.run(run_session(task, mock_p, _cfg(max_turns=6)))
    assert res_p.end_reason == "max_turns" and mock_p.calls == 6 and len(_nudges(res_p)) == 6

def test_a_cut_reply_gets_the_cut_nudge():
    """A toolless reply the server cut at its token limit (finish_reason "length") is told so -- its thinking is
    kept, continue from it -- instead of "No tool call found"; SessionResult.n_cut_replies counts it."""
    from arc.agent.session import _CUT_NUDGE
    assert _CUT_NUDGE == ("Your reply was cut off before its tool call because it was too long; your thinking so "
                          "far is kept, continue from it.")
    _assert_clean(_CUT_NUDGE, "cut nudge")
    task = _task_transpose("synthetic_cut_reply")
    mock = MockLLM([
        {"content": "", "finish_reason": "length"},           # cut mid-think
        {"content": "prose, not cut"},                         # an ordinary toolless reply
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert result.solved_by_submit and result.n_cut_replies == 1
    assert result.messages[3] == {"role": "user", "content": _CUT_NUDGE}
    assert result.messages[5]["content"] == _NO_TOOL_NUDGE and len(_nudges(result)) == 1

def test_toolless_then_done_ends_session():
    task = _task_transpose("synthetic_nudge_done")
    mock = MockLLM([{"content": "explaining my plan in prose"},
                    # first DONE: registry is empty -> the no-empty-hands
                    # guard intercepts it (even after a toolless nudge)
                    {"content": "All training pairs look right.\nDONE"},
                    {"content": "DONE"}])
    result = asyncio.run(run_session(task, mock, _cfg()))

    assert result.end_reason == "model_stopped"
    assert mock.calls == 3
    assert len(_nudges(result)) == 1


def test_done_without_nudge_ends_immediately():
    # DONE on the FIRST toolless reply never sees the toolless nudge; with an
    # empty registry it gets the no-empty-hands guard once, and the second
    # DONE ends the session
    task = _task_transpose("synthetic_first_done")
    mock = MockLLM([{"content": "DONE"}, {"content": "DONE"}])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert result.end_reason == "model_stopped"
    assert mock.calls == 2
    assert _nudges(result) == []


def test_tool_call_resets_toolless_streak():
    task = _task_transpose("synthetic_streak_reset")
    mock = MockLLM([
        {"content": "prose"},                    # toolless -> nudge
        _call("run_python", code="print(1)"),    # resets the streak
        {"content": "more prose"},               # toolless again -> nudged AGAIN, no end
        {"content": "DONE"},                     # empty registry -> guard
        {"content": "DONE"},                     # second DONE ends
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    assert mock.calls == 5
    assert result.end_reason == "model_stopped"
    assert len(_nudges(result)) == 2


def test_done_detection_contract():
    assert _is_done_reply("DONE")
    assert _is_done_reply("  DONE  \n")               # whitespace around the line tolerated
    assert _is_done_reply("All checks pass.\nDONE")   # own line among prose
    assert _is_done_reply("<think>wrap up</think>DONE")  # think spans stripped first
    assert not _is_done_reply("done")                 # case-sensitive
    assert not _is_done_reply("Done")
    assert not _is_done_reply("DONE.")                # not exactly DONE on the line
    assert not _is_done_reply("well DONE work")       # inline mention is not a stop
    assert not _is_done_reply("<think>DONE</think>")  # DONE only inside a think span
    assert not _is_done_reply(None)
    assert not _is_done_reply("")


def test_prompt_and_protocol_notes_carry_done_and_compute_lines():
    assert "Reply with exactly DONE when you are finished" in _NATIVE_PROTOCOL_NOTE
    # the old instant-end sentence is gone
    assert "ends the session" not in _NATIVE_PROTOCOL_NOTE
    assert "Use run_python for anything exact (positions, counts)" in SESSION_SYSTEM_PROMPT


def test_system_prompt_write_early_framing():
    # the old "useful workflow" sentence is replaced by the write-early loop
    assert "A useful workflow" not in SESSION_SYSTEM_PROMPT
    assert "write transform.py early, even a rough guess" in SESSION_SYSTEM_PROMPT
    assert "not to replace that loop" in SESSION_SYSTEM_PROMPT
    # the answers (user 2026-10-09): the submit tool, the program file, two submissions for open choices
    # (2026-10-16 CLEAN: in the opening, the open-choice policy in the audit step)
    assert "deliver it as a program file (transform.py, defining transform(grid)) through the submit tool" \
        in SESSION_SYSTEM_PROMPT
    assert ("You have one submission: the first program the submit tool accepts is your answer, and it ends the "
            "session") in SESSION_SYSTEM_PROMPT
    assert "two submissions" not in SESSION_SYSTEM_PROMPT and "then the other" not in SESSION_SYSTEM_PROMPT
    assert "Submitting ends the session, so audit first" in SESSION_SYSTEM_PROMPT
    assert "choose the simpler, more likely reading" in SESSION_SYSTEM_PROMPT
    assert "filled from your other checked" not in SESSION_SYSTEM_PROMPT
    assert "the notes tool" in SESSION_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# (k) no-empty-hands guard on BOTH exits: the first session-ending toolless
# exit (a DONE reply OR -- toolless_ends=True, the 843554f3 rule -- the second
# consecutive toolless reply) with an EMPTY
# registry is redirected once (exact message below); the guard fires at most
# once ACROSS both paths, after which either exit ends regardless; with a
# non-empty registry both exits end immediately and the guard message never
# enters the trace.
# ---------------------------------------------------------------------------

_GUARD_TEXT = ("You haven't tested any program yet. Write your current best hypothesis "
               "to transform.py and test it with test_program before finishing.")


def _guard_messages(result):
    return [m for m in result.messages
            if m.get("role") == "user" and m.get("content") == _GUARD_TEXT]


def test_empty_done_guard_text_is_exact():
    assert _EMPTY_DONE_GUARD == _GUARD_TEXT


def test_empty_done_guard_redirect_then_recovery():
    # DONE-empty -> guard (exact text) -> write_file+test_program -> DONE ->
    # ends with registry size 1: the salvaged candidate feeds the attempts
    task = _task_transpose("synthetic_guard_recovery")
    mock = MockLLM([
        {"content": "DONE"},                       # empty registry -> guard, not the end
        {"tool_calls": [{"name": "write_file",
                         "arguments": {"path": "transform.py", "content": TRANSPOSE}},
                        {"name": "test_program", "arguments": {}}]},
        {"content": "DONE"},                       # registry non-empty -> ends
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    assert mock.calls == 3
    assert result.end_reason == "model_stopped"
    # the guard message, exact text, immediately after the first DONE reply
    assert result.messages[3] == {"role": "user", "content": _GUARD_TEXT}
    assert len(_guard_messages(result)) == 1
    assert _nudges(result) == []                   # the guard is NOT the toolless nudge
    assert [c.tier for c in result.registry] == ["auto", "test_program"]
    assert all(c.all_train_verified for c in result.registry)
    assert result.attempts[0][0] == TEST_ANSWER


def test_empty_done_guard_fires_once():
    # DONE-empty -> guard -> DONE -> ends; the guard never fires twice even
    # though the registry is still empty at the second DONE
    task = _task_transpose("synthetic_guard_once")
    mock = MockLLM([{"content": "DONE"}, {"content": "DONE"}])
    result = asyncio.run(run_session(task, mock, _cfg()))

    assert mock.calls == 2
    assert result.end_reason == "model_stopped"
    assert len(_guard_messages(result)) == 1
    # the second DONE ends the session with nothing appended after it
    assert result.messages[-1]["role"] == "assistant"
    assert result.registry == []
    assert result.attempts == [[None, None]]


def test_done_with_registry_ends_immediately_without_guard():
    # a DONE with a NON-empty registry ends at once -- even a 0/N-verified
    # candidate counts (it still beats the input-grid fallback at selection)
    task = _task_transpose("synthetic_done_registered")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=IDENTITY_FILE),
        _call("test_program"),          # fails 0/2 but REGISTERS a candidate
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    assert mock.calls == 3
    assert result.end_reason == "model_stopped"
    assert [c.tier for c in result.registry] == ["auto", "test_program"]
    assert not any(c.all_train_verified for c in result.registry)
    assert _guard_messages(result) == []           # no guard message in the trace
    # the 0/2 candidate still fills attempt 1 (identity of the test input)
    assert result.attempts[0][0] == [[9, 1], [2, 3]]
    assert result.attempts[0][1] is None


def test_empty_done_guard_reply_counts_toward_toolless_streak():
    # interplay decision, pinned: the guard-fired DONE is itself a toolless
    # reply and counts toward the consecutive-toolless streak (the guard
    # resets nothing) -- so after the guard, a toolless PROSE reply is the
    # second consecutive toolless reply and ends the session, without the
    # toolless nudge ever appearing
    task = _task_transpose("synthetic_guard_streak")
    mock = MockLLM([{"content": "DONE"}, {"content": "hmm, prose only"}])
    result = asyncio.run(run_session(task, mock, _cfg(toolless_ends=True)))

    assert mock.calls == 2
    assert result.end_reason == "model_stopped"
    assert len(_guard_messages(result)) == 1
    assert _nudges(result) == []


def test_toolless_streak_with_empty_registry_fires_guard_then_recovers():
    # prose -> nudge -> prose: with an EMPTY registry the second consecutive
    # toolless reply no longer ends the session -- the guard intercepts it
    # once, and the model can still register a candidate
    task = _task_transpose("synthetic_streak_guard")
    mock = MockLLM([
        {"content": "musing one"},                 # toolless -> nudge
        {"content": "musing two"},                 # would end; guard fires instead
        {"tool_calls": [{"name": "write_file",
                         "arguments": {"path": "transform.py", "content": TRANSPOSE}},
                        {"name": "test_program", "arguments": {}}]},
        {"content": "DONE"},                       # registry non-empty -> ends
    ])
    result = asyncio.run(run_session(task, mock, _cfg(toolless_ends=True)))

    assert mock.calls == 4
    assert result.end_reason == "model_stopped"
    assert len(_nudges(result)) == 1
    assert len(_guard_messages(result)) == 1
    # the guard message sits right after the second prose reply
    assert result.messages[5] == {"role": "user", "content": _GUARD_TEXT}
    assert [c.tier for c in result.registry] == ["auto", "test_program"]
    assert all(c.all_train_verified for c in result.registry)
    assert result.attempts[0][0] == TEST_ANSWER


def test_toolless_streak_guard_fires_once_then_next_toolless_ends():
    # after the streak-path guard, the NEXT toolless reply ends the session
    # (the guarded reply itself stays counted in the streak)
    task = _task_transpose("synthetic_streak_guard_once")
    mock = MockLLM([{"content": "musing one"},
                    {"content": "musing two"},      # guard fires here
                    {"content": "musing three"}])   # ends (guard already used)
    result = asyncio.run(run_session(task, mock, _cfg(toolless_ends=True)))

    assert mock.calls == 3
    assert result.end_reason == "model_stopped"
    assert len(_guard_messages(result)) == 1
    assert len(_nudges(result)) == 1
    assert result.messages[-1]["role"] == "assistant"
    assert result.registry == []


def test_guard_fires_at_most_once_across_both_paths():
    # streak-path guard consumed -> a later DONE with a still-empty registry
    # ends immediately: the DONE path finds the shared once-flag already used
    task = _task_transpose("synthetic_guard_cross_paths")
    mock = MockLLM([{"content": "musing one"},
                    {"content": "musing two"},      # streak-path guard
                    {"content": "DONE"}])           # ends, no second guard
    result = asyncio.run(run_session(task, mock, _cfg(toolless_ends=True)))

    assert mock.calls == 3
    assert result.end_reason == "model_stopped"
    assert len(_guard_messages(result)) == 1
    assert result.messages[-1]["role"] == "assistant"


# ---------------------------------------------------------------------------
# (j) think-strip: outgoing requests lose prior turns' <think> spans; the
# stored trace keeps the originals; strip_prior_thinking=False sends verbatim.
# ---------------------------------------------------------------------------

def test_strip_think_spans_unit():
    assert strip_think_spans("<think>a</think>plan") == "plan"
    assert strip_think_spans("pre<think>a</think>mid<think>b</think>post") == "premidpost"
    assert strip_think_spans("<think>\nmulti\nline\n</think>\nDONE") == "\nDONE"
    # unclosed span (truncated turn): strips from <think> to end of message
    assert strip_think_spans("head<think>never closed") == "head"
    assert strip_think_spans("<think>all of it") == ""
    assert strip_think_spans("no spans at all") == "no spans at all"
    # DANGLING close: Qwen3.8's template auto-opens the think block, so the
    # output carries only the close tag -- the reasoning prefix must strip
    # (96% of fair-arm turns had this shape and the old matcher missed all)
    assert strip_think_spans("reasoning here</think>visible part") == "visible part"
    assert strip_think_spans("r1</think>mid<think>r2</think>post") == "midpost"
    assert strip_think_spans("</think>") == ""
    assert strip_think_spans("only reasoning, cap cut mid-think") == \
        "only reasoning, cap cut mid-think"  # no tags at all: kept (visible)


def test_reasoning_is_normalized_and_resent():
    """Ingress moves ALL thinking shapes into the reasoning_content field
    (content = pure visible); the trace keeps both channels; the outgoing
    history resends the field (the server template re-renders it) -- no
    think tags travel in content."""
    task = _task_transpose("synthetic_think_resend")
    mock = MockLLM([
        _call("run_python", say="<think>let me reason</think>inspecting", code="print(1)"),
        _call("run_python", say="auto-opened reasoning</think>", code="print(2)"),
        {"content": "DONE"},   # empty registry -> guard, then a second DONE ends
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))

    trace_assist = [m for m in result.messages if m.get("role") == "assistant"]
    assert trace_assist[0]["content"] == "inspecting"
    assert trace_assist[0]["reasoning_content"] == "let me reason"
    assert trace_assist[1]["content"] == ""          # dangling-close: all reasoning
    assert trace_assist[1]["reasoning_content"] == "auto-opened reasoning"

    sent_third = [m for m in mock.prompts[2] if m.get("role") == "assistant"]
    assert [m["content"] for m in sent_third] == ["inspecting", ""]
    assert [m["reasoning_content"] for m in sent_third] == ["let me reason",
                                                             "auto-opened reasoning"]
    assert sent_third[0]["tool_calls"][0]["function"]["name"] == "run_python"
    for msgs in mock.prompts:
        for m in msgs:
            assert "<think>" not in (m.get("content") or "")


def test_poisoned_history_tool_call_sanitized_in_outgoing():
    """fair5 8f3a5a89: completion-cap truncation mid-tool-call left invalid
    JSON arguments in history; the server 400'd on every later request
    re-parsing it. Contract: the malformed call is answered + counted, the
    TRACE keeps the broken arguments verbatim, and every outgoing request
    replaces them with '{}' so the session survives."""
    task = _task_transpose("synthetic_truncated_call")
    mock = MockLLM([
        {"tool_calls": [{"name": "run_python", "arguments": '{"code": "print(1)'}]},
        _call("run_python", code="print(2)"),
        {"content": "DONE"},   # empty registry -> guard, then a second DONE ends
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert result.n_malformed_calls == 1
    trace_assist = [m for m in result.messages if m.get("role") == "assistant"]
    assert trace_assist[0]["tool_calls"][0]["function"]["arguments"] == '{"code": "print(1)'
    for msgs in mock.prompts[1:]:
        for m in msgs:
            if m.get("role") == "assistant":
                for tc in (m.get("tool_calls") or []):
                    json.loads(tc["function"]["arguments"])  # never raises
    sent = [m for m in mock.prompts[1] if m.get("role") == "assistant"]
    assert sent[0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_chat_tools_reasoning_content_passthrough():
    llm = OpenAICompat(base_url="http://localhost:1/v1", model="test-model")

    class _Msg:
        content = "visible"
        reasoning_content = "hidden chain"
        tool_calls = None

    async def _fake_create(**kwargs):
        return _FakeToolResponse(_Msg())

    llm._client.chat.completions.create = _fake_create
    message, _, _ = asyncio.run(llm.chat_tools([{"role": "user", "content": "hi"}], 50))
    assert message["reasoning_content"] == "hidden chain"
    assert message["content"] == "visible"


# ---------------------------------------------------------------------------
# (l) history eviction: outgoing requests stub tool results older than the
# most recent keep_recent_results; the stored trace keeps every original;
# assistant/user messages are never elided.
# ---------------------------------------------------------------------------

def _turn(i, reasoning=True):
    a = {"role": "assistant", "content": f"a{i}",
         "tool_calls": [{"id": f"c{i}", "type": "function",
                         "function": {"name": "run_python", "arguments": "{}"}}]}
    if reasoning:
        a["reasoning_content"] = f"r{i}"
    return [a, {"role": "tool", "tool_call_id": f"c{i}", "content": f"t{i}"}]


def test_trim_history_unit():
    note = {"role": "user", "content": "NOTE"}
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(6):
        msgs += _turn(i)
        if i == 4:
            msgs.append({"role": "user", "content": "a nudge"})   # part of turn 4
    per = [estimate_prompt_tokens([m]) for m in msgs]
    # room for the newest five messages = turns 4 (with its nudge) and 5; the system prompt
    # and the task message stay as they were (the cached prefix), the note follows them
    out = _trim_history(msgs, (sum(per[-5:]) + 1) / 0.6, 1.0, note)
    assert out[0] is msgs[0] and out[1] is msgs[1] and out[2] is note
    assert [m["content"] for m in out[3:]] == ["a4", "t4", "a nudge", "a5", "t5"]
    # whole turns only: nothing inside a kept turn changes (its reasoning included)
    assert out[3] is msgs[-5] and out[3]["reasoning_content"] == "r4"
    # room for four: the window would start on t4 -> it moves on to the next model turn
    out = _trim_history(msgs, (sum(per[-4:]) + 1) / 0.6, 1.0, note)
    assert [m["content"] for m in out[3:]] == ["a5", "t5"]
    # keep_frac (SessionConfig.trim_keep): the same room at a smaller fraction of a larger limit
    out = _trim_history(msgs, (sum(per[-5:]) + 1) / 0.2, 1.0, note, 0.2)
    assert [m["content"] for m in out[3:]] == ["a4", "t4", "a nudge", "a5", "t5"]
    # ... and less of the same limit keeps fewer turns
    assert [m["content"] for m in _trim_history(msgs, (sum(per[-5:]) + 1) / 0.6, 1.0, note, 0.3)[3:]] \
        == ["a5", "t5"]
    # fixed (SessionConfig.trim_fixed): what the trim puts back besides the turns counts against the same room
    lim = (sum(per[-5:]) + 1) / 0.6
    assert [m["content"] for m in _trim_history(msgs, lim, 1.0, note, 0.6, 0.0)[3:]] == ["a4", "t4", "a nudge", "a5", "t5"]
    assert [m["content"] for m in _trim_history(msgs, lim, 1.0, note, 0.6, sum(per[-5:-2]))[3:]] == ["a5", "t5"]
    # limit 0: the last model turn alone
    assert [m["content"] for m in _trim_history(msgs, 0, 1.0, note)[3:]] == ["a5", "t5"]
    # a second trim drops the first one's note (it sits before the first kept model turn)
    again = _trim_history(out + _turn(6), 0, 1.0, {"role": "user", "content": "NOTE 2"})
    assert [m["content"] for m in again[1:]] == ["task", "NOTE 2", "a6", "t6"]


def test_with_images_puts_each_picture_at_its_slot():
    """Tool results with pictures (2026-10-20): text and image parts, each picture where the tool put its slot;
    a picture without a slot goes at the end; no picture: plain text, no marker left."""
    from arc.agent.session import _IMAGE_SLOT, _with_images
    a, b = ("a", "data:image/png;base64,AA"), ("b", "data:image/png;base64,BB")
    assert _with_images("plain", []) == "plain"
    assert _with_images("x:" + _IMAGE_SLOT, []) == "x:"
    parts = _with_images("one:" + _IMAGE_SLOT + "\nmid\ntwo:" + _IMAGE_SLOT + "\nend", [a, b])
    assert [p.get("text") or p["image_url"]["url"][-2:] for p in parts] == ["one:", "AA", "\nmid\ntwo:", "BB", "\nend"]
    parts = _with_images("cut by a cap", [a])
    assert parts == [{"type": "text", "text": "cut by a cap"}, {"type": "image_url", "image_url": {"url": a[1]}}]


def test_cap_images_unit():
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    msgs += [{"role": "user", "content": [{"type": "text", "text": f"viewed: {i}"}, img]}
             for i in range(MAX_IMAGES + 6)]
    out = _cap_images(msgs)
    n = sum(1 for m in out for p in (m["content"] if isinstance(m["content"], list) else [])
            if p.get("type") == "image_url")
    assert n <= MAX_IMAGES - 16
    assert out[2]["content"] == "viewed: 0 [older image dropped]"   # oldest first, text kept
    assert out[-1] is msgs[-1]                                       # newest untouched
    at_cap = msgs[:MAX_IMAGES + 2]                                   # exactly MAX_IMAGES images
    assert _cap_images(at_cap) is at_cap


def test_history_is_append_only_under_the_limit():
    """Under the context limit each outgoing request EXTENDS the last one
    instead of rewriting it. This is load-bearing for throughput, not
    cosmetics: a sliding stub window diverges the prompt prefix every turn and
    forces a full re-prefill (simulated 80.3% of a ~36k prompt; Kaggle measured
    a 4.9% prefix-cache hit rate and ~95 tok/s against a 389 tok/s bench)."""
    task = _task_transpose("synthetic_append_only")
    # (4 python calls -> 5 prompts, 4 extensions checked; each call is a fresh process, ~1 s on
    # Windows spawn, so 16 made this the suite's slowest test for no extra coverage)
    script = [_call("run_python", say=f"probe {i}", code=f"print(100 + {i})")
              for i in range(4)]
    script += [{"content": "DONE"}, {"content": "DONE"}]
    mock = MockLLM(script)
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=25)))

    assert result.n_run_python == 4
    assert result.trims == []
    for a, b in zip(mock.prompts, mock.prompts[1:]):
        assert len(b) > len(a)
        assert b[:len(a)] == a, "outgoing prompt was rewritten, not extended"


class _NoPromptCount(MockLLM):
    """MockLLM reporting no prompt-token count, so the session's size estimate
    stays uncalibrated (scale 1.0) and trim thresholds are deterministic."""

    async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None):
        message, usage, finish = await super().chat_tools(messages, max_tokens, tools=tools,
                                                          budget=budget)
        return message, dict(usage, prompt_tokens=0), finish


def test_system_prompt_states_each_fact_once():
    """2026-10-16 CLEAN: the prompt's sections in order, the notes line (as you go, asked before the trim) once,
    the facts the old prompt repeated stated once; the retired variants' texts are gone."""
    task = _task_transpose("synthetic_notes_prompt")
    args = (task.task_id, [(p.input, p.output) for p in task.train], [p.input for p in task.test])
    system = build_intro(*args)[0]["content"]
    heads = ["# What you are given", "# The rule", "# Method", "# Session", "# gridlib"]
    assert [system.index(h) for h in heads] == sorted(system.index(h) for h in heads)
    for gone in ("# Tips", "# Examples", "# Answers", "# Your workspace", "EVERY turn", "without warning",
                 "UNDERSTAND"):
        assert gone not in system
    for once in ("Write each finding into your notes (the notes tool) as you learn it",
                 "you are asked to bring your notes up to date", "never count digits",
                 "is a new process", "You have one submission", "is rejected", "One rule explains every"):
        assert system.count(once) == 1, once
    assert system.count("preloaded") == 0 and system.count("Already defined in every run_python call") == 1


def test_drop_notes_turn_only_drops_a_notes_only_answer():
    """_drop_notes_turn: the request + a turn of notes calls alone go; a turn that also ran another tool,
    a toolless reply, or no request at all leave the messages as they are (the same list)."""
    from arc.agent.session import _TRIM_NOTES_REQUEST, _drop_notes_turn

    def model(*names):
        return {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": "{}"}}
            for i, n in enumerate(names)]}

    head = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
            model("run_python"), {"role": "tool", "tool_call_id": "c0", "content": "out"}]
    ask = {"role": "user", "content": _TRIM_NOTES_REQUEST}
    notes_only = head + [ask, model("notes"), {"role": "tool", "tool_call_id": "c0", "content": "ok"}]
    assert _drop_notes_turn(notes_only) == head
    two_notes = head + [ask, model("notes", "notes"), {"role": "tool", "tool_call_id": "c0", "content": "ok"},
                        {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    assert _drop_notes_turn(two_notes) == head
    for kept in (head + [ask, model("notes", "run_python"), {"role": "tool", "tool_call_id": "c0", "content": "ok"},
                         {"role": "tool", "tool_call_id": "c1", "content": "out"}],
                 head + [ask, {"role": "assistant", "content": "thinking out loud"}],
                 head):
        assert _drop_notes_turn(kept) is kept
    # entirely (drop_notes_turn_all): the request and its answer go whatever the turn called; no request or no
    # answer yet: nothing goes
    mixed = head + [ask, model("notes", "run_python"), {"role": "tool", "tool_call_id": "c0", "content": "ok"},
                    {"role": "tool", "tool_call_id": "c1", "content": "out"}]
    assert _drop_notes_turn(mixed, entirely=True) == head
    assert _drop_notes_turn(head + [ask, {"role": "assistant", "content": "x"}], entirely=True) == head
    for kept in (head, head + [ask]):
        assert _drop_notes_turn(kept, entirely=True) is kept


def test_notes_requested_before_a_trim_then_shown_after_it():
    """Before older messages go, the harness asks the model to record its state with the notes tool (an
    ordinary turn: its tools, its usual thinking); the trim comes after that turn and the note after it
    shows the notes. trim_notes=False: no request. LEGACY = the a5377572 behaviour (the defaults until
    2026-10-13); the defaults now: the notes-only request, and the trim note without a duplicate of the notes."""
    from arc.agent.session import _TRIM_NOTES_REQUEST, _TRIM_NOTES_REQUESTS
    V12 = dict(notes_turn_all_tools=False, summary_last=False)   # (the 843554f3 defaults)
    LEGACY = dict(notes_turn_only=False, trim_note_notes=True, **V12)
    task = _task_transpose("synthetic_trim_notes")
    base = estimate_prompt_tokens(build_intro(task.task_id, [(p.input, p.output) for p in task.train],
                                              [p.input for p in task.test]))
    limit = base + 8000
    fat = []
    for i in range(8):
        e = _call("run_python", say=f"probe {i}", code=f"print('{i % 10}' * 2000)")
        e["reasoning_content"] = f"thinking {i} " + "r" * 2000
        fat.append(e)

    class _NotesWhenAsked(_NoPromptCount):
        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            if messages[-1].get("content") in _TRIM_NOTES_REQUESTS:   # answer the request with a notes call
                self.asked = getattr(self, "asked", 0) + 1
                self.prompts.append(list(messages))
                return ({"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"n{self.asked}", "type": "function", "function": {
                        "name": "notes", "arguments": json.dumps({"text": "STATE: the rule is a transpose"})}}]},
                        {"prompt_tokens": 0, "completion_tokens": 10}, "stop")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    script = ([_call("write_file", path="transform.py", content=IDENTITY_FILE), _call("test_program")] + fat
              + [_call("write_file", path="transform.py", content=TRANSPOSE), _call("submit"),
                 {"content": "DONE"}])
    mock = _NotesWhenAsked(script)
    result = asyncio.run(run_session(task, mock, _cfg(context_tokens=limit, max_turns=40, **LEGACY)))
    assert result.n_trim_requests >= 1 and result.n_trim_notes == result.n_trim_requests
    kinds = [t["kind"] for t in result.trims]
    assert kinds.index("notes_request") < kinds.index("trim")              # asked first, trimmed after
    first = next(t for t in result.trims if t["kind"] == "trim")
    note = mock.prompts[first["call"] + mock.asked][2]["content"]
    assert note.startswith(_TRIM_NOTE) and "STATE: the rule is a transpose" in note
    # by default the notes turn stays after the trim (its reasoning comes back with it; dropping it scored
    # 90 vs 97/120 at 64k): the post-trim prompt still holds the notes call
    j = next(i for i, p in enumerate(mock.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST)
    after = mock.prompts[j + 1]
    assert after[2]["content"].startswith(_TRIM_NOTE) and "STATE: the rule is a transpose" in after[2]["content"]
    assert [tc for m in after for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "notes"]
    assert "notes_turn" not in kinds
    assert result.solved_by_submit
    # drop_notes_turn=True: the request and the notes-only turn that answered it are gone
    mock_d = _NotesWhenAsked(script)
    dropped = asyncio.run(run_session(task, mock_d, _cfg(context_tokens=limit, max_turns=40, drop_notes_turn=True,
                                                         **LEGACY)))
    jd = next(i for i, p in enumerate(mock_d.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST)
    after_d = mock_d.prompts[jd + 1]
    assert "STATE: the rule is a transpose" in after_d[2]["content"]
    assert all(m.get("content") != _TRIM_NOTES_REQUEST for m in after_d)
    assert not [tc for m in after_d for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "notes"]
    kinds_d = [t["kind"] for t in dropped.trims]
    assert "notes_turn" in kinds_d and kinds_d.index("notes_turn") < kinds_d.index("trim")
    # drop_notes_turn_all=True: the same, whatever the turn called
    mock_a = _NotesWhenAsked(script)
    dropped_a = asyncio.run(run_session(task, mock_a, _cfg(context_tokens=limit, max_turns=40,
                                                           drop_notes_turn_all=True, **LEGACY)))
    ja = next(i for i, p in enumerate(mock_a.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST)
    after_a = mock_a.prompts[ja + 1]
    assert "STATE: the rule is a transpose" in after_a[2]["content"]
    assert all(m.get("content") != _TRIM_NOTES_REQUEST for m in after_a)
    assert not [tc for m in after_a for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "notes"]
    assert "notes_turn" in [t["kind"] for t in dropped_a.trims] and dropped_a.solved_by_submit
    # THE 843554f3 DEFAULTS (trim_note_notes=False, notes_turn_only=True): the notes-only request; the kept notes turn
    # wrote exactly notes.md, so the trim note names only the files (no second copy of the notes)
    from arc.agent.session import _TRIM_NOTES_REQUEST_ONLY
    mock_n = _NotesWhenAsked(script)
    res_n = asyncio.run(run_session(task, mock_n, _cfg(context_tokens=limit, max_turns=40, **V12)))
    assert all(p[-1].get("content") != _TRIM_NOTES_REQUEST for p in mock_n.prompts)
    jn = next(i for i, p in enumerate(mock_n.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST_ONLY)
    after_n = mock_n.prompts[jn + 1]
    assert after_n[2]["content"].startswith(_TRIM_NOTE) and "STATE: the rule is a transpose" not in after_n[2]["content"]
    assert "transform.py" in after_n[2]["content"]
    assert [tc for m in after_n for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "notes"]
    assert next(t for t in res_n.trims if t["kind"] == "trim")["notes_in_note"] is False and res_n.solved_by_submit
    # ... but an append (add=) does not hold the whole notes: the trim note keeps them (the fallback)

    class _AppendWhenAsked(_NoPromptCount):
        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            if messages[-1].get("content") in _TRIM_NOTES_REQUESTS:
                self.asked = getattr(self, "asked", 0) + 1
                self.prompts.append(list(messages))
                return ({"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"n{self.asked}", "type": "function", "function": {
                        "name": "notes", "arguments": json.dumps({"add": "STATE: the rule is a transpose"})}}]},
                        {"prompt_tokens": 0, "completion_tokens": 10}, "stop")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    mock_p = _AppendWhenAsked(script)
    res_p = asyncio.run(run_session(task, mock_p, _cfg(context_tokens=limit, max_turns=40, **V12)))
    jp = next(i for i, p in enumerate(mock_p.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST_ONLY)
    assert "STATE: the rule is a transpose" in mock_p.prompts[jp + 1][2]["content"]
    assert next(t for t in res_p.trims if t["kind"] == "trim")["notes_in_note"] is True
    # notes_turn_only=True: the reworded request (compaction next, only the notes tool); a run_python call in that
    # turn is answered "not run" and never executed, the notes call runs
    from arc.agent.session import _NOTES_ONLY_REFUSED

    class _NotesAndRunWhenAsked(_NoPromptCount):
        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            self.tool_names = [t["function"]["name"] for t in tools or []]
            if messages[-1].get("content") == _TRIM_NOTES_REQUEST_ONLY:
                self.asked = getattr(self, "asked", 0) + 1
                self.prompts.append(list(messages))
                return ({"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"r{self.asked}", "type": "function", "function": {
                        "name": "run_python", "arguments": json.dumps({"code": "print('RAN_IN_NOTES_TURN')"})}},
                    {"id": f"n{self.asked}", "type": "function", "function": {
                        "name": "notes", "arguments": json.dumps({"text": "STATE: the rule is a transpose"})}}]},
                        {"prompt_tokens": 0, "completion_tokens": 10}, "stop")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    mock_o = _NotesAndRunWhenAsked(script)
    only = asyncio.run(run_session(task, mock_o, _cfg(context_tokens=limit, max_turns=40, notes_turn_only=True,
                                                      trim_note_notes=True, **V12)))
    jo = next(i for i, p in enumerate(mock_o.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST_ONLY)
    assert "notes" in mock_o.tool_names and "run_python" in mock_o.tool_names     # the tool list is unchanged
    assert all(p[-1].get("content") != _TRIM_NOTES_REQUEST for p in mock_o.prompts)
    after_o = mock_o.prompts[jo + 1]
    assert "STATE: the rule is a transpose" in after_o[2]["content"]               # the notes call ran
    assert not any("RAN_IN_NOTES_TURN" in str(m.get("content")) for p in mock_o.prompts for m in p
                   if m.get("role") == "tool")
    refused = [e for e in only.tool_events if e.outcome == "notes_only_refused"]
    assert refused and refused[0].tool == "run_python" and only.n_trim_notes >= 1 and only.solved_by_submit
    assert _NOTES_ONLY_REFUSED.startswith("not run")
    # (trim_notes / notes_tool off retired 2026-10-16: the request before a trim and the notes tool are always on)
    # run 6 (12 sessions ended context_full on the notes turn at 98,304): the default window holds the
    # context limit + a turn that crossed it at the reply cap + its tool output (max 4.9k in runs 5+6)
    # + the notes turn with room for nearly a whole reply
    d = SessionConfig()
    crossed = d.context_tokens + d.max_completion_tokens + 5_000
    notes_room = int(0.95 * d.max_model_len - crossed) - 1024
    assert notes_room >= 0.85 * d.max_completion_tokens and d.max_model_len % 4096 == 0


def _summary_at(p):
    """Where the state summaries are in a prompt: user messages that start with the notes or the files (no header)."""
    return [i for i, m in enumerate(p) if m.get("role") == "user" and isinstance(m.get("content"), str)
            and m["content"].startswith(("Your notes (notes.md):", "Your files:"))]


def test_notes_turn_runs_every_tool_and_the_summary_comes_last():
    """notes_turn_all_tools (off by default since 2026-10-20) + summary_last (the default): the request says the notes are a MUST and
    every call of that turn runs; after the trim: system, task, one fixed line, the kept turns, then where the model
    stands (files, the latest check of each file, accepted answers; the notes only when no kept turn wrote exactly
    them). A later trim drops the earlier summary."""
    from arc.agent.session import (_TRIM_LINE, _TRIM_NOTES_REQUEST_MUST, _TRIM_NOTES_REQUESTS,
                                   _drop_notes_turn)
    assert _TRIM_NOTES_REQUEST_MUST in _TRIM_NOTES_REQUESTS
    assert "You MUST record your notes now; anything else you call this turn also runs." in _TRIM_NOTES_REQUEST_MUST
    task = _task_transpose("synthetic_summary_last")
    base = estimate_prompt_tokens(build_intro(task.task_id, [(p.input, p.output) for p in task.train],
                                              [p.input for p in task.test]))
    limit = base + 8000
    fat = []
    for i in range(14):
        e = _call("run_python", say=f"probe {i}", code=f"print('{i % 10}' * 2000)")
        e["reasoning_content"] = f"thinking {i} " + "r" * 2000
        fat.append(e)
    # transform.py checked (0/2) then rewritten; alt.py checked (2/2); transform.py (a distinct transpose) submitted
    # at the end -- single submit: an accepted submit ends the session, so the trims come before it
    script = ([_call("write_file", path="transform.py", content=IDENTITY_FILE), _call("test_program"),
               _call("write_file", path="alt.py", content=TRANSPOSE), _call("test_program", path="alt.py"),
               _call("write_file", path="transform.py", content=TRANSPOSE_B)] + fat
              + [_call("submit")])

    class _NotesAndRunWhenAsked(_NoPromptCount):
        notes_args = {"text": "STATE: the rule is a transpose"}

        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            if messages[-1].get("content") == _TRIM_NOTES_REQUEST_MUST:
                self.asked = getattr(self, "asked", 0) + 1
                self.prompts.append(list(messages))
                return ({"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"r{self.asked}", "type": "function", "function": {
                        "name": "run_python", "arguments": json.dumps({"code": "print('RAN_IN_NOTES_TURN')"})}},
                    {"id": f"n{self.asked}", "type": "function", "function": {
                        "name": "notes", "arguments": json.dumps(self.notes_args)}}]},
                        {"prompt_tokens": 0, "completion_tokens": 10}, "stop")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    def summaries(p):
        return [p[i]["content"] for i in _summary_at(p)]

    mock = _NotesAndRunWhenAsked(script)
    res = asyncio.run(run_session(task, mock, _cfg(context_tokens=limit, max_turns=60, notes_turn_all_tools=True)))
    assert res.solved_by_submit and res.n_trim_requests >= 2 and res.n_trim_notes == res.n_trim_requests
    assert not [e for e in res.tool_events if e.outcome == "notes_only_refused"]
    assert any("RAN_IN_NOTES_TURN" in str(m.get("content")) for m in res.messages if m.get("role") == "tool")
    j = next(i for i, p in enumerate(mock.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST_MUST)
    after = mock.prompts[j + 1]
    assert after[0] == res.messages[0] and after[1] == res.messages[1]
    assert after[2] == {"role": "user", "content": _TRIM_LINE} and after[3]["role"] == "assistant"
    assert summaries(after) == [after[-1]["content"]]
    s = after[-1]["content"]
    assert s.startswith("Your files:")                       # (no header: the notes or the files first)
    assert "- alt.py: def transform(grid)" in s and "- transform.py: def transform(grid)" in s
    assert ("Programs checked (the latest check of each file):\n- transform.py: 0/2 training pairs reproduced "
            "(example 1: 2/4 cells wrong; example 2: 2/4 cells wrong) -- the file has changed since\n"
            "- alt.py: 2/2 training pairs reproduced") in s
    assert s.endswith("Accepted answer: none yet.")
    # the kept notes turn wrote exactly notes.md: no second copy in the summary
    assert "Your notes" not in s and "STATE: the rule is a transpose" not in s
    assert [tc for m in after for tc in (m.get("tool_calls") or []) if tc["function"]["name"] == "notes"]
    first = next(t for t in res.trims if t["kind"] == "trim")
    assert first["notes_in_note"] is False
    # later trims: one summary at a time
    assert all(len(summaries(p)) <= 1 for p in mock.prompts)
    for p in mock.prompts:
        for m in p:
            if m["role"] == "user" and isinstance(m["content"], str):
                _assert_clean(m["content"], "summary-last prompt")
    for text in (_TRIM_NOTES_REQUEST_MUST, _TRIM_LINE, s):
        _assert_clean(text, "summary-last text")
    # the request and its answer still go with drop_notes_turn_all
    ask = mock.prompts[j]
    assert _drop_notes_turn(ask + [{"role": "assistant", "content": "x"}], entirely=True) == ask[:-1]

    # an append (add=) does not hold the whole notes: the summary shows them (the fallback)
    class _AppendWhenAsked(_NotesAndRunWhenAsked):
        notes_args = {"add": "STATE: the rule is a transpose"}

    mock_p = _AppendWhenAsked(script)
    res_p = asyncio.run(run_session(task, mock_p, _cfg(context_tokens=limit, max_turns=60, notes_turn_all_tools=True)))
    jp = next(i for i, p in enumerate(mock_p.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST_MUST)
    s_p = mock_p.prompts[jp + 1][-1]["content"]
    assert s_p.startswith("Your notes (notes.md):") and "STATE: the rule is a transpose" in s_p
    assert s_p.index("Your notes") < s_p.index("Your files:") < s_p.index("Programs checked")
    assert next(t for t in res_p.trims if t["kind"] == "trim")["notes_in_note"] is True and res_p.solved_by_submit

    # (notes_tool=False retired in the clean harness: the notes tool is always on)



def test_default_notes_turn_is_notes_only_with_the_summary_last():
    """THE DEFAULTS since 2026-10-20: v12's notes-only turn (_TRIM_NOTES_REQUEST_ONLY; another call of that turn is
    answered "not run") with v17's layout after the trim (the fixed line, the kept turns, the state summary last)."""
    from arc.agent.session import _NOTES_ONLY_REFUSED, _TRIM_LINE, _TRIM_NOTES_REQUEST_ONLY
    d = SessionConfig()
    assert d.notes_turn_only and not d.notes_turn_all_tools and d.summary_last
    task = _task_transpose("synthetic_default_notes_only")
    base = estimate_prompt_tokens(build_intro(task.task_id, [(p.input, p.output) for p in task.train],
                                              [p.input for p in task.test]))
    fat = []
    for i in range(10):
        e = _call("run_python", say=f"probe {i}", code=f"print('{i % 10}' * 2000)")
        e["reasoning_content"] = f"thinking {i} " + "r" * 2000
        fat.append(e)
    script = ([_call("write_file", path="transform.py", content=IDENTITY_FILE), _call("test_program")] + fat
              + [_call("write_file", path="transform.py", content=TRANSPOSE), _call("submit"), {"content": "DONE"}])

    class _NotesAndRunWhenAsked(_NoPromptCount):
        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            if messages[-1].get("content") == _TRIM_NOTES_REQUEST_ONLY:
                self.asked = getattr(self, "asked", 0) + 1
                self.prompts.append(list(messages))
                return ({"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"r{self.asked}", "type": "function", "function": {
                        "name": "run_python", "arguments": json.dumps({"code": "print('RAN_IN_NOTES_TURN')"})}},
                    {"id": f"n{self.asked}", "type": "function", "function": {
                        "name": "notes", "arguments": json.dumps({"text": "STATE: the rule is a transpose"})}}]},
                        {"prompt_tokens": 0, "completion_tokens": 10}, "stop")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    mock = _NotesAndRunWhenAsked(script)
    res = asyncio.run(run_session(task, mock, _cfg(context_tokens=base + 8000, max_turns=60)))
    assert res.solved_by_submit and res.n_trim_requests >= 1 and res.n_trim_notes == res.n_trim_requests
    refused = [e for e in res.tool_events if e.outcome == "notes_only_refused"]
    assert refused and all(e.tool == "run_python" for e in refused)
    assert not any("RAN_IN_NOTES_TURN" in str(m.get("content")) for m in res.messages if m.get("role") == "tool")
    assert any(m.get("content") == _NOTES_ONLY_REFUSED for m in res.messages if m.get("role") == "tool")
    j = next(i for i, p in enumerate(mock.prompts) if p[-1].get("content") == _TRIM_NOTES_REQUEST_ONLY)
    after = mock.prompts[j + 1]
    assert after[2] == {"role": "user", "content": _TRIM_LINE} and _summary_at(after) == [len(after) - 1]
    assert after[-1]["content"].startswith("Your files:")    # the kept notes turn wrote exactly them


def test_a_trim_that_keeps_the_last_notes_turn_asks_nothing_and_adds_no_summary():
    """NOTES KEPT (user 2026-10-31, arcagi3 d5cd09f): over the limit, the notes request comes only when the trim would
    drop the last notes turn; a trim that keeps it drops the older turns alone -- no request, no new summary: the one
    made at the trim after that notes turn stays right after it. Both trims put arcagi3's one line first (_TRIM_LINE)."""
    from arc.agent.session import _TRIM_LINE, _TRIM_NOTES_REQUESTS
    assert _TRIM_LINE == "[Harness note, not from a user: earlier turns were removed to save context.]"
    _assert_clean(_TRIM_LINE, "trim line")
    task = _task_transpose("synthetic_notes_kept")
    base = estimate_prompt_tokens(build_intro(task.task_id, [(p.input, p.output) for p in task.train],
                                              [p.input for p in task.test]))
    fat = []
    for i in range(16):
        e = _call("run_python", say=f"probe {i}", code=f"print('{i % 10}' * 2000)")
        e["reasoning_content"] = f"thinking {i} " + "r" * 2000
        fat.append(e)
    script = ([_call("write_file", path="transform.py", content=IDENTITY_FILE), _call("test_program")] + fat
              + [_call("write_file", path="transform.py", content=TRANSPOSE), _call("submit")])

    class _NotesWhenAsked(_NoPromptCount):
        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            if messages[-1].get("content") in _TRIM_NOTES_REQUESTS:
                self.asked = getattr(self, "asked", 0) + 1
                self.prompts.append(list(messages))
                return ({"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"n{self.asked}", "type": "function", "function": {
                        "name": "notes", "arguments": json.dumps({"text": f"STATE {self.asked}"})}}]},
                        {"prompt_tokens": 0, "completion_tokens": 10}, "stop")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    mock = _NotesWhenAsked(script)
    res = asyncio.run(run_session(task, mock, _cfg(context_tokens=base + 8000, max_turns=80)))
    assert res.solved_by_submit
    # a request and its trim, then trims that keep its notes turn, then the next request once a trim would drop it
    seq = ["kept" if t.get("notes_turn_kept") else t["kind"] for t in res.trims if t["kind"] != "images"]
    assert seq[0] == "notes_request" and "kept" in seq and set(seq) == {"notes_request", "trim", "kept"}
    assert all(seq[i - 1] == "notes_request" for i, s in enumerate(seq) if s == "trim")
    assert res.n_trim_requests == seq.count("trim") == mock.asked >= 2
    asked = 0
    for t in res.trims:
        if t["kind"] == "notes_request":
            asked += 1
        if t["kind"] != "trim":
            continue
        p = mock.prompts[t["call"]]   # (the first call after the trim)
        at = _summary_at(p)
        assert p[2] == {"role": "user", "content": _TRIM_LINE} and p[3]["role"] == "assistant" and len(at) == 1
        i = at[0]
        # the last request's summary, right after its notes turn (the reply, its result): the last message right
        # after the request's trim, followed by the newer turns after a kept one
        assert (i == len(p) - 1) is not t["notes_turn_kept"]
        assert p[i - 1]["role"] == "tool" and p[i - 2]["role"] == "assistant"
        call = p[i - 2]["tool_calls"][0]["function"]
        assert call["name"] == "notes" and json.loads(call["arguments"])["text"] == f"STATE {asked}"


def test_trim_history_min_turns_keeps_the_last_model_turns():
    """min_turns: the last N model turns stay whatever their size (the trim after a cut reply's notes turn)."""
    big = "x" * 40000
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a1"}, {"role": "tool", "tool_call_id": "c", "content": "r1"},
            {"role": "assistant", "content": None, "reasoning_content": big},          # the cut reply
            {"role": "user", "content": "notes request"},
            {"role": "assistant", "content": "notes turn"}, {"role": "tool", "tool_call_id": "n", "content": "ok"}]
    note = {"role": "user", "content": "LINE"}
    plain = _trim_history(msgs, 4000, 1.0, note, 0.6)
    assert all(m.get("reasoning_content") != big for m in plain)          # too big for 0.6 x 4000
    kept = _trim_history(msgs, 4000, 1.0, note, 0.6, min_turns=2)
    assert kept[:3] == [msgs[0], msgs[1], note] and kept[3:] == msgs[4:]   # the cut reply and the notes turn
    assert _trim_history(msgs, 10 ** 6, 1.0, note, 0.6, min_turns=2)[3:] == msgs[2:]   # no effect when all fit


def test_cut_reply_over_the_limit_gets_one_message_and_stays():
    """ONE MESSAGE (user 2026-10-20): a reply cut at its token limit that pushes the context over the limit gets the
    CUT notes request alone (no _CUT_NUDGE before it); the trim after the notes turn keeps the cut reply. An uncut
    toolless reply over the limit gets the plain request alone (no "No tool call found" nudge)."""
    from arc.agent.session import (_CUT_NUDGE, _TRIM_LINE, _TRIM_NOTES_REQUEST_ONLY,
                                   _TRIM_NOTES_REQUEST_ONLY_CUT, _TRIM_NOTES_REQUESTS)
    assert _TRIM_NOTES_REQUEST_ONLY_CUT in _TRIM_NOTES_REQUESTS
    for text in (_TRIM_NOTES_REQUEST_ONLY, _TRIM_NOTES_REQUEST_ONLY_CUT):
        assert "your latest turns stay, with their reasoning" in text
        _assert_clean(text, "notes request")
    assert _TRIM_NOTES_REQUEST_ONLY_CUT.startswith("[Harness note, not from a user] Your reply was cut off before its "
                                                    "tool call because it was too long")
    task = _task_transpose("synthetic_cut_over_limit")
    base = estimate_prompt_tokens(build_intro(task.task_id, [(p.input, p.output) for p in task.train],
                                              [p.input for p in task.test]))
    limit = base + 8000

    class _NotesWhenAsked(_NoPromptCount):
        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            if messages[-1].get("content") in _TRIM_NOTES_REQUESTS:
                self.asked = getattr(self, "asked", 0) + 1
                self.prompts.append(list(messages))
                return ({"role": "assistant", "content": None, "tool_calls": [{
                    "id": f"n{self.asked}", "type": "function", "function": {
                        "name": "notes", "arguments": json.dumps({"text": "STATE: the rule is a transpose"})}}]},
                        {"prompt_tokens": 0, "completion_tokens": 10}, "stop")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    for finish, request in (("length", _TRIM_NOTES_REQUEST_ONLY_CUT), ("stop", _TRIM_NOTES_REQUEST_ONLY)):
        script = [_call("write_file", path="transform.py", content=IDENTITY_FILE), _call("test_program"),
                  {"content": "", "finish_reason": finish, "reasoning_content": "CUTMARK " + "r" * 40000},
                  _call("write_file", path="transform.py", content=TRANSPOSE), _call("submit"), {"content": "DONE"}]
        mock = _NotesWhenAsked(script)
        res = asyncio.run(run_session(task, mock, _cfg(context_tokens=limit, max_turns=30)))
        # (this test's cut reply is bigger than its whole limit, so a second, plain notes round can follow the first;
        # real cut replies are <= the 32k reply cap against a 64k limit)
        assert res.solved_by_submit and res.n_trim_requests >= 1 and res.n_trim_notes == res.n_trim_requests
        ask = mock.prompts[next(i for i, p in enumerate(mock.prompts) if p[-1].get("content") in _TRIM_NOTES_REQUESTS)]
        assert ask[-1]["content"] == request                                     # the right variant, alone:
        assert ask[-2]["role"] == "assistant" and "CUTMARK" in (ask[-2].get("reasoning_content") or "")
        assert not any(m.get("role") == "user" and str(m.get("content")).startswith((_CUT_NUDGE, "No tool call found"))
                       for m in res.messages)
        req = next(t for t in res.trims if t["kind"] == "notes_request")
        assert req["after_cut"] is (finish == "length")
        after = mock.prompts[mock.prompts.index(ask) + 1]
        assert after[2]["content"] == _TRIM_LINE and _summary_at(after) == [len(after) - 1]
        if finish == "length":                                                   # the promise: the cut reply stays
            assert any("CUTMARK" in (m.get("reasoning_content") or "") for m in after)

def test_gridlib_changes_matching_nesting_blocks(capsys):
    """The run-5 requests: what changed (regions + what objects did), input -> output object matching,
    what lies inside what, and upscaled grids."""
    import numpy as np
    small = np.array([[1, 2], [3, 4]])
    big = np.kron(small, np.ones((2, 3), int))
    bh, bw, got = gridlib.blocks(big)
    assert (bh, bw) == (2, 3) and got.tolist() == small.tolist()
    assert gridlib.blocks(np.array([[1, 2], [3, 4]])) is None
    g = np.zeros((9, 9), int)
    g[0:7, 0:7] = 3
    g[1:6, 1:6] = 0                       # an outline of 3 ...
    g[2:5, 2:5] = 5
    g[3, 3] = 0                           # ... holding an outline of 5 holding a dot of 2
    g[3, 3] = 2
    nest = gridlib.nesting(g)
    assert nest[0]["outer"]["color"] == 3 and sorted(o["color"] for o in nest[0]["inner"]) == [2, 5]
    assert nest[1]["outer"]["color"] == 5 and [o["color"] for o in nest[1]["inner"]] == [2]
    a = np.zeros((6, 6), int)
    a[0, 0:2] = 4                         # a bar of 4 that will move
    a[3, 3] = 7                           # a dot that will change colour
    a[5, 5] = 9                           # a dot that will vanish
    b = np.zeros((6, 6), int)
    b[2, 0:2] = 4
    b[3, 3] = 8
    b[0, 5] = 1                           # a new dot
    rel = {(e["a"]["color"] if e["a"] else None, e["b"]["color"] if e["b"] else None): e["relation"]
           for e in gridlib.match_objects(a, b)}
    assert rel[(4, 4)] == "moved by (2, 0)" and rel[(7, 8)] == "recoloured 7->8"
    assert (9, None) in rel and rel[(9, None)] == "disappeared" and rel[(None, 1)] == "appeared"
    text = gridlib.changes(a, b)
    assert text.startswith("7 cells changed in") and "moved by (2, 0)" in text and "4->0 x2" in text
    assert gridlib.changes(a, a) == "" and gridlib.changes(a, b[:3]).startswith("shapes differ")


def test_full_context_trims_and_the_session_goes_on():
    """Over the limit the oldest messages go: the prompt restarts from the
    system prompt + the task restated (note, files, checked programs) + the
    newest turns; the session keeps working and solves; the trace keeps all."""
    task = _task_transpose("synthetic_trim")
    base = estimate_prompt_tokens(build_intro(task.task_id, [(p.input, p.output) for p in task.train],
                                              [p.input for p in task.test]))
    limit = base + 8000
    fat = []
    for i in range(8):   # ~2.4k tokens of digits per result + 2k chars of reasoning per turn
        e = _call("run_python", say=f"probe {i}", code=f"print('{i % 10}' * 2000)")
        e["reasoning_content"] = f"thinking {i} " + "r" * 2000
        fat.append(e)
    script = ([_call("write_file", path="transform.py", content=IDENTITY_FILE),
               _call("notes", add="identity fails: the output is the transpose"),
               _call("test_program")] + fat
              + [_call("write_file", path="transform.py", content=TRANSPOSE), _call("submit"),
                 {"content": "DONE"}])
    mock = _NoPromptCount(script)
    # (the scripted model does not answer the notes request: with the notes-only turn its next call would be refused)
    result = asyncio.run(run_session(task, mock, _cfg(context_tokens=limit, max_turns=30, notes_turn_only=False,
                                                      notes_turn_all_tools=False, summary_last=False)))

    kinds = [t["kind"] for t in result.trims]
    assert "trim" in kinds, kinds
    assert result.solved_by_submit and result.attempts[0][0] == TEST_ANSWER
    assert result.end_reason == "solved_submit"   # (single submit: the accepted answer ends the session)
    # the trace keeps every message: one tool result per tool call
    assert len(_tool_results(result)) == result.n_tool_calls == 13
    # the first request after the first trim: system + task unchanged, the note, a model turn
    first = next(i for i, t in enumerate(result.trims) if t["kind"] == "trim")
    after = mock.prompts[result.trims[first]["call"]]
    assert after[0] == result.messages[0] and after[1] == result.messages[1]
    assert after[3]["role"] == "assistant"
    note = after[2]["content"]
    assert note.startswith(_TRIM_NOTE)
    assert "- transform.py: def transform(grid)" in note      # the workspace's state
    # the notes, shown again (arcagi3's trim summary): the model's own record of what it learned
    assert "Your notes (notes.md):\n## Log\n- identity fails: the output is the transpose" in note
    assert "training pairs reproduced" not in note             # ...and nothing else
    # every request stays near the limit; a later one is much shorter than the trace
    # bounded by the limit + the turn that crossed it + the notes turn before the trim (this mock answers the
    # notes request with another ~3.4k-token probe): two turns, not one -- "+ 4000" held only while the limit
    # happened to fall early in a probe step (2026-10-07: a ~670-token longer system prompt moved it)
    assert max(estimate_prompt_tokens(p) for p in mock.prompts) < limit + 2 * 4000
    assert len(mock.prompts[-1]) < len(result.messages)
    # nothing the trims show the model leaks resource vocabulary
    for p in mock.prompts:
        for m in p:
            if m["role"] == "user" and isinstance(m["content"], str):
                _assert_clean(m["content"], "trim prompt")


def test_one_turn_bigger_than_the_window_ends_as_context_full():
    task = _task_transpose("synthetic_window")
    mock = MockLLM([_call("run_python", code="print(1)")])
    result = asyncio.run(run_session(task, mock, _cfg(max_model_len=3000)))
    assert result.end_reason == "context_full"
    assert mock.calls == 0


# ---------------------------------------------------------------------------
# (g) no resource leakage, ever: scan every message of the happy-path and
# kill-path traces (plus the tools schema and every constant shown to the
# model: protocol note, nudge, guard, elision stub, system prompt) for
# resource vocabulary. Budgets are enforced silently; the model must never
# see them.
# ---------------------------------------------------------------------------

_FORBIDDEN = ["remaining", "budget", "attempt ", "round ", "iteration"]


def _assert_clean(blob: str, where: str) -> None:
    low = blob.lower()
    for word in _FORBIDDEN:
        assert word not in low, f"forbidden {word!r} leaked into {where}: {low[:400]}"


def test_no_resource_leakage_in_traces(happy, killed):
    for name, (result, _) in (("happy", happy), ("killed", killed)):
        for i, msg in enumerate(result.messages):
            content = msg.get("content")
            if isinstance(content, str):
                _assert_clean(content, f"{name} message {i} ({msg.get('role')})")
            for tc in msg.get("tool_calls") or []:
                _assert_clean(json.dumps(tc), f"{name} message {i} tool_call")
    _assert_clean(json.dumps(TOOLS_SCHEMA), "tools schema")
    _assert_clean(_NATIVE_PROTOCOL_NOTE, "native protocol note")
    _assert_clean(_NO_TOOL_NUDGE, "toolless nudge")
    _assert_clean(_EMPTY_DONE_GUARD, "no-empty-hands guard")
    _assert_clean(_TRIM_NOTE, "trim note")
    _assert_clean(SESSION_SYSTEM_PROMPT, "system prompt")


# ---------------------------------------------------------------------------
# file contract: task.json carries train pairs + test INPUTS, never solutions
# ---------------------------------------------------------------------------

def test_materialize_task_writes_no_solutions(tmp_path):
    task = _task_transpose("synthetic_filecontract")
    task_dir = materialize_task(str(tmp_path), task)
    path = os.path.join(task_dir, "task.json")
    assert os.path.isfile(path)
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    assert payload["train"][0]["input"] == [[1, 2], [3, 4]]
    assert payload["train"][0]["output"] == [[1, 3], [2, 4]]
    assert payload["test"][0] == {"input": [[9, 1], [2, 3]]}  # no output key, ever
    assert "output" not in payload["test"][0]
    blob = json.dumps(payload)
    assert json.dumps(TEST_ANSWER) not in blob  # the solution grid appears nowhere


def test_run_python_code_is_saved_as_prev_and_history(tmp_path):
    """User 2026-10-06: every run_python call's code is saved as prev.py and history/call_<n>.py, so a
    function written in one call can be imported in the next; a chain of `from prev import ...` points
    each saved copy at the call it meant, never at itself."""
    task = _task_transpose("synthetic_prev")
    mock = MockLLM([
        _call("run_python", code="def twice(x):\n    return 2 * x\nif __name__ == '__main__':\n    print('one')"),
        _call("run_python", code="from prev import twice\ndef thrice(x):\n    return twice(x) + x\n"
                                 "if __name__ == '__main__':\n    print(thrice(5))"),
        _call("run_python", code="from prev import thrice, twice\nprint(thrice(1), twice(4))"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=20, exec_timeout=20.0)))
    tr = _tool_results(result)
    assert tr[0]["content"] == "one\n[code saved as prev.py]"
    assert tr[1]["content"] == "15\n[code saved as prev.py]"   # (history/call_2.py is written, not named)
    assert tr[2]["content"].startswith("3 8\n")                      # prev -> call 2 -> call 1, no self-import
    assert result.solved_by_submit


def test_check_reports_show_what_the_program_prints_and_flag_a_no_op():
    """Run-8 feedback ("debugging blind"): what transform prints is shown under each failing example
    (and what the file prints while loading); an output identical to the input, empty or of one colour is
    said in plain words; run_programs on the test inputs shows the prints and flags a no-op too."""
    task = _task_transpose("synthetic_prints")
    noop = ("print('loaded the file')\n"
            "def transform(grid):\n"
            "    print('rows', len(grid), 'first', grid[0].tolist())\n"
            "    return grid\n")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=noop),
        _call("test_program"),
        _call("run_programs", on="test"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=20)))
    tr = _tool_results(result)
    rep_ = tr[1]["content"]
    assert "your output is identical to this example's input -- transform changed nothing" in rep_
    assert "printed while loading transform.py:\n  loaded the file" in rep_
    assert "printed by transform.py on example 1:\n  rows 2 first [1, 2]" in rep_
    # each example in one place: its report, its map, its prints, then the next example; the loading prints last
    assert (rep_.index("example 1:") < rep_.index("example 1 in detail") < rep_.index("printed by transform.py on example 1")
            < rep_.index("example 2:") < rep_.index("example 2 in detail") < rep_.index("printed by transform.py on example 2")
            < rep_.index("printed while loading") < rep_.index("training pairs reproduced"))
    on_test = tr[2]["content"]
    assert "(identical to the test input: the program changed nothing)" in on_test
    assert "printed by transform.py on test input 1:\n  rows 2" in on_test
    assert result.solved_by_submit
    from arc.agent.prompts import _degenerate
    assert _degenerate([[3, 3]], [[1, 2]], [[1, 2]]) == ["your output is all one colour (3)"]
    assert _degenerate([], [[1]], [[1]]) == ["your output is empty"] and _degenerate([[2, 1]], [[1, 2]], [[2, 1]]) == []


def test_prev_py_is_kept_when_a_call_does_not_parse():
    """Run 8 (898e7135): a call whose code did not parse replaced a good prev.py; now only history/ keeps
    it, and the next `from prev import` still gets the last call that parsed."""
    task = _task_transpose("synthetic_prev_parse")
    mock = MockLLM([
        _call("run_python", code="def twice(x):\n    return 2 * x\n"),
        _call("run_python", code="def broken(:\n    pass\n"),
        _call("run_python", code="from prev import twice\nprint(twice(21))"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=20, exec_timeout=20.0)))
    tr = _tool_results(result)
    assert tr[1]["content"].endswith("[not saved as prev.py: it does not parse]")
    assert tr[2]["content"].startswith("42\n")


def test_prev_py_is_kept_when_a_call_raises():
    """Eval-120 feedback 2026-10-09 (89565ca0, d35bdbdc): a call that raised replaced prev.py, and importing
    prev runs its top-level code again, so every later `from prev import` failed the same way."""
    task = _task_transpose("synthetic_prev_raise")
    mock = MockLLM([
        _call("run_python", code="def twice(x):\n    return 2 * x\n"),
        _call("run_python", code="def thrice(x):\n    return 3 * x\nraise ValueError('probe')\n"),
        _call("run_python", code="from prev import twice\nprint(twice(21))"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=20, exec_timeout=20.0)))
    tr = _tool_results(result)
    assert "ValueError: probe" in tr[1]["content"]
    assert tr[1]["content"].endswith("[not saved as prev.py: it did not run cleanly]")
    assert tr[2]["content"].startswith("42\n")


def test_the_model_code_sees_only_its_working_directory():
    """Eval-120 2026-10-09 (e87109e9): a session walked the cluster filesystem and read the harness source
    (it could have read the evaluation solutions). As in arcagi3: the python calls and the checked programs
    read, write and list only the working directory (plus Python's library and gridlib's source) and start
    no other programs."""
    from arc.agent import session as session_mod
    outside = os.path.realpath(session_mod.__file__)
    probe = ("import os, inspect, subprocess, scipy.ndimage\n"
             "def tried(f):\n"
             "    try:\n"
             "        f()\n"
             "        return 'ok'\n"
             "    except PermissionError as e:\n"
             "        return 'refused: ' + str(e)[-48:]\n"
             f"print('read harness:', tried(lambda: open({outside!r}).read()))\n"
             f"print('list parent:', tried(lambda: os.listdir(os.path.dirname(os.getcwd()))))\n"
             "print('run program:', tried(lambda: subprocess.run(['python', '-c', '1'])))\n"
             "print('write here:', tried(lambda: open('mine.txt', 'w').write('x')))\n"
             "print('list here:', 'mine.txt' in os.listdir('.'))\n"
             "print('gridlib source:', 'def describe' in inspect.getsource(gridlib))\n")
    sneaky = ("def transform(grid):\n"
              f"    open({outside!r}).read()\n"
              "    return grid\n")
    task = _task_transpose("synthetic_confined")
    mock = MockLLM([
        _call("run_python", code=probe),
        _call("write_file", path="sneaky.py", content=sneaky),
        _call("test_program", path="sneaky.py"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=20, exec_timeout=30.0)))
    tr = _tool_results(result)
    out = tr[0]["content"]
    assert "read harness: refused" in out and "only your working directory is accessible here" in out
    assert "list parent: refused" in out
    assert "run program: refused" in out and "running other programs is not available" in out
    assert "write here: ok" in out and "list here: True" in out and "gridlib source: True" in out
    assert "only your working directory is accessible here" in tr[2]["content"]   # the checked program too
    assert result.solved_by_submit


def test_submit_guard_names_the_literal_and_spares_tables_that_are_not_grids():
    """Eval-120 2026-10-09: `((tr, tc), d) in seen` (e87109e9, 4 submits and ~20 turns lost) and cell-offset
    tables (dfadab01) were rejected as grids; the rejection now quotes the literal and its line."""
    msg = submit_guard(GRID_LITERAL_30)
    assert "line 2: [[1, 2, 3, 4, 5, 6]" in msg
    assert "line 3: g == [[1, 2], [3, 4]]" in submit_guard(LOOKUP_TABLE)
    assert submit_guard("def transform(grid):\n    if grid.tolist() in [[[1, 2], [3, 4]], [[5, 6], [7, 8]]]:\n"
                        "        return grid\n    return grid\n") is not None          # a lookup by membership
    allowed = [
        "def transform(grid):\n    seen = set()\n    if ((1, 2), 3) in seen:\n        pass\n    return grid\n",
        "def transform(grid):\n    tr = tc = d = 0\n    if ((tr, tc), d) in set():\n        pass\n    return grid\n",
        "def transform(grid):\n    for dr, dc in [(0, 1), (1, 0)]:\n        if (dr, dc) in [(0, 1), (1, 0)]:\n"
        "            pass\n    return grid\n",
        "def transform(grid):\n    pos = (0, 1)\n    if pos in [(0, 1), (2, 3)]:\n        pass\n    return grid\n",
        "OFFS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1), (-2, 0), (2, 0), (0, -2),"
        " (0, 2)]\ndef transform(grid):\n    return grid\n",
        "PAIRS = [(0, 1), (1, 0), (1, 1), (2, 0), (0, 2), (2, 2), (3, 0), (0, 3), (3, 3), (1, 2), (2, 1)]\n"
        "def transform(grid):\n    return grid\n",
    ]
    for code in allowed:
        assert submit_guard(code) is None, code


def test_timeout_says_when_nothing_was_printed():
    """Eval-120 2026-10-09: 7 of 34 timed-out calls had printed nothing (results collected and printed after
    the loop); the message now says how to see partial results."""
    from arc.agent import pyrun
    assert "Nothing was printed before the deadline" in pyrun._timeout_message(30, "")
    assert "Nothing was printed" not in pyrun._timeout_message(30, "found 3\n")
    tb = ('Traceback (most recent call last):\n  File "<session>", line 3, in <module>\n    while True: x += 1\n'
          '  File "/x/arc/agent/pyrun.py", line 77, in _fire\n    raise _Deadline("stopped at the time limit")\n'
          'arc.agent.pyrun._Deadline: stopped at the time limit')
    assert pyrun._own_frames(tb) == '  File "<session>", line 3, in <module>\n    while True: x += 1'


def test_gridlib_bbox_inputs_and_strict_connectivity():
    """Eval-120 feedback 2026-10-07: bbox(np.argwhere(...)) of ONE cell with coordinates <= 1 was read as a 1x2
    mask ((1, 1) -> (0, 0, 0, 1)); bbox of a (colour, mask) pair / an objects() entry raised an opaque error;
    a connectivity other than 4 silently meant 8 (a session passed 1 and 2 to dilate)."""
    import numpy as np
    g = np.zeros((5, 5), int)
    g[1, 1] = 3
    assert gridlib.bbox(np.argwhere(g == 3)) == (1, 1, 1, 1)
    assert gridlib.bbox(np.argwhere(g == 9)) is None
    assert gridlib.bbox(np.array([[0, 1], [1, 0]])) == (0, 0, 1, 1)          # int (N, 2) = cells, as in where()
    pair = gridlib.connected_components(g, ignore_color=0)[0]
    assert gridlib.bbox(pair) == (1, 1, 1, 1) and gridlib.bbox(gridlib.objects(g, ignore_color=0)[0]) == (1, 1, 1, 1)
    with pytest.raises(ValueError, match="ONE mask"):
        gridlib.bbox(gridlib.connected_components(g, ignore_color=0))
    with pytest.raises(ValueError, match="ONE mask"):
        gridlib.bbox(gridlib.objects(g, ignore_color=0))
    m = np.zeros((5, 5), bool)
    m[2, 2] = True
    assert int(gridlib.dilate(m, 4).sum()) == 5 and int(gridlib.dilate(m, 8).sum()) == 9
    for bad in (1, 2, 6):
        with pytest.raises(ValueError, match="connectivity must be 4"):
            gridlib.dilate(m, bad)
    with pytest.raises(ValueError, match="connectivity must be 4"):
        gridlib.components(np.eye(3, dtype=bool), 2)
    with pytest.raises(ValueError, match="connectivity must be 4"):
        gridlib.objects(g, connectivity=1)


def test_gridlib_cells_bbox_where_and_the_legend(capsys):
    """Run-8 feedback: positions computed (cells), bbox of [] / argwhere / cells(), where() of a mask, and the
    colour legend under every image."""
    import numpy as np
    from arc.agent.gridlib import ARC_PALETTE, render_png
    g = np.array([[0, 8], [8, 1]])
    assert gridlib.cells(g, 8) == [(0, 1, 8), (1, 0, 8)] and gridlib.cells(g) == [(0, 0, 0), (1, 1, 1)]
    assert gridlib.cells(g, [0, 1]) == [(0, 0, 0), (1, 1, 1)]
    assert gridlib.bbox([]) is None and gridlib.bbox(np.argwhere(np.eye(4) > 0)) == (0, 0, 3, 3)
    assert gridlib.bbox(gridlib.cells(g, 8)) == (0, 0, 1, 1) and gridlib.bbox(np.eye(3, dtype=bool)) == (0, 0, 2, 2)
    assert gridlib.where(np.eye(3, dtype=bool)) == "at (0,0) (1,1) (2,2)"
    w0, h0, _ = _decode_png(render_png(g, legend=False))
    w1, h1, px = _decode_png(render_png(g))
    body = gridlib._panel(g, 15, 5, "pil")[0]
    assert w1 == w0 and h0 < h1 <= h0 + 64                                # narrow: one row of digits
    assert any(px(x, y) == ARC_PALETTE[1] for x in range(w1) for y in range(body, h1))   # colour 1's swatch


def test_a_program_returning_a_non_grid_gets_a_report_not_a_crash():
    """Run 7 (4e34c42c): transform returned an int, the check report took len() of it and the whole
    session ended task_error. A number, a flat list and ragged rows each get a line saying so."""
    from arc.agent.prompts import demo_feedback
    assert "not a grid" in demo_feedback(1, [[1, 2]], 5, "example")
    assert "not a grid" in demo_feedback(1, [[1, 2]], [1, 2], "example")
    assert "not a grid" in demo_feedback(1, [[1, 2]], [[1, 2], [3]], "example")
    assert "shape mismatch, expected 1x2 got 0x0" in demo_feedback(1, [[1, 2]], [], "example")
    task = _task_transpose("synthetic_non_grid")
    mock = MockLLM([
        _call("write_file", path="transform.py", content="def transform(grid):\n    return 5\n"),
        _call("test_program"),
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(max_turns=20)))
    assert result.end_reason != "task_error" and result.solved_by_submit
    assert "your output is not a grid" in _tool_results(result)[1]["content"]


def test_gridlib_show_prints_digit_text(capsys):
    gridlib.show([[1, 2], [3, 4]])                 # numbered by default (models misread digit rows)
    assert capsys.readouterr().out == "   01\n0  12\n1  34\n"
    gridlib.show([[1, 2], [3, 4]], idx=False)      # the task text's rendering
    assert capsys.readouterr().out == "12\n34\n"


def test_png_ruler_window_marks_and_only():
    """Image tools (the models' feedback): every 5th line lighter in FULL-grid coordinates (also
    in a window), crossed cells, faded colours; one scale, so a 30x30 pair keeps its size."""
    import numpy as np
    from arc.agent.gridlib import (_FADED_RGB, _MARK_DARK, _RULER_RGB, _SEP_RGB, _draw, _extent,
                                   render_pair_png)
    g = np.full((7, 7), 2)
    canvas = np.zeros((_extent(7, 10), _extent(7, 10), 3), np.uint8)
    mark = np.zeros((7, 7), bool)
    mark[1, 1] = True
    _draw(canvas, g, 0, 0, mark=mark, only={3}, cell=10)
    assert tuple(canvas[55, 30]) == _RULER_RGB and tuple(canvas[11, 30]) == _SEP_RGB  # after row 4
    assert tuple(canvas[12, 12]) == _MARK_DARK and tuple(canvas[12 + 9, 12 + 9]) == _MARK_DARK
    assert tuple(canvas[30, 25]) == _FADED_RGB             # colour 2 left out by only={3}
    window = np.zeros((_extent(7, 10), _extent(7, 10), 3), np.uint8)
    _draw(window, g, 0, 0, r0=3, c0=3, cell=10)           # rows/columns 3.. of a bigger grid
    assert tuple(window[22, 30]) == _RULER_RGB            # the line after row 4 sits 2 rows down
    data = render_pair_png(np.zeros((30, 30), int), np.zeros((30, 30), int), legend=False)
    assert (int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")) == (1120, 544)


def test_gridlib_objects_behave_like_pairs_and_skip_the_background(capsys):
    """The traps the models hit (run-3 feedback): objects() entries indexed as t[0] / t[1] (KeyError) and
    sorted (TypeError); colour-0 objects silently dropped on a non-0 background (run 6: the default is
    now background(), like every other helper)."""
    import numpy as np
    g = np.array([[8, 8, 8, 8], [8, 0, 8, 3], [8, 0, 8, 3]])
    objs = gridlib.objects(g, ignore_color=8)
    assert [o[0] for o in objs] == [0, 3] and objs[0][1].sum() == 2 and objs[0]["size"] == 2
    color, mask = objs[1]
    assert color == 3 and objs[1]["bbox"] == (1, 3, 2, 3)
    assert [o["color"] for o in sorted(objs, reverse=True)] == [3, 0]   # by colour, then position
    assert objs[0] == gridlib.objects(g, ignore_color=8)[0] and objs[0] != objs[1]
    assert objs[0] in objs                                              # (== on masks: no ValueError)
    # None keeps every colour; the default skips background() (8 here), an explicit 0 skips 0
    assert sorted(o["color"] for o in gridlib.objects(g, ignore_color=None)) == [0, 3, 8]
    assert [o["color"] for o in gridlib.objects(g)] == [0, 3]
    assert sorted(o["color"] for o in gridlib.objects(g, ignore_color=0)) == [3, 8]
    # a bool mask: the groups of its True cells (run 6: the False region came back as a component)
    m = np.array([[True, False, False], [False, False, True]])
    assert [c for c, _ in gridlib.connected_components(m, 4)] == [1, 1]
    assert len(gridlib.components(m)) == 2 and len(gridlib.components(g == 0)) == 1
    assert gridlib.where([(1, 2), (0, 5)]) == "at (0,5) (1,2)"
    assert gridlib.where([(r, 1) for r in range(2, 9)]) == "in rows 2-8, cols 1-1"


def test_view_image_finds_root_files_asked_for_under_images(tmp_path):
    """save_png('x.png') writes to the workspace root; models then asked for images/x.png (5 run-4 sessions)."""
    from arc.agent.gridlib import render_png
    from arc.agent.session import _SessionState, _tool_view_image
    (tmp_path / "images").mkdir()
    (tmp_path / "mine.png").write_bytes(render_png([[1, 2]]))
    (tmp_path / "images" / "test1_input.png").write_bytes(render_png([[3]]))
    st = _SessionState(None, _cfg(), {}, [], str(tmp_path))
    from arc.agent.session import _IMAGE_SLOT
    assert _tool_view_image(st, "images/mine.png") == ("mine.png:" + _IMAGE_SLOT, "ok")
    assert _tool_view_image(st, "test1_input.png") == ("images/test1_input.png:" + _IMAGE_SLOT, "ok")
    assert _tool_view_image(st, "images/none.png")[1] == "error"
    assert len(st.pending_images) == 2


def test_multi_file_check_names_the_error():
    """test_program with several files said only "example 1: error" (e376de54, c7f57c3e)."""
    task = _task_transpose("synthetic_multi_error")
    mock = MockLLM([_call("write_file", path="boom.py", content="def transform(grid):\n    return grid[9][9]\n"),
                    _call("write_file", path="transform.py", content=TRANSPOSE),
                    _call("test_program", path="transform.py, boom.py"),
                    _call("submit"), {"content": "DONE"}])
    result = asyncio.run(run_session(task, mock, _cfg()))
    line = _tool_results(result)[2]["content"].splitlines()[1]
    assert line.startswith("boom.py: 0/2 training pairs reproduced (example 1: IndexError") and "out of bounds" in line


def test_render_png_rulers_and_cell_size():
    """RULERS (the image bench's variants): numbers in the margins, any pixels per cell, PIL's font or
    the bitmap one; the default image = the bench's r15f (15 px, numbers every 5); every canvas a
    multiple of the 32 px vision unit."""
    import numpy as np
    from arc.agent.gridlib import _LABEL_RGB, render_png
    g = np.zeros((30, 30), int)

    def size(data):
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    assert size(render_png(g, legend=False)) == size(render_png(g, cell=15, rulers=5, font="pil",
                                                                legend=False)) == (544, 544)
    assert size(render_png(g, cell=10, rulers=0, legend=False)) == (352, 352)            # the image before
    bm = {"font": "bitmap", "legend": False}
    for kw, want in (({"cell": 10, "rulers": 5, **bm}, (416, 416)), ({"cell": 15, "rulers": 5, **bm}, (576, 544)),
                     ({"cell": 20, "rulers": 5, **bm}, (736, 704)), ({"cell": 15, "rulers": 1, **bm}, (576, 576))):
        w, h = size(render_png(g, **kw))
        assert (w, h) == want and w % 32 == 0 and h % 32 == 0, kw
    for font in ("pil", "bitmap"):
        w, h, px = _decode_png(render_png(g, font=font))
        assert any(px(x, y) == _LABEL_RGB for x in range(32) for y in range(h)), font  # the row numbers


def test_gridlib_structure_helpers(capsys):
    """The structure helpers the models asked for most (run-2/3 feedback): describe, blobs, holes, frames,
    panels, runs, segments, a tolerant period, symmetry breaks, D4 shape matching, rays, adjacency."""
    import numpy as np
    from arc.agent.prompts import gridlib_reference
    g = np.zeros((7, 9), int)
    g[1:6, 1:6] = 3
    g[2:5, 2:5] = 0                                        # a 5x5 colour-3 outline around a 3x3 hole
    g[3, 3] = 4                                            # something inside the hole
    g[1:3, 7:9] = 2                                        # a 2x2 solid block
    assert gridlib.background(g) == 0
    fr = gridlib.frames(g)
    assert fr[0] == {"color": 3, "bbox": (1, 1, 5, 5), "kind": "frame", "interior": (2, 2, 4, 4)}
    assert {"color": 2, "bbox": (1, 7, 2, 8), "kind": "solid", "interior": None} in fr
    hs = gridlib.holes(g == 3)
    assert len(hs) == 1 and hs[0].sum() == 9 and hs[0][3, 3]          # the 3x3 inside, the 4 included
    assert gridlib.touching(g, g == 4) == {0: 4}
    assert gridlib.dilate(g == 4).sum() == 5 and gridlib.dilate(g == 4, 8).sum() == 9
    bl = gridlib.blobs(g)
    assert [b["size"] for b in bl] == [16, 4, 1] and bl[0]["colors"] == {3: 16}
    two = np.array([[1, 2, 0], [0, 0, 0]])
    assert gridlib.blobs(two)[0]["colors"] == {1: 1, 2: 1} and gridlib.blobs(two)[0]["patch"].tolist() == [[1, 2]]
    assert gridlib.runs([5, 5, 1, 1, 1, 5]) == [(0, 1, 5), (2, 4, 1), (5, 5, 5)]
    assert (1, 1, 1, 5, 3) in gridlib.segments(g) and (1, 1, 5, 1, 3) in gridlib.segments(g)
    assert gridlib.ray(g, (3, 3), (0, 1), until=3) == [(3, 4)]
    two = np.zeros((7, 11), int)
    two[1:6, 1:9] = 3
    two[2:5, 2:5] = 0
    two[2:5, 6:8] = 0
    two[3, 9:11] = 3                                 # two boxes sharing a side, a tail attached
    assert [(f["kind"], f["bbox"]) for f in gridlib.frames(two)] == [("frame", (1, 1, 5, 5)),
                                                                   ("frame", (1, 5, 5, 8))]
    diag = np.eye(5, dtype=int) * 4
    diag[0, 4] = diag[1, 3] = diag[3, 1] = diag[4, 0] = 6
    assert (0, 0, 4, 4, 4) in gridlib.segments(diag, diagonal=True)
    assert (0, 4, 1, 3, 6) in gridlib.segments(diag, diagonal=True) and not gridlib.segments(diag)
    assert gridlib.ray(g, (0, 0), (1, 1)) == [(1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 6)]
    # panels: a separator colour, mixed separator colours, none, a background lattice of equal cells
    sep = np.zeros((5, 7), int)
    sep[:, 3] = 5
    p = gridlib.panels(sep)
    assert p["colors"] == [5] and p["cols"] == [3] and p["boxes"] == [[(0, 0, 4, 2), (0, 4, 4, 6)]]
    sep[:, 0] = 2
    assert gridlib.panels(sep)["colors"] == [2, 5]
    assert gridlib.panels(np.zeros((4, 4), int)) is None
    lat = np.ones((8, 8), int)
    lat[:, [2, 5]] = 0
    lat[[2, 5], :] = 0
    lat[0, 0] = 7
    p = gridlib.panels(lat, color=0)
    assert len(p["boxes"]) == 3 and len(p["boxes"][0]) == 3
    # period: exact with a hidden patch (ignored), tolerant with a defect, none for no pattern
    tile = np.array([[1, 2, 3], [4, 5, 6]])
    pat = np.tile(tile, (4, 4))
    hidden = pat.copy()
    hidden[2:5, 3:7] = 0
    ph, pw, t, wrong = gridlib.period(hidden, ignore_color=0)
    assert (ph, pw, wrong) == (2, 3, []) and t.tolist() == tile.tolist()
    noisy = pat.copy()
    noisy[1, 1] = 9
    assert gridlib.period(noisy)[:2] == (2, 3) and gridlib.period(noisy)[3] == [(1, 1)]
    assert gridlib.period(np.arange(16).reshape(4, 4) % 10) is None
    assert gridlib.period(noisy, max_errors=0.05)[:2] == (2, 3)    # a share works too (run 6: None)
    assert gridlib.period(noisy, max_errors=0) is None or gridlib.period(noisy, max_errors=0)[:2] != (2, 3)
    # bbox of cells, not only of a mask; no one-cell-wide "solid" rectangles; dotted separators
    assert gridlib.bbox({(1, 2), (4, 0)}) == (1, 0, 4, 2) and gridlib.bbox(set()) is None
    line = np.zeros((4, 6), int)
    line[1, 0:5] = 7
    assert gridlib.frames(line) == []
    dotted = np.zeros((7, 7), int)
    dotted[3, ::2] = 5
    dotted[::2, 3] = 5
    assert gridlib.panels(dotted) is None
    assert gridlib.panels(dotted, min_fill=0.5)["boxes"] == [[(0, 0, 2, 2), (0, 4, 2, 6)],
                                                            [(4, 0, 6, 2), (4, 4, 6, 6)]]
    # mirrors: an axis off the centre (a mirror image cut off by the edge)
    half = np.array([[1, 7, 3, 3, 7], [4, 5, 6, 6, 5], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    m = gridlib.mirrors(half)                             # columns c <-> 5 - c, column 0 has no partner
    assert m[0]["kind"] == "cols" and m[0]["map"] == "c -> 5 - c" and m[0]["off"] == []
    assert not any(x["kind"] == "rows" and not x["off"] for x in m)   # empty rows do not mirror anything
    # run 7: describe() no longer reports off-centre mirrors (spurious on nearly empty grids)
    gridlib.describe(np.array([[0, 0, 0, 0, 0], [6, 2, 2, 2, 2], [2, 0, 0, 0, 2], [0, 0, 0, 0, 0],
                               [0, 0, 0, 0, 0]]))
    out = capsys.readouterr().out
    # (2026-10-11: no pointer to mirrors() either -- it left the system prompt's gridlib list)
    assert "mirror off" not in out and "mirrors()" not in out and "symmetry: horizontal (2 cells off" in out
    sym = np.array([[1, 2, 1], [3, 4, 3], [5, 6, 0]])
    br = gridlib.symmetry_breaks(sym)
    assert br["horizontal"] == [(2, 0), (2, 2)] and len(br["vertical"]) > 2
    assert gridlib.symmetry_breaks(sym, ignore_color=0)["horizontal"] == []
    # D4 shape matching
    L = np.zeros((5, 5), bool)
    L[0:3, 0] = True
    L[2, 1] = True
    L2 = np.zeros((5, 5), bool)
    L2[3, 1:4] = True
    L2[2, 1] = True                                          # the same L, rotated
    assert "rot90" in gridlib.same_shape(L2, L) or gridlib.same_shape(L2, L)
    assert gridlib.shape_key(L) == gridlib.shape_key(L2) and gridlib.shape_key(L, rotations=False) != \
        gridlib.shape_key(L2, rotations=False)
    assert set(gridlib.dihedral(sym)) == {"id", "rot90", "rot180", "rot270", "flip_lr", "flip_ud",
                                          "transpose", "anti_transpose"}
    gridlib.describe(g)
    out = capsys.readouterr().out
    assert out.startswith("7x9; colours") and "rectangles: frame 3 (1, 1, 5, 5), solid 2 (1, 7, 2, 8)" in out
    assert "enclosed regions (holes) by colour: 3: 1" in out
    ref = gridlib_reference()
    for name in ("describe", "blobs", "holes", "frames", "runs", "segments", "dihedral", "changes"):
        assert f"gridlib.{name}(" in ref
    # the rarely used ones are not listed (user 2026-10-11), but stay callable
    for name in ("show_pair", "nesting", "panels", "dilate", "touching", "match_objects", "ray", "symmetry_axes",
                 "symmetry_breaks", "mirrors", "find_tiling", "period", "blocks", "same_shape", "shape_key",
                 "save_diff_png"):
        assert f"gridlib.{name}(" not in ref and callable(getattr(gridlib, name))
    assert "round " not in ref.lower()


def test_check_report_shows_the_first_failing_example_and_compares_files(tmp_path):
    """The check report (the models' feedback): the first failing example in detail -- your
    output | where it is wrong, numbered; several files in one test_program call give one line each.
    (harness-consistent: no check render -- images/check_example<k>.png was viewed 0 times in 240 sessions)"""
    task = _task_transpose("synthetic_check_detail")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=IDENTITY_FILE),
        _call("write_file", path="t2.py", content=TRANSPOSE),
        _call("test_program"),
        _call("test_program", path="t2.py, transform.py"),
        _call("submit", path="t2.py"),
        {"content": "DONE"},
    ])
    workdir = str(tmp_path / "w")
    result = asyncio.run(run_session(task, mock, _cfg(), workdir=workdir))
    tr = _tool_results(result)
    detail = tr[2]["content"]
    assert "example 1 in detail -- your output | where it is wrong" in detail
    assert "example 2 in detail -- your output | where it is wrong" in detail   # EVERY failing example
    assert (detail.index("example 1:") < detail.index("example 1 in detail") < detail.index("example 2:")
            < detail.index("example 2 in detail"))                       # each map under its own example
    assert "0  12   |   0  .3" in detail and "1  34   |   1  2." in detail
    assert "wrong cells at (0,1) (1,0)" in detail                       # (row,col) of the map's digits
    assert "mismatches (r,c,expected,got): [(0, 1, 3, 2), (1, 0, 2, 3)]" in detail   # all, not "first 8"
    assert "rendered:" not in detail and not os.path.exists(os.path.join(workdir, "images", "check_example1.png"))
    assert tr[3]["content"] == ("t2.py: 2/2 training pairs reproduced\n"
                                "transform.py: 0/2 training pairs reproduced "
                                "(example 1: 2/4 cells wrong; example 2: 2/4 cells wrong)")
    assert result.solved_by_submit


def test_run_programs_on_train_is_retired():
    """run_programs on="train" retired (2026-10-20: 57 of its 67 calls were all-pass confirmations, which
    test_program with several files gives): the schema has no `on` and the description no training-inputs mode."""
    from arc.agent.session import TOOLS_SCHEMA
    rp = next(t["function"] for t in TOOLS_SCHEMA if t["function"]["name"] == "run_programs")
    assert list(rp["parameters"]["properties"]) == ["path"] and "train" not in rp["description"].replace("training", "")


def test_run_programs_shows_outputs_and_compares_files(tmp_path):
    """run_programs (the models' top request): one file -> each test output numbered + an
    input -> output image; two -> the second against the first as test_program reports (counts, the
    (r,c,first,second) cells, palette delta), both outputs side by side + where they differ (2026-10-20); the same
    output named and shown once; an error in full; at most two files; nothing is registered as an answer."""
    task = _task_transpose("synthetic_run_programs")
    boom = "def transform(grid):\n    raise ValueError('no rule yet')\n"
    mock = MockLLM([
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("write_file", path="v2.py", content=IDENTITY_FILE),
        _call("write_file", path="t3.py", content=TRANSPOSE),
        _call("write_file", path="boom.py", content=boom),
        _call("run_programs"),
        _call("run_programs", path="transform.py, v2.py"),
        _call("run_programs", path="transform.py,t3.py"),
        _call("run_programs", path="transform.py, boom.py, v2.py"),
        _call("submit"),
        {"content": "DONE"},
    ])
    workdir = str(tmp_path / "w")
    result = asyncio.run(run_session(task, mock, _cfg(), workdir=workdir))
    tr = _tool_results(result)
    one, two, same, boomed = (tr[k]["content"] for k in (4, 5, 6, 7))
    assert one.startswith("Test input 1 (2x2):\n  transform.py -> 2x2; colours {1: 1, 2: 1, 3: 1, 9: 1}")
    assert "   01\n0  92\n1  13" in one                          # the answer, numbered
    # the input -> output picture inside the tool result, right after that test input's grid, no file
    # (2026-10-20); two-file runs attach none
    assert "   01\n0  92\n1  13\n  the picture (test input 1 -> this output):[image]" in one
    assert not os.path.exists(os.path.join(workdir, "images", "test1_output.png"))
    raw = _tool_results(result, raw=True)[4]["content"]
    assert [p["type"] for p in raw] == ["text", "image_url"] or [p["type"] for p in raw][:2] == ["text", "image_url"]
    assert raw[0]["text"].endswith("  the picture (test input 1 -> this output):")
    assert raw[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert not any(m.get("role") == "user" and isinstance(m.get("content"), list) for m in result.messages)
    assert "picture" not in two and "picture" not in same
    assert ("  v2.py vs transform.py: 2/4 cells the same, 2/4 cells differ\n"
            "    differences (r,c,transform.py,v2.py): [(0, 1, 2, 1), (1, 0, 1, 2)]\n"
            "    palette delta (color: v2.py-transform.py count): {}\n"
            "transform.py | v2.py | where they differ ('.' = the same, the digit = v2.py's value):\n"
            "   01   |      01   |      01\n"
            "0  92   |   0  91   |   0  .1\n"
            "1  13   |   1  23   |   1  2.") in two                  # both answers in full, side by side
    assert "t3.py: the same output as transform.py\ntransform.py:\n   01\n0  92\n1  13" in same   # shown once
    assert "  boom.py: transform raised: Traceback (most recent call last):" in boomed
    assert "ValueError: no rule yet" in boomed                     # the whole error
    assert "(only the first 2 files were run)" in boomed and "v2.py" not in boomed
    assert not os.path.exists(os.path.join(workdir, "images", "test1_diff.png"))
    assert result.n_run_programs == 4                              # registers nothing:
    assert sorted(c.tier for c in result.registry) == ["auto"] * 4 + ["submit"]
    assert result.solved_by_submit and result.attempts[0][0] == TEST_ANSWER


def test_cells_listed_up_to_80_in_reports_and_comparisons():
    """CELLS_LISTED (2026-10-20: 40 -> 80): every differing cell up to 80, past that the first 80 and where all lie,
    in run_programs' comparison and test_program's report alike."""
    import numpy as np
    from arc.agent import prompts
    from arc.agent.session import CELLS_LISTED, _compare_outputs
    assert CELLS_LISTED == 80
    a = np.zeros((10, 10), int)
    b80, b85 = a.copy(), a.copy()
    b80.flat[:80] = 1
    b85.flat[:85] = 1
    full = "\n".join(_compare_outputs({"a.py": a, "b.py": b80}))
    assert "    differences (r,c,a.py,b.py): [(0, 0, 0, 1)," in full and full.count(", 0, 1)") == 80
    cut = "\n".join(_compare_outputs({"a.py": a, "b.py": b85}))
    assert "    first differences (r,c,a.py,b.py): [(0, 0, 0, 1)," in cut and cut.count(", 0, 1)") == 80
    assert "... all 85 in rows 0-8, cols 0-9" in cut
    rep = prompts.demo_feedback(1, b85.tolist(), a.tolist(), "example", CELLS_LISTED)
    assert "first mismatches (r,c,expected,got): [" in rep and rep.count(", 1, 0)") == 80 and "... all 85 " in rep


def test_pair_and_grid_summaries_and_the_intro_states_them():
    """PER-PAIR SUMMARY + stated shapes (the models' feedback: hand-counting digit rows cost
    the most turns): exact shapes, colour counts and changed cells, computed for the model."""
    assert gridlib.pair_summary([[0, 1], [1, 1]], [[0, 2], [2, 1]]) == (
        "2x2 -> 2x2; colours in {0: 1, 1: 3}, out {0: 1, 1: 1, 2: 2}; 2 cells changed: "
        "1->2 x2 at (0,1) (1,0)")
    # every change is listed (no "... (n more)"), past 12 cells by the rows and columns they span
    import numpy as np
    a = np.zeros((10, 10), int)
    b = a.copy()
    b[2:6, 3:7] = 4                                      # 16 cells 0->4
    for k in range(9):                                   # + 9 single-cell changes of 9 kinds
        a[9, k], b[9, k] = 1 + k % 9, 1 + (k + 1) % 9
    line = gridlib.pair_summary(a, b)
    assert "25 cells changed: 0->4 x16 in rows 2-5, cols 3-6, " in line and "more" not in line
    assert line.count("->") == 1 + 10 and "9->1 x1 at (9,8)" in line
    assert gridlib.pair_summary([[1, 2]], [[1], [2]]).endswith("; shapes differ")
    assert gridlib.pair_summary([[5]], [[5]]).endswith("; identical")
    assert gridlib.grid_summary([[9, 1], [2, 3]]) == "2x2; colours {1: 1, 2: 1, 3: 1, 9: 1}"
    task = _task_transpose("synthetic_summary")
    intro = build_intro(task.task_id, [(p.input, p.output) for p in task.train],
                        [p.input for p in task.test])[1]["content"]
    assert "Example 1 INPUT (2x2):" in intro and "Test input 1 (2x2):" in intro
    assert "Example 1 INPUT (2x2):\n   01\n0  12\n1  34\n" in intro       # numbered, as show() prints
    assert "- Example 1: 2x2 -> 2x2; colours in {1: 1, 2: 1, 3: 1, 4: 1}" in intro
    assert "- Test input 1: 2x2; colours {1: 1, 2: 1, 3: 1, 9: 1}" in intro


def test_gridlib_show_indices_window_and_background(capsys):
    g = [[0] * 12 for _ in range(11)]
    g[2][11] = 5
    gridlib.show(g, idx=True, bg=0, box=(1, 9, 2, 11))   # a window, in the full grid's coordinates
    assert capsys.readouterr().out == ("   01\n"     # the tens digit at the window's first column and at 10
                                       "   901\n"
                                       "1  ...\n"
                                       "2  ..5\n")
    gridlib.show([[1, 2], [3, 4]], idx=True)
    assert capsys.readouterr().out == "   01\n0  12\n1  34\n"   # under 10 columns: the units line only
    # every column's units digit under the tens digit where it changes (the 231f6ce8 session-end
    # answers: 215 of 240 asked for a number over every column instead of groups of five)
    gridlib.show([[c % 10 for c in range(21)]])
    assert capsys.readouterr().out == ("   0         1         2\n"
                                       "   012345678901234567890\n"
                                       "0  012345678901234567890\n")


def test_gridlib_show_pair_and_show_diff(capsys):
    gridlib.show_pair([[1, 2], [3, 4]], [[5], [6], [7]], idx=False)
    assert capsys.readouterr().out == "12   |   5\n34   |   6\n     |   7\n"
    gridlib.show_diff([[1, 2], [3, 4]], [[1, 9], [3, 4]])
    assert capsys.readouterr().out == ("   01\n0  .9\n1  ..\n"
                                       "1 of 4 cells differ, (r, c, a, b): [(0, 1, 2, 9)]\n")
    gridlib.show_diff([[1]], [[1, 2]])
    assert capsys.readouterr().out == "shapes differ: 1x1 vs 1x2\n"


def test_gridlib_objects_also_unpack_like_component_pairs():
    g = [[0, 3, 3], [0, 0, 0], [4, 0, 0]]
    objs = gridlib.objects(g)
    assert [(o["color"], o["size"], o["bbox"]) for o in objs] == [(3, 2, (0, 1, 0, 2)), (4, 1, (2, 0, 2, 0))]
    for (color, mask), (c2, m2) in zip(objs, gridlib.connected_components(g)):
        assert color == c2 and (mask == m2).all()
    assert sorted(objs[0].keys()) == ["bbox", "color", "mask", "size"] and len({**objs[0]}) == 4


# ---------------------------------------------------------------------------
# LLM extension: MockLLM scripted tool turns + OpenAICompat native tools
# ---------------------------------------------------------------------------

def test_mockllm_chat_tools_scripted_turns():
    mock = MockLLM([_call("run_python", say="hi", code="print(1)"), "plain text"])
    msg, usage, finish = asyncio.run(mock.chat_tools([{"role": "user", "content": "go"}], 100))
    assert msg["role"] == "assistant" and msg["content"] == "hi"
    assert msg["tool_calls"][0]["function"]["name"] == "run_python"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"code": "print(1)"}
    assert finish == "tool_calls"
    assert usage["total_tokens"] > 0
    assert len(mock.prompts) == 1

    msg2, _, finish2 = asyncio.run(mock.chat_tools([{"role": "user", "content": "go"}], 100))
    assert msg2 == {"role": "assistant", "content": "plain text"}  # no tool_calls key
    assert finish2 == "stop"

    # budget accounting flows through chat_tools exactly like chat
    tight = MockLLM([_call("run_python", code="print(1)")])
    with pytest.raises(BudgetExceeded):
        asyncio.run(tight.chat_tools([{"role": "user", "content": "go"}], 100,
                                     budget=TokenBudget(1)))


class _FakeFunction:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments


class _FakeToolCall:
    def __init__(self, id_, name, arguments):
        self.id, self.type, self.function = id_, "function", _FakeFunction(name, arguments)


class _FakeToolMessage:
    def __init__(self, content, tool_calls):
        self.content, self.tool_calls = content, tool_calls


class _FakeToolChoice:
    def __init__(self, message, finish_reason):
        self.message, self.finish_reason = message, finish_reason


class _FakeToolUsage:
    prompt_tokens = 3
    completion_tokens = 4
    total_tokens = 7


class _FakeToolResponse:
    def __init__(self, message, finish_reason="tool_calls"):
        self.choices = [_FakeToolChoice(message, finish_reason)]
        self.usage = _FakeToolUsage()


def test_openai_compat_chat_tools_passthrough():
    llm = OpenAICompat(base_url="http://localhost:1/v1", model="test-model")
    captured = {}

    async def _fake_create(**kwargs):
        captured.update(kwargs)
        return _FakeToolResponse(_FakeToolMessage(
            None, [_FakeToolCall("id1", "run_python", '{"code": "print(1)"}')]))

    llm._client.chat.completions.create = _fake_create
    message, usage, finish = asyncio.run(
        llm.chat_tools([{"role": "user", "content": "hi"}], 100, tools=TOOLS_SCHEMA))

    assert captured["tools"] == TOOLS_SCHEMA
    assert message == {"role": "assistant", "content": None,
                       "tool_calls": [{"id": "id1", "type": "function",
                                       "function": {"name": "run_python",
                                                    "arguments": '{"code": "print(1)"}'}}]}
    assert finish == "tool_calls"
    assert usage["total_tokens"] == 7


# (v14) a server outage is waited out: refused connections / HTTP 5xx are retried within outage_s (the kernel's
# watchdog restarts vLLM meanwhile); timeouts and 4xx keep the old rules
def _llm_errors():
    import httpx
    import openai
    req = httpx.Request("POST", "http://localhost:1/v1/chat/completions")
    return {"refused": openai.APIConnectionError(request=req),
            "timeout": openai.APITimeoutError(request=req),
            "dead_engine": openai.InternalServerError("EngineDeadError", response=httpx.Response(500, request=req),
                                                      body=None),
            "bad_request": openai.BadRequestError("context too long", response=httpx.Response(400, request=req),
                                                  body=None)}


def _flaky_llm(fails, **kw):
    llm = OpenAICompat(base_url="http://localhost:1/v1", model="test-model", **{"base_delay": 0.0, **kw})
    calls = []

    async def _fake_create(**kwargs):
        calls.append(1)
        if len(calls) <= len(fails):
            raise fails[len(calls) - 1]
        return _FakeToolResponse(_FakeToolMessage("ok", None))

    llm._client.chat.completions.create = _fake_create
    return llm, calls


def _ask(llm):
    return asyncio.run(llm.chat_tools([{"role": "user", "content": "hi"}], 50))


def test_outage_is_waited_out():
    e = _llm_errors()
    llm, calls = _flaky_llm([e["refused"]] * 6 + [e["dead_engine"]] * 3 + [e["timeout"]] * 2, outage_s=60)
    message, _, _ = _ask(llm)
    assert message["content"] == "ok" and len(calls) == 12   # 9 outage failures free, 2 timeouts of 3 retries


def test_outage_off_fails_after_retries():
    e = _llm_errors()
    llm, calls = _flaky_llm([e["refused"]] * 10)
    with pytest.raises(type(e["refused"])):
        _ask(llm)
    assert len(calls) == 4   # 1 + 3 retries, as before v14


def test_outage_wait_bounded_by_window_and_deadline():
    e = _llm_errors()
    llm, calls = _flaky_llm([e["refused"]] * 1000, outage_s=60, give_up_at=time.time() - 1)
    with pytest.raises(type(e["refused"])):
        _ask(llm)
    assert len(calls) == 1   # past the deadline: no waiting
    llm, calls = _flaky_llm([e["dead_engine"]] * 1000, outage_s=0.05, base_delay=0.01)
    with pytest.raises(type(e["dead_engine"])):
        _ask(llm)
    assert len(calls) < 1000


def test_timeouts_and_client_errors_are_not_outages():
    e = _llm_errors()
    llm, calls = _flaky_llm([e["timeout"]] * 10, outage_s=60)
    with pytest.raises(type(e["timeout"])):
        _ask(llm)
    assert len(calls) == 4
    llm, calls = _flaky_llm([e["bad_request"]] * 10, outage_s=60)
    with pytest.raises(type(e["bad_request"])):
        _ask(llm)
    assert len(calls) == 1


def test_eval_session_preserve_thinking_mapping():
    # preserve maps through the merged builder (sampling isolated via server)
    merged = eval_session._merged_thinking_extra_body
    assert merged("default", "default", sampling_mode="server") is None
    assert merged("off", "default", sampling_mode="server") == {
        "chat_template_kwargs": {"preserve_thinking": False}}
    assert merged("on", "default", sampling_mode="server") == {
        "chat_template_kwargs": {"preserve_thinking": True}}


def test_split_thinking_unit():
    from arc.agent.llm import split_thinking
    # dangling close (Qwen3.8 auto-open): reasoning prefix -> field
    assert split_thinking("deep reasoning</think>visible") == ("deep reasoning", "visible")
    # classic pair (Qwen3.6)
    assert split_thinking("<think>r</think>v") == ("r", "v")
    # multiple pairs concatenate reasoning, visible joins in order
    assert split_thinking("<think>a</think>x<think>b</think>y") == ("a\nb", "xy")
    # truncated open (cap cut mid-think)
    assert split_thinking("head<think>cut off") == ("cut off", "head")
    # dangling close followed by a later pair
    assert split_thinking("r1</think>mid<think>r2</think>end") == ("r1\nr2", "midend")
    # tagless text is all visible
    assert split_thinking("just words") == ("", "just words")


def test_chat_tools_normalizes_dangling_close():
    llm = OpenAICompat(base_url="http://localhost:1/v1", model="test-model")

    class _Msg:
        content = "hidden chain</think>the visible reply"
        reasoning_content = None
        tool_calls = None

    async def _fake_create(**kwargs):
        return _FakeToolResponse(_Msg())

    llm._client.chat.completions.create = _fake_create
    message, _, _ = asyncio.run(llm.chat_tools([{"role": "user", "content": "hi"}], 50))
    assert message["content"] == "the visible reply"
    assert message["reasoning_content"] == "hidden chain"


def test_eval_session_sampling_presets_and_reasoning_effort():
    merged = eval_session._merged_thinking_extra_body
    # think-off + auto sampling -> instruct preset (the model card's
    # non-thinking values; presence_penalty 1.5 is the anti-repetition lever)
    body = merged("default", "off")
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["temperature"] == 0.7 and body["top_p"] == 0.80
    assert body["presence_penalty"] == 1.5 and body["top_k"] == 20
    # think-on (and template-default) + auto -> thinking preset
    for enable in ("on", "default"):
        b = merged("default", enable, sampling_mode="auto")
        assert b["temperature"] == 0.6 and b["top_p"] == 0.95      # (ours, 2026-10-11; the card: 1.0)
        assert b["presence_penalty"] == 0.0
    # server: no sampling params at all; all-default everything -> None
    b = merged("default", "off", sampling_mode="server")
    assert set(b) == {"chat_template_kwargs"}
    assert merged("default", "default", sampling_mode="server") is None
    # reasoning_effort lands in chat_template_kwargs only when non-default
    b = merged("default", "on", reasoning_effort="low")
    assert b["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in merged("default", "on")["chat_template_kwargs"]


# ---------------------------------------------------------------------------
# (l) context guard + 4xx no-retry + anti-overfit prompt (smoke #7 batch)
# ---------------------------------------------------------------------------

def test_retrying_call_raises_4xx_immediately():
    from arc.agent.llm import _retrying_call

    class Fake4xx(Exception):
        status_code = 400

    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise Fake4xx("bad request")

    with pytest.raises(Fake4xx):
        asyncio.run(_retrying_call(fn, retries=3, base_delay=0.01))
    assert calls["n"] == 1  # no retries on deterministic client errors


def test_retrying_call_still_retries_5xx():
    from arc.agent.llm import _retrying_call

    class Fake5xx(Exception):
        status_code = 500

    calls = {"n": 0}

    async def fn():
        calls["n"] += 1
        raise Fake5xx("server error")

    with pytest.raises(Fake5xx):
        asyncio.run(_retrying_call(fn, retries=2, base_delay=0.01))
    assert calls["n"] == 3  # original + 2 retries


def test_system_prompt_without_the_dropped_method_bullets():
    """User 2026-10-09: the MECHANISM, "Leftovers are clues" and rule-family bullets were dropped."""
    for gone in ("Derive the rule as a MECHANISM", "Leftovers are clues", "small set of families"):
        assert gone not in SESSION_SYSTEM_PROMPT


def test_estimate_prompt_tokens_digit_aware():
    from arc.agent.session import _est_text_tokens, estimate_prompt_tokens
    # digit grid: ~1 token/char (proven tokenizer property)
    grid_text = ("0123456789" + "\n") * 30
    assert _est_text_tokens(grid_text) == len(grid_text)
    # prose: ~3.5 chars/token
    prose = "the quick brown fox jumps over the lazy dog " * 10
    assert _est_text_tokens(prose) < len(prose) // 3
    # tool-call arguments counted
    msgs = [{"role": "assistant", "content": None,
             "tool_calls": [{"function": {"name": "run_python",
                                          "arguments": '{"code": "' + "9" * 700 + '"}'}}]}]
    assert estimate_prompt_tokens(msgs) > 700


def test_system_prompt_family_menu_and_contracts():
    assert "numpy integer array" in SESSION_SYSTEM_PROMPT       # transform input contract
    assert "transform(grid) gets only its grid" in SESSION_SYSTEM_PROMPT
    from arc.agent import pyrun
    assert "Already defined in every run_python call and in your own modules" in SESSION_SYSTEM_PROMPT
    assert "never import them" in SESSION_SYSTEM_PROMPT and "from train at run time" not in SESSION_SYSTEM_PROMPT
    assert pyrun.PREIMPORTED_TEXT in SESSION_SYSTEM_PROMPT
    assert "Every run_python call is a new process" in SESSION_SYSTEM_PROMPT
    assert "older messages and reasoning are dropped" in SESSION_SYSTEM_PROMPT
    assert "server-side" not in SESSION_SYSTEM_PROMPT           # de-jargoned


def test_view_image_flow_and_estimator():
    """(n) vision: materialized tasks carry images/ PNGs; view_image queues
    the PNG and the loop delivers it as ONE user message (text pointer +
    image_url data URI) after the turn's tool results; the estimator counts
    a flat per-image cost; bad paths and non-PNGs answer cleanly."""
    import tempfile
    from arc.agent.session import _IMAGE_EST_TOKENS, estimate_prompt_tokens
    task = _task_transpose("synthetic_vision")
    with tempfile.TemporaryDirectory() as base:
        workdir = materialize_task(base, task)
        # numbered like the task text (Example 1, Test input 1)
        assert os.path.isfile(os.path.join(workdir, "images", "example1_input.png"))
        assert os.path.isfile(os.path.join(workdir, "images", "example1_pair.png"))
        assert os.path.isfile(os.path.join(workdir, "images", "test1_input.png"))
        assert not os.path.exists(os.path.join(workdir, "images", "test1_output.png"))
        mock = MockLLM([
            _call("view_image", path="images/example1_input.png"),
            _call("view_image", path="example1_pair.png"),    # a bare name: found in images/
            _call("view_image", path="images/nope.png"),      # missing
            _call("view_image", path="../escape.png"),        # path safety
            _call("write_file", path="transform.py", content=TRANSPOSE),
            _call("submit"),
        ])
        result = asyncio.run(run_session(task, mock, _cfg(), workdir=workdir))
    tr = _tool_results(result)
    assert tr[0]["content"] == "images/example1_input.png:[image]"
    assert tr[1]["content"] == "images/example1_pair.png:[image]"
    assert tr[2]["content"].startswith("image not found")
    assert tr[3]["content"] == "path must stay inside your working directory"
    assert result.n_view_image == 4
    # the picture rides in the tool result itself (2026-10-20); no user message carries one
    parts = _tool_results(result, raw=True)[0]["content"]
    assert parts[0] == {"type": "text", "text": "images/example1_input.png:"}
    assert parts[1]["type"] == "image_url" and parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert not any(m.get("role") == "user" and isinstance(m.get("content"), list) for m in result.messages)
    # estimator prices the image flat
    base_est = estimate_prompt_tokens([{"role": "user", "content": "hi"}])
    img_est = estimate_prompt_tokens([{"role": "user", "content": [
        {"type": "text", "text": "hi"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
    assert img_est - base_est >= _IMAGE_EST_TOKENS
    # solved end still works with vision calls in the history
    assert result.solved_by_submit


def test_tools_in_session_order_and_the_guard_note():
    """2026-10-16 CLEAN: every tool always offered, in the order a session uses them (vision retired), the images
    in the prompt. harness-consistent: test_program says what submit would reject; run_programs defaults to
    the test inputs; the diverse nudge is retired."""
    from arc.agent.session import TOOLS_SCHEMA, _tools_schema, build_intro
    task = _task_transpose("synthetic_gate")
    on = build_intro("t", [(p.input, p.output) for p in task.train], [p.input for p in task.test])
    assert "view_image shows shapes and layout" in on[0]["content"]
    assert [t["function"]["name"] for t in _tools_schema()] == [
        "view_image", "run_python", "write_file", "edit_file", "test_program", "run_programs", "submit", "notes"]
    assert _tools_schema() is not TOOLS_SCHEMA
    literal = ("import numpy as np\nTABLE = [[1, 2, 3, 4, 5, 6, 7], [8, 9, 1, 2, 3, 4, 5], [6, 7, 8, 9, 1, 2, 3]]\n"
               "def transform(grid):\n    return np.asarray(grid).T\n")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=literal),
        _call("test_program"),                 # passes, but names what submit would reject
        _call("run_programs"),                 # the default: the test inputs
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("test_program"),
        _call("submit"),
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    tr = _tool_results(result)
    assert "2/2 training pairs reproduced" in tr[1]["content"]
    assert "note: submit would reject this program -- the code embeds a grid-shaped literal with 21 integers" \
        in tr[1]["content"] and "20 or more is rejected" in tr[1]["content"]
    assert tr[2]["content"].startswith("Test input 1")
    assert "note: submit would reject" not in tr[4]["content"]
    assert result.solved_by_submit


def _decode_png(data):
    """(width, height, pixel(x, y) -> (r, g, b)) of an RGB PNG with one IDAT chunk."""
    import struct
    import zlib
    w, h = struct.unpack(">II", data[16:24])
    i = data.index(b"IDAT")
    n = struct.unpack(">I", data[i - 4:i])[0]
    raw = zlib.decompress(data[i + 4:i + 4 + n])
    stride = 3 * w + 1
    return w, h, lambda x, y: tuple(raw[y * stride + 1 + 3 * x: y * stride + 4 + 3 * x])


def test_render_png_geometry_and_palette():
    from arc.agent.gridlib import (ARC_PALETTE, CELL_PX, IMAGE_MAX_PIXELS, IMAGE_PATCH,
                                   render_pair_png, render_png)
    data = render_png([[0, 1], [2, 3]], cell=10, rulers=0, legend=False)
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h, px = _decode_png(data)
    assert (w, h) == (32, 32)        # 2 x (10 + 1) + 1 = 23 px, padded to the 32-px patch grid
    assert px(1, 1) == ARC_PALETTE[0] and px(12, 1) == ARC_PALETTE[1] and px(1, 12) == ARC_PALETTE[2]
    assert px(11, 1) == (60, 60, 60)                            # the 1 px line between cells
    assert px(30, 30) == (255, 255, 255)                        # outside the grid: white
    zeros = lambda h_, w_: [[0] * w_ for _ in range(h_)]  # noqa: E731
    # ONE scale everywhere: exactly CELL_PX = 15 px per cell, inputs and outputs alike
    for png, y in ((render_png(zeros(30, 30), rulers=0), 1),
                   (render_pair_png(zeros(30, 30), zeros(3, 3), rulers=0), 1),
                   (render_pair_png(zeros(3, 3), zeros(30, 30), rulers=0), 481 // 2)):  # (centred 3x3)
        w, h, px = _decode_png(png)
        run = 0
        while px(1 + run, y) == ARC_PALETTE[0]:
            run += 1
        assert run == CELL_PX == 15
    # every ARC size fits the server's max_pixels as drawn (never resampled), rulers included
    for png in (render_png(zeros(30, 30)), render_pair_png(zeros(30, 30), zeros(3, 3))):
        w, h, _ = _decode_png(png)
        assert w % IMAGE_PATCH == 0 and h % IMAGE_PATCH == 0 and w * h <= IMAGE_MAX_PIXELS
    w, h, _ = _decode_png(render_pair_png(zeros(30, 30), zeros(30, 30)))   # the largest (+ its legend)
    assert (w, h) == (1120, 576) and w * h <= IMAGE_MAX_PIXELS


def test_submitted_answers_lead_the_selection():
    from arc.agent import select
    from arc.agent.harness import CandidateResult
    srcs = ["def transform(grid):\n    return grid",
            "import numpy as np\ndef transform(grid):\n    return np.asarray(grid).T",
            "import numpy as np\ndef transform(grid):\n    return np.asarray(grid)[::-1]"]
    pool = [CandidateResult(program_src=s, round_idx=i, held_out_idx=None, per_demo=[(True, None)],
                            all_demo_verified=True, loo_verified=False,
                            literal_screen_flagged=False, mdl=i + 1) for i, s in enumerate(srcs)]
    grid = [[1, 2], [3, 4]]
    # simplest-first without submits; the submitted program first with one
    assert select.assemble_attempts(pool, grid) == [[[1, 2], [3, 4]], [[1, 3], [2, 4]]]
    assert select.assemble_attempts(pool, grid, first=[srcs[2]]) == [[[3, 4], [1, 2]],
                                                                    [[1, 2], [3, 4]]]


def test_a_slot_the_verified_programs_leave_empty_takes_a_partial_one():
    """(2026-10-20) Every verified program gives the same test output -> slot 2 takes the best partial program
    (most pairs matched) whose output differs; literal-flagged never; no partial -> the slot stays empty."""
    from arc.agent import select
    from arc.agent.harness import CandidateResult

    def cand(src, matched, verified, flagged=False, mdl=1):
        return CandidateResult(program_src=src, round_idx=0, held_out_idx=None,
                               per_demo=[(True, None)] * matched + [(False, None)] * (3 - matched),
                               all_demo_verified=verified, loo_verified=False, literal_screen_flagged=flagged, mdl=mdl)
    ident = "def transform(grid):\n    return grid"
    ident2 = "def transform(grid):\n    return [list(r) for r in grid]"
    flip = "import numpy as np\ndef transform(grid):\n    return np.asarray(grid)[::-1]"
    trans = "import numpy as np\ndef transform(grid):\n    return np.asarray(grid).T"
    grid = [[1, 2], [3, 4]]
    pool = [cand(ident, 3, True), cand(ident2, 3, True, mdl=2),            # verified, the same output
            cand(trans, 1, False), cand(flip, 2, False, flagged=True), cand(flip + "\n", 2, False)]
    # the 2-of-3 partial (not the flagged copy of it) beats the 1-of-3 one
    assert select.assemble_attempts(pool, grid, first=[ident]) == [[[1, 2], [3, 4]], [[3, 4], [1, 2]]]
    assert select.assemble_attempts(pool[:2], grid) == [[[1, 2], [3, 4]], None]   # nothing partial: empty
    # a program that reproduces no training pair never fills it
    assert select.assemble_attempts(pool[:2] + [cand(trans, 0, False)], grid) == [[[1, 2], [3, 4]], None]


def test_gridlib_reference_closes_the_system_prompt():
    """Tools are defined by their schemas (no tool list in the system prompt: arcagi3's layout); the
    gridlib index -- Python functions, not tools, one line each (user 2026-10-09: the prompt was far too
    long) -- closes the system prompt; help(gridlib.name) has the full doc."""
    task = _task_transpose("synthetic_sysref")
    mock = MockLLM([{"content": "DONE"}, {"content": "DONE"}])
    result = asyncio.run(run_session(task, mock, _cfg()))
    system, user = result.messages[0], result.messages[1]
    content = system["content"]
    assert system["role"] == "system" and "Tools:" not in content
    assert ("gridlib.connected_components(grid: Grid, connectivity: int = 8, ignore_color: Union[int, str, None] = "
            "'background') -> List[Tuple[int, Mask]]") in content     # (typed, with the return type: 2026-10-22)
    assert "Object = {color: int, mask: Mask, bbox: Box, size: int}" in content   # the returned dicts' fields
    assert "the notes tool" in content and "gridlib.sweep tries the readings" not in content   # (step dropped 10-11)
    assert "help(gridlib.name)" in content and "Objects and regions:" in content
    assert ("gridlib.save_png(grid: Grid, path: str, box: Optional[Box] = None, "
            "mark: Union[Mask, Sequence[Cell], None] = None, only: Optional[List[int]] = None) -> str") in content  # (vision on)
    assert "gridlib.connected_components" not in user["content"]
    run_python = next(t for t in TOOLS_SCHEMA if t["function"]["name"] == "run_python")["function"]
    assert "gridlib.connected_components" not in run_python["description"]


# ---------------------------------------------------------------------------
# (m) silent auto-capture (smoke #10 batch): every written/edited version of
# a transform-defining .py is verified+registered server-side (tier "auto"),
# so the registry never again depends on the model routing its iteration
# through test_program (135a2760 lost 35 candidate versions to a run_python
# self-test loop and died context_full with an empty registry).
# ---------------------------------------------------------------------------

def test_auto_capture_salvages_never_tested_session():
    """The smoke-#10 loss scenario: the model writes a correct program, never
    calls test_program or submit, and the session ends — the auto capture
    alone must carry it into the attempts. The no-empty-hands guard must NOT
    fire: the registry isn't empty, the harness already holds the fact."""
    task = _task_transpose("synthetic_auto_salvage")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=TRANSPOSE),
        {"content": "DONE"},   # ends immediately: registry has the auto entry
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert mock.calls == 2
    assert [c.tier for c in result.registry] == ["auto"]
    assert result.registry[0].all_train_verified
    assert result.n_auto_captures == 1
    assert result.any_train_verified
    assert result.attempts[0][0] == TEST_ANSWER


def test_auto_capture_is_silent_and_tracks_failing_versions():
    """Result text of write_file/edit_file is byte-identical to the
    no-capture contract (no verification report leaks), while each distinct
    version — failing included — lands in the registry."""
    task = _task_transpose("synthetic_auto_silent")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=IDENTITY_FILE),  # 0/2
        _call("edit_file", path="transform.py",
              old="    return grid", new="    return np.asarray(grid).T"),  # 2/2
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    tr = _tool_results(result)
    n_bytes = len(IDENTITY_FILE.encode("utf-8"))
    assert tr[0]["content"] == f"wrote {n_bytes} bytes to transform.py"  # no report appended
    assert "@@" in tr[1]["content"]                                     # plain diff, nothing else
    assert "reproduced" not in tr[0]["content"] and "reproduced" not in tr[1]["content"]
    assert [c.tier for c in result.registry] == ["auto", "auto"]
    assert [c.all_train_verified for c in result.registry] == [False, True]
    assert result.n_auto_captures == 2
    # best-ranked verified auto candidate feeds attempt 1
    assert result.attempts[0][0] == TEST_ANSWER


def test_auto_capture_dedupes_identical_bytes_and_skips_non_candidates():
    task = _task_transpose("synthetic_auto_dedupe")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("write_file", path="transform.py", content=TRANSPOSE),   # same bytes: no new entry
        _call("write_file", path="notes.md", content="def transform ideas..."),  # not .py
        _call("write_file", path="helper.py", content="def helper():\n    return 1\n"),  # no transform
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert [c.tier for c in result.registry] == ["auto"]
    assert result.n_auto_captures == 1


def test_auto_capture_screened_by_submit_guard():
    """The silent path must not be laxer than the loud one: a program the
    AST guard would reject at submit (grid literal / lookup table) never
    enters the registry through a write."""
    task = _task_transpose("synthetic_auto_guarded")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=GRID_LITERAL_30),
        _call("write_file", path="lookup.py", content=LOOKUP_TABLE),
        {"content": "DONE"},   # empty registry -> guard, then a second DONE ends
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert result.registry == []
    assert result.n_auto_captures == 0
    assert result.attempts == [[None, None]]


def test_auto_capture_disabled_by_config():
    task = _task_transpose("synthetic_auto_off")
    mock = MockLLM([
        _call("write_file", path="transform.py", content=TRANSPOSE),
        {"content": "DONE"},   # registry empty again -> guard fires
        {"content": "DONE"},
    ])
    result = asyncio.run(run_session(task, mock, _cfg(auto_capture=False)))
    assert result.registry == []
    assert result.n_auto_captures == 0


def test_task_error_records_traceback_text():
    """Smoke #10: a task died and its exception went to a stderr nobody
    kept. A mid-session transport failure must land in error_text while the
    registry still feeds the attempts."""
    class _ExplodingLLM(MockLLM):
        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None):
            if self.calls >= 1:
                raise RuntimeError("transport exploded mid-session")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget)

    task = _task_transpose("synthetic_error_text")
    mock = _ExplodingLLM([_call("write_file", path="transform.py", content=TRANSPOSE)])
    result = asyncio.run(run_session(task, mock, _cfg()))
    assert result.end_reason == "task_error"
    assert "RuntimeError" in result.error_text
    assert "transport exploded mid-session" in result.error_text
    assert "Traceback" in result.error_text
    # durable work still selected despite the death
    assert result.attempts[0][0] == TEST_ANSWER
    # non-error sessions keep the field empty (checked on the happy fixture
    # implicitly via asdict round-trips elsewhere; direct check here)
    assert result.registry[0].tier == "auto"


def test_context_refusal_with_room_for_the_prompt_recalibrates_instead_of_cutting():
    """Run 4, abc82100: the reply's allowance came out 1 token over the window (the prompt estimate ran
    low); the old recovery cut the history three times and ended the session. The server names the
    prompt's real size: recalibrate and ask for less, keeping the history."""
    class _CtxErr(Exception):
        status_code = 400

    class _OverLLM(MockLLM):
        asks = []

        async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, **kw):
            self.asks.append(max_tokens)
            if len(self.asks) == 1:
                from arc.agent.session import _est_text_tokens   # (the server counts the tool schemas too)
                real = int(1.5 * (estimate_prompt_tokens(messages) + _est_text_tokens(json.dumps(tools))))
                raise _CtxErr(f"Error code: 400 - This model's maximum context length is 8192 tokens. However, "
                              f"you requested {max_tokens} output tokens and your prompt contains at least "
                              f"{real} input tokens, for a total of at least {real + max_tokens} tokens.")
            return await super().chat_tools(messages, max_tokens, tools=tools, budget=budget, **kw)

    task = _task_transpose("synthetic_ctx_refusal")
    mock = _OverLLM([_call("write_file", path="transform.py", content=TRANSPOSE), _call("submit"),
                     {"content": "DONE"}])
    result = asyncio.run(run_session(task, mock, _cfg(max_model_len=32768, max_completion_tokens=65536)))
    assert not [t for t in result.trims if t["kind"] == "cut"]          # the history kept
    assert mock.asks[1] < mock.asks[0]                                  # a smaller reply asked for
    assert result.end_reason != "task_error" and result.attempts[0][0] == TEST_ANSWER
    from arc.agent.session import _prompt_tokens_from_error
    assert _prompt_tokens_from_error(Exception("... your prompt contains at least 60267 input tokens")) == 60267
    assert _prompt_tokens_from_error(Exception("requested 9000 tokens (7000 in the messages, 2000 in")) == 7000
    assert _prompt_tokens_from_error(Exception("too long")) is None


# ---------------------------------------------------------------------------
# TIME-BOUNDED TURNS: budget_seconds gates entry to a turn, but the turn
# itself must also be bounded or one 64k generation outlives the whole
# budget (measured on L4x4: tasks overran their wall cap 1.7-2.0x, which
# starves the tail of a fixed-deadline queue).
# ---------------------------------------------------------------------------

class _SlowLLM(MockLLM):
    """MockLLM that burns real wall time per call and records the per-turn
    token cap the session asked it for."""

    def __init__(self, script, seconds_per_call):
        super().__init__(script)
        self.seconds_per_call = seconds_per_call
        self.asks = []

    async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None):
        self.asks.append(max_tokens)
        await asyncio.sleep(self.seconds_per_call)
        return await super().chat_tools(messages, max_tokens, tools=tools,
                                        budget=budget)


def test_slow_turns_never_end_the_session_early():
    """The SOFT half is gone (2026-10-20): it clamped each turn to (time left x the session's measured tokens/s) and
    ended the session below min_turn_tokens -- 3a25b0d8 ended with 6,900 of its 7,200 s left after one slow first
    call. Slow turns with short replies now keep the full reply room; only the time itself ends a session."""
    task = _task_transpose("synthetic_turn_clamp")
    mock = _SlowLLM([_call("write_file", path="a.txt", content="x"), _call("write_file", path="b.txt", content="y"),
                     _call("write_file", path="c.txt", content="z"), {"content": "DONE"}], seconds_per_call=0.4)
    result = asyncio.run(run_session(task, mock, _cfg(budget_seconds=20.0, max_turns=50)))
    assert result.end_reason != "budget_seconds", result.end_reason
    assert len(mock.asks) >= 4 and len(set(mock.asks)) == 1, mock.asks   # every turn: the same full room


def test_hung_turn_cannot_outlive_its_time_slice():
    """HARD half: if the rate estimate is wrong and a turn runs long anyway,
    wait_for ends the session at its budget. One turn is discarded; the
    registry (server-verified candidates) is untouched and still selected
    over, so nothing durable is lost."""
    task = _task_transpose("synthetic_turn_wall")
    mock = _SlowLLM([_call("run_python", code="x = 1")], seconds_per_call=60.0)
    t0 = time.monotonic()
    result = asyncio.run(run_session(task, mock, _cfg(budget_seconds=5.0, turn_overrun_grace_s=1.0)))
    elapsed = time.monotonic() - t0
    assert result.end_reason == "budget_seconds"
    assert elapsed < 30.0, elapsed          # not the 60s the turn asked for
    assert len(mock.asks) == 1, mock.asks
    assert result.attempts and len(result.attempts[0]) == 2


def test_unbounded_budget_leaves_turns_unclamped():
    """No budget_seconds -> no wait_for, no clamp: the turn still gets the
    full max_completion_tokens headroom (the e87109e9 regression guard)."""
    task = _task_transpose("synthetic_turn_unbounded")
    mock = _SlowLLM([_call("run_python", code="x = 1"), {"content": "DONE"}],
                    seconds_per_call=0.0)
    asyncio.run(run_session(task, mock, _cfg(
        budget_seconds=None, max_completion_tokens=65536)))
    assert mock.asks[0] == 65536, mock.asks


# ---------------------------------------------------------------------------
# COMMIT NUDGE: sessions that never write_file get budget-triggered pushes.
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# SUBMISSION RUNNER BUDGET: time early finishers leave flows to later tasks.
# ---------------------------------------------------------------------------

def test_gate_order_and_breaks():
    """The gate's pick: tasks not started (in order), then the fewest tokens generated, then the longest
    waiting; a holder gives its slot up only at a break, after at least one turn, to a task picked before it."""
    from arc.agent.gate import Gate
    g = Gate(1, time.time() + 100, quantum=10)
    a, b, c = g.register("a"), g.register("b"), g.register("c")
    assert asyncio.run(g.acquire(a)) and a.holding and g.free == 0
    b.started, b.spent, b.waiting, b.wait_seq = True, 50, True, 1
    c.waiting, c.wait_seq = True, 2
    assert g._next() is c                      # not started yet goes first ...
    c.waiting = False
    assert g._next() is b                      # ... then the fewest tokens
    assert not g.should_yield(a, trimmed=True)        # no turn since it got the slot
    g.charge(a, 5)
    assert not g.should_yield(a, trimmed=False)       # no break: 5 < quantum 10
    assert not g.should_yield(a, trimmed=True)        # a break, but b (50 tok) is not before a (5)
    g.charge(a, 60)
    assert g.should_yield(a, trimmed=False)           # quantum used up, b (50) before a (65)
    asyncio.run(g.release(a))
    assert g.free == 1 and not a.holding
    # no model call starts after the deadline
    late = Gate(1, time.time() - 1)
    assert asyncio.run(late.acquire(late.register("x"))) is False


def test_gate_never_yields_with_negative_quantum():
    """quantum < 0: a holder keeps its slot through trims and any token count, even with a task not started
    waiting (the slot goes on when the session ends)."""
    from arc.agent.gate import Gate
    g = Gate(1, time.time() + 100, quantum=-1)
    a, b = g.register("a"), g.register("b")
    assert asyncio.run(g.acquire(a))
    b.waiting, b.wait_seq = True, 1                   # not started: would go first under quantum 0
    g.charge(a, 10**6)
    assert not g.should_yield(a, trimmed=True)
    assert not g.should_yield(a, trimmed=False)
    asyncio.run(g.done(a))
    assert g.free == 1 and g._next() is b


def test_schedule_tasks_share_and_gate():
    """schedule_tasks: share hands each task its budget at start (an early finisher's time flows on);
    gate runs every task with budget None through one Gate."""
    from arc.agent.gate import WRAP_UP_S, schedule_tasks
    now = time.time()
    seen = []

    async def instant(task, budget, gate, ticket):
        seen.append((task, budget, gate, ticket))
        return task

    out = asyncio.run(schedule_tasks(["a", "b", "c"], instant, 1, now + 3000, "share"))
    assert out == ["a", "b", "c"]
    b = [x[1] for x in seen]
    assert b[0] == pytest.approx(1000, abs=2) and b[1] == pytest.approx(1500, abs=2)
    assert b[2] == pytest.approx(3000 - WRAP_UP_S, abs=2)   # the last one: everything left
    # behind schedule: a task that would get under a minute is skipped (None)
    assert asyncio.run(schedule_tasks(["a"], instant, 1, time.time() + 100, "share")) == [None]
    seen.clear()

    async def gated(task, budget, gate, ticket):
        assert budget is None and gate is not None
        ok = await gate.acquire(ticket)
        gate.charge(ticket, 10)
        await gate.done(ticket)
        return ok

    assert asyncio.run(schedule_tasks(["a", "b", "c"], gated, 2, time.time() + 3000, "gate")) == [True] * 3


RIVAL = ("import numpy as np\ndef transform(grid):\n    g = np.asarray(grid)\n"
         "    return g.T if g[0, 0] < 9 else g[::-1].T")   # fits both training pairs, another test answer
RIVAL_ANSWER = [[2, 9], [3, 1]]


def test_gate_tail_repeats_rank_after_originals():
    """TAIL REPEATS in the gate: no idle slot while an original is unstarted or waiting; a registered repeat
    holds its slot claim; a waiting original goes before a repeat however much it spent, and a holding repeat
    gives its slot back at its next break."""
    from arc.agent.gate import Gate
    g = Gate(2, time.time() + 100)
    a, b = g.register("a"), g.register("b")
    assert g.idle_slots() == 0
    assert asyncio.run(g.acquire(a)) and asyncio.run(g.acquire(b)) and g.idle_slots() == 0
    asyncio.run(g.done(a))
    assert g.idle_slots() == 1
    r = g.register("a", repeat=True)
    assert g.idle_slots() == 0
    assert asyncio.run(g.acquire(r)) and r.holding
    g.charge(r, 5)
    asyncio.run(g.release(b))
    b.waiting, b.wait_seq, b.spent = True, 7, 10 ** 6
    assert g._next() is b and g.idle_slots() == 0
    assert g.should_yield(r, trimmed=True)


def test_tail_candidates_and_merge_repeat(tmp_path):
    """The tail's order (50-250k, 0-25k, 25-50k, >250k; the most tokens first within a band, 2026-11-01), the fit
    (a first session longer than the time left is not repeated) and the merge (a differing answer takes attempt 2;
    equal to attempt 1, or None: nothing changes)."""
    import kaggle_session_run as K
    toks = {"short": 20_000, "small": 40_000, "mid": 70_000, "a": 120_000, "b": 140_000, "long": 200_000,
            "huge": 400_000}
    assert K.tail_candidates(toks, set()) == ["long", "b", "a", "mid", "short", "small", "huge"]
    assert K.tail_candidates(toks, {"long", "a"}) == ["b", "mid", "short", "small", "huge"]
    secs = {tid: tok / 25 for tid, tok in toks.items()}   # 25 tok/s: long 8000 s, mid 2800 s, short 800 s
    assert K.tail_candidates(toks, set(), secs, 3000.0) == ["mid", "short", "small"]
    assert K.tail_candidates(toks, set(), secs, 500.0) == []
    sub = tmp_path / "submission.json"
    sub.write_text(json.dumps({"t": [{"attempt_1": [[1]], "attempt_2": [[1]]},
                                     {"attempt_1": [[2]], "attempt_2": [[3]]}]}))
    assert K.merge_repeat(str(sub), "t", [[[1]], [[4]]]) == 1
    assert json.loads(sub.read_text())["t"] == [{"attempt_1": [[1]], "attempt_2": [[1]]},
                                                {"attempt_1": [[2]], "attempt_2": [[4]]}]
    assert K.merge_repeat(str(sub), "t", [None, [[4]]]) == 0 and K.merge_repeat(str(sub), "x", [[[5]]]) == 0


class _BySession(MockLLM):
    """Answers each session from its own conversation (any interleaving): a task's first session writes the
    transpose, its second (the repeat -- the same prompt, nothing handed over) the rival program; then submits."""

    def __init__(self):
        super().__init__([])
        self.sessions: dict = {}

    async def chat_tools(self, messages, max_tokens, **kw):
        key = json.dumps(messages[1]["content"])
        n = sum(1 for m in messages if m.get("role") == "assistant")
        if n == 0:
            self.sessions[key] = self.sessions.get(key, 0) + 1
        program = TRANSPOSE if self.sessions[key] == 1 else RIVAL
        steps = [_call("write_file", path="transform.py", content=program), _call("submit"), {"content": "DONE"}]
        self.script, self.calls = [steps[min(n, 2)]], 0
        return await super().chat_tools(messages, max_tokens, **kw)


def test_run_pass_tail_repeats_fill_attempt_2(tmp_path, monkeypatch):
    """kaggle_session_run --tail-repeats end to end on the single-submit harness: two tasks, two slots; once both
    originals finished, each gets a fresh second session (the same intro as its first: no handoff) whose accepted,
    different answer becomes attempt 2; attempt 1 stays the original's."""
    import kaggle_session_run as K
    monkeypatch.setattr(K, "TAIL_ORDER", ((0, float("inf")),))
    monkeypatch.setattr(K, "TAIL_POLL_S", 0.05)
    tasks = {t.task_id: t for t in (_task_transpose("tail_a"), _task_transpose("tail_b"))}
    sub = tmp_path / "submission.json"
    sub.write_text(json.dumps({tid: [{"attempt_1": [[0]], "attempt_2": [[0]]}] for tid in tasks}))
    llm = _BySession()
    verdict = asyncio.run(K.run_pass(tasks, llm, _cfg(), 2, str(tmp_path / "wd"), str(sub), time.time() + 600,
                                     "t", schedule="gate", tail_repeats=True, tail_min_left_s=0.0))
    assert verdict == {"tail_a": True, "tail_b": True}
    out = json.loads(sub.read_text())
    assert all(out[tid][0] == {"attempt_1": TEST_ANSWER, "attempt_2": RIVAL_ANSWER} for tid in tasks)
    assert sorted(llm.sessions.values()) == [2, 2]                 # one repeat per task
    intros = [p[:2] for p in llm.prompts if sum(1 for m in p if m.get("role") == "assistant") == 0]
    assert len(intros) == 4 and len({json.dumps(i) for i in intros}) == 2   # a repeat's prompt = its first's
    assert os.path.isdir(os.path.join(str(tmp_path / "wd"), "_repeat"))


def test_run_pass_tail_repeats_are_single_submit_after_a_2submit_pass(tmp_path, monkeypatch):
    """--submits 2 for the first pass (2026-11-01): the originals get the two-submission prompt and keep their session
    after the first accepted submit (the mock then replies DONE); the tail repeats are single submit -- the
    one-submission prompt, the same task intro (no handoff) -- and their differing answer still becomes attempt 2."""
    import kaggle_session_run as K
    monkeypatch.setattr(K, "TAIL_ORDER", ((0, float("inf")),))
    monkeypatch.setattr(K, "TAIL_POLL_S", 0.05)
    tasks = {t.task_id: t for t in (_task_transpose("tail2_a"), _task_transpose("tail2_b"))}
    sub = tmp_path / "submission.json"
    sub.write_text(json.dumps({tid: [{"attempt_1": [[0]], "attempt_2": [[0]]}] for tid in tasks}))
    llm = _BySession()
    verdict = asyncio.run(K.run_pass(tasks, llm, _cfg(submits=2), 2, str(tmp_path / "wd"), str(sub),
                                     time.time() + 600, "t", schedule="gate", tail_repeats=True, tail_min_left_s=0.0))
    assert verdict == {"tail2_a": True, "tail2_b": True}
    out = json.loads(sub.read_text())
    assert all(out[tid][0]["attempt_1"] == TEST_ANSWER and out[tid][0]["attempt_2"] == RIVAL_ANSWER for tid in tasks)
    intros = [p[:2] for p in llm.prompts if sum(1 for m in p if m.get("role") == "assistant") == 0]
    systems = [i[0]["content"] for i in intros]
    assert len(intros) == 4
    assert sum("You have two submissions" in s for s in systems) == 2      # the originals
    assert sum("You have one submission" in s for s in systems) == 2       # the repeats
    assert len({json.dumps(i[1]) for i in intros}) == 2                    # each repeat's task intro = its first's


def test_run_pass_token_cap_ends_sessions_and_skips_their_repeats(tmp_path, monkeypatch):
    """TOKEN CAP (2026-11-01): cfg.budget_tokens reaches every session of the pass -- the cap ends each one at its
    second turn's start (budget_tokens), and a session the cap ended gets no tail repeat."""
    import kaggle_session_run as K
    monkeypatch.setattr(K, "TAIL_ORDER", ((0, float("inf")),))
    monkeypatch.setattr(K, "TAIL_POLL_S", 0.05)
    tasks = {t.task_id: t for t in (_task_transpose("cap_a"), _task_transpose("cap_b"))}
    sub = tmp_path / "submission.json"
    sub.write_text(json.dumps({tid: [{"attempt_1": [[0]], "attempt_2": [[0]]}] for tid in tasks}))
    llm = _BySession()
    asyncio.run(K.run_pass(tasks, llm, _cfg(budget_tokens=1), 2, str(tmp_path / "wd"), str(sub), time.time() + 600,
                           "t", schedule="gate", tail_repeats=True, tail_min_left_s=0.0))
    assert sorted(llm.sessions.values()) == [1, 1]                 # no repeats
    assert len(llm.prompts) == 2                                   # one turn each: the cap ended them
    assert not os.path.isdir(os.path.join(str(tmp_path / "wd"), "_repeat"))


def test_run_pass_token_cap_reaches_the_tail_repeats(tmp_path, monkeypatch):
    """TOKEN CAP in both passes: under a cap the originals finish (2-submit), and their tail repeats run with the same
    budget_tokens (single submit) -- every session of the run sees the cap."""
    import kaggle_session_run as K
    monkeypatch.setattr(K, "TAIL_ORDER", ((0, float("inf")),))
    monkeypatch.setattr(K, "TAIL_POLL_S", 0.05)
    seen, real = [], K.run_session

    async def spy(task, llm, cfg, **kw):
        res = await real(task, llm, cfg, **kw)
        seen.append(("_repeat" in kw["workdir"], cfg.budget_tokens, cfg.submits, res.end_reason))
        return res
    monkeypatch.setattr(K, "run_session", spy)
    tasks = {t.task_id: t for t in (_task_transpose("capr_a"), _task_transpose("capr_b"))}
    sub = tmp_path / "submission.json"
    sub.write_text(json.dumps({tid: [{"attempt_1": [[0]], "attempt_2": [[0]]}] for tid in tasks}))
    asyncio.run(K.run_pass(tasks, _BySession(), _cfg(budget_tokens=10 ** 6, submits=2), 2, str(tmp_path / "wd"),
                           str(sub), time.time() + 600, "t", schedule="gate", tail_repeats=True, tail_min_left_s=0.0))
    assert sorted(s[:3] for s in seen) == [(False, 10 ** 6, 2)] * 2 + [(True, 10 ** 6, 1)] * 2
    assert all(s[3] != "budget_tokens" for s in seen)


def test_main_passes_budget_tokens(tmp_path, monkeypatch):
    """--budget-tokens N -> SessionConfig.budget_tokens = N for the pass (0, the default: None = no cap)."""
    import kaggle_session_run as K
    seen = []

    async def fake_run_pass(tasks, llm, cfg, *a, **kw):
        seen.append(cfg)
        return {}
    monkeypatch.setattr(K, "run_pass", fake_run_pass)
    monkeypatch.setattr(K, "load_tasks", lambda path: {})
    monkeypatch.setattr(K, "OpenAICompat", lambda **kw: None)
    base = ["kaggle_session_run.py", "--challenges", "c.json", "--sub", str(tmp_path / "submission.json"),
            "--deadline-ts", str(time.time() + 60)]
    for extra in (["--budget-tokens", "300000", "--submits", "2"], []):
        monkeypatch.setattr(K.sys, "argv", base + extra)
        K.main()
    assert [(c.budget_tokens, c.submits) for c in seen] == [(300000, 2), (None, 1)]


def test_session_gives_its_slot_up_banks_and_resumes(tmp_path):
    """THE GATE end to end: two sessions, one slot, quantum 1 -- the first gives its slot to the task not
    started yet after its first turn (banking its answers), waits, gets it back and finishes; both solve."""
    from arc.agent.gate import Gate
    gate = Gate(1, time.time() + 600, quantum=1)
    tickets = [gate.register(tid) for tid in ("first", "second")]
    banks = []

    def script():
        return MockLLM([_call("write_file", say="the rule is a transpose", path="transform.py",
                              content=TRANSPOSE),
                        _call("submit", say="it reproduces both pairs"),
                        {"content": "DONE"}])

    async def both():
        return await asyncio.gather(*(
            run_session(_task_transpose(t.task_id), script(), _cfg(), workdir=str(tmp_path / t.task_id),
                        gate=gate, ticket=t, on_bank=lambda att, t=t: banks.append((t.task_id, att)))
            for t in tickets))

    first, second = asyncio.run(both())
    # first: turn 1 (write) -> yields to the task not started yet, banking the auto-captured answer; second:
    # turn 1, turn 2 (submit: accepted -> single submit ends it, the slot goes back); first resumes and submits
    assert first.n_yields == 1 and second.n_yields == 0 and first.t_wait > 0
    assert banks == [("first", [[TEST_ANSWER, None]])]
    assert [t.turns for t in tickets] == [2, 1]   # (slot acquisitions: first twice, second once -- it never yields)
    for r in (first, second):
        assert r.solved_by_submit and r.attempts[0][0] == TEST_ANSWER
        assert r.end_reason == "solved_submit"
    assert gate.free == 1 and all(t.finished and not t.holding for t in tickets)
    # a session that never gets a slot before the deadline: no sandbox, no answers
    late = Gate(1, time.time() - 1)
    res = asyncio.run(run_session(_task_transpose("late"), script(), _cfg(), workdir=str(tmp_path / "late"),
                                  gate=late, ticket=late.register("late")))
    assert res.end_reason == "not_started" and res.attempts == [[None, None]] and res.n_llm_calls == 0


def test_task_budget_is_arcagi3_share():
    """arcagi3's Scheduler "share": (slots x time left - what running tasks still hold) / tasks not started."""
    from arc.agent.gate import task_budget
    window, n, conc = 11 * 3600 + 50 * 60, 240, 16
    static = window * conc / n                                  # 2840 s
    # the first 16 start together: each gets the static share (each one's hold is subtracted for the next)
    held = 0.0
    for k in range(conc):
        b = task_budget(window, conc, n - k, held)
        assert b == pytest.approx(static)
        held += b
    # 10 min in, one of them finished (the 15 others hold 2240 s each): the 17th inherits a slice of it
    left = window - 600
    b17 = task_budget(left, conc, n - conc, 15 * (static - 600))
    assert b17 == pytest.approx((conc * left - 15 * (static - 600)) / (n - conc)) and b17 > static
    # behind schedule there is no floor: the shares shrink evenly instead of the tail being dropped
    assert task_budget(3600, conc, 140, 16 * 1000) == pytest.approx((16 * 3600 - 16000) / 140)
    # never past the deadline (60 s kept for the wrap-up); the last task alone gets everything left
    assert task_budget(7200, conc, 1, 0.0) == 7140
    assert task_budget(7200, conc, 0, 0.0) == 7140             # (no division by zero)
    # an optional per-task cap
    assert task_budget(window, conc, 1, 0.0, cap=300) == 300


def test_gridlib_always_preloaded(tmp_path):
    """(gridlib off retired 2026-10-16) every python call and checked program has gridlib, show, np and ndimage;
    the system prompt ends with the gridlib reference, its Images group included."""
    task = _task_transpose("synthetic_gridlib_always")
    mock = MockLLM([
        _call("run_python", code="import builtins\nprint(sorted(n for n in ('gridlib', 'show', 'np', 'ndimage') "
                                 "if hasattr(builtins, n)))"),
        _call("write_file", path="transform.py",
              content="def transform(grid):\n    return gridlib.crop(grid, (0, 0, 0, 0))\n"),
        _call("test_program"),
        {"content": "DONE"}])
    result = asyncio.run(run_session(task, mock, _cfg()))
    tr = _tool_results(result, saved_footer=False)
    assert tr[0]["content"].strip() == "['gridlib', 'ndimage', 'np', 'show']"
    assert "NameError" not in tr[2]["content"]
    system = build_intro("t", [([[1]], [[2]])], [[[3]]])[0]["content"]
    assert system.rstrip().endswith("render two grids side by side to a PNG and return its path") \
        and "gridlib.save_png(" in system


def test_rule_priors_merged_into_the_rule_section():
    """(tips switch retired 2026-10-16) the measured priors sit in "# The rule" as one "Usually, not always"
    bullet; the rich set's extras are not there."""
    system = build_intro("t", [([[1]], [[2]])], [[[3]]])[0]["content"]
    rule = system[system.index("# The rule"):system.index("# Method")]
    assert "- Usually, not always: colour 0 (black) is the background" in rule and "whole objects" in rule
    assert "is often a key" not in system and "# Tips" not in system


def test_preview_images_message_after_the_task_text(tmp_path):
    """preview_images: the first request carries the training pairs' pictures in a user message of its own
    right after the (unchanged) task message; off: no image part anywhere in the first request."""
    class _Recording(MockLLM):
        first = None

        async def chat_tools(self, messages, *args, **kwargs):
            if self.first is None:
                self.first = [dict(m) for m in messages]
            return await super().chat_tools(messages, *args, **kwargs)

    task = _task_transpose("synthetic_preview")
    for on in (True, False):
        wd = materialize_task(str(tmp_path / ("on" if on else "off")), task)
        mock = _Recording([{"content": "DONE"}] * 4)
        asyncio.run(run_session(task, mock, _cfg(preview_images=on), workdir=wd))
        msgs = mock.first
        assert msgs[1]["role"] == "user" and isinstance(msgs[1]["content"], str)   # the task text, as before
        if on:
            m = msgs[2]
            assert m["role"] == "user" and isinstance(m["content"], list)
            assert sum(p.get("type") == "image_url" for p in m["content"]) == len(task.train)
            assert "images/example1_pair.png" in m["content"][0]["text"]
        else:
            assert not any(isinstance(m.get("content"), list) for m in msgs)



def test_grid_runs_list_under_sparse_task_grids():
    """harness-runs: a runs list under every task grid that is >= 75% one colour (and the prompt sentence about
    it), none under a denser grid; grid_runs=False is the v12 task text; the feedback question names the list.
    (2026-10-16 CLEAN: build_intro's default = the shipped grid_runs=True)"""
    from arc.agent import session as S
    sparse = [[0] * 12 for _ in range(12)]
    sparse[3][4] = sparse[3][5] = sparse[3][6] = 2
    sparse[7][9] = 5
    dense = [[(r * 3 + c) % 4 for c in range(12)] for r in range(12)]
    on = S.build_intro("t", [(sparse, dense)], [sparse], grid_runs=True)
    off = S.build_intro("t", [(sparse, dense)], [sparse], grid_runs=False)
    assert on == S.build_intro("t", [(sparse, dense)], [sparse])
    user = on[1]["content"]
    assert user.count("Runs per row (colour 0, the background, not listed):") == 2   # example input + test input
    assert "r 3: 4-6:2\nr 7: 9:5" in user   # (row numbers padded to the widest, as in the digit rows)
    assert "Runs per row" not in off[1]["content"]
    assert S._grid_runs(dense) == ""
    assert "a runs list gives each row's runs" in on[0]["content"]
    assert "a runs list gives each row's runs" not in off[0]["content"]
    assert on[0]["content"].count("every column's units digit). Under a grid that is at least 75% one colour") == 1
    assert "every column's units digit). Take positions from those numbers" in off[0]["content"]
    fb = S._FEEDBACK_REQUEST.replace(S._FEEDBACK_GRIDS, S._FEEDBACK_GRIDS_RUNS)
    assert "a list of each row's runs" in fb and fb.count("How would you prefer them formatted") == 1


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGALRM"), reason="the soft timeout needs SIGALRM (Linux)")
def test_verify_soft_timeout_reports_where_the_program_was():
    """harness-runs: a program about to time out in the verify job is stopped where it is -- the examples
    already checked keep their result, the running one names its line (with source), later ones are not run;
    a file whose top-level code loops is reported the same way."""
    from arc.agent import session as S
    g = [[1, 2], [3, 4]]
    src = ("def transform(grid):\n"
           "    if grid[0][0] == 5:\n"
           "        print('looping now')\n"
           "        while True:\n"
           "            pass\n"
           "    return grid\n")
    pairs = [(g, g), ([[5, 0], [0, 0]], g), (g, g)]
    out = S._exec_verify_job(src, pairs, timeout=2.6)
    assert out["timed_out_at"] == 1
    assert out["pairs"][0]["ok"] and out["pairs"][0]["error"] is None
    err = out["pairs"][1]["error"]
    assert err.startswith("timeout: stopped after") and "while True" in err and 'File "<program>", line 4' in err
    assert out["pairs"][1]["printed"].strip() == "looping now"
    assert out["pairs"][2]["error"].startswith("not run: the time limit ran out while the program was on input 2")
    out = S._exec_verify_job("x = 0\nwhile True:\n    x += 1\n", pairs, timeout=2.6)
    assert "loading the file (its top-level code) was running here" in out["compile_error"]
    assert "x += 1" in out["compile_error"] or "while True" in out["compile_error"]
    assert "_fire" not in err and "_SoftTimeout" not in err   # (the harness's alarm frame left out)
    out = S._exec_verify_job(src.replace("== 5", "== 9"), pairs, timeout=2.6)   # no timeout: unchanged
    assert "timed_out_at" not in out and all(p["error"] is None for p in out["pairs"])
    assert [p["ok"] for p in out["pairs"]] == [True, False, True]


@pytest.mark.skipif(not hasattr(__import__("signal"), "SIGALRM"), reason="the soft timeout needs SIGALRM (Linux)")
def test_test_program_timeout_report_keeps_checked_examples(tmp_path):
    """harness-runs: test_program on a program that loops on the second example, through the real session pool:
    the report keeps example 1, shows where example 2 was stuck (its source line) and what it printed."""
    loop = ("import numpy as np\n"
            "def transform(grid):\n"
            "    g = np.asarray(grid)\n"
            "    if g[0, 0] == 5:\n"
            "        print('second example, looping')\n"
            "        while True:\n"
            "            g = g + 0\n"
            "    return g.T\n")
    script = [_call("write_file", path="transform.py", content=loop), _call("test_program"), {"content": "DONE"}]
    result = asyncio.run(run_session(_task_transpose("synthetic_soft_timeout"), MockLLM(script),
                                     _cfg(verify_timeout=4.0), workdir=str(tmp_path / "w")))
    rep = _tool_results(result)[1]["content"]
    assert "1/2 training pairs reproduced" in rep, rep
    # (the alarm lands on the loop's header or its body: either line, with its source)
    assert "timeout: stopped after" in rep and ("while True:" in rep or "g = g + 0" in rep), rep
    assert "example 1: MATCH" in rep and "second example, looping" in rep, rep


# --- 2-SUBMIT (SessionConfig.submits = 2, user 2026-11-01: "try 2submit version of this harness"): v18's two-slot
# protocol and wording on the current harness; the default (1) stays the single-submit text byte for byte.
from arc.agent import session as _S  # noqa: E402


def test_two_submit_canonical_trace():
    # v18's CANONICAL two-slot trace: write -> failing test -> edit -> passing test -> submit (slot 1, the session
    # continues) -> second theory -> test -> submit (slot 2) -> session complete.
    task = _task_transpose("synthetic_two_submit")
    script = [
        _call("write_file", path="transform.py", content=IDENTITY_FILE),
        _call("test_program"),
        _call("edit_file", path="transform.py", old="    return grid", new="    return np.asarray(grid).T"),
        _call("test_program"),
        _call("submit"),                 # slot 1 accepted -- the session continues
        _call("write_file", path="b.py", content=TRANSPOSE_B),
        _call("test_program", path="b.py"),
        _call("submit", path="b.py"),    # slot 2 accepted -- the session ends
    ]
    mock = MockLLM(script)
    result = asyncio.run(run_session(task, mock, _cfg(submits=2)))
    assert result.end_reason == "solved_submit" and result.solved_by_submit
    assert result.n_submit == 2 and mock.calls == len(script)
    subs = [m["content"] for m in _tool_results(result) if "submission" in m["content"]]
    assert "accepted as your FIRST submission" in subs[0] and "reply DONE" in subs[0], subs[0]
    assert "second submission accepted; session complete" in subs[1], subs[1]
    assert result.attempts[0][0] == TEST_ANSWER


def test_two_submit_duplicate_resubmit_ends_the_session():
    task = _task_transpose("synthetic_two_submit_dup")
    script = [
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        _call("submit"),                 # the same program again -- ends the session
        _call("run_python", code="print(1)"),
    ]
    mock = MockLLM(script)
    result = asyncio.run(run_session(task, mock, _cfg(submits=2)))
    assert result.end_reason == "solved_submit" and result.n_submit == 2 and mock.calls == 3
    assert "this exact program was already accepted; session complete" in _tool_results(result)[-1]["content"]


def test_two_submit_wording_and_single_submit_unchanged():
    pairs = [([[1, 2]], [[1], [2]])]
    one = _S.build_intro("t", pairs, [[[3, 4]]])[0]["content"]
    two = _S.build_intro("t", pairs, [[[3, 4]]], submits=2)[0]["content"]
    assert one.startswith(_S.SESSION_SYSTEM_PROMPT[:200])
    assert "You have one submission: the first program the submit tool accepts" in one
    assert "You have two submissions; the task is solved if either is right." in two
    assert "submit the simpler, more likely reading first, then the other." in two
    assert "You have one submission" not in two and "Submitting ends the session" not in two
    assert _S._tools_schema() == list(_S.TOOLS_SCHEMA) and _S._tools_schema(1) == list(_S.TOOLS_SCHEMA)
    sub2 = next(t for t in _S._tools_schema(2) if t["function"]["name"] == "submit")["function"]["description"]
    assert sub2.startswith("Deliver a program file as an answer:") and "Two submissions: after the first" in sub2
    assert "One submission" not in sub2
    assert next(t for t in _S.TOOLS_SCHEMA if t["function"]["name"] == "submit")["function"]["description"] \
        .startswith("Deliver a program file as your answer:")   # (the module schema is not modified)


def test_two_submit_state_summary_lists_both_answers(tmp_path):
    task = _task_transpose("synthetic_two_submit_summary")
    script = [
        _call("write_file", path="transform.py", content=TRANSPOSE),
        _call("submit"),
        _call("write_file", path="b.py", content=TRANSPOSE_B),
        _call("submit", path="b.py"),
    ]
    result = asyncio.run(run_session(task, MockLLM(script), _cfg(submits=2)))
    (tmp_path / "transform.py").write_text(TRANSPOSE)    # (the files as submitted: "changed since" stays off)
    (tmp_path / "b.py").write_text(TRANSPOSE_B)
    state = _S._SessionState(None, _cfg(submits=2), {}, [(p.input, p.output) for p in task.train], str(tmp_path))
    state.registry = result.registry
    state.verified_submits = [c.program_src for c in result.registry if c.tier == "submit"]
    text = _S._state_summary(state, [])[0]["content"]
    assert "Accepted answers: transform.py (first answer); b.py (second answer)." in text, text
    state.verified_submits = state.verified_submits[:1]
    assert "Accepted answers: transform.py (first answer); a second answer slot is open." \
        in _S._state_summary(state, [])[0]["content"]
