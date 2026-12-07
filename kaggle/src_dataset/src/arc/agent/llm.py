"""Provider adapters behind one minimal async interface.

`class LLM: async def chat(messages, max_tokens) -> (text, usage,
finish_reason)` where `messages` is an OpenAI-style [{"role", "content"}, ...]
list, `usage` is {"prompt_tokens", "completion_tokens", "total_tokens"}, and
`finish_reason` is a normalized string ("length" when the completion was cut
off by `max_tokens` -- harness.py checks exactly that value to distinguish a
truncated reply from a genuine parse failure -- otherwise the provider's own
reason, or None if the provider/mock doesn't expose one). `budget` is an
additive optional kwarg (not part of the minimal contract call sites rely on
positionally) that gives hard per-task token accounting: pass a shared
`TokenBudget` and it raises `BudgetExceeded` once the running total is over.

OpenAICompat talks to ANY OpenAI-compatible endpoint (vllm or api.openai.com
— same client, different base_url), which is the whole point on Kaggle where
vllm serves the OpenAI chat API. Its constructor also takes an `extra_body`
dict (r6-lite), forwarded verbatim as the SDK's `extra_body` kwarg on every
call — the intended use is
`{"chat_template_kwargs": {"enable_thinking": true/false}}` to override a
thinking-mode proposer's default (its chat template otherwise always opens a
<think> block); see scripts/eval_agentic.py's --enable-thinking. AnthropicLLM
is for the A1 ceiling arm; its
import is guarded so a machine without `anthropic` installed only loses that
one provider, not the module. Anthropic's own stop_reason ("max_tokens") is
normalized to "length" so harness.py never needs provider-specific knowledge.

Tool calling (freeform session harness, arc.agent.session): `chat_tools` is
an ADDITIVE second method — `async def chat_tools(messages, max_tokens, *,
tools=None, budget=None) -> (message_dict, usage, finish_reason)` — where
`messages` may now also contain assistant messages with a "tool_calls" list
and {"role": "tool", "tool_call_id", "content"} results, `tools` is an
OpenAI tools-schema list, and `message_dict` is the assistant reply as a
plain JSON-serializable dict: {"role": "assistant", "content": str|None,
"tool_calls": [{"id", "type": "function", "function": {"name", "arguments"}}]}
(the "tool_calls" key present only when the model called tools; "arguments"
is the raw JSON STRING, exactly as the OpenAI wire format carries it — the
session harness owns decoding it). The plain `chat` contract above is
untouched; harness.py never sees or needs `chat_tools`.

THINKING NORMALIZATION (chat_tools only): reasoning arrives from a server in
one of three shapes — (a) already separated in the response's
`reasoning_content` field (vllm running a reasoning parser), (b) embedded in
`content` as a DANGLING-close prefix "reasoning</think>visible" (Qwen3.8:
its chat template auto-opens the think block inside the prompt, so the
generation carries only the close tag; this is our serving today, no parser
flag), or (c) embedded as classic "<think>reasoning</think>visible" pairs
(Qwen3.6 and other explicit-tag models). `_normalize_thinking` converts all
three AT INGRESS to ONE representation: message["reasoning_content"] holds
the reasoning (key present only when there is any), message["content"] holds
pure visible text. Everything downstream — traces, history strip/resend,
token estimation, DONE detection, soft-landing — sees exactly one shape.
The session harness owns the outbound side: strip_prior_thinking=True drops
the field from outgoing history; False resends it, which Qwen3.8's template
renders natively (it re-wraps `reasoning_content` in <think> tags; note its
preserve_thinking kwarg defaults TRUE and its last-query rule keeps
reasoning for every turn after the last user message regardless).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

try:
    from anthropic import AsyncAnthropic
    _HAS_ANTHROPIC = True
except ImportError:  # pragma: no cover - exercised on machines without the package
    _HAS_ANTHROPIC = False

Message = Dict[str, str]
Usage = Dict[str, int]


def split_thinking(content: str) -> Tuple[str, str]:
    """Split raw model output into (reasoning, visible), handling every
    thinking shape observed in the wild (module docstring: THINKING
    NORMALIZATION): dangling-close "r</think>v" (auto-opened template),
    classic "<think>r</think>v" pairs (multiple pairs concatenate), and an
    unclosed trailing "<think>r" (cap-truncated turn). Text with no think
    tags is all visible. Whitespace inside reasoning is kept verbatim;
    visible parts are joined exactly as they appeared."""
    reasoning_parts: List[str] = []
    visible = content
    close = visible.find("</think>")
    opener = visible.find("<think>")
    if close != -1 and (opener == -1 or opener > close):
        # implicit opener at message start (Qwen3.8 auto-open)
        reasoning_parts.append(visible[:close])
        visible = visible[close + len("</think>"):]
    while True:
        i = visible.find("<think>")
        if i == -1:
            break
        j = visible.find("</think>", i)
        if j == -1:
            # truncated: think runs to end of message
            reasoning_parts.append(visible[i + len("<think>"):])
            visible = visible[:i]
            break
        reasoning_parts.append(visible[i + len("<think>"):j])
        visible = visible[:i] + visible[j + len("</think>"):]
    return "\n".join(p for p in reasoning_parts if p.strip()), visible


def _normalize_thinking(message: dict) -> dict:
    """INGRESS normalization (mutates and returns `message`): move any
    reasoning embedded in content into the `reasoning_content` field so the
    whole pipeline sees one shape. Server-separated reasoning (a parser
    already filled reasoning_content) is kept and content-embedded reasoning
    appends after it (both present = parser handled part of it)."""
    content = message.get("content")
    if isinstance(content, str) and ("<think>" in content or "</think>" in content):
        reasoning, visible = split_thinking(content)
        if reasoning:
            prior = message.get("reasoning_content") or ""
            message["reasoning_content"] = (prior + "\n" + reasoning).strip("\n") \
                if prior else reasoning
        message["content"] = visible
    return message


class BudgetExceeded(Exception):
    """Raised by TokenBudget.charge when a task's token budget is used up."""


class TokenBudget:
    """Shared per-task token counter. One instance per `solve_task` call,
    passed into every `chat(..., budget=...)` so many concurrent tasks can
    share one LLM client without their budgets crossing wires."""

    def __init__(self, max_tokens: Optional[int], mode: str = "total"):
        # mode: "total" (prompt+completion — the constrained harness's
        # convention, where every round is a fresh single-turn prompt) or
        # "completion" (generated tokens only — the freeform session
        # convention: multi-turn history is re-sent every call and, with
        # prefix caching, re-billing it charges sessions for bookkeeping
        # rather than work; smoke #3 showed both thinking arms dying of
        # prompt re-billing at identical budgets).
        self.max_tokens = max_tokens
        self.mode = mode
        self.used = 0

    @property
    def charge_field(self) -> str:
        return "completion_tokens" if self.mode == "completion" else "total_tokens"

    def charge(self, n: int) -> None:
        self.used += n
        if self.max_tokens is not None and self.used > self.max_tokens:
            raise BudgetExceeded(f"token budget exceeded: {self.used}/{self.max_tokens}")


class LLM:
    """Common minimal interface; subclasses implement `chat` (and, for the
    freeform session harness, optionally `chat_tools` — see the module
    docstring's tool-calling contract)."""

    async def chat(self, messages: Sequence[Message], max_tokens: int, *,
                   budget: Optional[TokenBudget] = None) -> Tuple[str, Usage, Optional[str]]:
        raise NotImplementedError

    async def chat_tools(self, messages: Sequence[dict], max_tokens: int, *,
                         tools: Optional[List[dict]] = None,
                         budget: Optional[TokenBudget] = None,
                         tool_choice: Optional[str] = None,
                         extra: Optional[dict] = None) -> Tuple[dict, Usage, Optional[str]]:
        """Tool-calling variant: returns the assistant MESSAGE DICT (possibly
        carrying "tool_calls") instead of bare text. The freeform session
        harness REQUIRES it (native tool calling is its only protocol); only
        providers with native tool-call support implement it. Plain `chat`
        remains for the constrained harness (harness.py)."""
        raise NotImplementedError(f"{type(self).__name__} does not support native tool calling, "
                                  "which the session harness requires")


OUTAGE_SLEEP_MAX = 30.0  # seconds between retries while the server is down


def _outage(e: BaseException) -> bool:
    """A request the server could not take: a refused / reset / dropped connection, or HTTP 5xx (a dead engine
    answers 500 while vLLM's API server stays up -- arcagi3's nr16). Not a timeout: a hung request has already
    waited request_timeout."""
    try:
        import openai
    except ImportError:  # (MockLLM-only machines)
        return False
    if isinstance(e, openai.APITimeoutError):
        return False
    if isinstance(e, openai.APIConnectionError):
        return True
    status = getattr(e, "status_code", None)
    return isinstance(e, openai.APIStatusError) and status is not None and int(status) >= 500


async def _retrying_call(fn, retries: int, base_delay: float, outage_s: float = 0.0,
                         give_up_at: Optional[float] = None):
    """`retries` failures after the first are retried (exponential sleeps). outage_s > 0 (the Kaggle runner, v14):
    a server outage (_outage) is retried until outage_s have passed since its first failure, sleeps capped at
    OUTAGE_SLEEP_MAX, never past give_up_at (epoch s) -- so a watchdog restart of vLLM (~12 min on L4) costs a
    session a pause instead of the task (v12's 1st try / v13 = 10.00: once the server was gone every session ended
    task_error after 3 retries, ~7 s). Outage failures do not count against `retries`."""
    last_exc: Optional[BaseException] = None
    counted = waited = 0
    outage_t0: Optional[float] = None
    while True:
        try:
            return await fn()
        except Exception as e:  # noqa: BLE001 - provider SDK errors are heterogeneous
            status = getattr(e, "status_code", None)
            if status is not None and 400 <= int(status) < 500:
                # Deterministic client errors (context overflow, bad request)
                # cannot be fixed by resending the same request -- smoke #7
                # burned 3 retries on a 400 before surfacing it.
                raise
            last_exc = e
            if outage_s > 0 and _outage(e):
                now = time.time()
                if outage_t0 is None:
                    outage_t0 = now
                    print(f"[llm] server unavailable ({type(e).__name__}): retrying for up to {outage_s:.0f}s",
                          file=sys.stderr, flush=True)
                if now - outage_t0 < outage_s and (give_up_at is None or now < give_up_at):
                    await asyncio.sleep(min(base_delay * 2 ** min(waited, 6), OUTAGE_SLEEP_MAX))
                    waited += 1
                    continue
                break
            if counted == retries:
                break
            await asyncio.sleep(base_delay * (2 ** counted))
            counted += 1
    assert last_exc is not None
    raise last_exc


class OpenAICompat(LLM):
    """Adapter for any OpenAI-compatible chat endpoint: vllm's server or
    api.openai.com, selected purely by `base_url`."""

    def __init__(self, base_url: Optional[str] = None, api_key: str = "EMPTY",
                model: str = "gpt-4o-mini", retries: int = 3, base_delay: float = 1.0,
                request_timeout: float = 1800.0, extra_body: Optional[dict] = None,
                outage_s: float = 0.0, give_up_at: Optional[float] = None):
        """outage_s / give_up_at: how long a request waits out a server outage (_retrying_call); 0 = fail after
        `retries` like any other error."""
        from openai import AsyncOpenAI  # deferred: keeps the module importable without the pkg
        # request_timeout: a single 16k-token completion behind N-way
        # concurrency on one vllm GPU can exceed the client default (600s);
        # timing out and re-queueing behind the same congestion killed the
        # first VL-30B r4 run. Retries stay ours (max_retries=0).
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key,
                                   timeout=request_timeout, max_retries=0)
        self.model = model
        self.retries = retries
        self.base_delay = base_delay
        self.outage_s, self.give_up_at = outage_s, give_up_at
        # r6-lite: passed verbatim as the OpenAI SDK's `extra_body` kwarg on
        # every call -- the escape hatch for vllm-specific (non-OpenAI-spec)
        # fields the SDK itself doesn't model, e.g.
        # {"chat_template_kwargs": {"enable_thinking": False}} to force a
        # thinking-mode model's chat template not to open a <think> block.
        # None (default) sends nothing extra -- exactly today's behavior.
        self.extra_body = extra_body

    async def chat(self, messages, max_tokens, *, budget=None):
        async def _call():
            kwargs = dict(model=self.model, messages=list(messages), max_tokens=max_tokens)
            if self.extra_body is not None:
                kwargs["extra_body"] = self.extra_body
            return await self._client.chat.completions.create(**kwargs)

        resp = await _retrying_call(_call, self.retries, self.base_delay, self.outage_s, self.give_up_at)
        choice = resp.choices[0]
        text = choice.message.content or ""
        finish_reason = getattr(choice, "finish_reason", None)
        u = resp.usage
        usage: Usage = {
            "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0) if u else 0,
            "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0) if u else 0,
            "total_tokens": int(getattr(u, "total_tokens", 0) or 0) if u else 0,
        }
        if budget is not None:
            budget.charge(usage[budget.charge_field])
        return text, usage, finish_reason

    async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, tool_choice=None,
                         extra=None):
        """`extra`: this call's additions to extra_body (dict values merged one level deep, e.g.
        {"chat_template_kwargs": {"reasoning_effort": "low"}}).
        Native tool-calling call (vllm's OpenAI-compatible server supports
        the same `tools` field). The assistant reply is normalized to a plain
        dict (module docstring contract) so the session harness can append it
        verbatim to its running messages list — no SDK objects leak out."""
        async def _call():
            kwargs = dict(model=self.model, messages=list(messages), max_tokens=max_tokens)
            if tools:
                kwargs["tools"] = tools
                if tool_choice:  # "none": the same prompt (tool schemas included) but a plain-text reply
                    kwargs["tool_choice"] = tool_choice
            body = dict(self.extra_body or {})
            for k, v in (extra or {}).items():
                body[k] = {**body[k], **v} if isinstance(v, dict) and isinstance(body.get(k), dict) else v
            if body:
                kwargs["extra_body"] = body
            return await self._client.chat.completions.create(**kwargs)

        resp = await _retrying_call(_call, self.retries, self.base_delay, self.outage_s, self.give_up_at)
        choice = resp.choices[0]
        msg = choice.message
        message: dict = {"role": "assistant", "content": msg.content}
        # Separated reasoning (server-side parser), if any; then normalize
        # content-embedded shapes into the same field (module docstring:
        # THINKING NORMALIZATION).
        # newer vLLM (the arcagi3 nightly e9757321) returns it as `reasoning` -- the deprecated name
        # `reasoning_content` is renamed on the way in and out; reading only the old name silently dropped
        # every turn's thinking (Eden 1818857 ran in de-facto strip mode). The server still accepts
        # `reasoning_content` on outgoing messages (protocol.py renames it), so only this read changes.
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if reasoning:
            message["reasoning_content"] = reasoning
        _normalize_thinking(message)
        tool_calls = getattr(msg, "tool_calls", None) or []
        if tool_calls:
            message["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls]
        finish_reason = getattr(choice, "finish_reason", None)
        u = resp.usage
        usage: Usage = {
            "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0) if u else 0,
            "completion_tokens": int(getattr(u, "completion_tokens", 0) or 0) if u else 0,
            "total_tokens": int(getattr(u, "total_tokens", 0) or 0) if u else 0,
        }
        if budget is not None:
            budget.charge(usage[budget.charge_field])
        return message, usage, finish_reason


class AnthropicLLM(LLM):
    """A1-ceiling adapter (Fable/Opus via the Messages API)."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-opus-4-1-20250805",
                retries: int = 3, base_delay: float = 1.0):
        if not _HAS_ANTHROPIC:
            raise ImportError("anthropic is not installed; `pip install anthropic` to use AnthropicLLM")
        self._client = AsyncAnthropic(api_key=api_key)
        self.model = model
        self.retries = retries
        self.base_delay = base_delay

    async def chat(self, messages, max_tokens, *, budget=None):
        messages = list(messages)
        system: Optional[str] = None
        if messages and messages[0].get("role") == "system":
            system = messages[0]["content"]
            messages = messages[1:]

        async def _call():
            kwargs = {"model": self.model, "max_tokens": max_tokens, "messages": messages}
            if system is not None:
                kwargs["system"] = system
            return await self._client.messages.create(**kwargs)

        resp = await _retrying_call(_call, self.retries, self.base_delay)
        text = "".join(block.text for block in resp.content if getattr(block, "type", None) == "text")
        stop_reason = getattr(resp, "stop_reason", None)
        # normalize to the OpenAI-style sentinel harness.py checks for
        finish_reason = "length" if stop_reason == "max_tokens" else stop_reason
        u = resp.usage
        prompt_toks = int(getattr(u, "input_tokens", 0) or 0)
        completion_toks = int(getattr(u, "output_tokens", 0) or 0)
        usage: Usage = {"prompt_tokens": prompt_toks, "completion_tokens": completion_toks,
                        "total_tokens": prompt_toks + completion_toks}
        if budget is not None:
            budget.charge(usage[budget.charge_field])
        return text, usage, finish_reason


class MockLLM(LLM):
    """Canned scripted responses for offline tests. `script[i]` answers the
    i-th call; once exhausted, the LAST entry repeats. Every call's messages
    list is recorded in `self.prompts` for feedback-content assertions.
    Token usage is a deterministic word-count proxy (no real tokenizer needed
    offline) — proportional to prompt/completion length, which is enough to
    exercise budget accounting in tests.

    A script entry is either a plain `str` (finish_reason defaults to
    "stop"), a `(text, finish_reason)` tuple (so tests can simulate a
    provider truncating a completion: `MockLLM([(cut_off_text, "length")])`),
    or — for scripted TOOL-CALL turns against `chat_tools` (session harness
    tests) — a dict: {"content": str|None, "tool_calls": [{"name": str,
    "arguments": dict|str, "id": optional}], "finish_reason": optional}.
    `arguments` given as a dict is json.dumps'd so the entry reads naturally
    in a test while the returned message still carries the wire-format JSON
    string. A plain-`str` entry answered via `chat_tools` becomes a
    tool-call-free assistant message (how a test scripts "the model stopped
    calling tools"); a dict entry answered via plain `chat` degrades to its
    "content" text so a mis-paired script fails loudly in assertions, not
    with a crash."""

    def __init__(self, script: Sequence[Union[str, Tuple[str, str], dict]]):
        self.script: List[Union[str, Tuple[str, str], dict]] = list(script)
        self.prompts: List[List[Message]] = []
        self.calls = 0

    def _next_entry(self):
        entry = self.script[min(self.calls, len(self.script) - 1)] if self.script else ""
        self.calls += 1
        return entry

    @staticmethod
    def _usage_for(messages, completion_text: str, budget) -> Usage:
        # content may be None (assistant tool-call messages) or a LIST
        # (multimodal user messages) — count text only
        def _txt(c):
            if isinstance(c, list):
                return " ".join(p.get("text") or "" for p in c
                                if isinstance(p, dict) and p.get("type") == "text")
            return c or ""
        prompt_toks = sum(len(_txt(m.get("content")).split())
                          for m in messages if isinstance(m, dict))
        completion_toks = len(completion_text.split())
        usage: Usage = {"prompt_tokens": prompt_toks, "completion_tokens": completion_toks,
                        "total_tokens": prompt_toks + completion_toks}
        if budget is not None:
            budget.charge(usage[budget.charge_field])
        return usage

    async def chat(self, messages, max_tokens, *, budget=None):
        messages = list(messages)
        self.prompts.append(messages)
        entry = self._next_entry()
        if isinstance(entry, tuple):
            text, finish_reason = entry
        elif isinstance(entry, dict):
            text, finish_reason = (entry.get("content") or ""), entry.get("finish_reason", "stop")
        else:
            text, finish_reason = entry, "stop"
        usage = self._usage_for(messages, text, budget)
        return text, usage, finish_reason

    async def chat_tools(self, messages, max_tokens, *, tools=None, budget=None, tool_choice=None,
                         extra=None):
        messages = list(messages)
        self.prompts.append(messages)
        self.tool_choices = getattr(self, "tool_choices", []) + [tool_choice]
        self.extras = getattr(self, "extras", []) + [extra]
        entry = self._next_entry()
        content: Optional[str] = None
        finish_reason = "stop"
        tool_calls: List[dict] = []
        if isinstance(entry, dict):
            content = entry.get("content")
            for i, tc in enumerate(entry.get("tool_calls") or []):
                args = tc.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args)
                tool_calls.append({"id": tc.get("id") or f"call_{self.calls}_{i}",
                                   "type": "function",
                                   "function": {"name": tc["name"], "arguments": args}})
            finish_reason = entry.get("finish_reason", "tool_calls" if tool_calls else "stop")
        elif isinstance(entry, tuple):
            content, finish_reason = entry
        else:
            content = entry
        message: dict = {"role": "assistant", "content": content}
        if isinstance(entry, dict) and entry.get("reasoning_content"):
            # mirrors OpenAICompat: separated thinking rides along for traces
            message["reasoning_content"] = entry["reasoning_content"]
        _normalize_thinking(message)  # same ingress path as OpenAICompat
        if tool_calls:
            message["tool_calls"] = tool_calls
        completion_text = " ".join([content or ""] +
                                   [tc["function"]["arguments"] for tc in tool_calls])
        usage = self._usage_for(messages, completion_text, budget)
        return message, usage, finish_reason
