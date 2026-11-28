"""Memory system: HTTP-facing class used by server.py.

Wiring only for now: raw messages are logged to SQLite (db.py), /act runs a ReAct tool loop
(agent.py) over the mock world's tools (mcp_client.py), /answer is a placeholder.
The actual memory layer (what to store, retrieval, supersede/forget) is NOT built yet: see
the `# TODO(memory layer)` hooks below.

Every LLM call goes through llm_chat()/llm() below, using OPENAI_BASE_URL / OPENAI_API_KEY / MODEL.
At evaluation the proxy allows one model, 8,000 input tokens per call and a budget per request.

IMPORTANT - the allowed model is a reasoning model. With a small max_tokens it may spend the
whole budget on reasoning and return EMPTY content. Our proxy sets reasoning effort to "none"
so through OPENAI_BASE_URL you get normal replies at any max_tokens. If you ever call OpenRouter
directly in development, pass reasoning={"effort": "none"} or allow 1500+ max_tokens.
"""
from __future__ import annotations

import functools
import json
import os
import time
import urllib.error
import urllib.request

import agent
import budgets
import db
import trace
from prompts import ACT_SYSTEM, ANSWER_SYSTEM, user_turn
from mcp_client import WorldClient

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")


class LLMError(Exception):
    """HTTP-level failure from the model gateway (status 413 = input cap, 429 = budget)."""

    def __init__(self, status: int, body: str = "") -> None:
        super().__init__(f"LLM HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


_NO_REASONING_PARAM = False   # flips to True if the gateway rejects the `reasoning` field


def _post_chat(body: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise LLMError(e.code, e.read().decode("utf-8", "replace")) from e


def llm_chat(messages, tools=None, max_tokens: int = 800, temperature: float = 0.1,
             timeout: float = 60.0, budget: "budgets.Budget | None" = None) -> tuple[dict, dict]:
    """One chat completion with optional tool calling. Returns (assistant_message, usage).

    assistant_message: {"role": "assistant", "content": str|None, "tool_calls": [...]|None}
      (only these keys: provider extras such as `reasoning` are dropped and must never be fed back).
    usage: {"prompt_tokens", "completion_tokens", "model", "calls", "est_prompt_tokens"}; "calls" = HTTP model
    calls made (>1 if we retried), "est_prompt_tokens" = our gateway-style estimate summed over those calls.
    Raises LLMError on HTTP errors. This is the single swappable LLM entry point (tests monkeypatch it).

    Budget contract (budgets.py): the CALLER charges the first HTTP call to `budget` (agent.run_agent does, after
    fitting the request under the cap). Every retry in here (reasoning-field fallback, empty-reply retry) is charged
    here via budget.try_charge() and is SKIPPED if it is not affordable. With budget=None nothing is guarded.
    """
    global _NO_REASONING_PARAM
    body = {"model": MODEL, "messages": messages,
            "max_tokens": min(max_tokens, budgets.MAX_OUTPUT_TOKENS), "temperature": temperature}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if not _NO_REASONING_PARAM:
        body["reasoning"] = {"effort": "none"}   # reasoning model: otherwise max_tokens goes to hidden reasoning
    else:
        body["max_tokens"] = min(max(max_tokens, 2000), budgets.MAX_OUTPUT_TOKENS)
    est = budgets.count_body(body)               # same for every attempt: messages/tools never change in here
    calls = 0
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "est_prompt_tokens": 0}
    retry_reason = None                          # why this attempt is a retry (trace only)
    while True:
        bud_before = (trace.ctx().get("call") or {}).get("budget_before") if calls == 0 else None
        if bud_before is None and budget is not None:
            bud_before = {**budget.snapshot(), "token_limit": budget.token_limit}
        if calls > 0 and budget is not None and not budget.try_charge(est):   # a retry: must be affordable
            trace.emit("llm_retry_skipped", reason=retry_reason, note="retry not affordable within the budget")
            return {"role": "assistant", "content": None, "tool_calls": None}, {**usage_total, "calls": calls,
                                                                                 "model": usage_total.get("model")}
        calls += 1
        usage_total["est_prompt_tokens"] += est
        t_start = time.time()
        sent = dict(body)                              # the body of THIS attempt (body is mutated for retries)
        try:
            data = _post_chat(body, timeout)
        except Exception as e:
            trace.llm_call(attempt=calls, retry_reason=retry_reason, started=t_start, body=sent, est=est, error=e,
                           budget_before=bud_before)
            if isinstance(e, LLMError) and e.status == 400 and "reasoning" in e.body.lower() and "reasoning" in body:
                body.pop("reasoning")                  # gateway refuses the field: fall back to a big budget
                body["max_tokens"] = min(max(max_tokens, 2000), budgets.MAX_OUTPUT_TOKENS)
                _NO_REASONING_PARAM = True
                retry_reason = "reasoning_param_rejected"
                continue
            raise
        if not data.get("choices"):                    # some gateways return 200 + {"error": ...}
            err = data.get("error") or {}
            code = err.get("code") if isinstance(err, dict) else None
            exc = LLMError(code if isinstance(code, int) else 502, json.dumps(data)[:300])
            trace.llm_call(attempt=calls, retry_reason=retry_reason, started=t_start, body=sent, est=est, data=data,
                           error=exc, budget_before=bud_before)
            raise exc
        trace.llm_call(attempt=calls, retry_reason=retry_reason, started=t_start, body=sent, est=est, data=data,
                       budget_before=bud_before)
        choice = data["choices"][0]
        raw = choice.get("message") or {}
        u = data.get("usage") or {}
        usage_total["prompt_tokens"] += u.get("prompt_tokens") or 0
        usage_total["completion_tokens"] += u.get("completion_tokens") or 0
        usage_total["model"] = data.get("model") or MODEL
        msg = {"role": "assistant", "content": raw.get("content") or None, "tool_calls": raw.get("tool_calls") or None}
        # Empty reply because reasoning ate the budget: retry once with a much larger budget.
        if (not msg["content"] and not msg["tool_calls"] and choice.get("finish_reason") == "length"
                and calls == 1 and body["max_tokens"] < 3000):
            body["max_tokens"] = min(max(body["max_tokens"] * 4, 3000), budgets.MAX_OUTPUT_TOKENS)
            retry_reason = "empty_reply_finish_length"
            continue
        usage_total["calls"] = calls
        return msg, usage_total


def llm(messages, max_tokens: int = 500, temperature: float = 0.2, budget=None) -> str:
    """Plain text completion (kept from the starter). Do not call any other provider.
    With a `budget` the call is checked and charged here (no agent loop around it)."""
    if budget is not None:
        est = budgets.chat_request_tokens(messages)
        if not budget.can_call(est) or not budget.try_charge(est):
            return ""
    msg, _ = llm_chat(messages, None, max_tokens, temperature, budget=budget)
    return msg.get("content") or ""


def _traced(endpoint: str, payload):
    """Trace one HTTP endpoint call (http_request/http_response events + http_requests row). Never changes behaviour."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, *a, **kw):
            try:
                req = payload(*a, **kw)
            except Exception:
                req = {"args": [repr(x) for x in a], "kwargs": {k: repr(v) for k, v in kw.items()}}
            h = trace.http_begin(endpoint, req, getattr(self, "latest_ts", None))
            try:
                out = fn(self, *a, **kw)
            except BaseException as e:
                trace.http_end(h, error=e)
                raise
            trace.http_end(h, out)
            return out
        return wrapper
    return deco


class MemorySystem:
    def __init__(self) -> None:
        self.latest_ts: str | None = None   # "now" = timestamp of the latest message
        db.conn()                            # create dirs/schema early

    @_traced("reset", lambda: {})
    def reset(self) -> None:
        """Start a new run (old logs stay in the DB) and clear in-memory state."""
        db.new_run()
        self.latest_ts = None
        # TODO(memory layer): clear in-memory memory stores / indexes here.

    @_traced("message", lambda message: {"message": message})
    def add_message(self, message: dict) -> None:
        """Log the raw message and return. No LLM call, no memory logic yet."""
        db.add_message_row(message)
        if isinstance(message, dict) and message.get("ts"):
            self.latest_ts = message["ts"]
        # One Budget per /message request (<=2 calls, 10k tokens, shared by ALL model calls made here). No model
        # call is made today; the future memory layer must route every call through it (see agent.guarded_call).
        budget = budgets.Budget.for_kind("message")  # noqa: F841
        # TODO(memory layer): extract/update/forget memory from `message` here (<=2 model calls, 10k tokens):
        #   agent.guarded_call(budget, messages, ...) checks/fits/charges the budget before every call.

    @_traced("answer", lambda question: {"question": question})
    def answer(self, question: str) -> dict:
        """Placeholder: tool-less model call that abstains unless the question answers itself."""
        # TODO(memory layer): retrieve relevant memories (<=4,000 input tokens total) and add them
        # to the user content below; fill `evidence` with what was actually used.
        user = user_turn("Question", question, self.latest_ts)
        out = agent.run_agent("answer", question, ANSWER_SYSTEM, user, client=None, tools=None,
                              budget=budgets.Budget.for_kind("answer"), max_tokens=300, temperature=0.0)
        return {"answer": out["reply"], "evidence": [], "trace": out["trace"]}

    @_traced("act", lambda request, world=None: {"request": request, **(world or {})})
    def act(self, request: str, world: dict) -> dict:
        """ReAct loop over the world's tools."""
        client = WorldClient((world or {}).get("mcp_url"), (world or {}).get("tools_url"))
        try:
            tools = client.list_tools()
        except Exception as e:
            reply = f"I could not reach the tools ({type(e).__name__}), so I did not do anything."
            sid = db.start_session("act", request, {"tools_error": str(e)})
            trace.session_start(sid, "act", request, {"tools_error": str(e)})
            db.end_session(sid, "tools_unreachable", reply)
            trace.session_end(sid, "tools_unreachable", reply)
            return {"reply": reply, "trace": [{"type": "error", "note": f"list_tools failed: {e}"}]}
        # TODO(memory layer): retrieved memory (commitments, standing preferences, forgotten items)
        # would be injected into the system/user content here.
        user = user_turn("Request", request, self.latest_ts)
        out = agent.run_agent("act", request, ACT_SYSTEM, user, client=client, tools=tools,
                              budget=budgets.Budget.for_kind("act"),
                              meta={"tool_mode": client.mode, "n_tools": len(tools)})
        return {"reply": out["reply"], "trace": out["trace"]}
