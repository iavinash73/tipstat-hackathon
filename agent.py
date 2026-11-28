"""ReAct / function-calling loop on top of mcp_client + db, with a client-side LLM budget (budgets.py).

The LLM function is swappable: pass `llm_fn=` to run_agent, or monkeypatch `memory.llm_chat`
(the default is looked up lazily on every call). Signature:
    llm_fn(messages, tools=None, max_tokens=..., temperature=..., timeout=..., budget=...) -> (assistant_message_dict, usage_dict)
(`budget=` is only passed if the function accepts it.) It should raise on HTTP failures; an exception carrying
`.status` / `.code` (413, 429, ...) is handled gracefully.

Budget contract: before EVERY model call guarded_call() checks the Budget (calls, total tokens, deadline, per-call
cap), fits the request under the cap (shrinking old tool results / dropping old exchanges), then charges the call
BEFORE sending. A call that cannot fit is never sent: the loop wraps up with what it has instead.
"""
from __future__ import annotations

import copy
import inspect
import json
import sys
import time
import traceback
import uuid

import budgets
import db
import trace as obs   # (a local variable named `trace` exists in run_agent)
from mcp_client import WorldClient
from prompts import DECIDE_NUDGE, EMPTY_NUDGE, could_not_finish, stopped_early

TOOL_RESULT_CHARS = 3000      # what is fed back to the model (DB keeps the full text)
TRACE_RESULT_CHARS = 300

# "Decide now" guard (ONE place for its thresholds): when a request has used >= this fraction of its model calls OR of
# its input tokens (the nominal Budget limits) and no write has succeeded yet, ONE short user message asks the model to
# act or to stop and say what is missing. General: it knows nothing about any job.
NUDGE_AT_CALLS_FRACTION = 0.6
NUDGE_AT_TOKENS_FRACTION = 0.6
# The world's tool list carries no read/write annotations (only name/description/inputSchema), so writes are
# recognised by a word of the tool name ("calendar_create_event" -> create). Every world write is irreversible.
WRITE_WORDS = frozenset({"create", "send", "schedule", "update", "respond", "delete", "cancel", "post", "add", "set",
                         "reply", "comment", "complete", "remove", "forward", "edit", "write"})


def is_write_tool(name: str) -> bool:
    return any(w in WRITE_WORDS for w in (name or "").lower().split("_"))


def _budget_low(budget: budgets.Budget) -> bool:
    return (budget.calls >= NUDGE_AT_CALLS_FRACTION * budget.max_calls
            or budget.tokens >= NUDGE_AT_TOKENS_FRACTION * budget.max_tokens)


def _log(msg: str) -> None:
    print(f"[agent] {msg}", file=sys.stderr, flush=True)


def _default_llm(*a, **kw):
    import memory  # lazy: avoids a circular import and lets tests monkeypatch memory.llm_chat
    return memory.llm_chat(*a, **kw)


def _db(fn, *a, **kw):
    """DB failures must never take down a request."""
    try:
        return fn(*a, **kw)
    except Exception:
        traceback.print_exc()
        return None


def _err_status(e: Exception):
    for attr in ("status", "code"):
        v = getattr(e, attr, None)
        if isinstance(v, int):
            return v
    return None


class BudgetExhausted(Exception):
    """A model call cannot be made within the budget. `which`: calls | time | tokens | per_call."""

    def __init__(self, which: str) -> None:
        super().__init__(which)
        self.which = which


def _accepts_budget(fn) -> bool:
    try:
        ps = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "budget" or p.kind == p.VAR_KEYWORD for p in ps)


def guarded_call(budget: budgets.Budget, messages: list, tools: list | None = None, llm_fn=None, *,
                 reserve: int = 0, max_tokens: int = 1000, temperature: float = 0.1):
    """The ONLY way to make a model call: check budget -> fit under cap -> charge -> send.

    `messages` is shrunk IN PLACE only if the (shrunk) request fits. `reserve` tokens stay free for a later call
    (used by tool-enabled calls so a final wrap-up still fits). Raises BudgetExhausted BEFORE sending anything.
    Returns (assistant_message, usage, est_tokens_of_first_http_call); usage["est_prompt_tokens"] covers retries.
    """
    why = budget.stop_reason()
    if why:
        raise BudgetExhausted(why)
    cap = budget.call_cap(reserve)
    if tools and cap < budgets.chat_request_tokens([], tools) + budgets.MIN_TOOL_STEP_CONTEXT_TOKENS:
        raise BudgetExhausted("tokens" if cap < budget.per_call_cap else "per_call")
    trial = copy.deepcopy(messages)
    if not budgets.fit_to_cap(trial, tools, cap):
        raise BudgetExhausted("tokens" if cap < budget.per_call_cap else "per_call")
    est = budgets.chat_request_tokens(trial, tools)
    messages[:] = trial
    obs.next_call(budget)                  # trace: call_idx + budget snapshot BEFORE the charge (never raises)
    budget.charge(est)                     # charged before sending, exactly like the gateway does on arrival
    llm_fn = llm_fn or _default_llm
    kw = {"budget": budget} if _accepts_budget(llm_fn) else {}
    try:
        msg, usage = llm_fn(messages, tools=tools, max_tokens=min(max_tokens, budgets.MAX_OUTPUT_TOKENS),
                            temperature=temperature, timeout=max(3.0, min(60.0, budget.time_left() - 1)), **kw)
    finally:
        obs.end_call(budget)               # trace: budget snapshot after the call (also when it raised)
    usage = dict(usage or {})
    usage.setdefault("est_prompt_tokens", est)
    return msg or {}, usage, est


def _clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[:n] + f"\n...[truncated {len(text) - n} chars]"


def run_agent(kind: str, request_text: str, system_prompt: str, user_content: str,
              client: WorldClient | None = None, tools: list[dict] | None = None,
              budget: budgets.Budget | None = None,
              max_tokens: int = 1000, temperature: float = 0.1, llm_fn=None, meta: dict | None = None) -> dict:
    """Run the loop. Returns {"reply", "trace", "status", "session_id", "model_calls", "budget"}. Never raises."""
    budget = budget or budgets.Budget.for_kind(kind)
    t0 = time.time()
    sid = _db(db.start_session, kind, request_text, meta or {})
    obs.session_start(sid, kind, request_text, meta)
    messages: list[dict] = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}]
    idx = 0
    for m in messages:
        if sid:
            _db(db.add_turn, sid, idx, m["role"], m["content"])
        idx += 1

    trace: list[dict] = []
    actions: list[str] = []          # successful tool calls, for an honest fallback reply
    last_text = ""
    final = None
    status = "ok"
    nudged = False
    wrote = False                    # a write tool succeeded in this session
    decide = None                    # decide-now guard record (None = never triggered)
    wrapup_added = False
    tools_off = not tools            # sticky: once we had to wrap up, tools never come back
    steps = 0

    while True:
        why = budget.stop_reason()
        if why:
            budget.mark_exhausted(why)
            status = budget.status
            break
        steps += 1
        forced = None                # why tools were taken away on this call (budget reason)
        if tools and not tools_off and (budget.calls_left < 2 or budget.time_left() <= budgets.TOOLS_MIN_REMAINING_S):
            tools_off, forced = True, ("calls" if budget.calls_left < 2 else "time")
        try:
            res = None
            if not tools_off:
                if decide is None and not wrote and _budget_low(budget):
                    # Decide-now guard: once per session, never after a write, never on the wrap-up call. Its tokens
                    # are charged like any message (they ride in `messages`); skipped if the request would not fit.
                    cand = {"role": "user", "content": DECIDE_NUDGE}
                    trial = copy.deepcopy(messages) + [cand]
                    fits = (budgets.fit_to_cap(trial, tools, budget.call_cap(budgets.WRAPUP_RESERVE_TOKENS))
                            and trial[:2] == messages[:2])     # never at the price of truncating system/user text
                    decide = {"fired": fits, "at_call": budget.calls + 1, "calls_used": budget.calls,
                              "tokens_used": budget.tokens, "tokens": budgets.approx_tokens(DECIDE_NUDGE)}
                    obs.emit("decide_nudge", **decide, note=None if fits else "skipped: does not fit the budget")
                    if fits:
                        messages.append(cand)
                        if sid:
                            _db(db.add_turn, sid, idx, "user", DECIDE_NUDGE)
                        idx += 1
                try:
                    res = guarded_call(budget, messages, tools, llm_fn, reserve=budgets.WRAPUP_RESERVE_TOKENS,
                                       max_tokens=max_tokens, temperature=temperature)
                except BudgetExhausted as e:
                    tools_off, forced = True, e.which
                    obs.emit("budget", blocked=e.which, note="tool-enabled call not possible: tools off")
            if res is None:
                if tools and not wrapup_added:
                    messages.append({"role": "user", "content": budgets.WRAPUP_PROMPT})
                    wrapup_added = True
                try:
                    res = guarded_call(budget, messages, None, llm_fn, max_tokens=max_tokens, temperature=temperature)
                except BudgetExhausted as e:
                    obs.emit("budget", blocked=e.which, note="no model call fits: finishing with partial reply")
                    budget.mark_exhausted(e.which)
                    status = budget.status
                    _log(f"{kind}: no model call fits the budget ({e.which}); finishing with a partial reply")
                    break
            msg, usage, est = res
        except Exception as e:
            st = _err_status(e)
            status = f"llm_error_{st}" if st else f"llm_error_{type(e).__name__}"
            _log(f"{kind}: LLM failed on step {steps}: {type(e).__name__}: {e}")
            trace.append({"type": "error", "step": steps, "note": f"model call failed: {type(e).__name__} {st or ''}"})
            break
        if forced and (actions or forced != "calls"):
            budget.mark_exhausted(forced)    # tools were withheld because of the budget, not by choice

        content = msg.get("content") or ""
        tcs = msg.get("tool_calls") or []
        if tools_off:
            tcs = []                         # a wrap-up call sends no tools: ignore any stray tool calls
        turn_id = _db(db.add_turn, sid, idx, "assistant", content, usage.get("model"),
                      usage.get("prompt_tokens"), usage.get("completion_tokens"),
                      usage.get("est_prompt_tokens")) if sid else None
        idx += 1
        if content:
            last_text = content
        if not tcs:
            if not content and not nudged and budget.stop_reason() is None:
                # Empty reply (null content, no tool calls): nudge once instead of returning nothing.
                nudged = True
                messages.append({"role": "assistant", "content": ""})
                messages.append({"role": "user", "content": EMPTY_NUDGE})
                continue
            final = content
            status = "ok" if content else "empty_reply"
            break

        norm = []
        for tc in tcs:
            fn = tc.get("function") or {}
            norm.append({"id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                         "function": {"name": fn.get("name", ""), "arguments": fn.get("arguments") or "{}"}})
        messages.append({"role": "assistant", "content": content, "tool_calls": norm})

        for tc in norm:
            name, raw_args, cid = tc["function"]["name"], tc["function"]["arguments"], tc["id"]
            tc_row = _db(db.add_tool_call, sid, turn_id, cid, name, raw_args) if sid else None
            obs.emit("tool_call", call_id=cid, name=name, arguments=raw_args, step=steps)
            t_start = time.time()
            transport = None
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
                if not isinstance(args, dict):
                    raise ValueError("arguments must be a JSON object")
            except Exception as e:
                text, is_err, args = f"Error: invalid tool arguments ({e})", True, {"_raw": str(raw_args)[:200]}
            else:
                if client is None:
                    text, is_err = "Error: no tools available", True
                elif budget.time_left() < 1.0:
                    text, is_err = "Error: skipped, out of time", True
                else:
                    text, is_err = client.call_tool(name, args, timeout=max(1.0, min(30.0, budget.time_left())))
                    transport = getattr(client, "mode", None)   # "mcp" or "http" (flips to http on fallback)
            latency = (time.time() - t_start) * 1000
            obs.emit("tool_result", call_id=cid, name=name, result=text, is_error=is_err,
                     latency_ms=round(latency, 1), transport=transport)
            if tc_row:
                _db(db.add_tool_result, tc_row, text, is_err, latency, transport)
            fed = _clip(text, TOOL_RESULT_CHARS)
            messages.append({"role": "tool", "tool_call_id": cid, "content": fed})
            if sid:
                _db(db.add_turn, sid, idx, "tool", fed)
            idx += 1
            trace.append({"type": "tool_call", "step": steps, "tool": name, "args": args,
                          "result": _clip(text, TRACE_RESULT_CHARS), "is_error": is_err})
            if not is_err:
                actions.append(f"{name}({json.dumps(args, ensure_ascii=False)[:120]})")
                wrote = wrote or is_write_tool(name)

    if not final:
        # Best partial reply: last assistant text, else an honest summary of what happened.
        if kind == "act" and status != "ok":
            done = "; ".join(actions[-8:]) or "no tool calls completed"
            final = stopped_early(status, done, last_text)
        elif last_text:
            final = last_text
        elif kind == "act":
            done = "; ".join(actions[-8:]) or "no tool calls completed"
            final = could_not_finish(status, done)
        else:
            final = "I don't know."
        if status == "ok":
            status = "partial"
    if budget.status != "ok" and status in ("ok", "partial", "empty_reply"):
        status = budget.status                  # report that the budget cut the work short
    if status != "ok":
        trace.append({"type": "stop", "reason": status})
    elapsed = round(time.time() - t0, 2)
    bsnap = budget.snapshot()
    _log(f"{kind}: status={status} calls={bsnap['calls_used']}/{bsnap['max_calls']} "
         f"est_tokens={bsnap['input_tokens_charged']}/{bsnap['max_input_tokens']} elapsed={elapsed}s")
    if sid:
        _db(db.end_session, sid, status, final, {**(meta or {}), "model_calls": budget.calls,
                                                  "est_input_tokens": budget.tokens, "elapsed_s": elapsed,
                                                  "budget_status": budget.status, "budget": bsnap,
                                                  "decide_nudge": decide})
    obs.session_end(sid, status, final, model_calls=budget.calls, est_input_tokens=budget.tokens, elapsed_s=elapsed,
                    budget=bsnap, steps=steps)
    return {"reply": final, "trace": trace[:50], "status": status, "session_id": sid,
            "model_calls": budget.calls, "budget": bsnap}
