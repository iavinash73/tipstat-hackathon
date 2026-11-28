"""Client-side LLM budget guard: obey the organisers' gateway limits BY CONSTRUCTION.

Everything here mirrors harness/proxy.py (the real gateway). Nothing is imported from harness/ at runtime
(it may not exist in the grader's environment): the counting logic is copied verbatim below.

Gateway rules (SPEC.md "Limits", RULES.md section 4, harness/proxy.py):
  - per call: <= 8,000 estimated input tokens (HTTP 413)                       proxy.py:  est > CFG["max_input"]
  - per request window (/message, /answer, /act): model calls and input tokens (HTTP 429)
                                                                                proxy.py:  w["calls"] / w["tokens"] check
  - the window is charged the ESTIMATE (not the provider's prompt_tokens)      proxy.py:  _record_and_send "windows are charged the estimate"
  - max_tokens above 4,096 is clamped; reasoning effort defaults to "none"
  - wall-clock limits live in the harness (harness/run.py: 30 s / 30 s / 90 s HTTP timeouts), not in the proxy.
"""
from __future__ import annotations

import json
import threading
import time

# ----------------------------------------------------------------------------- limits (ONE place)
MAX_INPUT_TOKENS_PER_CALL = 8000   # SPEC.md Limits; proxy.py MAX_INPUT_TOKENS default 8000 -> 413 above it
MAX_OUTPUT_TOKENS = 4096           # proxy.py MAX_OUTPUT_TOKENS default 4096 (larger max_tokens is clamped)

# kind -> (model calls, total input tokens, harness HTTP timeout seconds)
#   /message: SPEC.md Limits "up to 2 / 10,000 / 30 s";  harness/run.py --message-calls/--message-tokens/--message-timeout
#   /answer : SPEC.md Limits "up to 2 / 4,000 / 30 s";   harness/run.py --answer-calls/--answer-tokens/--answer-timeout
#   /act    : SPEC.md Limits "up to 12 / 60,000 / 90 s"; harness/run.py --act-calls/--act-tokens/--act-timeout
LIMITS = {
    "message": {"calls": 2, "tokens": 10_000, "timeout_s": 30.0},
    "answer": {"calls": 2, "tokens": 4_000, "timeout_s": 30.0},
    "act": {"calls": 12, "tokens": 60_000, "timeout_s": 90.0},
}
# Our own safety margins (the counter is exact, the margins absorb anything we did not foresee).
PER_CALL_MARGIN = 0.04             # a call is built to <= 96% of 8,000 = 7,680 estimated tokens
TOTAL_MARGIN = 0.03                # a request spends <= 97% of its token budget
DEADLINE_MARGIN_S = {"message": 5.0, "answer": 5.0, "act": 10.0}   # finish this much before the harness timeout
MIN_TIME_FOR_CALL_S = 3.0          # below this many seconds left no new model call is started
TOOLS_MIN_REMAINING_S = 12.0       # tool-enabled calls need this much time left (a wrap-up must still fit)
WRAPUP_RESERVE_TOKENS = 2500       # kept free on every tool-enabled call so a final no-tools wrap-up still fits
MIN_TOOL_STEP_CONTEXT_TOKENS = 1500  # tool step only if cap >= tool-schema tokens + this (else it can't do useful work)

WRAPUP_PROMPT = ("Out of budget: give your final reply now, stating what you did and what remains undone. "
                 "Do not call tools.")


# ----------------------------------------------------------------------------- token counting
# Copied verbatim from harness/common.py:approx_tokens and harness/proxy.py:_msg_text / billable_text
# (the gateway's enforced metric). Keep in sync with proxy.py; tests compare against it.
def approx_tokens(text: str) -> int:
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    return max(1, ascii_n // 4 + (len(text) - ascii_n))


def _msg_text(m: dict) -> str:
    c = m.get("content", "")
    if isinstance(c, list):
        c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return str(c or "")


def billable_text(req: dict) -> str:
    """Everything the model will read, as one string (messages, tool_calls, tools, response_format, ...)."""
    parts = []
    for m in req.get("messages", []):
        parts.append(_msg_text(m))
        for k in ("name", "tool_call_id"):
            if m.get(k):
                parts.append(str(m[k]))
        if m.get("tool_calls"):
            parts.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    for k in ("tools", "response_format", "stop", "tool_choice"):
        if req.get(k):
            parts.append(json.dumps(req[k], ensure_ascii=False))
    return " ".join(parts)


def count_body(body: dict) -> int:
    """Estimated input tokens of a chat-completions request body, exactly as the gateway counts them."""
    return approx_tokens(billable_text(body))


def chat_request_tokens(messages: list, tools: list | None = None) -> int:
    """Estimate for the body memory.llm_chat sends (it adds tool_choice="auto" whenever tools are given)."""
    body: dict = {"messages": messages}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    return count_body(body)


# ----------------------------------------------------------------------------- budget
class Budget:
    """Per-HTTP-request budget (one /message, /answer or /act). Thread-safe, never raises."""

    def __init__(self, kind: str, max_calls: int, max_tokens: int, deadline_s: float,
                 per_call_cap: int = MAX_INPUT_TOKENS_PER_CALL) -> None:
        self.kind = kind
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.deadline_s = deadline_s
        self.per_call_cap = int(per_call_cap * (1 - PER_CALL_MARGIN))
        self.token_limit = int(max_tokens * (1 - TOTAL_MARGIN))
        self.t0 = time.time()
        self.calls = 0
        self.tokens = 0
        self.status = "ok"          # first budget_exhausted_<which> wins
        self._lock = threading.Lock()

    @classmethod
    def for_kind(cls, kind: str) -> "Budget":
        lim = LIMITS[kind]
        return cls(kind, lim["calls"], lim["tokens"], lim["timeout_s"] - DEADLINE_MARGIN_S[kind])

    # -- state
    def time_left(self) -> float:
        return self.t0 + self.deadline_s - time.time()

    @property
    def calls_left(self) -> int:
        return self.max_calls - self.calls

    @property
    def tokens_left(self) -> int:
        return self.token_limit - self.tokens

    def call_cap(self, reserve: int = 0) -> int:
        """Largest estimated input a call may have right now (per-call cap and what is left, minus `reserve`)."""
        return min(self.per_call_cap, self.tokens_left - reserve)

    def stop_reason(self) -> str | None:
        """Why NO further model call can be made at all (None = a call is possible)."""
        if self.calls_left <= 0:
            return "calls"
        if self.time_left() < MIN_TIME_FOR_CALL_S:
            return "time"
        if self.tokens_left <= 0:
            return "tokens"
        return None

    def can_call(self, est_tokens: int, reserve: int = 0) -> bool:
        return self.stop_reason() is None and est_tokens <= self.call_cap(reserve)

    # -- accounting (conservative: charged BEFORE the request is sent, like the gateway does on arrival)
    def charge(self, est_tokens: int) -> None:
        with self._lock:
            self.calls += 1
            self.tokens += est_tokens

    def try_charge(self, est_tokens: int) -> bool:
        """Charge one more model call if (and only if) it is affordable; used for retries."""
        with self._lock:
            if (self.calls_left <= 0 or self.time_left() < MIN_TIME_FOR_CALL_S
                    or est_tokens > min(self.per_call_cap, self.tokens_left)):
                return False
            self.calls += 1
            self.tokens += est_tokens
            return True

    def mark_exhausted(self, which: str) -> None:
        if self.status == "ok":
            self.status = f"budget_exhausted_{which}"

    def snapshot(self) -> dict:
        return {"kind": self.kind, "status": self.status, "calls_used": self.calls, "max_calls": self.max_calls,
                "input_tokens_charged": self.tokens, "max_input_tokens": self.max_tokens,
                "elapsed_s": round(time.time() - self.t0, 2), "deadline_s": self.deadline_s,
                "per_call_cap": self.per_call_cap}


# ----------------------------------------------------------------------------- fitting a request under a cap
def fit_to_cap(messages: list, tools: list | None, cap: int) -> bool:
    """Shrink `messages` IN PLACE until chat_request_tokens(messages, tools) <= cap. Returns True if it fits.

    Order: shrink oldest tool results (1200 / 500 / 150 chars / omitted) -> drop oldest tool exchanges
    (assistant tool_calls + its tool results) -> truncate the user message, then the system prompt.
    Not a memory layer: only a guard so we never send an over-cap call. Tools are never edited here
    (the caller decides to drop them for a final no-tools call).
    """
    def est() -> int:
        return chat_request_tokens(messages, tools)

    if cap <= 0:
        return False
    if est() <= cap:
        return True
    for limit in (1200, 500, 150, 0):
        for m in messages:
            c = m.get("content")
            if m.get("role") == "tool" and isinstance(c, str) and len(c) > max(limit, 20):
                m["content"] = c[:limit] + " ...[shrunk]" if limit else "[omitted to save tokens]"
                if est() <= cap:
                    return True
    while True:   # drop oldest tool exchanges, keeping system + first user
        i = next((k for k in range(2, len(messages)) if messages[k].get("role") == "assistant"
                  and messages[k].get("tool_calls")), None)
        if i is None:
            break
        j = i + 1
        while j < len(messages) and messages[j].get("role") == "tool":
            j += 1
        del messages[i:j]
        if est() <= cap:
            return True
    for idx in (1, 0):   # last resort: truncate user message, then system prompt
        if idx >= len(messages) or not isinstance(messages[idx].get("content"), str):
            continue
        while est() > cap and len(messages[idx]["content"]) > 200:
            messages[idx]["content"] = messages[idx]["content"][: len(messages[idx]["content"]) * 3 // 4]
        if est() <= cap:
            return True
    return est() <= cap
