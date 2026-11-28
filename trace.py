"""Tiny observability layer (stdlib only): JSONL event log + SQLite rows for every model call / endpoint.

Env: TRACE (default on, '0' disables ALL tracing incl. the new DB tables), TRACE_DIR (default ./state/traces).
Events go to <TRACE_DIR>/run_<run_id>.jsonl (one JSON object per line, flushed, `tail -f` friendly).
Every public function here swallows its own errors (one-line warning on stderr): tracing never breaks a request.
Request bodies only are logged: never the API key / Authorization header.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from datetime import datetime

RESP_MAX = 20_000                       # http_response body kept in the log (chars)
_LOCK = threading.Lock()
_FILES: dict = {}
_WARNED: set = set()
_TL = threading.local()                 # per-thread (= per HTTP request) context


def enabled() -> bool:
    return os.environ.get("TRACE", "1") != "0"


def _warn(e: Exception, what: str) -> None:
    msg = f"[trace] {what} failed: {type(e).__name__}: {e}"
    if msg not in _WARNED:              # one line per distinct problem, not one per request
        _WARNED.add(msg)
        print(msg, file=sys.stderr, flush=True)


def ctx() -> dict:
    """Thread-local context: http_id, endpoint, now, session_id, call (current guarded model call), ..."""
    if not hasattr(_TL, "d"):
        _TL.d = {}
    return _TL.d


def _iso(t: float) -> str:
    return datetime.fromtimestamp(t).astimezone().isoformat(timespec="milliseconds")


def _red_obj(o):
    """Safety phase: scrub-term spans in event strings become '[withheld]' (no-op until something was forgotten)."""
    try:
        import safety
        return safety.redact_obj(o) if safety.active() else o
    except Exception:
        return o


def emit(event: str, **fields) -> None:
    if not enabled():
        return
    try:
        import db
        now, c = time.time(), ctx()
        run = db.peek_run()
        rec = {"ts": _iso(now), "t_unix": round(now, 3), "run_id": run,
               "session_id": fields.pop("session_id", c.get("session_id")), "event": event, **_red_obj(fields)}
        line = json.dumps(rec, ensure_ascii=False, default=str)
        path = os.path.join(os.environ.get("TRACE_DIR", "./state/traces"), f"run_{run or 0}.jsonl")
        with _LOCK:
            fh = _FILES.get(path)
            if fh is None or fh.closed:
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                fh = _FILES[path] = open(path, "a", encoding="utf-8")
            fh.write(line + "\n")
            fh.flush()
    except Exception as e:
        _warn(e, "emit")


def _safe(fn, what, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception as e:
        _warn(e, what)


def _dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, default=str)


# ------------------------------------------------------------------ HTTP endpoints (memory.MemorySystem wrappers)
def http_begin(endpoint: str, request, now) -> dict:
    """Start tracing one endpoint call. `/reset` is written at the end so it lands in the NEW run."""
    c = ctx()
    c.clear()
    h = {"id": None, "endpoint": endpoint, "t0": time.time(), "now": now, "request": request}
    c.update(http_id=None, endpoint=endpoint, now=now)
    if enabled():
        def go():
            import db
            if endpoint != "reset":
                db.current_run()
                h["id"] = c["http_id"] = db.add_http_request(db.peek_run(), endpoint, h["t0"], now, _dumps(request))
                emit("http_request", endpoint=endpoint, request=request, now=now, started=_iso(h["t0"]))
        _safe(go, "http_begin")
    return h


def http_end(h: dict, response=None, error: BaseException | None = None) -> None:
    c = ctx()
    sid, lat = c.get("session_id"), round((time.time() - h["t0"]) * 1000, 1)
    status = "200" if error is None else "500"
    if enabled():
        def go():
            import db
            s = _dumps(response if error is None else {"error": f"{type(error).__name__}: {error}"})
            body = response if len(s) <= RESP_MAX else s[:RESP_MAX] + f"...[trimmed {len(s) - RESP_MAX} chars]"
            if h["id"] is None:                                   # deferred (/reset): new run exists now
                h["id"] = db.add_http_request(db.current_run(), h["endpoint"], h["t0"], h["now"], _dumps(h["request"]))
                emit("http_request", endpoint=h["endpoint"], request=h["request"], now=h["now"], started=_iso(h["t0"]))
            db.finish_http_request(h["id"], sid, lat, body if isinstance(body, str) else _dumps(body), status)
            emit("http_response", endpoint=h["endpoint"], status=status, ok=error is None, latency_ms=lat, response=body)
        _safe(go, "http_end")
    c.clear()


# ------------------------------------------------------------------ sessions, model calls, budget
def session_start(sid, kind: str, request_text: str, meta=None) -> None:
    c = ctx()
    c.update(session_id=sid, call=None, call_idx=0, tools_inlined=False)
    if sid and enabled():
        _safe(lambda: __import__("db").link_session_http(sid, c.get("http_id")), "session_start")
        emit("session_start", kind=kind, request=request_text, meta=meta, now=c.get("now"))


def session_end(sid, status: str, reply: str, **totals) -> None:
    emit("session_end", session_id=sid, status=status, reply=reply, **totals)


def next_call(budget) -> int:
    """Called by agent.guarded_call right before a model call: remember call_idx + budget snapshot BEFORE it."""
    c = ctx()
    idx = (c.get("call_idx") or 0) + 1
    snap = _safe(lambda: {**budget.snapshot(), "token_limit": budget.token_limit}, "budget snapshot")
    c.update(call_idx=idx, call={"idx": idx, "budget_before": snap})
    return idx


def end_call(budget) -> None:
    c = ctx()
    idx = (c.get("call") or {}).get("idx")
    c["call"] = None
    if enabled():
        _safe(lambda: emit("budget", call_idx=idx, budget=budget.snapshot()), "budget event")


def tools_hash(tools) -> str | None:
    return hashlib.sha1(_dumps(tools).encode()).hexdigest()[:12] if tools else None


def llm_call(*, attempt: int, retry_reason, started: float, body: dict, est: int, data=None, error=None,
             budget_before=None) -> None:
    """Record ONE HTTP attempt to the model gateway (success or failure)."""
    if not enabled():
        return

    def go():
        import db
        c = ctx()
        call = c.get("call") or {}
        req = dict(body)
        tools = req.pop("tools", None)
        th = tools_hash(tools)
        if tools:
            db.put_tool_schema(th, _dumps(tools))
        data_ = data if isinstance(data, dict) else {}
        usage = data_.get("usage") or {}
        choice = (data_.get("choices") or [{}])[0]
        err = None if error is None else {"type": type(error).__name__, "status": getattr(error, "status", None),
                                          "body": getattr(error, "body", None) or str(error)[:2000]}
        lat = round((time.time() - started) * 1000, 1)
        bud = budget_before if budget_before is not None else call.get("budget_before")
        row = dict(run_id=db.current_run(), session_id=c.get("session_id"), http_request_id=c.get("http_id"),
                   call_idx=call.get("idx"), attempt=attempt, retry_reason=retry_reason, started_ts=started,
                   latency_ms=lat, model=req.get("model"), est_input_tokens=est,
                   prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                   finish_reason=choice.get("finish_reason"), tools_hash=th, tools_count=len(tools or []))
        db.add_llm_call(**row, request_json=_dumps(req), response_json=_dumps(data) if data else None,
                        budget_json=_dumps(bud), error_json=_dumps(err) if err else None)
        first = bool(tools) and not c.get("tools_inlined")       # full tools array only on the first call per session
        c["tools_inlined"] = c.get("tools_inlined") or bool(tools)
        emit("llm_call", **{k: v for k, v in row.items() if k not in ("run_id", "session_id", "started_ts")},
             started=_iso(started), now=c.get("now"), request=req, response=data, error=err, budget_before=bud,
             tools=tools if first else None)
    _safe(go, "llm_call")
