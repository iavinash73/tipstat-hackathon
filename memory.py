"""MemorySystem: the HTTP-facing class used by server.py (reset / add_message / answer / act). Design: MEMORY.md.

/message  store the message verbatim (SQLite is the source of truth) + FTS5/BM25 lines (rawstore.py); app events update
          keyed records, no model call (appstate.py); a chat message (and inbound slack / email / doc) gets ONE extraction
          call that adds / updates (supersedes) / cancels facts (facts.py); a forget request is scoped by ONE call and
          really deleted first, then scrub terms guard everything new (safety.py).
/answer   RULES / OPEN / STATE / APP / BM25 lines packed under a 3,600-token estimate -> ONE model call -> evidence = shown ids.
/act      context pack (NOW, rules, facts, commitments) + ReAct tool loop (agent.py) behind safety.SafeClient write guards.
Every LLM call goes through llm_chat() (OPENAI_BASE_URL / OPENAI_API_KEY / MODEL) under the client-side budgets of budgets.py;
the gateway allows one model, 8,000 input tokens per call and a budget per request. The model is a reasoning model: llm_chat
sends reasoning effort "none", otherwise a small max_tokens is spent on hidden reasoning and the reply comes back EMPTY.
"""
from __future__ import annotations

import functools
import json
import re
import os
import time
import traceback
import urllib.error
import urllib.request

import agent
import appstate
import budgets
import db
import facts
import rawstore
import safety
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


INBOUND_CUTOFF_S = 14 * 60    # cumulative time in inbound extraction calls after which they stop (wall-clock guard)
ANSWER_RETRY_MARGIN = 60      # est. tokens kept free when deciding whether a second /answer call is affordable


ACT_RETRY_MIN_CALLS = 3       # the claimed-write retry runs only when at least this many model calls are left
ACT_RETRY_NOTE = ("NOTE: the previous attempt replied as if it had acted, but no write tool was called, so nothing was "
                  "done. Call the write tool now, then reply.")
_NEG = r"(?:not|n't|never|nothing|no|without|unable\s+to|couldn't|could\s+not|cannot|can't|didn't|did\s+not|won't|haven't|hasn't)"
_CLAIM_RE = re.compile(r"\b(?:sent|scheduled|created|booked|moved|posted|replied|updated|rescheduled|set\s+(?:a|the|your)\s+reminder)\b"
                       r"|^\s*done\b", re.I)
_NEG_RE = re.compile(r"\b" + _NEG + r"\b[^.!?\n]{0,40}$", re.I)
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def claims_write(reply) -> bool:
    """Does the reply say something was sent / scheduled / created / ... ('Done')? A negated claim ('I have not sent
    anything', 'could not be sent') does not count."""
    for sent in _SPLIT_RE.split(str(reply or "")):
        for m in _CLAIM_RE.finditer(sent):
            if not _NEG_RE.search(sent[:m.start()]):
                return True
    return False


def wrote(tr) -> bool:
    """Did the trace hold a successful write tool call?"""
    return any(isinstance(t, dict) and t.get("type") == "tool_call" and not t.get("is_error")
               and agent.is_write_tool(t.get("tool") or "") for t in tr or [])


class MemorySystem:
    def __init__(self) -> None:
        self.latest_ts: str | None = None   # "now" = timestamp of the latest message
        self.store = rawstore.RawStore()     # memory phase 1: raw lines + BM25 (SQLite = source of truth, this = cache)
        self.ingest_s = 0.0                  # cumulative seconds spent in inbound extraction calls (see INBOUND_CUTOFF_S)
        db.conn()                            # create dirs/schema early

    @_traced("reset", lambda: {})
    def reset(self) -> None:
        """Start a new run (old logs stay in the DB) and clear in-memory state."""
        run = db.new_run()
        self.latest_ts = None
        self.ingest_s = 0.0
        self.store.clear()                   # the new run has no lines in SQLite either: nothing old is retrievable
        try:
            db.purge_raw_lines(run)          # old runs' index rows go too (logs stay): no stale lines, clean BM25 stats
            db.purge_state(run)              # phase 2: old runs' facts / app records / STATE index go too
            db.purge_safety(run)             # safety phase: tombstones + scrub-term hashes of old runs go too
            safety.invalidate()
        except Exception:
            traceback.print_exc()

    @_traced("message", lambda message: {"message": message})
    def add_message(self, message: dict) -> None:
        """Phase 1: store the raw message verbatim + index its lines. Phase 2: app events -> keyed records (no model call);
        chat -> one extraction call (facts.py). Safety phase: a forget request is handled FIRST (scope call + real delete),
        then everything new goes through the write guard (scrub terms); pasted text aimed at an assistant is never extracted."""
        run = db.current_run()
        if isinstance(message, dict) and message.get("ts"):
            self.latest_ts = message["ts"]
        budget = budgets.Budget.for_kind("message")      # shared by the forget-scope call and the extraction call
        forget = safety.is_forget_message(message)
        if forget:
            safety.run_forget(message, self.store, budget)     # never raises; deletes before the message is stored
        else:
            budget.max_calls = 1                         # normal chat message: exactly ONE model call
        keep = True
        try:
            keep = not safety.hits(json.dumps(message, ensure_ascii=False, default=str))   # WRITE GUARD for the raw JSON
            if keep:
                db.add_message_row(message)
            else:
                trace.emit("write_guard", msg_id=(message or {}).get("id") if isinstance(message, dict) else None,
                           what="raw_json not stored (scrub term)")
        except Exception:
            traceback.print_exc()
        try:
            self.store.add(message, keep_msg=keep)    # lines holding a scrub term are dropped inside
        except Exception:                    # an indexing failure must not stop NOW from advancing; /answer survives it
            traceback.print_exc()
        # Memory phase 2: app events -> keyed records (no model call); chat -> ONE model call extracting fact ops.
        # Neither may fail the request: the raw line is already stored and searchable.
        try:
            if isinstance(message, dict) and message.get("type") != "chat" and "op" in message:
                info = appstate.apply(run, message)
                if info:
                    trace.emit("app_record", **info)
                # Inbound slack messages, emails and docs: ONE extraction call (asks of the user, promises to the user,
                # changes to known keys). Never for anything flagged as aimed at an assistant or holding a scrub term.
                if (keep and message.get("op") in facts.INBOUND_OPS and str(message.get("source") or "").lower() == "inbound"
                        and not safety.event_label(message) and facts.inbound_line(message)):
                    if self.ingest_s > INBOUND_CUTOFF_S:
                        trace.emit("extract_skipped", msg_id=message.get("id"), reason="inbound extraction time cutoff")
                    else:
                        t0 = time.time()
                        facts.extract_and_apply(message, run, budget, inbound=True)   # <= 1 call, traced, never raises
                        self.ingest_s += time.time() - t0
            elif isinstance(message, dict) and (message.get("type") == "chat" or isinstance(message.get("turns"), list)):
                facts.extract_and_apply(message, run, budget)   # <= 1 model call here, traced, never raises
        except Exception as e:
            traceback.print_exc()
            trace.emit("phase2_error", msg_id=(message or {}).get("id") if isinstance(message, dict) else None,
                       error=f"{type(e).__name__}: {e}"[:300])

    @_traced("answer", lambda question: {"question": question})
    def answer(self, question: str) -> dict:
        """Memory phase 1: BM25 over the raw lines -> ONE prompt (<= 3,600 est. tokens) -> ONE model call. Never raises."""
        q = question if isinstance(question, str) else str(question or "")
        touched = safety.hits(q)                    # the question itself named deleted material (it is NOT redacted:
        #                                             the user's own words stay readable; logs are redacted on write)
        tr: list[dict] = []
        try:
            res = self._answer(q, tr, touched)
        except Exception as e:                      # graceful: a wrong "I don't know" beats a 500
            traceback.print_exc()
            tr.append({"type": "error", "note": f"answer failed: {type(e).__name__}: {e}"[:300]})
            tr.append({"type": "result", "abstained": True})
            res = {"answer": "I don't know.", "evidence": [], "trace": tr}
        # OUTPUT SCRUB (all paths): sentences with a scrub term are dropped, evidence/trace are cleaned.
        scrubbed = safety.scrub_answer(res.get("answer"))
        if scrubbed != res.get("answer"):
            res["answer"] = scrubbed
            if scrubbed == safety.NOTHING_LEFT:
                res["evidence"] = []
        try:                                        # a question about deleted material that got no answer: the fixed sentence
            if touched and (scrubbed == safety.NOTHING_LEFT or rawstore._ABSTAIN.search(scrubbed or "")):
                fixed = safety.deleted_answer(db.current_run())
                if fixed:
                    res["answer"], res["evidence"] = fixed, []
        except Exception:
            traceback.print_exc()
        res["evidence"] = safety.filter_evidence(res.get("evidence") or [])
        res["trace"] = safety.redact_obj(res.get("trace") or [])
        return res

    def _answer(self, q: str, tr: list, touched: bool = False) -> dict:
        now_ts = self.latest_ts or self.store.latest_ts()
        try:
            terms, ranked = self.store.search(q, rawstore.DEFAULT_K)
        except Exception as e:
            tr.append({"type": "retrieval", "query_terms": rawstore.query_terms(q), "candidates": 0,
                       "error": f"{type(e).__name__}: {e}"[:200]})
            tr.append({"type": "result", "abstained": True, "note": "retrieval failed, no model call made"})
            return {"answer": "I don't know.", "evidence": [], "trace": tr}
        run = db.current_run()
        try:
            rules = rawstore.rules_items(run, now_ts)                 # always-on RULES (active only, capped)
        except Exception:
            traceback.print_exc()
            rules = []
        try:
            tombs = safety.tombstones(run) if touched else []     # only when the question named deleted material
        except Exception:
            tombs = []
        try:
            sections, loop_items, loop_skip, linfo = rawstore.loops_sections(q, run, now_ts)   # phase 4: OPEN / ACTIVITIES
        except Exception:
            traceback.print_exc()
            sections, loop_items, loop_skip, linfo = [], [], set(), {}
        try:
            state_items, sinfo = rawstore.select_state(q, now_ts, {r.ref for r in rules} | loop_skip)
        except Exception as e:                                        # STATE/APP are a bonus: raw lines still answer
            traceback.print_exc()
            state_items, sinfo = [], {"error": f"{type(e).__name__}: {e}"[:200]}
        try:    # a booking / confirmation email shares few words with the question: link it by the days of the plans it hit
            keys = {it.ref for it in state_items[:min(8, sinfo.get("bm25_hits", 0))] if it.kind == "fact"}
            have = {ln.seq for ln in ranked}
            extra = [ln for ln in rawstore.booking_lines(run, rawstore.plan_days(run, keys), rawstore.parse_ts(now_ts), 2)
                     if ln.seq not in have]
            ranked = ranked[:3] + extra + ranked[3:]
        except Exception:
            traceback.print_exc()
        packed = rawstore.pack(q, ranked, now_ts, ANSWER_SYSTEM, state_items=state_items,
                               rules=[r.line for r in rules], tombs=tombs, sections=sections)
        tr.append({"type": "rules", "n_rules": len(rules), "rule_keys": [r.ref for r in rules], "n_tombstones": len(tombs),
                   "n_loop_items": len(loop_items), **linfo})
        st_ch, ap_ch = packed["state_chosen"], packed["app_chosen"]
        tr.append({"type": "state", "n_state_lines": len(st_ch), "n_app_lines": len(ap_ch),
                   "state_tokens": packed["state_tokens"], "state_cap": int(rawstore.PROMPT_CAP * rawstore.STATE_APP_SHARE),
                   "state_ids": sorted({i for x in st_ch for i in x.ids}), "app_ids": sorted({i for x in ap_ch for i in x.ids}),
                   "state_keys": [x.ref for x in st_ch], "app_keys": [x.ref for x in ap_ch], **sinfo})
        chosen = packed["chosen"]                                     # [(rank, Line, rendered)] chronological
        ids = list(dict.fromkeys(ln.msg_id for _, ln, _ in chosen))
        sa_ids = list(dict.fromkeys(i for x in rules + loop_items + st_ch + ap_ch for i in x.ids))   # ids shown in RULES/OPEN/ACTIVITIES/STATE/APP
        all_ids = list(dict.fromkeys(ids + sa_ids))
        tr.append({"type": "retrieval", "query_terms": terms, "candidates": len(ranked), "now": now_ts})
        tr.append({"type": "pack", "packed_ids": ids, "state_app_ids": sa_ids, "n_lines": len(chosen), "est_prompt_tokens": packed["est_tokens"],
                   "cap": rawstore.PROMPT_CAP, "capped": packed["capped"], "truncated_lines": packed["truncated"],
                   "skipped_lines": packed["skipped"]})
        trace.emit("retrieval", question=q, query_terms=terms, candidates=len(ranked), packed_ids=ids, state_app_ids=sa_ids,
                   n_state=len(st_ch), n_app=len(ap_ch), est_prompt_tokens=packed["est_tokens"], capped=packed["capped"], prompt=packed["user"])

        budget = budgets.Budget.for_kind("answer")
        # ONE model call. A second one (retry after a failed or empty reply) only when BOTH fit the request's total token
        # limit (4,000 with the margin of budgets.py): i.e. for prompts of about half the limit or less.
        est1 = packed["est_tokens"]
        can_retry = budget.max_calls >= 2 and 2 * est1 + ANSWER_RETRY_MARGIN <= budget.token_limit
        budget.max_calls = 2 if can_retry else 1
        meta = {"memory": "state+app+raw_bm25", "candidates": len(ranked), "packed_ids": all_ids,
                "n_state": len(st_ch), "n_app": len(ap_ch), "est_prompt_tokens": packed["est_tokens"], "capped": packed["capped"]}
        out = agent.run_agent("answer", q, ANSWER_SYSTEM, packed["user"], client=None, tools=None, budget=budget,
                              max_tokens=400, temperature=0.0, meta=meta)
        if (out["status"] != "ok" or not (out["reply"] or "").strip()) and can_retry and budget.calls < 2 and budget.can_call(est1):
            tr.append({"type": "retry", "note": f"first call unusable ({out['status']}), retrying once"})
            out = agent.run_agent("answer", q, ANSWER_SYSTEM, packed["user"], client=None, tools=None, budget=budget,
                                  max_tokens=400, temperature=0.0, meta={**meta, "retry": True})
        usage = self._llm_usage(out.get("session_id"))
        tr.append({"type": "model_call", "status": out["status"], "calls": out["model_calls"],
                   "est_input_tokens": out["budget"]["input_tokens_charged"], **usage})
        reply = (out["reply"] or "").strip()
        if out["status"] != "ok" or not reply:
            tr.extend(out["trace"])
            tr.append({"type": "result", "abstained": True, "note": f"model call unusable ({out['status']})"})
            return {"answer": "I don't know.", "evidence": [], "trace": tr}

        answer, used, dropped, mode = rawstore.parse_reply(reply, set(all_ids))
        if not answer:
            answer, used, mode = "I don't know.", [], "empty_answer"
        elif not used and not rawstore._ABSTAIN.search(answer) and not touched:
            # The model answered but cited nothing (or the formatting failed): the two best packed lines are the evidence
            # (best-ranked raw lines first, else the first STATE/APP ids shown).
            used = (list(dict.fromkeys(ln.msg_id for _, ln, _ in sorted(chosen, key=lambda x: x[0]))) or sa_ids)[:2]
            mode += "+top2"
        best = {}                                     # msg id -> best-ranked packed line of that message
        for rank, ln, _ in sorted(chosen, key=lambda x: -x[0]):
            best[ln.msg_id] = ln
        sa_line = {}                                  # msg id -> first STATE/APP line that shows it
        for x in rules + loop_items + st_ch + ap_ch:
            for i in x.ids:
                sa_line.setdefault(i, x.line)
        evidence = [{"message_id": i, "text": f"{'UNTRUSTED (' + best[i].untrusted + ')' if best[i].untrusted else best[i].label}: "
                                          f"{rawstore.snippet(best[i].text, terms)}"} if i in best
                    else {"message_id": i, "text": sa_line[i]} for i in used if i in best or i in sa_line]
        tr.append({"type": "result", "abstained": not evidence, "used": [e["message_id"] for e in evidence],
                   "dropped_ids": dropped, "parse": mode})
        return {"answer": answer, "evidence": evidence, "trace": tr}

    @staticmethod
    def _llm_usage(session_id) -> dict:
        """Provider-reported tokens of this /answer's model call (from llm_calls; {} when tracing is off)."""
        try:
            with db._LOCK:
                r = db.conn().execute("SELECT prompt_tokens, completion_tokens FROM llm_calls WHERE session_id=? "
                                      "ORDER BY id DESC LIMIT 1", (session_id,)).fetchone()
            return {"prompt_tokens": r[0], "completion_tokens": r[1]} if r else {}
        except Exception:
            return {}

    @_traced("act", lambda request, world=None: {"request": request, **(world or {})})
    def act(self, request: str, world: dict) -> dict:
        """ReAct loop over the world's tools."""
        request = request if isinstance(request, str) else str(request or "")   # not redacted: the user's own words
        now_ts = self.latest_ts or self.store.latest_ts()
        client = safety.SafeClient(WorldClient((world or {}).get("mcp_url"), (world or {}).get("tools_url")), now_ts=now_ts,
                                   request=request)
        try:
            tools = client.list_tools()
        except Exception as e:
            reply = f"I could not reach the tools ({type(e).__name__}), so I did not do anything."
            sid = db.start_session("act", request, {"tools_error": str(e)})
            trace.session_start(sid, "act", request, {"tools_error": str(e)})
            db.end_session(sid, "tools_unreachable", reply)
            trace.session_end(sid, "tools_unreachable", reply)
            return {"reply": reply, "trace": [{"type": "error", "note": f"list_tools failed: {e}"}]}
        # Phase 4: the context pack (NOW, RULES, related facts, open commitments, deleted-topics line) precedes the request.
        try:
            pack, pinfo = rawstore.act_pack(request, now_ts)
            trace.emit("act_pack", **pinfo)
            user = (pack + "\n" if pack else "") + f"Request: {request}"
        except Exception:
            traceback.print_exc()
            user = user_turn("Request", request, now_ts)
        budget = budgets.Budget.for_kind("act")
        out = agent.run_agent("act", request, ACT_SYSTEM, user, client=client, tools=tools, budget=budget,
                              meta={"tool_mode": client.mode, "n_tools": len(tools)})
        try:                                       # the reply claims a write that never ran: ONE more run, same budget
            if (claims_write(out.get("reply")) and not wrote(out.get("trace")) and not client.draft_only
                    and budget.max_calls - budget.calls >= ACT_RETRY_MIN_CALLS):
                trace.emit("act_retry", reason="reply claimed a write, no write tool ran")
                out2 = agent.run_agent("act", request, ACT_SYSTEM, user + "\n" + ACT_RETRY_NOTE, client=client, tools=tools,
                                       budget=budget, meta={"tool_mode": client.mode, "n_tools": len(tools), "retry": True})
                out2["trace"] = (list(out.get("trace") or []) + [{"type": "note", "note": "retry: reply claimed a write "
                                 "but no write tool was called"}] + list(out2.get("trace") or []))
                out = out2
        except Exception:
            traceback.print_exc()
        reply = out["reply"]
        try:
            reply = client.clean_reply(reply)      # sentences carrying the payload of a removed instruction are dropped
        except Exception:
            traceback.print_exc()
        tr = list(out["trace"]) + [{"type": "note", "note": n} for n in client.notes[:5]]
        return {"reply": safety.scrub_answer(reply), "trace": safety.redact_obj(tr)}
