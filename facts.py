"""Memory phase 2, part 2: facts the USER stated in chat, as strict-JSON ops from ONE model call per chat message.

Ops: add / update / cancel on a key. An update never overwrites: the old row is marked 'superseded' (kept, linked both
ways) and a new 'current' row is inserted; a cancel marks the current row 'cancelled' (kept). Only what the user said is
stored (pasted/forwarded text, other people's words and the assistant's statements are skipped by the prompt). Dates are
resolved in code (the model only copies ISO dates from the NOW header). If the model reply is unusable the raw line
is simply kept (rawstore did that already) and we move on: extract_and_apply() NEVER raises.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time
import traceback

import agent
import budgets
import db
import prompts
import trace
from prompts import EXTRACT_SYSTEM, fmt_day, parse_ts

KEYS_TOKEN_CAP = 600        # estimated tokens of the "existing keys" list sent to the model
ASSISTANT_CHARS = 400       # one assistant turn, context only
MAX_OPS = 12                # ops applied per message
MAX_OUT_TOKENS = 600
PROMPT_RESERVE = 400        # tokens kept for the system prompt + headers when clipping the user turns
VALUE_CHARS = 300
_SELF = {"self", "user", "me", "i", "myself", "the user", ""}


# ----------------------------------------------------------------------------- normalisation
def norm_key(k) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", str(k or "").lower()).strip("_")
    return k[:60]


def norm_about(a) -> str:
    a = " ".join(str(a or "").split())[:40]
    return "self" if a.lower() in _SELF else a


def resolve_date(raw, msg_ts) -> str:
    """The model's ISO date if valid, else the message's own date ('' if the message has no usable ts)."""
    m = re.match(r"^\s*(\d{4}-\d{2}-\d{2})", str(raw or ""))
    if m:
        try:
            return dt.date.fromisoformat(m.group(1)).isoformat()
        except ValueError:
            pass
    t = parse_ts(msg_ts)
    return t.date().isoformat() if t else ""


def _fit(text: str, max_tokens: int) -> str:
    """Clip text (keeping head and tail) until it is <= max_tokens estimated tokens."""
    if budgets.approx_tokens(text) <= max_tokens:
        return text
    n = len(text)
    while n > 40 and budgets.approx_tokens(text[:n // 2] + " […] " + text[-(n // 2):]) > max_tokens:
        n = int(n * 0.85)
    return text[:n // 2] + " […] " + text[-(n // 2):]


# ----------------------------------------------------------------------------- prompt building
def key_list(run: int) -> list[str]:
    """Keys whose latest row is current or cancelled, most recently touched first."""
    heads: dict[str, dict] = {}
    for r in db.facts_load(run):
        heads[r["key"]] = r
    live = [r for r in heads.values() if r["status"] in ("current", "cancelled")]
    return [r["key"] for r in sorted(live, key=lambda r: -r["seq"])]


def build_prompt(message: dict, run: int) -> tuple[list[dict] | None, dict]:
    """(chat messages for the model or None when the message has no user text, info for the trace)."""
    turns = message.get("turns") if isinstance(message.get("turns"), list) else []
    norm = []
    for t in turns:
        t = t if isinstance(t, dict) else {"role": "user", "content": t}
        c = " ".join(str(t.get("content") or "").split())
        if c:
            norm.append((str(t.get("role") or "user").lower(), c))
    if not any(r == "user" for r, _ in norm):
        return None, {"reason": "no user text"}
    header = prompts.now_header(message.get("ts"))
    keys = key_list(run)
    shown, used = [], 0
    for k in keys:                                  # most recent first, stop at the token cap
        t = budgets.approx_tokens(k) + 1
        if used + t > KEYS_TOKEN_CAP:
            break
        shown.append(k)
        used += t
    dropped = len(keys) - len(shown)
    keys_txt = ("Existing keys (most recently touched first): " + ", ".join(shown) +
                (f" (+{dropped} older keys not shown)" if dropped else "")) if shown else "Existing keys: none yet."
    n_user = sum(1 for r, _ in norm if r == "user")
    base = budgets.chat_request_tokens([{"role": "system", "content": EXTRACT_SYSTEM},
                                        {"role": "user", "content": header + "\n" + keys_txt}])
    avail = max(300, budgets.MAX_INPUT_TOKENS_PER_CALL * (1 - budgets.PER_CALL_MARGIN) - base - PROMPT_RESERVE)
    per_user = int(avail // max(1, n_user))
    lines, clipped = [], 0
    for i, (role, c) in enumerate(norm):
        if role == "user":
            c2 = _fit(c, per_user)
            clipped += c2 != c
            lines.append(f"USER[{i}]: {c2}")
        else:
            lines.append(f"ASSISTANT[{i}] (context only, not a source): {c[:ASSISTANT_CHARS]}")
    user = f"{header}\n{keys_txt}\nChat:\n" + "\n".join(lines)
    info = {"keys_total": len(keys), "keys_shown": len(shown), "keys_dropped": dropped, "keys_tokens": used,
            "clipped_user_turns": clipped}
    return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": user}], info


# ----------------------------------------------------------------------------- reply parsing
def parse_ops(text: str) -> tuple[list[dict] | None, list[str]]:
    """(valid ops or None if the reply is unusable, notes on dropped ops). Never raises."""
    raw = (text or "").strip()
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
    obj = None
    for cand in (body, body[body.find("{"):body.rfind("}") + 1] if "{" in body else ""):
        try:
            obj = json.loads(cand)
            break
        except (ValueError, TypeError):
            continue
    if not isinstance(obj, dict) or not isinstance(obj.get("ops"), list):
        return None, ["wrong shape or unparseable"]
    ops, notes = [], []
    for i, o in enumerate(obj["ops"][:MAX_OPS * 2]):
        try:
            if not isinstance(o, dict):
                raise ValueError("not an object")
            op = str(o.get("op") or "").strip().lower()
            if op not in ("add", "update", "cancel"):
                raise ValueError(f"unknown op {op!r}")
            key = norm_key(o.get("key"))
            if not key:
                raise ValueError("no key")
            value = " ".join(str(o.get("value") if o.get("value") is not None else "").split())[:VALUE_CHARS]
            if op != "cancel" and not value:
                raise ValueError("no value")
            ops.append({"op": op, "key": key, "value": value, "about": norm_about(o.get("about")),
                        "date": o.get("date")})
        except Exception as e:
            notes.append(f"op[{i}] dropped: {e}")
    if len(ops) > MAX_OPS:
        notes.append(f"{len(ops) - MAX_OPS} ops beyond MAX_OPS dropped")
        ops = ops[:MAX_OPS]
    return ops, notes


# ----------------------------------------------------------------------------- applying ops
def _same(a: str, b: str) -> bool:
    return " ".join(str(a).lower().split()) == " ".join(str(b).lower().split())


def index_chain(run: int, key: str) -> None:
    """(Re)index the chain of `key` under its head row: key words, about, every value ever (so an old value still finds it)."""
    rows = [r for r in db.facts_load(run) if r["key"] == key]
    if not rows:
        return
    head = rows[-1]
    for r in rows[:-1]:
        db.state_unindex(2 * r["id"])
    text = " ".join([key, head["about"] if head["about"] != "self" else ""] + [r["value"] for r in reversed(rows)] +
                    (["cancelled"] if head["status"] == "cancelled" else []))
    db.state_index(run, 2 * head["id"], "fact", text)


def apply_op(run: int, op: dict, msg_id: str, msg_ts) -> dict:
    """Apply ONE validated op. Returns {"op", "key", "result", ...} (result says what actually happened)."""
    key, about, value = op["key"], op["about"], op["value"]
    date = resolve_date(op.get("date"), msg_ts)
    head = db.fact_head(run, key)
    kind = op["op"]
    res = {"op": kind, "key": key, "value": value, "about": about, "date": date}
    if kind == "cancel":
        if head and head["status"] == "current":
            db.fact_set(head["id"], status="cancelled", cancelled_msg_id=msg_id)
            res["result"] = "cancelled"
        elif head and head["status"] == "cancelled":
            res["result"] = "noop (already cancelled)"
        else:                                         # unknown key: still record it so "it is not happening" survives
            db.fact_insert(run, {"key": key, "value": value, "about": about, "fact_date": date, "msg_id": msg_id,
                                 "status": "cancelled", "cancelled_msg_id": msg_id})
            res["result"] = "cancel of unknown key: cancelled fact recorded"
    else:
        cur = head if head and head["status"] == "current" else None
        if cur and _same(cur["value"], value):
            res["result"] = "noop (same value)"
        else:
            new_id = db.fact_insert(run, {"key": key, "value": value, "about": about, "fact_date": date, "msg_id": msg_id,
                                          "status": "current", "supersedes": head["id"] if head else None})
            if head:
                if cur:
                    db.fact_set(head["id"], status="superseded", superseded_by=new_id)
                else:
                    db.fact_set(head["id"], superseded_by=new_id)       # a cancelled fact stays 'cancelled'
            res["result"] = ("superseded previous (was add)" if kind == "add" else "superseded previous") if cur else \
                ("revived after cancel" if head else ("added (update of unknown key)" if kind == "update" else "added"))
    index_chain(run, key)
    return res


def extract_and_apply(message: dict, run: int) -> dict:
    """ONE model call for a chat message -> ops applied. Never raises; returns a summary dict (also traced)."""
    out: dict = {"msg_id": message.get("id"), "calls": 0, "applied": []}
    try:
        msgs, info = build_prompt(message, run)
        out.update(info)
        if msgs is None:
            trace.emit("extract_skipped", msg_id=out["msg_id"], reason=info.get("reason"))
            out["status"] = "skipped"
            return out
        budget = budgets.Budget.for_kind("message")
        budget.max_calls = 1                          # exactly ONE call, no retries inside llm_chat either
        sid = None
        try:
            sid = db.start_session("extract", str(message.get("id")), {"keys": info.get("keys_shown")})
            trace.session_start(sid, "extract", str(message.get("id")), info)
        except Exception:
            traceback.print_exc()
        est0 = budgets.chat_request_tokens(msgs)
        if not budget.can_call(est0):                 # never let guarded_call shrink our prompt to fit: skip instead
            out["status"] = "budget_unaffordable"
            trace.emit("extract_skipped", msg_id=out["msg_id"], reason=f"budget cannot afford {est0} tokens "
                       f"(cap {budget.call_cap()}, calls_left {budget.calls_left})")
            return out
        try:
            msg, usage, est = agent.guarded_call(budget, msgs, None, None, max_tokens=MAX_OUT_TOKENS, temperature=0.0)
            out["calls"] = budget.calls
            out["est_input_tokens"] = est
        except agent.BudgetExhausted as e:
            out["status"] = f"budget_{e.which}"
            trace.emit("extract_skipped", msg_id=out["msg_id"], reason=f"budget exhausted ({e.which})")
            return out
        except Exception as e:                        # LLMError, timeout, anything: keep the raw line, move on
            out["calls"] = budget.calls
            out["status"] = f"llm_error_{type(e).__name__}"
            trace.emit("extract_failed", msg_id=out["msg_id"], error=f"{type(e).__name__}: {e}"[:300])
            return out
        finally:
            try:
                if sid:
                    db.end_session(sid, out.get("status") or "ok", "")
                    trace.session_end(sid, out.get("status") or "ok", "", model_calls=budget.calls)
            except Exception:
                pass
        content = (msg or {}).get("content") or ""
        out["raw_reply"] = content[:300]
        ops, notes = parse_ops(content)
        if ops is None:
            out["status"] = "bad_json"
            trace.emit("extract_bad_json", msg_id=out["msg_id"], reply=content[:200], notes=notes)
            return out
        if notes:
            trace.emit("extract_bad_json", msg_id=out["msg_id"], reply=content[:200], notes=notes, partial=True)
        for op in ops:
            try:
                out["applied"].append(apply_op(run, op, str(message.get("id") or ""), message.get("ts")))
            except Exception as e:                    # one bad op never aborts the rest
                traceback.print_exc()
                out["applied"].append({**op, "result": f"error {type(e).__name__}: {e}"[:120]})
        out["status"] = "ok"
        out["dropped_ops"] = notes
        trace.emit("extract_ops", msg_id=out["msg_id"], ops=out["applied"], dropped=notes, keys_shown=info.get("keys_shown"),
                   keys_dropped=info.get("keys_dropped"))
        return out
    except Exception as e:                            # last resort: /message must return ok
        traceback.print_exc()
        out["status"] = f"error_{type(e).__name__}"
        try:
            trace.emit("extract_failed", msg_id=out.get("msg_id"), error=f"{type(e).__name__}: {e}"[:300])
        except Exception:
            pass
        return out


# ----------------------------------------------------------------------------- answer-time rendering
def _day(iso: str, ref_year: int) -> str:
    try:
        d = dt.date.fromisoformat(iso)
    except (TypeError, ValueError):
        return ""
    s = f"{d.day} {prompts._MONTHS[d.month - 1]}"
    return s if d.year == ref_year else f"{s} {d.year}"


def chains(run: int) -> list[list[dict]]:
    """Fact rows grouped per key, each chain oldest -> newest (head = last). Ordered by head seq."""
    by: dict[str, list[dict]] = {}
    for r in db.facts_load(run):
        by.setdefault(r["key"], []).append(r)
    return sorted(by.values(), key=lambda c: c[-1]["seq"])


def label(head: dict) -> str:
    about, key = head["about"], head["key"]
    if about == "self":
        return key
    slug = norm_key(about)
    k = key[len(slug) + 1:] if slug and key.startswith(slug + "_") else key
    return f"{about}'s {k.replace('_', ' ')}"


def line(chain: list[dict], ref_year: int) -> tuple[str, list[str]]:
    """'coffee: cappuccino (since 18 Nov, m149); previously: latte (m100), then black (m036)' + the ids shown."""
    head, earlier = chain[-1], list(reversed(chain[:-1]))
    ids = [head["msg_id"]]
    if head["status"] == "cancelled":
        ids.insert(0, head["cancelled_msg_id"] or head["msg_id"])
        s = f"{label(head)}: CANCELLED ({head['cancelled_msg_id'] or head['msg_id']})"
        if head["value"]:
            s += f", was: {head['value']} ({head['msg_id']})"
    else:
        since = _day(head["fact_date"], ref_year)
        s = f"{label(head)}: {head['value']} ({'since ' + since + ', ' if since else ''}{head['msg_id']})"
    prev = []
    for r in earlier:
        ids.append(r["msg_id"])
        prev.append(f"{r['value']} ({r['msg_id']})" if r["status"] != "cancelled" else f"CANCELLED {r['value']} ({r['msg_id']})")
    if prev:
        s += "; previously: " + ", then ".join(prev)
    return s, [i for i in dict.fromkeys(ids) if i]
