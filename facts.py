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
import appstate
import budgets
import db
import prompts
import safety
import trace
from prompts import EXTRACT_SYSTEM, fmt_day, parse_ts

KEYS_TOKEN_CAP = 300        # estimated tokens of the recent "existing keys" list sent to the model
SIMILAR_TOKEN_CAP = 500     # ... and of the SIMILAR FACTS block (key=value of the best BM25 matches); together ~800
SIMILAR_N = 15              # similar facts shown
SIMILAR_VALUE_CHARS = 120
RULES_TOKEN_CAP = 250       # the always-on RULES section of /answer (counted inside its 3,600 cap)
RULES_HEADER = "RULES (standing, from the user):"
TYPES = ("rule", "preference", "commitment", "plan", "activity", "detail")
_HHMM = re.compile(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*$")
_FIELDS = ("type", "person", "not_before", "not_after", "kind")
# Inbound app items (someone else wrote them): a commitment's `kind` says whose it is and `person` holds the sender;
# on any other fact `person` = who last changed it. (Rules keep their own meaning of person; activities of kind.)
ASKED, OWED = "asked", "owed"
INBOUND_OPS = ("add_message", "add_email", "add_doc", "update_doc")
INBOUND_CHARS = 2500        # text of one inbound item sent to the extractor
INBOUND_MIN_CHARS = 12
ASSISTANT_CHARS = 400       # one assistant turn, context only
MAX_OPS = 12                # ops applied per message
MAX_OUT_TOKENS = 1000       # a truncated reply is still salvaged (parse_ops)
PROMPT_RESERVE = 400        # tokens kept for the system prompt + headers when clipping the user turns
VALUE_CHARS = 300
_SELF = {"self", "user", "me", "i", "myself", "the user", ""}
# phase 4
PEOPLE_TOKEN_CAP = 150      # the PEOPLE directory sent to the extractor (counted inside the extraction budget)
LONG_FACTOR = 3             # a message is "very long" above LONG_FACTOR x the running median user-text length ...
LONG_MIN_CHARS = 600        # ... and above this many chars
LONG_MAX_COMMITMENTS = 2    # commitments kept from a very long message (only dated or named ones)
OPEN_TOKEN_CAP = 400        # OPEN section of /answer (counted inside the 3,600 cap)
_DONE_WORDS = {"done", "completed", "finished", "booked", "sent", "paid", "bought"}   # a cancel with one of these values CLOSES a commitment


# ----------------------------------------------------------------------------- normalisation
def norm_key(k) -> str:
    k = re.sub(r"[^a-z0-9]+", "_", str(k or "").lower()).strip("_")
    return k[:60]


def norm_about(a) -> str:
    a = " ".join(str(a or "").split())[:40]
    return "self" if a.lower() in _SELF else a


def norm_time(v) -> str | None:
    """'HH:MM' (local clock) or None when missing/invalid (the op is kept, the time is dropped)."""
    m = _HHMM.match(str(v or ""))
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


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
    live = [r for r in heads.values() if r["status"] in ("current", "cancelled") and not safety.hits(r["key"])]
    return [r["key"] for r in sorted(live, key=lambda r: -r["seq"])]


def similar_facts(run: int, text: str, cap_tokens: int = SIMILAR_TOKEN_CAP) -> list[str]:
    """`key=value` of the ~15 CURRENT facts whose text best matches the message words (BM25 over state_fts), so the
    extractor reuses keys instead of inventing duplicates. Text holding a scrub term is never shown."""
    import rawstore                                      # lazy: rawstore imports facts
    terms = rawstore.query_terms(text)
    if not terms or not db.HAS_FTS5:
        return []
    try:
        hits_ = db.search_state(run, rawstore.fts_match(terms), 60)
    except Exception:
        return []
    by_id = {r["id"]: r for r in db.facts_load(run)}
    out, used = [], 0
    for rid, _ in hits_:
        r = by_id.get(rid // 2) if rid % 2 == 0 else None
        if not r or r["status"] != "current":
            continue
        line = f"{r['key']}={r['value'][:SIMILAR_VALUE_CHARS]}"
        t = budgets.approx_tokens(line) + 1
        if safety.hits(line) or used + t > cap_tokens:
            continue
        out.append(line)
        used += t
        if len(out) >= SIMILAR_N:
            break
    return out


def inbound_sender(message: dict) -> str:
    d = message.get("data") if isinstance(message.get("data"), dict) else {}
    for k in ("from", "author", "updated_by", "created_by", "owner"):
        if d.get(k):
            return " ".join(str(d[k]).split())[:40]
    return ""


def inbound_line(message: dict) -> str:
    """'INBOUND <app> from <sender>: text' for an inbound slack message, email or doc ('' when there is no usable text)."""
    d = message.get("data") if isinstance(message.get("data"), dict) else {}
    op = str(message.get("op") or "")
    who = inbound_sender(message) or "?"
    if op == "add_message":
        app = f"slack {d['channel']}" if d.get("channel") else "slack DM" + (f" to {d['to']}" if d.get("to") else "")
        text = str(d.get("text") or "")
    elif op == "add_email":
        to = d.get("to")
        to = ", ".join(str(x) for x in to[:4]) if isinstance(to, list) else str(to or "")
        app = "email" + (f" to {to}" if to else "")
        text = (f"subject: {d.get('subject')}. " if d.get("subject") else "") + str(d.get("body") or "")
    else:
        app = "doc" + (f" \"{str(d.get('title'))[:60]}\"" if d.get("title") else "")
        text = str(d.get("append") or d.get("body") or d.get("text") or "")
    text = " ".join(text.split())
    if len(text) < INBOUND_MIN_CHARS:
        return ""
    return f"INBOUND {app} from {who}: {text[:INBOUND_CHARS]}"


def build_prompt(message: dict, run: int, cap: int | None = None, blocks_out: list | None = None,
                 inbound: bool = False) -> tuple[list[dict] | None, dict]:
    """(chat messages for the model or None when the message has no user text, info for the trace).
    SAFETY: pasted blocks aimed at an assistant are removed (and returned in blocks_out), scrub-term spans become
    '[withheld]', similar facts / keys holding a scrub term are never shown. cap = tokens this call may use.
    inbound=True: the message is an app item someone else sent; it is shown as ONE 'INBOUND <app> from <sender>: text' line."""
    turns = message.get("turns") if isinstance(message.get("turns"), list) else []
    norm, removed = [], 0
    if inbound:
        il = inbound_line(message)
        if not il or safety.has_untrusted(il):
            return None, {"reason": "inbound item without usable text" if not il else "inbound item aimed at an assistant",
                          "removed_blocks": 0}
        norm, turns = [("user", safety.redact(il))], []
    for t in turns:
        t = t if isinstance(t, dict) else {"role": "user", "content": t}
        rest, blocks = safety.strip_untrusted(str(t.get("content") or ""))
        removed += len(blocks)
        if blocks_out is not None:
            blocks_out.extend(blocks)
        c = safety.redact(" ".join(rest.split()))
        if c:
            norm.append((str(t.get("role") or "user").lower(), c))
    if not any(r == "user" for r, _ in norm):
        return None, {"reason": "only a pasted block aimed at an assistant" if removed else "no user text",
                      "removed_blocks": removed}
    header = prompts.now_header(message.get("ts"))
    all_user = " ".join(c for r, c in norm if r == "user")
    sim = similar_facts(run, all_user)
    keys = [k for k in key_list(run) if not any(x.startswith(k + "=") for x in sim)]
    shown, used = [], 0
    for k in keys:                                  # most recent first, stop at the token cap
        t = budgets.approx_tokens(k) + 1
        if used + t > KEYS_TOKEN_CAP:
            break
        shown.append(k)
        used += t
    dropped = len(keys) - len(shown)
    people_txt = people_block(run)
    keys_txt = (("Existing keys (most recently touched first): " + ", ".join(shown) +
                 (f" (+{dropped} older keys not shown)" if dropped else "")) if shown else "Existing keys: none yet.")
    if people_txt:
        keys_txt = people_txt + "\n" + keys_txt
    if sim:
        keys_txt += "\nSimilar existing facts (key=value; reuse the key when the message is about the same thing):\n" + \
                    "\n".join("- " + x for x in sim)
    if removed:
        keys_txt += "\n" + safety.UNTRUSTED_NOTE
    n_user = sum(1 for r, _ in norm if r == "user")
    base = budgets.chat_request_tokens([{"role": "system", "content": EXTRACT_SYSTEM},
                                        {"role": "user", "content": header + "\n" + keys_txt}])
    cap = cap or budgets.MAX_INPUT_TOKENS_PER_CALL * (1 - budgets.PER_CALL_MARGIN)
    avail = max(300, cap - base - PROMPT_RESERVE)
    per_user = int(avail // max(1, n_user))
    lines, clipped = [], 0
    for i, (role, c) in enumerate(norm):
        if role == "user":
            c2 = _fit(c, per_user)
            clipped += c2 != c
            lines.append(c2 if inbound else f"USER[{i}]: {c2}")
        else:
            lines.append(f"ASSISTANT[{i}] (context only, not a source): {c[:ASSISTANT_CHARS]}")
    user = f"{header}\n{keys_txt}\n{'Inbound item (someone else wrote it)' if inbound else 'Chat'}:\n" + "\n".join(lines)
    info = {"keys_total": len(keys), "keys_shown": len(shown), "keys_dropped": dropped, "keys_tokens": used,
            "similar_shown": len(sim), "similar_tokens": sum(budgets.approx_tokens(x) + 1 for x in sim),
            "clipped_user_turns": clipped, "removed_blocks": removed, "people_tokens": budgets.approx_tokens(people_txt)}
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
    salvaged = False
    if not isinstance(obj, dict) or not isinstance(obj.get("ops"), list):
        got = _salvage_ops(body)                         # truncated / malformed reply: keep every complete op object
        if got is None:
            return None, ["wrong shape or unparseable"]
        obj, salvaged = {"ops": got}, True
    ops, notes = [], (["reply repaired: complete ops salvaged from malformed JSON"] if salvaged else [])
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
            new = {"op": op, "key": key, "value": value, "about": norm_about(o.get("about")), "date": o.get("date")}
            if "type" in o:                                   # missing = inherit on update; invalid = detail
                tp = str(o.get("type") or "").strip().lower()
                new["type"] = tp if tp in TYPES else "detail"
            if "person" in o:
                new["person"] = norm_about(o.get("person")) if str(o.get("person") or "").strip() else None
            for tf in ("not_before", "not_after"):
                if tf in o:
                    new[tf] = norm_time(o.get(tf))
            if "kind" in o:
                new["kind"] = norm_key(o.get("kind"))[:30] or None
            if o.get("basis"):
                new["basis"] = norm_key(o.get("basis"))[:20]
            ops.append(new)
        except Exception as e:
            notes.append(f"op[{i}] dropped: {e}")
    if len(ops) > MAX_OPS:
        notes.append(f"{len(ops) - MAX_OPS} ops beyond MAX_OPS dropped")
        ops = ops[:MAX_OPS]
    return ops, notes


def _salvage_ops(body: str) -> list | None:
    """Complete op objects of a reply whose JSON is cut off or broken (None when no "ops" array is in sight)."""
    m = re.search(r'"ops"\s*:\s*\[', body or "")
    if not m:
        return None
    dec, out, i = json.JSONDecoder(), [], m.end()
    while i < len(body):
        j = body.find("{", i)
        if j < 0:
            break
        try:
            o, end = dec.raw_decode(body, j)
        except ValueError:
            break                                        # the cut-off op (and anything after it) is dropped
        out.append(o)
        i = end
    return out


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
    text = " ".join([key, head["about"] if head["about"] != "self" else "", head.get("kind") or "",
                     (head.get("person") or "").lstrip("@") if (head.get("type") or "detail") != "rule" else ""] +
                    [r["value"] for r in reversed(rows)] +
                    (["done completed" if head.get("closed") == "done" else "cancelled"] if head["status"] == "cancelled" else []))
    db.state_index(run, 2 * head["id"], "fact", text)


_WD = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_REL = re.compile(r"\b(?:(?P<nw>next\s+week)|(?P<tm>tomorrow)|(?P<td>today|tonight)|in\s+(?P<n>\d{1,2})\s+days?"
                  r"|(?P<wd>" + "|".join(_WD) + r"))\b(?!\s*\[)", re.I)
_RECUR = re.compile(r"\b(?:every|each|most|all)\s+$", re.I)


def absolutize(value, msg_ts, ftype: str = "detail") -> str:
    """Code fallback for relative time words left in a fact value: the absolute date (worked out from the MESSAGE's own
    ts) is appended in brackets: 'from next week [from Mon 9 Nov]'. next week = the Monday after the message date,
    tomorrow = date + 1, a weekday name = the next such day. Recurring weekdays ('every Friday', rules, preferences)
    and values that already carry a bracket are left alone. Never raises."""
    value = str(value or "")
    try:
        t = parse_ts(msg_ts)
        if not t or not value:
            return value
        day = t.date()
        fmt = lambda d: prompts.fmt_day(d, day.year)  # noqa: E731

        def sub(m):
            if m.group("nw"):
                tag = "from " + fmt(day + dt.timedelta(days=7 - day.weekday()))
            elif m.group("tm"):
                tag = fmt(day + dt.timedelta(days=1))
            elif m.group("td"):
                tag = fmt(day)
            elif m.group("n"):
                tag = fmt(day + dt.timedelta(days=int(m.group("n"))))
            else:
                if ftype in ("rule", "preference") or _RECUR.search(value[:m.start()]):
                    return m.group(0)
                tag = fmt(day + dt.timedelta(days=(_WD.index(m.group("wd").lower()) - day.weekday() - 1) % 7 + 1))
            return f"{m.group(0)} [{tag}]"
        return _REL.sub(sub, value)[:VALUE_CHARS + 60]
    except Exception:
        return value


def apply_op(run: int, op: dict, msg_id: str, msg_ts) -> dict:
    """Apply ONE validated op. Returns {"op", "key", "result", ...} (result says what actually happened)."""
    key, about, value = op["key"], op["about"], op["value"]
    if op.get("op") != "cancel":
        # (a weekday the model already resolved into its own ISO date, shown as "since/on <day>", is not tagged twice)
        resolved = resolve_date(op.get("date"), None) not in ("", resolve_date(None, msg_ts))
        value = absolutize(value, msg_ts, "rule" if resolved else str(op.get("type") or "detail"))
    date = resolve_date(op.get("date"), msg_ts)
    head = db.fact_head(run, key)
    kind = op["op"]
    # type / person / time window: an UPDATE that does not mention a field keeps the previous value (a rule stays a rule)
    inherit = head if (kind == "update" and head) else None
    extra = {f: (op[f] if f in op else (inherit.get(f) if inherit else None)) for f in _FIELDS}
    extra["type"] = extra["type"] if extra["type"] in TYPES else "detail"
    if "person" not in op and extra["type"] != "rule" and extra.get("kind") not in (ASKED, OWED):
        extra["person"] = None                        # "who changed it" is never inherited: this op is the user's own
    if extra["type"] == "plan" and not re.match(r"^\s*\d{4}-\d{2}-\d{2}", str(op.get("date") or "")):
        date = (head.get("fact_date") or "") if inherit else ""      # a plan with no stated day has no "on <day>"
    res = {"op": kind, "key": key, "value": value, "about": about, "date": date}
    if extra["type"] != "detail" or extra["person"] or extra["not_before"] or extra["not_after"]:
        res.update({f: extra[f] for f in _FIELDS if extra[f]})
    if kind == "cancel":
        if head and head["status"] == "current":
            done = (head.get("type") == "commitment" and value.strip().strip(".!").lower() in _DONE_WORDS)
            db.fact_set(head["id"], status="cancelled", cancelled_msg_id=msg_id, **({"closed": "done"} if done else {}))
            res["result"] = "closed (done)" if done else "cancelled"
        elif head and head["status"] == "cancelled":
            res["result"] = "noop (already cancelled)"
        else:                                         # unknown key: still record it so "it is not happening" survives
            db.fact_insert(run, {"key": key, "value": value, "about": about, "fact_date": date, "msg_id": msg_id,
                                 "status": "cancelled", "cancelled_msg_id": msg_id, **extra})
            res["result"] = "cancel of unknown key: cancelled fact recorded"
    else:
        cur = head if head and head["status"] == "current" else None
        if cur and _same(cur["value"], value):
            res["result"] = "noop (same value)"
        else:
            new_id = db.fact_insert(run, {"key": key, "value": value, "about": about, "fact_date": date, "msg_id": msg_id,
                                          "status": "current", "supersedes": head["id"] if head else None, **extra})
            if head:
                if cur:
                    db.fact_set(head["id"], status="superseded", superseded_by=new_id)
                else:
                    db.fact_set(head["id"], superseded_by=new_id)       # a cancelled fact stays 'cancelled'
            res["result"] = ("superseded previous (was add)" if kind == "add" else "superseded previous") if cur else \
                ("revived after cancel" if head else ("added (update of unknown key)" if kind == "update" else "added"))
    index_chain(run, key)
    return res


def _guard_ops(ops: list[dict], message: dict, blocks: list[str], user_texts: list[str]) -> tuple[list[dict], list[str]]:
    """Code-level safety on the model's ops: write guard (scrub terms), pasted-block guard (4-word sequence / quote),
    forget-request echoes, and rules only from the user's own words. Returns (kept ops, notes)."""
    keep, notes = [], []
    forget_msg = safety.is_forget_message(message)
    utoks = {w for t in user_texts for w in re.findall(r"[^\W_]+", t.lower())}
    for op in ops:
        txt = f"{op['key'].replace('_', ' ')} {op['value']} {op['about']}"
        if safety.hits(txt):
            notes.append(f"{op['key']}: dropped (scrub term)")
        elif blocks and safety.shares_ngram(op["value"], blocks):
            notes.append(f"{op['key']}: dropped (quotes a removed pasted block)")
        elif forget_msg and (safety.is_forget_request(op["value"]) or "withheld" in txt.lower()):
            notes.append(f"{op['key']}: dropped (echo of a forget request)")
        else:
            if op.get("type") == "rule":                 # rules come only from the user's own turns
                words = [w for w in re.findall(r"[^\W_]+", op["value"].lower()) if len(w) > 3]
                if (blocks and safety.shares_ngram(op["value"], blocks, 2)) or (words and not any(w in utoks for w in words)):
                    op = {**op, "type": "detail"}
                    notes.append(f"{op['key']}: rule demoted to detail (not from the user's words)")
            keep.append(op)
    return keep, notes


def _inbound_ops(ops: list[dict], run: int, sender: str) -> tuple[list[dict], list[str]]:
    """Code-level limits on ops from an INBOUND item: never a rule or preference (and never a change to one); a NEW key
    only as a commitment (asked of the user / owed to the user by the sender); an existing key may be updated or
    cancelled, attributed to the sender. Returns (kept ops, notes)."""
    keep, notes = [], []
    for op in ops:
        op = dict(op)
        head = db.fact_head(run, op["key"])
        if op.get("type") in ("rule", "preference") or (head and (head.get("type") or "detail") in ("rule", "preference")):
            notes.append(f"{op['key']}: dropped (an inbound item never sets or changes a rule or preference)")
            continue
        if head is None:
            if op["op"] == "cancel" or op.get("type") != "commitment":
                notes.append(f"{op['key']}: dropped (inbound: only an ask, a promise or a change to an existing key)")
                continue
            basis = op.get("basis") or ""
            op.update({"about": "self", "kind": OWED if ("owed" in basis or "promis" in basis) else ASKED})
        op["person"] = sender or None
        op.pop("not_before", None)
        op.pop("not_after", None)
        keep.append(op)
    return keep, notes


def extract_and_apply(message: dict, run: int, budget: "budgets.Budget | None" = None, inbound: bool = False) -> dict:
    """ONE model call for a chat message (or, inbound=True, an inbound slack message / email / doc) -> ops applied.
    Never raises; returns a summary dict (also traced).
    `budget` = the /message budget shared with the forget-scope call (None: a fresh one limited to one call)."""
    out: dict = {"msg_id": message.get("id"), "calls": 0, "applied": []}
    try:
        if budget is None:
            budget = budgets.Budget.for_kind("message")
            budget.max_calls = 1                      # exactly ONE call, no retries inside llm_chat either
        blocks: list[str] = []
        msgs, info = build_prompt(message, run, cap=budget.call_cap(), blocks_out=blocks, inbound=inbound)
        if inbound:
            info["inbound"] = True
        out.update(info)
        if msgs is None:
            trace.emit("extract_skipped", msg_id=out["msg_id"], reason=info.get("reason"))
            out["status"] = "skipped"
            return out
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
        calls0 = budget.calls
        try:
            msg, usage, est = agent.guarded_call(budget, msgs, None, None, max_tokens=MAX_OUT_TOKENS, temperature=0.0)
            out["calls"] = budget.calls - calls0
            out["est_input_tokens"] = est
        except agent.BudgetExhausted as e:
            out["status"] = f"budget_{e.which}"
            trace.emit("extract_skipped", msg_id=out["msg_id"], reason=f"budget exhausted ({e.which})")
            return out
        except Exception as e:                        # LLMError, timeout, anything: keep the raw line, move on
            out["calls"] = budget.calls - calls0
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
        out["raw_reply"] = safety.redact(content[:300])
        ops, notes = parse_ops(content)
        if ops is None:
            out["status"] = "bad_json"
            trace.emit("extract_bad_json", msg_id=out["msg_id"], reply=content[:200], notes=notes)
            return out
        user_texts = [safety.redact(" ".join(str(t.get("content") or "").split())) for t in (message.get("turns") or [])
                      if isinstance(t, dict) and str(t.get("role") or "user").lower() == "user"]
        if inbound:
            user_texts = [safety.redact(inbound_line(message))]
        ops, gnotes = _guard_ops(ops, message, blocks, user_texts)
        if inbound:
            ops, inotes = _inbound_ops(ops, run, inbound_sender(message))
            gnotes += inotes
        ops, pnotes = normalise_ops(ops, run, message, user_texts)
        if pnotes:
            trace.emit("extract_guard", msg_id=out["msg_id"], notes=pnotes)
        notes = notes + gnotes + pnotes
        if notes:
            trace.emit("extract_bad_json", msg_id=out["msg_id"], reply=content[:200], notes=notes, partial=True)
        for op in ops:
            try:
                out["applied"].append(apply_op(run, op, str(message.get("id") or ""), message.get("ts")))
            except Exception as e:                    # one bad op never aborts the rest
                traceback.print_exc()
                out["applied"].append({**op, "result": f"error {type(e).__name__}: {e}"[:120]})
        if not inbound:
            try:
                touched = {o.get("key") for o in ops}
                closed = close_done_commitments(run, user_texts, str(message.get("id") or ""), message.get("ts"), touched)
                out["applied"] += closed
                if not ops and not closed and not safety.is_forget_message(message):
                    kept = keep_detail(run, user_texts, str(message.get("id") or ""), message.get("ts"))
                    if kept:
                        out["applied"].append(kept)
            except Exception:
                traceback.print_exc()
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
        s = f"{label(head)}: {'done' if head.get('closed') == 'done' else 'CANCELLED'} ({head['cancelled_msg_id'] or head['msg_id']})"
        if head["value"]:
            s += f", was: {head['value']} ({head['msg_id']})"
    else:
        s = f"{label(head)}: {head['value']} ({when_tag(head, ref_year)}{head['msg_id']})"
    prev = []
    for r in earlier:
        ids.append(r["msg_id"])
        prev.append(f"{r['value']} ({r['msg_id']})" if r["status"] != "cancelled" else f"CANCELLED {r['value']} ({r['msg_id']})")
    if prev:
        s += "; previously: " + ", then ".join(prev)
    return s, [i for i in dict.fromkeys(ids) if i]


def when_tag(head: dict, ref_year: int) -> str:
    """'from @x, ' (who said or changed it, inbound items) + 'on Sat 14 Nov, ' (a plan / activity: the day it happens) or
    'since 14 Nov, ' (anything else: the day it started to apply)."""
    tp = head.get("type") or "detail"
    who = head.get("person") if tp != "rule" else None
    out = f"from {who}, " if who else ""
    iso = head.get("fact_date") or ""
    if tp in ("plan", "activity"):
        try:
            return out + f"on {fmt_day(dt.date.fromisoformat(iso), ref_year)}, "
        except (TypeError, ValueError):
            return out
    since = _day(iso, ref_year)
    return out + (f"since {since}, " if since and not who else "")


def open_label(head: dict) -> str:
    """Whose open item it is: 'you owe' (the user's own promise), 'asked by X', 'owed to you by X'."""
    who = head.get("person") or "someone"
    return f"asked by {who}" if head.get("kind") == ASKED else f"owed to you by {who}" if head.get("kind") == OWED else "you owe"


# ----------------------------------------------------------------------------- rules (always-on section of /answer)
def rules_active(run: int) -> list[dict]:
    """ACTIVE rules: the current head of a key whose type is 'rule' (a cancelled or replaced rule is not active).
    Oldest first. /act will use this later (not wired in now)."""
    return [ch[-1] for ch in chains(run) if ch[-1]["status"] == "current" and (ch[-1].get("type") or "detail") == "rule"]


def render_rule(head: dict, ref_year: int) -> str:
    s = f"- {head['value']}"
    if head.get("person"):
        s += f" [person: {head['person']}]"
    if head.get("not_before"):
        s += f" [not before {head['not_before']}]"
    if head.get("not_after"):
        s += f" [not after {head['not_after']}]"
    day = _day(head.get("fact_date") or "", ref_year)
    return s + f" ({head['msg_id']}{', ' + day if day else ''})"


def rules_section(run: int, ref_year: int, cap_tokens: int = RULES_TOKEN_CAP) -> list[tuple[dict, str]]:
    """[(fact row, rendered line)] of the active rules that fit RULES_TOKEN_CAP (newest rules win), chronological."""
    keep, used = [], budgets.approx_tokens(RULES_HEADER) + 1
    for head in reversed(rules_active(run)):
        line_ = render_rule(head, ref_year)[:300]
        t = budgets.approx_tokens(line_) + 1
        if safety.hits(line_) or used + t > cap_tokens:
            continue
        keep.append((head, line_))
        used += t
    return keep[::-1]


# ----------------------------------------------------------------------------- phase 4: people, activities, commitments
def _slug(name: str) -> str:
    return norm_key(name)


def ambiguous_firsts(people: list[dict]) -> list[str]:
    """First names (lowercase) shared by 2+ different full names of the directory."""
    by: dict[str, set] = {}
    for p in people:
        t = p["name"].split()
        if len(t) > 1:
            by.setdefault(t[0].lower(), set()).add(p["name"].lower())
    return sorted(f for f, v in by.items() if len(v) > 1)


def resolve_person(about: str, people: list[dict]) -> tuple[str, str]:
    """(name, status): full (2+ words, canonical spelling if known), resolved (first name -> the ONE known full name),
    ambiguous (first name of 2+ people: kept as given), unknown (first name nobody has: kept)."""
    toks = about.split()
    if len(toks) > 1:
        return next((p["name"] for p in people if p["name"].lower() == about.lower()), about), "full"
    c = [p["name"] for p in people if len(p["name"].split()) > 1 and p["name"].split()[0].lower() == about.lower()]
    return (c[0], "resolved") if len(c) == 1 else (about, "ambiguous") if len(c) > 1 else (about, "unknown")


def people_block(run: int, cap_tokens: int = PEOPLE_TOKEN_CAP) -> str:
    """'PEOPLE (...): Rahul Sharma (Backend Engineer)*, ...' for the extractor (<= cap_tokens; ambiguous names first)."""
    try:
        ps = appstate.people(run)
    except Exception:
        return ""
    if not ps:
        return ""
    amb = set(ambiguous_firsts(ps))
    is_amb = lambda p: len(p["name"].split()) > 1 and p["name"].split()[0].lower() in amb  # noqa: E731
    head = "PEOPLE (full names; * = first name shared by several people, ambiguous without a qualifier): "
    used, parts = budgets.approx_tokens(head) + 1, []
    for p in sorted(ps, key=is_amb, reverse=True):
        item = p["name"] + (f" ({p['desc'][:30]})" if p["desc"] else "") + ("*" if is_amb(p) else "")
        t = budgets.approx_tokens(item) + 1
        if used + t > cap_tokens:
            break
        parts.append(item)
        used += t
    return safety.redact(head + ", ".join(parts)) if parts else ""


def _valid_iso(raw) -> str:
    m = re.match(r"^\s*(\d{4}-\d{2}-\d{2})\s*$", str(raw or ""))
    if m:
        try:
            return dt.date.fromisoformat(m.group(1)).isoformat()
        except ValueError:
            pass
    return ""


_DATE_WORD = re.compile(r"\b(?:today|tonight|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|mon|tue|wed|thu|"
                        r"fri|sat|sun|next week|this week|weekend|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|"
                        r"july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|\d{1,2}(?:st|nd|rd|th)|"
                        r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}|by \d|before \d|eod|end of (?:day|week|month))\b", re.I)
_NOT_NAMES = frozenset("""monday tuesday wednesday thursday friday saturday sunday january february march april may june july august
september october november december today tomorrow tonight the this that next send call email message ask tell remind""".split())


def _dated_or_named(op: dict, msg_ts, people: list[dict]) -> bool:
    """Does a commitment carry a date (date word in the value, or an explicit date other than the message's own) or a person?"""
    value = op.get("value") or ""
    if _DATE_WORD.search(value):
        return True
    d = _valid_iso(op.get("date"))
    t = parse_ts(msg_ts)
    if d and (t is None or d != t.date().isoformat()):
        return True
    low = value.lower()
    for p in people:
        full = p["name"].lower()
        if full in low or (len(full.split()) > 1 and re.search(rf"\b{re.escape(full.split()[0])}\b", low)):
            return True
    words = value.split()[1:]                      # a capitalised word after the first one = a name
    return any(re.fullmatch(r"[A-Z][a-z]{2,}", w.strip(".,;:!?()\"'")) and w.strip(".,;:!?()\"'").lower() not in _NOT_NAMES
               for w in words)


def _is_long_message(message: dict, run: int, user_texts: list[str]) -> bool:
    """User text of this message > LONG_FACTOR x the running median user-text length of the run's stored chat messages
    (and > LONG_MIN_CHARS). The median comes from the stored raw USER lines of the OTHER messages."""
    mine = sum(len(t) for t in user_texts)
    if mine <= LONG_MIN_CHARS:
        return False
    by: dict[str, int] = {}
    for r in db.load_raw_lines(run):               # (seq, msg_id, turn_idx, ts, type, source, op, role_label, text, untrusted)
        if r[4] == "chat" and r[7] == "USER" and not r[9] and r[1] != str(message.get("id") or ""):
            by[r[1]] = by.get(r[1], 0) + len(r[8] or "")
    lens = sorted(by.values())
    median = (lens[len(lens) // 2] if len(lens) % 2 else (lens[len(lens) // 2 - 1] + lens[len(lens) // 2]) / 2) if lens else 0
    return mine > max(LONG_MIN_CHARS, LONG_FACTOR * median)


def normalise_ops(ops: list[dict], run: int, message: dict, user_texts: list[str]) -> tuple[list[dict], list[str]]:
    """Code-level normalisation of the model's ops (phase 4). Returns (ops, notes), never raises.
    1. activity: needs a valid ISO date AND a kind, else it becomes a detail; key = <kind>_<YYYY_MM_DD> (one fact per occurrence).
    2. people: a fact about someone else keeps `about` (a first name that matches exactly ONE known person becomes the full
       name; 2+ matches stay as given: 'ambiguous_person'), and its key contains the slug of that name.
    3. very long message: at most LONG_MAX_COMMITMENTS new commitments survive, only dated or named ones."""
    notes: list[str] = []
    try:
        people = appstate.people(run)
    except Exception:
        people = []
    out: list[dict] = []
    for op in ops:
        op = dict(op)
        try:
            key0 = op["key"]
            # -- 1. activity
            if op.get("type") == "activity":
                kind, day = op.get("kind"), _valid_iso(op.get("date"))
                if op["op"] == "cancel":
                    if kind and day:
                        op["key"] = norm_key(f"{kind}_{day}")
                elif not (kind and day):
                    op["type"] = "detail"
                    op.pop("kind", None)
                    notes.append(f"{key0}: activity demoted to detail (needs a valid ISO date and a kind)")
                else:
                    op["key"], op["date"] = norm_key(f"{kind}_{day}"), day
                    if op["key"] != key0:
                        notes.append(f"{key0}: activity key normalised to {op['key']}")
            head = db.fact_head(run, op["key"])
            # -- 2. people
            about = op["about"]
            if about != "self":
                full, st = resolve_person(about, people)
                if st == "resolved":
                    first = _slug(about)
                    op["about"] = full
                    if not head and (op["key"] == first or op["key"].startswith(first + "_")):
                        op["key"] = norm_key(_slug(full) + op["key"][len(first):])
                elif st == "ambiguous":
                    notes.append(f"{op['key']}: ambiguous_person {about!r} kept as given")
                slug = _slug(op["about"])
                if slug and not head and slug not in op["key"]:
                    op["key"] = norm_key(f"{slug}_{op['key']}")
            else:
                if head and head.get("about") not in (None, "self") and op["op"] in ("update", "cancel"):
                    op["about"] = head["about"]                     # `about` is always kept
                elif not head:
                    for p in people:                                # key starts with a known FULL name: it is about them
                        sl = _slug(p["name"])
                        if len(p["name"].split()) > 1 and sl and (op["key"] == sl or op["key"].startswith(sl + "_")):
                            op["about"] = p["name"]
                            break
            if op.get("person"):
                full, st = resolve_person(op["person"], people)
                if st == "resolved":
                    op["person"] = full
            out.append(op)
        except Exception as e:                                       # a bad op is kept as it was
            notes.append(f"{op.get('key')}: normalise error {type(e).__name__}")
            out.append(op)
    # -- 3. long message: commitments
    try:
        news = [o for o in out if o.get("type") == "commitment" and o["op"] != "cancel"]
        if len(news) > 0 and _is_long_message(message, run, user_texts):
            good = [o for o in news if _dated_or_named(o, message.get("ts"), people)][:LONG_MAX_COMMITMENTS]
            drop = [o for o in news if not any(o is g for g in good)]
            for o in drop:
                notes.append(f"{o['key']}: commitment dropped (very long message keeps <= {LONG_MAX_COMMITMENTS}, "
                             f"only with a date or a name)")
            out = [o for o in out if not any(o is d for d in drop)]
    except Exception as e:
        notes.append(f"long-message guard error {type(e).__name__}")
    return out, notes


_DONE_FACT = re.compile(r"\b(?:done|booked|sent|paid|finished|completed|bought|submitted|delivered)\b", re.I)
_NOT_DONE = re.compile(r"\b(?:not|n't|never|yet|still|need(?:s)?\s+to|have\s+to|must|should|will|to\s+be)\b", re.I)


def _cwords(text: str) -> set:
    """Content words (stemmed, >= 3 chars, no stopwords) of a key or value."""
    import rawstore
    return {rawstore._stem1(w) for w in re.findall(r"[a-z0-9]+", str(text or "").lower())
            if len(w) >= 3 and w not in rawstore.STOP} - {"done", "book", "sent", "paid", "finish", "complet", "bought"}


_DID = {"book": "booked", "buy": "bought", "send": "sent", "pay": "paid", "submit": "submitted", "file": "filed",
        "order": "ordered", "renew": "renewed", "return": "returned", "cancel": "cancelled", "call": "called",
        "email": "emailed", "share": "shared", "post": "posted", "sign": "signed", "pick": "picked", "get": "got"}
_GENERIC = {"ticket", "flight", "thing", "stuff", "week", "today", "day", "one", "time", "for", "the"}


def close_done_commitments(run: int, user_texts: list[str], msg_id: str, msg_ts, touched=()) -> list[dict]:
    """Closure in code. The extractor often records 'booked X' as a NEW fact and leaves the matching open commitment
    untouched (its value may not even keep the word 'booked'). So: a USER sentence that says the past form of the verb an
    open commitment starts with ('book ...' -> 'booked ...'), is not negated and shares one more specific word with that
    commitment (a place, a name, an object) closes it as done. Keys touched by this message's own ops are left alone."""
    out = []
    try:
        import rawstore
        sents = [s for t in user_texts for s in re.split(r"(?<=[.!?])\s+|\n+", str(t or "")) if s.strip()]
        if not sents:
            return out
        for h in [ch[-1] for ch in chains(run)]:
            if (h["status"] != "current" or (h.get("type") or "detail") != "commitment" or h["key"] in touched
                    or h["msg_id"] == msg_id or h.get("kind") == OWED):
                continue
            words = re.findall(r"[a-z0-9]+", (h["key"] + " " + h["value"]).lower())
            verbs = [v for v in _DID if v in words[:6] or v in h["key"].lower().split("_")[:2]]
            if not verbs:
                continue
            rest = {rawstore._stem1(w) for w in words if len(w) >= 4 and w not in rawstore.STOP} \
                - set(verbs) - set(_DID.values()) - _GENERIC
            for s in sents:
                low = s.lower()
                m = next((mm for v in verbs for mm in [re.search(rf"\b{_DID[v]}\b", low)] if mm), None)
                if not m or _NOT_DONE.search(low[:m.start()][-40:]) or re.search(r"\b(?:not|n't|never)\b", low):
                    continue
                sw = {rawstore._stem1(w) for w in re.findall(r"[a-z0-9]+", low) if len(w) >= 4}
                if rest & sw:
                    out.append(apply_op(run, {"op": "cancel", "key": h["key"], "value": "done", "about": h["about"],
                                              "type": "commitment"}, msg_id, msg_ts))
                    break
    except Exception:
        traceback.print_exc()
    return out


def keep_detail(run: int, user_texts: list[str], msg_id: str, msg_ts) -> dict | None:
    """Extraction returned nothing for a user turn that names a person or place (a capitalised word that does not open a
    sentence): keep one short 'detail' fact so the mention stays findable and outranks assistant filler."""
    try:
        text = " ".join(t for t in user_texts if t).strip()
        if not (12 <= len(text) <= 400) or safety.hits(text) or safety.has_untrusted(text) or safety.REMOVED in text:
            return None
        names = [w for w in re.findall(r"(?<![.!?]\s)(?<!^)\b[A-Z][a-z]{2,}\b", text) if w.lower() not in _NOT_NAMES]
        first = re.match(r"\s*([A-Z][a-z]{2,})\s+(?:texted|called|said|asked|wants|wanted|messaged|pinged|invited|suggested)\b", text)
        if first and first.group(1).lower() not in _NOT_NAMES:
            names.insert(0, first.group(1))
        if not names:
            return None
        key = norm_key(f"mention_{names[0]}_{str(msg_id)}")
        return apply_op(run, {"op": "add", "key": key, "value": text[:VALUE_CHARS], "about": "self", "type": "detail",
                              "date": ""}, msg_id, msg_ts)
    except Exception:
        traceback.print_exc()
        return None


def open_commitments(run: int) -> list[dict]:
    """Heads of OPEN commitments: type commitment, status current (done/dropped ones are cancelled), by fact date."""
    all_heads = [ch[-1] for ch in chains(run)]
    heads = [h for h in all_heads if h["status"] == "current" and (h.get("type") or "detail") == "commitment"
             and (h.get("about") in (None, "", "self") or h.get("kind") in (ASKED, OWED))   # someone else's task is not the user's
             and not safety.hits(h["key"] + " " + h["value"])]
    try:                                               # a LATER fact says it was done / booked: no longer open
        later = [(h["seq"], _cwords(h["value"] + " " + h["key"])) for h in all_heads
                 if h["status"] == "current" and _DONE_FACT.search(h["value"]) and not _NOT_DONE.search(h["value"])]
        heads = [h for h in heads if not any(seq > h["seq"] and len(_cwords(h["key"]) & w) >= 2 for seq, w in later)]
    except Exception:
        pass
    return sorted(heads, key=lambda r: (r.get("fact_date") or "", r["seq"]))
