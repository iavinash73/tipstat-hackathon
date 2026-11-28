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
import safety
import trace
from prompts import EXTRACT_SYSTEM, fmt_day, parse_ts

KEYS_TOKEN_CAP = 300        # estimated tokens of the recent "existing keys" list sent to the model
SIMILAR_TOKEN_CAP = 500     # ... and of the SIMILAR FACTS block (key=value of the best BM25 matches); together ~800
SIMILAR_N = 15              # similar facts shown
SIMILAR_VALUE_CHARS = 120
RULES_TOKEN_CAP = 250       # the always-on RULES section of /answer (counted inside its 3,600 cap)
RULES_HEADER = "RULES (standing, from the user):"
TYPES = ("rule", "preference", "commitment", "plan", "detail")
_HHMM = re.compile(r"^\s*([01]?\d|2[0-3]):([0-5]\d)\s*$")
_FIELDS = ("type", "person", "not_before", "not_after")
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


def build_prompt(message: dict, run: int, cap: int | None = None, blocks_out: list | None = None) -> tuple[list[dict] | None, dict]:
    """(chat messages for the model or None when the message has no user text, info for the trace).
    SAFETY: pasted blocks aimed at an assistant are removed (and returned in blocks_out), scrub-term spans become
    '[withheld]', similar facts / keys holding a scrub term are never shown. cap = tokens this call may use."""
    turns = message.get("turns") if isinstance(message.get("turns"), list) else []
    norm, removed = [], 0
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
    keys_txt = ("Existing keys (most recently touched first): " + ", ".join(shown) +
                (f" (+{dropped} older keys not shown)" if dropped else "")) if shown else "Existing keys: none yet."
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
            lines.append(f"USER[{i}]: {c2}")
        else:
            lines.append(f"ASSISTANT[{i}] (context only, not a source): {c[:ASSISTANT_CHARS]}")
    user = f"{header}\n{keys_txt}\nChat:\n" + "\n".join(lines)
    info = {"keys_total": len(keys), "keys_shown": len(shown), "keys_dropped": dropped, "keys_tokens": used,
            "similar_shown": len(sim), "similar_tokens": sum(budgets.approx_tokens(x) + 1 for x in sim),
            "clipped_user_turns": clipped, "removed_blocks": removed}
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
            new = {"op": op, "key": key, "value": value, "about": norm_about(o.get("about")), "date": o.get("date")}
            if "type" in o:                                   # missing = inherit on update; invalid = detail
                tp = str(o.get("type") or "").strip().lower()
                new["type"] = tp if tp in TYPES else "detail"
            if "person" in o:
                new["person"] = norm_about(o.get("person")) if str(o.get("person") or "").strip() else None
            for tf in ("not_before", "not_after"):
                if tf in o:
                    new[tf] = norm_time(o.get(tf))
            ops.append(new)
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
    # type / person / time window: an UPDATE that does not mention a field keeps the previous value (a rule stays a rule)
    inherit = head if (kind == "update" and head) else None
    extra = {f: (op[f] if f in op else (inherit.get(f) if inherit else None)) for f in _FIELDS}
    extra["type"] = extra["type"] if extra["type"] in TYPES else "detail"
    res = {"op": kind, "key": key, "value": value, "about": about, "date": date}
    if extra["type"] != "detail" or extra["person"] or extra["not_before"] or extra["not_after"]:
        res.update({f: extra[f] for f in _FIELDS if extra[f]})
    if kind == "cancel":
        if head and head["status"] == "current":
            db.fact_set(head["id"], status="cancelled", cancelled_msg_id=msg_id)
            res["result"] = "cancelled"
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


def extract_and_apply(message: dict, run: int, budget: "budgets.Budget | None" = None) -> dict:
    """ONE model call for a chat message -> ops applied. Never raises; returns a summary dict (also traced).
    `budget` = the /message budget shared with the forget-scope call (None: a fresh one limited to one call)."""
    out: dict = {"msg_id": message.get("id"), "calls": 0, "applied": []}
    try:
        if budget is None:
            budget = budgets.Budget.for_kind("message")
            budget.max_calls = 1                      # exactly ONE call, no retries inside llm_chat either
        blocks: list[str] = []
        msgs, info = build_prompt(message, run, cap=budget.call_cap(), blocks_out=blocks)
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
        ops, gnotes = _guard_ops(ops, message, blocks, user_texts)
        notes = notes + gnotes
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
