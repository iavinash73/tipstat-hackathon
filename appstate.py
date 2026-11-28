"""Memory phase 2, part 1: app events -> keyed records (SQLite table app_records). NO model call.

One record per app object (calendar:<event id>, task:<key>, reminder:<id>, doc:<id>, person:<id>, email:<thread>,
slack:<channel|dm|thread>). A change keeps the latest state (cur_text) plus what it was before (prev_text, e.g. the old
time of a moved meeting) and a small capped history; a cancel keeps the record, marked cancelled. Communication events
(email / slack messages) are append-only: the record shows the latest message, the raw lines stay in rawstore for BM25.
Every record carries its message ids (first / last / cancelled). Never raises out of apply() (the caller also guards it).
"""
from __future__ import annotations

import json
import re

import db
import safety
from prompts import fmt_day, parse_ts

HIST_MAX = 6          # prior states kept per record
CLIP = 160            # one free-text field in a record line
DATA_CLIP = 4000      # one string stored in data_json
COMM_KINDS = ("email", "slack")   # append-only: never used as "recent" filler at answer time
_DONE = {"done", "closed", "resolved", "complete", "completed", "finished"}
_CANC = {"cancelled", "canceled", "wontfix", "won't do", "abandoned", "dropped"}


def _clip(s, n: int = CLIP) -> str:
    s = " ".join(str(s if s is not None else "").split())
    return s if len(s) <= n else s[:n].rstrip() + "…"


def _when(v, ref_year: int) -> str:
    """ISO datetime/date -> 'Mon 9 Nov 18:00' (local time of the string); anything else -> clipped text."""
    t = parse_ts(v) if isinstance(v, str) else None
    if t is None:
        return _clip(v, 60)
    s = fmt_day(t.date(), ref_year)
    return s + (f" {t:%H:%M}" if len(str(v).strip()) > 10 else "")


def _names(v) -> str:
    if isinstance(v, (list, tuple)):
        out = []
        for x in v:
            out.append(str(x.get("email") or x.get("name") or x) if isinstance(x, dict) else str(x))
        return ", ".join(out[:6]) + (f" +{len(out) - 6}" if len(out) > 6 else "")
    return _clip(v, 80)


def _capped(d: dict) -> dict:
    return {k: (v[:DATA_CLIP] if isinstance(v, str) else v) for k, v in d.items()}


# ----------------------------------------------------------------------------- per-kind rendering
def _range(d: dict, ry: int) -> str:
    """'Mon 9 Nov 18:00-18:45' (end only when it is a time on the same day, else ' - <end>')."""
    if not d.get("start"):
        return ""
    w = _when(d["start"], ry)
    s, e = parse_ts(d["start"]), parse_ts(d.get("end")) if d.get("end") else None
    if s is not None and e is not None and len(str(d["end"])) > 10:
        w += f"-{e:%H:%M}" if e.date() == s.date() else f" - {_when(d['end'], ry)}"
    return w


def _cal_text(d: dict, key: str, ry: int) -> str:
    parts = [_clip(d.get("title") or key.split(":", 1)[-1], 80), _range(d, ry)]
    if d.get("location"):
        parts.append(f"@{_clip(d['location'], 50)}")
    if d.get("attendees"):
        parts.append(f"with {_names(d['attendees'])}")
    if d.get("rsvp"):
        parts.append(f"[RSVP {d['rsvp']}" + (f": {_clip(d['rsvp_note'], 60)}" if d.get("rsvp_note") else "") + "]")
    return " ".join(p for p in parts if p)


def _cal_was(old: dict, new: dict, ry: int) -> str:
    """Only what changed, old values: 'Fri 6 Nov 18:00-18:45; location X'."""
    out = []
    if old.get("start") != new.get("start") or old.get("end") != new.get("end"):
        out.append(_range(old, ry) or "time unknown")
    for k in ("title", "location", "attendees"):
        if old.get(k) != new.get(k) and old.get(k) not in (None, ""):
            out.append(f"{k} {_names(old[k])}")
        elif old.get(k) != new.get(k) and k != "title":
            out.append(f"{k} none")
    if old.get("rsvp") != new.get("rsvp"):
        out.append(f"RSVP {old.get('rsvp') or 'none'}")
    return "; ".join(out)


_TASK_FIELDS = ("title", "status", "assignee", "priority", "due", "labels", "description")


def _task_text(d: dict, key: str, ry: int) -> str:
    head = _clip(d.get("title") or key.split(":", 1)[-1], 80)
    bits = [f"{k}={_when(d[k], ry) if k == 'due' else _clip(d[k], 40)}" for k in ("status", "assignee", "priority", "due") if d.get(k)]
    if d.get("description"):
        bits.append(f"desc: {_clip(d['description'], 80)}")
    if d.get("last_comment"):
        bits.append(f"last comment: {_clip(d['last_comment'], 100)}")
    return head + ((" " + "; ".join(bits)) if bits else "")


def _task_was(old: dict, new: dict, ry: int) -> str:
    out = [f"{k} {_when(old[k], ry) if k == 'due' else _clip(old.get(k), 40) or 'none'}"
           for k in _TASK_FIELDS if k != "description" and old.get(k) != new.get(k) and (old.get(k) or k in ("status", "assignee", "due"))]
    return "; ".join(out)


def _rem_text(d: dict, key: str, ry: int) -> str:
    what = d.get("text") or d.get("title") or d.get("note") or key.split(":", 1)[-1]
    due = next((d[k] for k in ("due", "when", "remind_at", "time", "at") if d.get(k)), None)
    return _clip(what, 120) + (f" (due {_when(due, ry)})" if due else "")


def _doc_text(d: dict, key: str, ry: int) -> str:
    t = _clip(d.get("title") or key.split(":", 1)[-1], 80)
    latest = d.get("last_append") or d.get("body") or ""
    s = f"{t}" + (f"; latest edit: {_clip(latest, 120)}" if latest else "")
    if d.get("last_comment"):
        s += f"; last comment: {_clip(d['last_comment'], 100)}"
    return s


def _generic_text(d: dict, key: str, ry: int) -> str:
    bits = []
    for k, v in d.items():
        if k in ("id", "ts", "created_by") or v in (None, "", [], {}):
            continue
        bits.append(f"{k}={_when(v, ry) if isinstance(v, str) and k in ('start', 'end', 'due') else _clip(v, 60)}")
        if len(bits) >= 8:
            break
    return "; ".join(bits) or key


_RENDER = {"calendar": _cal_text, "task": _task_text, "reminder": _rem_text, "doc": _doc_text}


# ----------------------------------------------------------------------------- op -> (key, kind, action, fields)
def _id(d: dict, *names) -> str:
    for n in names:
        if d.get(n) not in (None, ""):
            return str(d[n])
    return ""


def _route(op: str, d: dict, msg: dict) -> tuple[str, str, str, dict] | None:
    """(key, kind, action, fields). action: add | update | cancel | complete | rsvp | comment | append | message."""
    if op in ("add_event", "update_event", "cancel_event", "rsvp_event"):
        key = "calendar:" + (_id(d, "id", "event_id") or "?")
        f = {k: v for k, v in d.items() if k not in ("id", "event_id", "created_by")}
        if op == "rsvp_event":
            return key, "calendar", "rsvp", {"rsvp": d.get("response"), "rsvp_note": d.get("note")}
        return key, "calendar", {"add_event": "add", "update_event": "update", "cancel_event": "cancel"}[op], f
    if op in ("add_task", "update_task", "add_task_comment"):
        key = "task:" + (_id(d, "key", "id", "task_id", "task_key") or "?")
        f = {k: v for k, v in d.items() if k not in ("key", "id", "task_id", "task_key", "comment", "author", "ts")}
        if op == "add_task_comment":
            return key, "task", "comment", {"last_comment": _comment_text(d)}
        if d.get("comment"):
            f["last_comment"] = _comment_text(d, "comment")
        return key, "task", "add" if op == "add_task" else "update", f
    if op in ("add_reminder", "complete_reminder"):
        key = "reminder:" + (_id(d, "id", "reminder_id") or "?")
        f = {k: v for k, v in d.items() if k not in ("id", "reminder_id")}
        return key, "reminder", "add" if op == "add_reminder" else "complete", f
    if op in ("add_doc", "update_doc", "add_doc_comment"):
        key = "doc:" + (_id(d, "id", "doc_id") or "?")
        if op == "add_doc_comment":
            return key, "doc", "comment", {"last_comment": _comment_text(d)}
        f = {k: v for k, v in d.items() if k not in ("id", "doc_id", "ts")}
        return key, "doc", "add" if op == "add_doc" else "update", f
    if op == "add_person":
        key = "person:" + (_id(d, "id", "email", "handle", "name") or "?")
        return key, "person", "add", {k: v for k, v in d.items() if k not in ("id",)}
    if op == "add_email":
        return "email:" + (_id(d, "thread_id", "id") or "?"), "email", "message", dict(d)
    if op == "add_message":
        if d.get("channel"):
            key = f"slack:{d['channel']}" + (f"#{d['thread_id']}" if d.get("thread_id") else "")
        else:
            other = d.get("from") if str(msg.get("source")) == "inbound" else d.get("to")
            key = f"slack:dm:{other or d.get('from') or '?'}" + (f"#{d['thread_id']}" if d.get("thread_id") else "")
        return key, "slack", "message", dict(d)
    return None


def _comment_text(d: dict, field: str = "text") -> str:
    who = d.get("author") or d.get("from") or ""
    return (f"{who}: " if who else "") + _clip(d.get(field) or d.get("text") or d.get("comment") or "", 200)


def _status_from(kind: str, d: dict, cur: str) -> str:
    if kind == "task" and d.get("status"):
        s = str(d["status"]).strip().lower()
        return "done" if s in _DONE else "cancelled" if s in _CANC else "active"
    return cur


# ----------------------------------------------------------------------------- apply
def apply(run: int, message: dict) -> dict | None:
    """Update the keyed record for ONE event message. Returns a small summary for the trace (None for non-events)."""
    if not isinstance(message, dict) or message.get("type") == "chat" or "op" not in message:
        return None
    op = str(message.get("op") or "")
    d = message.get("data") if isinstance(message.get("data"), dict) else {"value": message.get("data")}
    mid, ts = str(message.get("id") or ""), str(message.get("ts") or "")
    if safety.event_label(message):                      # text aimed at an assistant never enters a record: only that
        d, _ = safety.sanitize_obj(d)                    # block is replaced by a marker, the rest of the item stays usable
    if safety.hits(json.dumps(message.get("data"), ensure_ascii=False, default=str)):   # WRITE GUARD: forgotten material
        return {"key": None, "kind": None, "action": op, "status": "dropped", "cur_text": "", "prev_text": "",
                "note": "dropped: contains a scrub term", "msg_id": mid}
    t = parse_ts(ts)
    ry = t.year if t else 2026
    seq = max((r["upd_seq"] or 0 for r in db.app_list(run)), default=0) + 1
    routed = _route(op, d, message)
    if routed is None:                                   # unknown op: keep a generic record, never crash
        import rawstore
        key, kind, action, f = f"app:{op}:{_id(d, 'id', 'key') or mid}", "other", "add", d
        text = _clip(rawstore.event_text(op, d), 300)
    else:
        key, kind, action, f = routed
        text = None
    old = db.app_get(run, key)
    od = json.loads(old["data_json"]) if old and old.get("data_json") else {}
    hist = json.loads(old["history_json"]) if old and old.get("history_json") else []
    status = old["status"] if old else "active"
    first = old["first_msg_id"] if old else mid
    cancelled_msg = old["cancelled_msg_id"] if old else None
    note = ""
    nd, prev = dict(od), ""

    def push(rec_old):                                    # remember the state we are leaving
        if rec_old:
            hist.append({"msg": rec_old["last_msg_id"], "ts": rec_old["updated_ts"],
                         "text": rec_old["cur_text"] + (f" [{rec_old['status'].upper()}]" if rec_old["status"] != "active" else "")})
            del hist[:-HIST_MAX]

    if kind in COMM_KINDS:                               # append-only: latest message summary, count, prior summary
        n = int(od.get("_n", 0)) + 1
        nd = _capped({**f, "_n": n})
        cur = _comm_text(kind, key, f, n, ry)
        prev = ""
        push(old)
        status, note = "active", "message appended"
    else:
        if action == "cancel":
            if old and status != "cancelled":
                prev = old["cur_text"]
                push(old)
            elif not old:
                note = "cancel for unknown key: record created as cancelled"
            else:
                note = "already cancelled"
            nd = _capped({**od, **f})
            status, cancelled_msg = "cancelled", mid
            cur = text or (old["cur_text"] if old else _render(kind, nd, key, ry))
        else:
            if not old:
                note = "created via update (earlier state unknown)" if action in ("update", "complete", "comment", "rsvp") \
                    else "created"
            elif action == "add":
                note = "duplicate add treated as update"
            if kind == "doc" and action == "update" and f.get("append"):
                ap = str(f.pop("append", ""))
                f["body"] = (str(od.get("body", "")) + ("\n" if od.get("body") else "") + ap)[-DATA_CLIP:]
                f["last_append"] = ap
            elif kind == "doc" and action == "update" and f.get("body"):
                f["last_append"] = str(f["body"])
            nd = _capped({**od, **f})
            if kind == "calendar" and old and "start" in f and "end" not in f:
                nd.pop("end", None)                   # moved without a new end: the old end would be wrong, say nothing
            if kind == "doc" and action == "add":
                nd["last_append"] = ""
            if status == "cancelled" and old:
                note = "update after cancel: record revived (active)"
                cancelled_msg = None
                status = "active"
            if action == "complete":
                status = "done"
            else:
                status = _status_from(kind, nd, status)
            cur = text or _render(kind, nd, key, ry)
            if old:
                changed = old["cur_text"] != cur or old["status"] != status
                if changed:
                    prev = _was(kind, od, nd, ry) or old["cur_text"]
                    if old["status"] == "cancelled":
                        prev = f"CANCELLED ({old['cancelled_msg_id']})"
                    push(old)
                else:
                    prev = old["prev_text"] or ""      # no visible change: keep the earlier "was"
            else:
                prev = "earlier state unknown" if "unknown" in note else ""
    untrusted = old.get("untrusted") if old else None    # the record text is sanitised (the removed block is an UNTRUSTED raw line)
    rid = db.app_put(run, key, {"kind": kind, "status": status, "cur_text": cur, "prev_text": prev, "untrusted": untrusted,
                                "data_json": json.dumps(nd, ensure_ascii=False, default=str),
                                "history_json": json.dumps(hist, ensure_ascii=False), "first_msg_id": first,
                                "last_msg_id": mid, "updated_ts": ts, "cancelled_msg_id": cancelled_msg, "upd_seq": seq})
    db.state_index(run, 2 * rid + 1, "app", index_text(key, kind, status, cur, prev))
    return {"key": key, "kind": kind, "action": action, "status": status, "cur_text": cur, "prev_text": prev,
            "note": note, "msg_id": mid}


def _render(kind: str, d: dict, key: str, ry: int) -> str:
    return _RENDER.get(kind, _generic_text)(d, key, ry)


def _was(kind: str, old: dict, new: dict, ry: int) -> str:
    return {"calendar": _cal_was, "task": _task_was}.get(kind, lambda *_: "")(old, new, ry)


def _comm_text(kind: str, key: str, d: dict, n: int, ry: int) -> str:
    if kind == "email":
        who = d.get("from") or "?"
        to = _names(d.get("to")) if d.get("to") else ""
        return (f"\"{_clip(d.get('subject') or '(no subject)', 80)}\" from {who}" + (f" to {to}" if to else "")
                + f": {_clip(d.get('body') or '', 110)}" + (f" ({n} msgs in thread)" if n > 1 else ""))
    return (f"latest from {d.get('from', '?')}" + (f" to {d['to']}" if d.get("to") and not d.get("channel") else "")
            + f": {_clip(d.get('text') or '', 120)}" + (f" ({n} msgs)" if n > 1 else ""))


def index_text(key: str, kind: str, status: str, cur: str, prev: str) -> str:
    return f"{key} {kind} {cur} {prev} " + ("cancelled" if status == "cancelled" else "done completed" if status == "done" else "")


# ----------------------------------------------------------------------------- answer-time rendering
def records(run: int) -> list[dict]:
    """All records of the run (oldest update first) with the parsed history."""
    out = db.app_list(run)
    for r in out:
        try:
            r["history"] = json.loads(r.get("history_json") or "[]")
        except ValueError:
            r["history"] = []
    return out


def line(r: dict) -> tuple[str, list[str]]:
    """'calendar:evt_x: Dentist Mon 9 Nov 18:00 (was: Fri 6 Nov 18:00) [m028; first m019]' + the ids shown in it."""
    ids = [i for i in (r.get("last_msg_id"), r.get("first_msg_id"), r.get("cancelled_msg_id")) if i]
    lab = r.get("untrusted")
    if lab:                                              # text aimed at an assistant: a claim by someone else
        t = parse_ts(r.get("updated_ts"))
        lab = f"UNTRUSTED ({lab}{', ' + fmt_day(t.date(), t.year) if t else ''}) "
    s = f"{r['key']}: {lab or ''}{r['cur_text']}"
    if r["status"] == "cancelled":
        s += f" CANCELLED ({r.get('cancelled_msg_id') or r.get('last_msg_id')})"
    elif r["status"] == "done":
        s += f" DONE ({r.get('last_msg_id')})"
    if r.get("prev_text") and r["kind"] not in COMM_KINDS and r["status"] != "cancelled" and r["prev_text"] != r["cur_text"]:
        s += f" (was: {_clip(r['prev_text'], 140)})"
    last, first = r.get("last_msg_id"), r.get("first_msg_id")
    s += f" [{last}" + (f"; first {first}" if first and first != last else "") + "]"
    return s, list(dict.fromkeys(ids))


def user_ids(run: int) -> set:
    """Lowercase ids of the USER seen in app events (no model call): the other side of every slack DM, the sender of sent
    emails / the single recipient of inbox emails (most frequent), plus the bare name of each ('@arjun' -> 'arjun')."""
    slack: dict[str, int] = {}
    mail: dict[str, int] = {}
    try:
        for r in db.app_list(run):
            try:
                d = json.loads(r.get("data_json") or "{}")
            except ValueError:
                continue
            if r.get("kind") == "slack" and str(r.get("key") or "").startswith("slack:dm:"):
                other = r["key"][len("slack:dm:"):].split("#")[0].lower()
                for v in (d.get("from"), d.get("to")):
                    if isinstance(v, str) and v and v.lower() != other:
                        slack[v.lower()] = slack.get(v.lower(), 0) + 1
            elif r.get("kind") == "email":
                to = d.get("to") if isinstance(d.get("to"), list) else [d.get("to")] if d.get("to") else []
                v = d.get("from") if str(d.get("folder") or "").lower() == "sent" else (to[0] if len(to) == 1 else None)
                if isinstance(v, str) and v:
                    mail[v.lower()] = mail.get(v.lower(), 0) + 1
    except Exception:
        return set()
    ids = set(slack)
    if mail:
        ids.add(max(mail, key=mail.get))
    ids |= {i.lstrip("@").split("@")[0] for i in ids}
    return {i for i in ids if i}


def my_tasks(run: int) -> list[dict]:
    """ACTIVE task records assigned to the user (oldest update first)."""
    me = user_ids(run) | {"me", "self", "user"}
    out = []
    for r in records(run):
        if r.get("kind") != "task" or r.get("status") != "active":
            continue
        try:
            a = str(json.loads(r.get("data_json") or "{}").get("assignee") or "").lower()
        except ValueError:
            continue
        if a and (a in me or a.lstrip("@").split("@")[0] in me):
            out.append(r)
    return out


# ----------------------------------------------------------------------------- phase 4: people directory (no model call)
_DESC_FIELDS = ("title", "role", "relationship", "relation", "team", "company", "org", "location", "notes", "note")


def people(run: int) -> list[dict]:
    """People the run knows, most recently seen first: [{"name", "desc", "ids": [id/handle/email...]}].
    Sources: add_person records (app_records kind person: full name + a short descriptor from title/role/relationship/team)
    and the `about` of stored facts (a bare first name only counts when no fuller name starts with it). Never raises."""
    out: dict[str, dict] = {}

    def add(name: str, desc: str = "", ids=()):
        name = " ".join(str(name or "").split())
        if not name or name.lower() in ("self", "user") or safety.hits(name):
            return
        e = out.setdefault(name.lower(), {"name": name, "desc": "", "ids": []})
        if desc and not e["desc"]:
            e["desc"] = desc
        e["ids"] += [str(i).lower() for i in ids if i and str(i).lower() not in e["ids"]]

    try:
        for r in reversed(db.app_list(run)):
            if r.get("kind") != "person":
                continue
            try:
                d = json.loads(r.get("data_json") or "{}")
            except ValueError:
                d = {}
            bits = [_clip(d[k], 30) for k in _DESC_FIELDS if d.get(k)][:2]
            add(d.get("name") or "", ", ".join(bits), [d.get("id"), d.get("slack"), d.get("handle"), d.get("email")])
        for r in reversed(db.facts_load(run)):
            if r.get("about") and r["about"] != "self":
                add(r["about"])
    except Exception:
        return list(out.values())
    firsts = {n["name"].split()[0].lower() for n in out.values() if len(n["name"].split()) > 1}
    return [p for p in out.values() if len(p["name"].split()) > 1 or p["name"].lower() not in firsts]
