"""Memory phase 1: raw store + lexical (BM25) retrieval + prompt packing. No interpretation of the messages at all.

- RawStore.add(message): every /message becomes one compact searchable LINE per chat turn / app event (verbatim JSON of
  the whole message is kept by db.add_message_row). Lines go to SQLite (db.raw_lines + FTS5 index) and to an in-memory
  cache. SQLite is the source of truth: the cache is rebuilt lazily from it (new run / process restart).
- RawStore.search(question): FTS5 BM25 over the CURRENT run's lines only, top-K.
- pack(): render lines as "m028 Mon 9 Nov (3d ago) USER: ..." and fill the prompt up to a hard estimated-token cap.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import threading
from dataclasses import dataclass

import appstate
import budgets
import db
import facts
import prompts
import safety
from prompts import fmt_day, parse_ts

PROMPT_CAP = 3600        # hard cap (budgets.py estimate: system + user) for the whole /answer prompt
DEFAULT_K = 40           # BM25 candidates considered
LINE_CHARS = 500         # one line is cut here (a pasted email cannot eat the cap)
EVIDENCE_CHARS = 200
QUESTION_CHARS = 1000
MAX_TERMS = 24
STATE_APP_SHARE = 0.40   # at most this share of PROMPT_CAP goes to STATE + APP lines; the rest is raw MEMORY lines
STATE_LINE_CHARS = 420   # one STATE/APP line is cut here
STATE_K = 60             # BM25 candidates among STATE/APP texts
RECENT_FACTS = 3         # most recently touched facts added when there is room (after the BM25 hits)
RECENT_APP = 3           # same for app records (communication records excluded: raw lines already cover them)

STOP = frozenset("""a about above after again all also am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers him his
how i if in into is it its just me more most my no nor not now of off on once only or other our out over own same she
should so some such than that the their them then there these they this those through to too under until up very was we
were what when where which while who whom why will with would you your yours s t ve ll re d m withheld""".split())


@dataclass
class Line:
    seq: int
    msg_id: str
    turn_idx: int
    ts: str
    type: str
    source: str | None      # inbound | user | assistant for events, None for chat
    op: str | None
    label: str              # USER / ASSISTANT / INBOUND (provenance shown to the model)
    text: str
    untrusted: str | None = None   # safety phase: source of text aimed at an assistant ('email from x'); None = trusted


# ----------------------------------------------------------------------------- message -> lines
_APP = {"add_message": "slack", "add_person": "contact", "add_event": "calendar", "update_event": "calendar",
        "cancel_event": "calendar", "rsvp_event": "calendar", "add_email": "email", "add_doc": "docs",
        "update_doc": "docs", "add_doc_comment": "docs", "add_task": "tasks", "update_task": "tasks",
        "add_task_comment": "tasks", "add_reminder": "reminders", "complete_reminder": "reminders"}
_SKIP = {"ts", "thread_id", "unread", "labels", "folder", "read"}
_FIRST = ("channel", "from", "to", "cc", "author", "title", "subject", "name", "key", "doc_id", "id", "start", "end",
          "due", "status", "response", "assignee", "priority", "location", "attendees")
_LAST = ("text", "body", "append", "comment", "note", "description")
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$")


def _clean(s) -> str:
    return " ".join(str(s).split())


def _val(v) -> str:
    """Scalar/list/dict -> text; ISO datetimes become 'Thu 5 Nov 2026 17:00' (searchable and readable)."""
    if isinstance(v, str) and _ISO.match(v.strip()):
        t = parse_ts(v.strip())
        if t is not None:
            return fmt_day(t.date()) + (f" {t:%H:%M}" if len(v.strip()) > 10 else "")
    if isinstance(v, (list, tuple)):
        return ", ".join(_val(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return str(v)


def event_text(op: str, d) -> str:
    app = _APP.get(op, "app")
    if not isinstance(d, dict):
        return _clean(f"{app} {op}: {_val(d)}")
    if op == "add_message":
        where = f"in {d['channel']}" if d.get("channel") else ""
        to = f" to {d['to']}" if d.get("to") and not d.get("channel") else ""
        kind = "message" if d.get("channel") else "DM"
        thread = " (thread reply)" if d.get("thread_id") else ""
        return _clean(f"slack {kind}{thread} {where} from {d.get('from', '?')}{to}: {_val(d.get('text', ''))}")
    skip = _SKIP | ({"id"} if op == "add_email" else set())
    keys = [k for k in _FIRST if k in d] + [k for k in d if k not in _FIRST and k not in _LAST]
    keys = [k for k in keys if k not in skip] + [k for k in _LAST if k in d]
    parts = [f"{k}={_val(d[k])}" for k in keys if d[k] not in (None, "", [], {})]
    return _clean(f"{app} {op}: " + "; ".join(parts))


def message_lines(message: dict) -> list[tuple]:
    """(turn_idx, source, op, label, text, untrusted) for each searchable line of one raw message (no interpretation).
    untrusted = source label when the text is aimed at an assistant (safety.py): a chat USER turn that contains such a
    paste is split into the user's own words (trusted line) and the pasted block (UNTRUSTED line)."""
    out = []
    if not isinstance(message, dict):
        return out
    turns = message.get("turns")
    if message.get("type") == "chat" or (isinstance(turns, list) and "op" not in message):
        for i, t in enumerate(turns or []):
            t = t if isinstance(t, dict) else {"role": "user", "content": t}
            role = str(t.get("role") or "user").upper()
            raw = str(t.get("content") or "")
            if role == "USER" and safety.has_untrusted(raw):
                rest, blocks = safety.strip_untrusted(raw)
                if _clean(rest):
                    out.append((i, None, None, role, _clean(rest), None))
                out += [(i, None, None, role, _clean(b), "pasted in chat") for b in blocks if _clean(b)]
                continue
            text = _clean(raw)
            if text:
                out.append((i, None, None, role, text, None))
    elif "op" in message or message.get("type") == "event":
        src = str(message.get("source") or "").lower() or None
        label = {"inbound": "INBOUND", "user": "USER", "assistant": "ASSISTANT"}.get(src or "", "EVENT")
        text = event_text(str(message.get("op") or "event"), message.get("data"))
        if text:
            out.append((0, src, message.get("op"), label, text, safety.event_label(message)))
    else:
        out.append((0, None, None, "EVENT", _clean(json.dumps(message, ensure_ascii=False)), None))
    return out


# ----------------------------------------------------------------------------- query
def query_terms(question) -> list[str]:
    """Lowercased content words of the question (stopwords/1-letter dropped, de-duplicated). Never raises."""
    seen, out = set(), []
    for tok in re.findall(r"[^\W_]+", str(question or "").lower()):
        if tok in STOP or (len(tok) == 1 and not tok.isdigit()) or tok in seen:
            continue
        seen.add(tok)
        out.append(tok)
    return out[:MAX_TERMS]


def fts_match(terms: list[str]) -> str:
    """Every term is a quoted phrase (word chars only, so nothing can be read as FTS syntax), joined with OR."""
    return " OR ".join(f'"{t}"' for t in terms)


# ----------------------------------------------------------------------------- store
class RawStore:
    """In-memory cache of the current run's lines; SQLite (db.py) is the source of truth."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._run: int | None = None
        self._lines: dict[int, Line] = {}
        self._msgs: list[dict] = []
        self._latest_ts: str | None = None
        self._loaded = False             # the last _sync() (re)loaded the cache from SQLite

    def clear(self) -> None:
        with self._lock:
            self._run, self._lines, self._msgs, self._latest_ts = None, {}, [], None

    def _sync(self) -> int:
        """Current run id; (re)load the cache from SQLite when the run changed (/reset, process restart)."""
        with self._lock:
            run = db.current_run()
            self._loaded = run != self._run
            if run != self._run:
                self._lines = {r[0]: Line(*r) for r in db.load_raw_lines(run)}
                self._msgs = db.load_raw_messages(run)
                self._latest_ts = next((m.get("ts") for m in reversed(self._msgs)
                                        if isinstance(m, dict) and m.get("ts")), None)
                self._run = run
            return run

    def add(self, message: dict, keep_msg: bool = True) -> int:
        """Index one message (SQLite first, then the cache). Returns the number of lines. Raw JSON is stored by db.
        WRITE GUARD: a line containing a scrub term is not stored at all. keep_msg=False: the raw JSON was not stored."""
        with self._lock:
            run = self._sync()
            m = message if isinstance(message, dict) else {}
            msg_id, ts, typ = str(m.get("id") or ""), str(m.get("ts") or ""), str(m.get("type") or "")
            seq0 = max(self._lines, default=-1) + 1
            specs = [x for x in message_lines(message) if not safety.hits(x[4])]
            lines = [Line(seq0 + n, msg_id, turn, ts, typ, src, op, label, text, unt)
                     for n, (turn, src, op, label, text, unt) in enumerate(specs)]
            db.add_raw_lines(run, [(ln.seq, ln.msg_id, ln.turn_idx, ln.ts, ln.type, ln.source, ln.op, ln.label, ln.text,
                                    ln.untrusted) for ln in lines])
            for ln in lines:
                self._lines[ln.seq] = ln
            if keep_msg and not (self._loaded and self._msgs and self._msgs[-1] == message):   # a reload already holds it
                self._msgs.append(message)
            if ts:
                self._latest_ts = ts
            return len(lines)

    def drop_messages(self, msg_ids) -> None:
        """Forget: remove every line and the raw message of these message ids from the in-memory copy."""
        ids = set(msg_ids)
        with self._lock:
            self._sync()
            self._lines = {s: ln for s, ln in self._lines.items() if ln.msg_id not in ids}
            self._msgs = [m for m in self._msgs if not (isinstance(m, dict) and m.get("id") in ids)]

    def latest_ts(self) -> str | None:
        with self._lock:
            self._sync()
            return self._latest_ts

    def messages(self) -> list[dict]:
        with self._lock:
            self._sync()
            return list(self._msgs)

    def lines(self) -> list[Line]:
        with self._lock:
            self._sync()
            return [self._lines[s] for s in sorted(self._lines)]

    def search(self, question, k: int = DEFAULT_K) -> tuple[list[str], list[Line]]:
        """(query terms, top-k lines by BM25, best first) over the current run only. Raises sqlite3.Error."""
        terms = query_terms(question)
        with self._lock:
            run = self._sync()
            if not terms or not db.HAS_FTS5:
                return terms, []
            rows = db.search_raw(run, fts_match(terms), k)
            return terms, [self._lines[s] for s, _ in rows if s in self._lines]


# ----------------------------------------------------------------------------- rendering + packing
_MON = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON})\b(?:,?\s+(\d{{4}})\b)?", re.I)
_MDY = re.compile(rf"\b({_MON})\b\.?\s+(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?(?:,?\s+(\d{{4}})\b)?", re.I)
_YMD = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def rel_days(n: int) -> str:
    """n = days from NOW to the date."""
    return "today" if n == 0 else "tomorrow" if n == 1 else "yesterday" if n == -1 else \
        f"in {n} days" if n > 1 else f"{-n} days ago"


def annotate_dates(text: str, now: dt.date | None, line_day: dt.date | None) -> str:
    """Append [=3 days ago] / [=in 2 days] after explicit dates ('9 Nov', 'Nov 9th', '2026-11-09') vs NOW."""
    if now is None:
        return text

    def make(y, mon, d, whole):
        mi = _MON_NUM.get(str(mon).lower()[:3]) if not str(mon).isdigit() else int(mon)
        if not mi or (str(mon).lower() == "may" and str(mon)[0] != "M"):   # lowercase 'may' is the verb
            return whole
        ref = line_day or now
        cands = []
        for yy in ([int(y)] if y else [ref.year - 1, ref.year, ref.year + 1]):
            try:
                cands.append(dt.date(yy, mi, int(d)))
            except ValueError:
                pass
        if not cands:
            return whole
        day = min(cands, key=lambda c: abs((c - ref).days))
        return f"{whole} [={rel_days((day - now).days)}]"

    text = _DMY.sub(lambda m: make(m.group(3), m.group(2), m.group(1), m.group(0)), text)
    text = _MDY.sub(lambda m: make(m.group(3), m.group(1), m.group(2), m.group(0)), text)
    return _YMD.sub(lambda m: make(m.group(1), m.group(2), m.group(3), m.group(0)), text)


_MON_NUM = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}


def render_line(ln: Line, now: dt.datetime | None, chars: int = LINE_CHARS) -> tuple[str, bool]:
    """'m028 Mon 9 Nov (3d ago) USER: text' and whether the text was cut."""
    t = parse_ts(ln.ts)
    day = t.date() if t else None
    nd = now.date() if now else None
    when, text = "", ln.text
    cut = len(text) > chars
    if cut:
        text = text[:chars].rstrip() + "…"
    if day:
        when = " " + fmt_day(day, nd.year if nd else day.year)
        if nd:
            n = (nd - day).days
            when += " (today)" if n == 0 else f" ({n}d ago)" if n > 0 else f" (in {-n}d)"
    label = f"UNTRUSTED ({ln.untrusted})" if ln.untrusted else ln.label        # who said it, never the user's own words
    return f"{ln.msg_id}{when} {label}: {annotate_dates(text, nd, day)}", cut


@dataclass
class StateItem:
    kind: str            # fact | app
    ref: str             # fact key / app record key
    line: str            # compact rendered line (what the model sees; also the evidence text)
    ids: list            # real message ids that appear in the line
    rowid: int           # state_fts rowid
    recent: int          # recency rank key (higher = touched later)
    comm: bool = False   # communication record (never used as recency filler)


def select_state(question: str, now_ts: str | None, skip_keys=()) -> tuple[list[StateItem], dict]:
    """STATE/APP candidates for the question, best first: BM25 hits over their text (key, value, about / cur+prev text),
    then the most recently touched facts / non-communication app records. Raises sqlite3.Error only from the search."""
    run = db.current_run()
    now = parse_ts(now_ts)
    ry = now.year if now else dt.date.today().year
    items: dict[int, StateItem] = {}
    for ch in facts.chains(run):
        head = ch[-1]
        if head["key"] in skip_keys:                  # an active rule is shown in the RULES section, not twice
            continue
        text, ids = facts.line(ch, ry)
        if not safety.hits(text):
            items[2 * head["id"]] = StateItem("fact", head["key"], text[:STATE_LINE_CHARS], ids, 2 * head["id"], head["seq"])
    for r in appstate.records(run):
        text, ids = appstate.line(r)
        if not safety.hits(text):
            items[2 * r["id"] + 1] = StateItem("app", r["key"], text[:STATE_LINE_CHARS], ids, 2 * r["id"] + 1,
                                               r["upd_seq"] or 0, r["kind"] in appstate.COMM_KINDS)
    terms = query_terms(question)
    hits = [rid for rid, _ in db.search_state(run, fts_match(terms), STATE_K)] if terms else []
    order = [items[h] for h in hits if h in items]
    seen = {i.rowid for i in order}
    rf = [i for i in sorted(items.values(), key=lambda i: -i.recent) if i.kind == "fact" and i.rowid not in seen][:RECENT_FACTS]
    ra = [i for i in sorted(items.values(), key=lambda i: -i.recent)
          if i.kind == "app" and not i.comm and i.rowid not in seen][:RECENT_APP]
    order += sorted(rf + ra, key=lambda i: -i.recent)
    return order, {"state_total": sum(1 for i in items.values() if i.kind == "fact"),
                   "app_total": sum(1 for i in items.values() if i.kind == "app"), "bm25_hits": len(order) - len(rf) - len(ra)}


def rules_items(run: int, now_ts: str | None) -> list[StateItem]:
    """The always-on RULES lines (active, user-stated rules; capped), as StateItems so their ids count as shown."""
    now = parse_ts(now_ts)
    out = []
    for head, line_ in facts.rules_section(run, now.year if now else dt.date.today().year):
        out.append(StateItem("rule", head["key"], line_, [head["msg_id"]] if head["msg_id"] else [], 2 * head["id"], head["seq"]))
    return out


def compose_user(header: str, rendered: list[str], question: str, state: list[str] | None = None,
                 app: list[str] | None = None, rules: list[str] | None = None) -> str:
    parts = [header] if header else []
    if rules:
        parts.append(facts.RULES_HEADER + "\n" + "\n".join(rules))
    if state:
        parts.append("STATE (latest tracked values):\n" + "\n".join(state))
    if app:
        parts.append("APP (latest state of app items):\n" + "\n".join(app))
    parts.append(("MEMORY (raw lines, oldest to newest):\n" + "\n".join(rendered)) if rendered
                 else "MEMORY: no raw lines found.")
    parts.append(f"Question: {question}")
    return "\n".join(parts)


def pack(question: str, ranked: list[Line], now_ts: str | None, system: str, cap: int = PROMPT_CAP,
         state_items: list[StateItem] | None = None, rules: list[str] | None = None,
         tombs: list[str] | None = None) -> dict:
    """Fill the prompt up to the estimated-token cap (budgets.py counter: system + user).

    Order: system, NOW header, RULES (always on, reserved first), STATE (tombstones first, then lines), APP lines
    (together at most STATE_APP_SHARE of the cap beyond the reserved RULES/tombstones, best-ranked first,
    a line that does not fit is skipped), then raw MEMORY lines best-rank first in whatever room is left (rendered
    chronologically). Returns {user, chosen: [(rank, Line, rendered)], state_chosen, app_chosen (StateItems), est_tokens,
    capped, truncated, skipped, state_tokens}.
    """
    q = _clean(question)[:QUESTION_CHARS]
    now = parse_ts(now_ts)
    header = prompts.now_header(now_ts)
    est = lambda user: budgets.chat_request_tokens(  # noqa: E731
        [{"role": "system", "content": system}, {"role": "user", "content": user}])
    tb = list(tombs or [])
    base = est(compose_user(header, [], q, tb, None, rules))          # RULES + tombstones are reserved before STATE/APP
    st: list[StateItem] = []
    ap: list[StateItem] = []
    for it in state_items or []:
        trial_s, trial_a = st + ([it] if it.kind == "fact" else []), ap + ([it] if it.kind == "app" else [])
        e = est(compose_user(header, [], q, tb + [x.line for x in trial_s], [x.line for x in trial_a], rules))
        if e - base <= int(cap * STATE_APP_SHARE) and e <= cap:
            st, ap = trial_s, trial_a
    sl, al = tb + [x.line for x in st], [x.line for x in ap]
    state_tokens = est(compose_user(header, [], q, sl, al, rules)) - base
    chosen: list[tuple] = []
    skipped = 0
    for rank, ln in enumerate(ranked):
        r, cut = render_line(ln, now)
        trial = sorted(chosen + [(rank, ln, r, cut)], key=lambda x: x[1].seq)
        if est(compose_user(header, [x[2] for x in trial], q, sl, al, rules)) <= cap:
            chosen = trial
        else:
            skipped += 1
    user = compose_user(header, [x[2] for x in chosen], q, sl, al, rules)
    return {"user": user, "chosen": [(x[0], x[1], x[2]) for x in chosen], "est_tokens": est(user),
            "capped": skipped > 0, "truncated": sum(1 for x in chosen if x[3]), "skipped": skipped,
            "state_chosen": st, "app_chosen": ap, "state_tokens": state_tokens}


# ----------------------------------------------------------------------------- model reply -> answer + evidence
_ABSTAIN = re.compile(r"never mentioned|not mentioned|don'?t know|do not know|no record|haven'?t mentioned", re.I)


def snippet(text: str, terms: list[str], n: int = EVIDENCE_CHARS) -> str:
    if len(text) <= n:
        return text
    low = text.lower()
    pos = min((p for p in (low.find(t) for t in terms) if p >= 0), default=0)
    start = max(0, pos - 60)
    return ("…" if start else "") + text[start:start + n].strip() + ("…" if start + n < len(text) else "")


def parse_reply(text: str, packed_ids: set[str]) -> tuple[str, list[str], list[str], str]:
    """(answer, used ids that were really packed, dropped ids, mode json|json_no_used|text).

    Robust to code fences / prose around the JSON. If the JSON is unusable the whole text is the answer."""
    raw = (text or "").strip()
    body = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I).strip()
    obj = None
    for cand in (body, body[body.find("{"):body.rfind("}") + 1] if "{" in body else ""):
        try:
            obj = json.loads(cand)
            break
        except (ValueError, TypeError):
            continue
    if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
        used_raw = obj.get("used")
        used = [str(u).strip() for u in used_raw] if isinstance(used_raw, list) else None
        ids = [u for u in dict.fromkeys(used or []) if u in packed_ids]
        return obj["answer"].strip(), ids, [u for u in dict.fromkeys(used or []) if u not in packed_ids], \
            "json" if used is not None else "json_no_used"
    m = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)', body)       # truncated / malformed JSON
    ans = m.group(1).replace('\\"', '"').replace("\\n", " ") if m else raw
    cited = [i for i in dict.fromkeys(re.findall(r"\bm\d+\b", raw)) if i in packed_ids]
    return ans.strip(), cited, [], "text"
