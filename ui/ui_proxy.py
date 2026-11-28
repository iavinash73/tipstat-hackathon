"""Memory Inspector: a small web page in front of the real memory service. Standard library only.

  python ui/launch.py                 # starts server.py + this proxy (recommended)
  BACKEND_URL=http://127.0.0.1:8000 HARNESS_DB=./state/harness.db python ui/ui_proxy.py --port 8080

What it does
  * serves ui/static/index.html
  * forwards GET /health and POST /reset /message /answer /act UNCHANGED to the real backend (BACKEND_URL, the
    untouched server.py in its own process) and returns the backend's JSON as is
  * around each forwarded call it reads the backend's SQLite file READ-ONLY (SELECTs only, current run only),
    before and after, and records the row-level difference; GET /debug/state, /debug/turns, /debug/config and
    /debug/sample feed the page
  * for /act it supplies the mock world's tool URLs itself (the page only sends the request text); by default the
    kit's world/ server is started inside this process and kept for the whole session

Nothing here imports or changes the memory layer. Forgotten content: the page's own history is purged together
with the backend's (see _hygiene).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sqlite3
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

UI_DIR = Path(__file__).resolve().parent
ROOT = UI_DIR.parent
sys.path.insert(0, str(ROOT))        # for the kit's world/ package only

BACKEND = os.environ.get("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
DB_PATH = os.path.abspath(os.environ.get("HARNESS_DB") or str(ROOT / "state" / "harness.db"))
CALL_TIMEOUT = float(os.environ.get("UI_CALL_TIMEOUT", "300"))


# ----------------------------------------------------------------------------- sample persona (dev data only)
def _sample_dir() -> Path | None:
    """UI_SAMPLE_DIR, else data/dev/persona_a, else the first persona folder under data/dev."""
    p = os.environ.get("UI_SAMPLE_DIR")
    if p:
        return Path(p).resolve()
    dev = ROOT / "data" / "dev"
    if (dev / "persona_a" / "stream.jsonl").exists():
        return dev / "persona_a"
    dirs = sorted(d for d in dev.iterdir() if (d / "stream.jsonl").exists()) if dev.is_dir() else []
    return dirs[0] if dirs else None


def sample(n: int | None) -> dict:
    d = _sample_dir()
    if not d:
        return {"name": None, "total": 0, "messages": []}
    msgs = [json.loads(l) for l in (d / "stream.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return {"name": d.name, "total": len(msgs), "messages": msgs[:n] if n else msgs}


# ----------------------------------------------------------------------------- reading the memory (read-only SQLite)
# One entry per ledger shown on the page. To show another table: add a reader here that returns {row id: row dict}
# for the given run, and add its name to LEDGERS in static/index.html.
def _ro() -> sqlite3.Connection:
    c = sqlite3.connect(f"file:{quote(DB_PATH)}?mode=ro", uri=True, timeout=10)
    c.row_factory = sqlite3.Row
    return c


def _cols(c, table) -> set:
    return {r[1] for r in c.execute(f"PRAGMA table_info({table})")}


def _json(s, default):
    try:
        return json.loads(s) if s else default
    except (TypeError, ValueError):
        return default


def _clip(v, n=400):
    if isinstance(v, str) and len(v) > n:
        return v[:n] + "…"
    if isinstance(v, dict):
        return {k: _clip(x, n) for k, x in v.items()}
    if isinstance(v, list):
        return [_clip(x, n) for x in v[:20]]
    return v


def _messages(c, run) -> dict:
    """The raw log: one row per stored message with its searchable lines (raw_lines). A message the backend no longer
    holds (forgotten, or refused by its write guard) is listed by id and time only; the forget request itself too."""
    out = {}
    for r in c.execute("SELECT msg_id, ts, type, raw_json FROM messages WHERE run_id=? ORDER BY id", (run,)):
        m = _json(r["raw_json"], {})
        out[str(r["msg_id"])] = {"id": r["msg_id"], "ts": r["ts"], "type": r["type"], "source": m.get("source"), "op": m.get("op"),
                                 "lines": [], "untrusted": None}
    has_u = "untrusted" in _cols(c, "raw_lines")
    for r in c.execute(f"SELECT msg_id, ts, type, source, op, role_label, text, {'untrusted' if has_u else 'NULL'} AS untrusted "
                       "FROM raw_lines WHERE run_id=? ORDER BY seq", (run,)):
        row = out.setdefault(str(r["msg_id"]), {"id": r["msg_id"], "ts": r["ts"], "type": r["type"], "source": r["source"],
                                                "op": r["op"], "lines": [], "untrusted": None})
        row["lines"].append(f"{r['role_label']}: {_clip(r['text'], 600)}")
        if r["untrusted"]:
            row["untrusted"] = r["untrusted"]
    forget_ids = {str(r[0]) for r in c.execute("SELECT msg_id FROM forgets WHERE run_id=?", (run,))}
    for r in c.execute("SELECT request_json FROM http_requests WHERE run_id=? AND endpoint='message' ORDER BY id", (run,)):
        m = (_json(r["request_json"], {}) or {}).get("message")
        if isinstance(m, dict) and m.get("id") and str(m["id"]) not in out:
            mid = str(m["id"])
            out[mid] = ({"id": mid, "ts": m.get("ts"), "redacted": True, "forget_request": True} if mid in forget_ids
                        else {"id": mid, "ts": m.get("ts"), "purged": True, "deleted": True})
    return out


def _facts(c, run) -> dict:
    """facts.py: what the user stated. One row per VERSION; an update supersedes, never overwrites."""
    rows = [dict(r) for r in c.execute("SELECT * FROM facts WHERE run_id=? ORDER BY key, seq, id", (run,))]
    n = Counter(r["key"] for r in rows)
    seen, out = Counter(), {}
    for r in rows:
        seen[r["key"]] += 1
        out[f"{r['key']}#{r['id']}"] = {
            "key": r["key"], "version": seen[r["key"]], "of": n[r["key"]], "value": r["value"], "status": r["status"],
            "type": r.get("type"), "about": r["about"], "person": r.get("person"), "kind": r.get("kind"),
            "date": r["fact_date"], "not_before": r.get("not_before"), "not_after": r.get("not_after"),
            "closed": r.get("closed"), "msg": r["msg_id"], "cancelled_msg": r["cancelled_msg_id"],
            "supersedes": r["supersedes"], "superseded_by": r["superseded_by"], "db_id": r["id"]}
    return out


def _records(c, run) -> dict:
    """appstate.py: one keyed record per app object (calendar event, task, reminder, doc, person, email thread, Slack
    conversation), built without a model call; history = earlier states."""
    out = {}
    for r in c.execute("SELECT * FROM app_records WHERE run_id=? ORDER BY id", (run,)):
        r = dict(r)
        out[r["key"]] = {
            "key": r["key"], "kind": r["kind"], "status": r["status"], "text": r["cur_text"], "was": r["prev_text"] or None,
            "updated": r["updated_ts"], "first_msg": r["first_msg_id"], "last_msg": r["last_msg_id"],
            "cancelled_msg": r["cancelled_msg_id"], "untrusted": r.get("untrusted"),
            "history": [[h.get("msg"), h.get("ts"), _clip(h.get("text"), 300)] for h in _json(r["history_json"], []) if isinstance(h, dict)],
            "data": _clip(_json(r["data_json"], {}), 300)}
    return out


def _forgets(c, run) -> dict:
    """safety.py: a forget leaves a content-free marker (request id + day). Scrub terms are salted hashes: counted only."""
    return {f"forget{i + 1}": {"msg": r["msg_id"], "date": r["forget_date"]}
            for i, r in enumerate(c.execute("SELECT msg_id, forget_date FROM forgets WHERE run_id=? ORDER BY id", (run,)))}


LEDGERS = {"messages": _messages, "facts": _facts, "records": _records, "forgets": _forgets}
EMPTY = {**{k: {} for k in LEDGERS}, "counters": {"run": None, "latest_ts": None, "rows": {k: 0 for k in LEDGERS}, "scrub_terms": 0},
         "http": {}}


def snapshot() -> dict:
    """Structured copy of the CURRENT run's memory. Opens the file read-only, runs SELECTs, closes."""
    if not os.path.exists(DB_PATH):
        return json.loads(json.dumps(EMPTY))
    last = None
    for _ in range(4):               # the backend may be mid-VACUUM after a forget: retry briefly
        try:
            c = _ro()
            try:
                run = c.execute("SELECT MAX(id) FROM runs").fetchone()[0]
                if run is None:
                    return json.loads(json.dumps(EMPTY))
                c.execute("BEGIN")   # one consistent read
                snap = {name: fn(c, run) for name, fn in LEDGERS.items()}
                ts = [m.get("ts") for m in snap["messages"].values() if m.get("ts")]
                snap["counters"] = {"run": run, "latest_ts": max(ts) if ts else None,
                                    "rows": {k: len(snap[k]) for k in LEDGERS},
                                    "scrub_terms": c.execute("SELECT COUNT(*) FROM scrub_terms WHERE run_id=?", (run,)).fetchone()[0]}
                # the backend's own log of each call, as it stands NOW (it rewrites these rows when something is forgotten)
                snap["http"] = {r["id"]: hashlib.sha1(f"{r['request_json']}|{r['response_json']}".encode()).hexdigest()
                                for r in c.execute("SELECT id, request_json, response_json FROM http_requests WHERE run_id=?", (run,))}
                snap["llm"] = [{"id": r["id"], "error": bool(r["error_json"])} for r in
                               c.execute("SELECT id, error_json FROM llm_calls WHERE run_id=? ORDER BY id", (run,))]
                return snap
            finally:
                c.close()
        except sqlite3.Error as e:
            last = e
            time.sleep(0.25)
    raise RuntimeError(f"cannot read {DB_PATH}: {last}")


# ----------------------------------------------------------------------------- diff
def _tone(ledger, kind, row, changes):
    status = (row or {}).get("status")
    if kind == "added":
        if ledger == "forgets":
            return "red", "tombstone"
        if (row or {}).get("untrusted"):
            return "purple", "untrusted"
        return "green", "new"
    if ledger == "messages" and ("purged" in changes or "redacted" in changes):
        return "red", "forgotten (purged)"
    if "status" in changes:
        if status == "superseded":
            return "amber", "superseded"
        if status in ("cancelled", "canceled", "declined"):
            return "red", "cancelled"
        if status in ("done", "completed", "closed"):
            return "amber", "closed"
    if "closed" in changes and (row or {}).get("closed"):
        return "amber", "closed"
    return "amber", "updated"


def diff(before: dict, after: dict) -> dict:
    """Row-level difference between two snapshots: added / changed (field: from -> to) / removed."""
    forget = len(after["forgets"]) > len(before["forgets"])
    rows = []
    for ledger in LEDGERS:
        b, a = before.get(ledger, {}), after.get(ledger, {})
        for rid, row in a.items():
            if rid not in b:
                if row.get("purged") or row.get("redacted"):      # arrived and was not kept: nothing to show
                    rows.append({"ledger": ledger, "id": rid, "kind": "added", "tone": "red",
                                 "label": "forget request" if row.get("redacted") else "not kept", "row": row})
                    continue
                tone, label = _tone(ledger, "added", row, {})
                rows.append({"ledger": ledger, "id": rid, "kind": "added", "tone": tone, "label": label, "row": row})
            elif b[rid] != row:
                gone = ledger == "messages" and (row.get("purged") or row.get("redacted"))
                changes = {k: {"from": b[rid].get(k), "to": row.get(k)}
                           for k in sorted(set(b[rid]) | set(row)) if b[rid].get(k) != row.get(k)}
                tone, label = _tone(ledger, "changed", row, changes)
                if forget or gone:   # never re-publish what was just removed
                    changes = {k: {"to": v["to"]} for k, v in changes.items() if k in ("purged", "redacted", "status")} or {"content": {"to": "rewritten"}}
                rows.append({"ledger": ledger, "id": rid, "kind": "changed", "tone": tone, "label": label, "changes": changes})
        for rid in b:
            if rid not in a:         # rows only disappear on a forget (or a reset); their content and keys are not repeated
                rows.append({"ledger": ledger, "id": None, "kind": "removed", "tone": "red", "label": "forgotten (purged)", "purged": True})
    for r in rows:                   # supersession: link the old version to the one that replaced it in this call
        if r["ledger"] == "facts" and r["label"] == "superseded":
            old = after["facts"][r["id"]]
            new_id = f"{old['key']}#{old['superseded_by']}"
            r["superseded_by"], r["old_value"] = new_id, old.get("value")
            r["new_value"] = (after["facts"].get(new_id) or {}).get("value")
    chips = Counter((r["ledger"], r["tone"], r["label"]) for r in rows)
    return {"rows": rows, "forget": forget,
            "chips": [{"ledger": l, "tone": t, "label": lab, "n": n} for (l, t, lab), n in chips.items()]}


# ----------------------------------------------------------------------------- the page's own history, kept clean
TURNS: list[dict] = []
LOCK = threading.Lock()
STATE = {"busy": None, "run": None}


def _strings(o, out):
    if isinstance(o, str):
        if len(o) >= 8:
            out.add(o.lower())
    elif isinstance(o, dict):
        for v in o.values():
            _strings(v, out)
    elif isinstance(o, list):
        for v in o:
            _strings(v, out)


def _purge(turn: dict, why: str) -> None:
    turn["purged"] = why
    turn["request"] = {"id": turn.get("msg_id"), "purged": True}
    turn["response"] = None
    turn["delta"] = {"rows": [{"ledger": r["ledger"], "id": None, "kind": r["kind"], "tone": "red", "label": "forgotten (purged)", "purged": True}
                              for r in turn["delta"]["rows"]], "forget": turn["delta"]["forget"], "chips": []}


def _hygiene(before: dict, after: dict) -> None:
    """After every call: drop from the recorded turns whatever the backend has since forgotten.

    A turn is emptied when (a) its message is no longer stored, (b) the backend rewrote its own log row of that call
    (it redacts request/response text holding a forgotten term), or (c) it still contains a text that the forget just
    removed from memory. The forget request itself is kept as a content-free marker."""
    forgets = {str(f["msg"]) for f in after["forgets"].values()}
    removed: set = set()
    if len(after["forgets"]) > len(before["forgets"]):
        gone, kept = set(), set()
        for ledger in ("messages", "facts", "records"):
            for rid, row in before[ledger].items():
                cur = after[ledger].get(rid)
                if cur is None or cur.get("purged") or cur.get("redacted"):
                    _strings(row, gone)
                    gone.add(rid.split("#")[0].lower())
            _strings(after[ledger], kept)
        removed = {s for s in gone - kept if len(s) >= 8}
    for t in TURNS:
        if t.get("purged") or t["kind"] == "reset":
            continue
        mid = t.get("msg_id")
        if mid and mid in forgets:
            if not t.get("redacted"):
                t["redacted"] = True
                t["request"] = {"id": mid, "redacted": True}
            continue
        cur = after["messages"].get(mid) if mid else None
        if mid and (cur is None or cur.get("purged")):
            _purge(t, "message forgotten")
        elif t.get("hid") and after["http"].get(t["hid"]) not in (None, t.get("hsig")):
            _purge(t, "mentions something forgotten")
        elif removed:
            blob = json.dumps([t.get("request"), t.get("response"), t.get("delta")], ensure_ascii=False).lower()
            if any(s in blob for s in removed):
                _purge(t, "mentions something forgotten")


# ----------------------------------------------------------------------------- mock world for /act
def _first_ts() -> str | None:
    """Timestamp of the sample persona's first message: the world's clock while the memory is still empty."""
    for m in sample(1)["messages"]:
        if m.get("ts"):
            return m["ts"]
    return None


class World:
    """Where /act finds its tools: WORLD_URL if set, else the kit's mock world started inside this process."""

    def __init__(self):
        self.url, self.mode, self.note = None, "none", ""
        self.until = None     # memory clock the world was last brought up to; None = load afresh on the next job
        ext = os.environ.get("WORLD_URL", "").rstrip("/")
        if ext:
            self.url, self.mode = ext, "external"
        elif os.environ.get("UI_EMBED_WORLD", "1") != "0":
            try:
                from world.server import serve
                s = socket.socket()
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
                s.close()
                srv = serve(port, "127.0.0.1")
                threading.Thread(target=srv.serve_forever, daemon=True).start()
                self.url, self.mode = f"http://127.0.0.1:{port}/t/ui", "embedded"
            except Exception as e:
                self.note = f"could not start the embedded mock world: {type(e).__name__}: {e}"
        else:
            self.note = "no WORLD_URL and UI_EMBED_WORLD=0"

    def _http(self, path, body=None, timeout=5.0):
        headers = {"Content-Type": "application/json"}
        if os.environ.get("WORLD_ADMIN_TOKEN"):
            headers["X-Admin-Token"] = os.environ["WORLD_ADMIN_TOKEN"]
        req = urllib.request.Request(self.url + path, headers=headers, data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")

    def status(self) -> dict:
        ok = False
        if self.url:
            try:
                self._http("/health", timeout=2.0)
                ok = True
            except Exception as e:
                self.note = f"mock world not reachable: {type(e).__name__}"
        return {"mode": self.mode, "ok": ok, "note": "" if ok else self.note}

    def urls(self) -> dict:
        return {"mcp_url": f"{self.url}/mcp", "tools_url": f"{self.url}/tools"} if self.url else {}

    def prepare(self, clock: str | None) -> str | None:
        """Make the sample persona's world ready for one job and unlock its tools.

        Loaded once per session (first job after a start or a reset) and then kept, so what the agent did earlier is
        still there for the next job. Before each later job only the clock moves to the memory's clock; for the
        embedded world the persona's own items that happened in between are applied on top, without a reload."""
        d = _sample_dir()
        if not (self.url and d and clock):
            return None
        try:
            from world.state import _load_events, _parse
            if self.until is None or _parse(clock) < _parse(self.until):
                self._http("/admin/load", {"persona_dir": str(d), "date": clock[:10], "clock": clock, "until": clock}, 20)
                self.until = clock
                return None
            note = None
            if self.mode == "embedded":
                from world.server import get_world
                w, evpath = get_world("ui"), d / "world" / "world_events.jsonl"
                with w.lock:
                    for ev in (_load_events(evpath) if evpath.exists() else []):
                        if _parse(self.until) < _parse(ev["ts"]) <= _parse(clock):
                            w.apply(ev)
            elif clock != self.until:
                note = "external world: clock advanced, newer sample items not added"
            self._http("/admin/clock", {"clock": clock})
            self._http("/admin/lock", {"locked": False})
            self.until = clock
            return note
        except Exception as e:
            return f"world not ready ({type(e).__name__}); tools may be empty or locked"

    def forget_session(self):
        self.until = None
        self.lock()

    def lock(self):
        try:
            self._http("/admin/lock", {"locked": True})
        except Exception:
            pass


WORLD = World()


# ----------------------------------------------------------------------------- forwarding
class BackendError(Exception):
    def __init__(self, code, body):
        super().__init__(body.get("error") if isinstance(body, dict) else str(body))
        self.code, self.body = code, body


def backend(path: str, body=None, timeout: float = CALL_TIMEOUT):
    """Send the call to the real backend and return (status, parsed JSON) exactly as it answered."""
    req = urllib.request.Request(BACKEND + path, headers={"Content-Type": "application/json"},
                                 data=None if body is None else json.dumps(body, ensure_ascii=False).encode())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"error": raw.decode("utf-8", "replace")[:300]}
    except Exception as e:
        raise BackendError(502, {"error": f"memory service not reachable at {BACKEND} ({type(e).__name__})"})


def inspected(kind: str, path: str, body: dict, shown: dict | None, msg_id=None):
    """Forward one call, recording a turn: the memory before/after difference and the backend's reply."""
    with LOCK:
        STATE["busy"] = kind
        try:
            before = snapshot()
            t0 = time.time()
            code, out, error = 502, None, None
            try:
                code, out = backend(path, body)
                if code >= 400:
                    error = (out or {}).get("error") or f"HTTP {code}"
            except BackendError as e:
                code, out, error = e.code, e.body, str(e)
            after = snapshot()
            if kind == "reset" or after["counters"]["run"] != STATE["run"]:
                TURNS.clear()        # a new run: the conversation starts again
            STATE["run"] = after["counters"]["run"]
            had = {c["id"] for c in before.get("llm", [])}
            new_calls = [c for c in after.get("llm", []) if c["id"] not in had]
            hid = max(after["http"]) if after["http"] and set(after["http"]) - set(before["http"]) else None
            turn = {"n": len(TURNS) + 1, "kind": kind, "msg_id": msg_id, "request": shown,
                    "response": None if error else out, "error": error, "latency_s": round(time.time() - t0, 2),
                    "delta": diff(before, after) if kind != "reset" else {"rows": [], "forget": False, "chips": []},
                    "store_now": after["counters"]["latest_ts"], "hid": hid, "hsig": after["http"].get(hid),
                    "llm": {"n": len(new_calls), "errors": ["the model did not respond"] if new_calls and new_calls[-1]["error"] else []}}
            TURNS.append(turn)
            _hygiene(before, after)
            return code, out
        finally:
            STATE["busy"] = None


def debug_state() -> dict:
    snap = snapshot()
    if snap["counters"]["run"] != STATE["run"] and not STATE["busy"]:
        with LOCK:                   # the backend was reset or restarted behind our back
            if snap["counters"]["run"] != STATE["run"]:
                if STATE["run"] is not None:
                    TURNS.clear()
                STATE["run"] = snap["counters"]["run"]
    snap.pop("http", None)
    snap.pop("llm", None)
    return {**snap, "busy": STATE["busy"], "epoch": snap["counters"]["run"] or 0, "turns_n": len(TURNS)}


def debug_config() -> dict:
    ok = False
    try:
        ok = backend("/health", timeout=2.0)[0] == 200
    except BackendError:
        pass
    d = _sample_dir()
    return {"backend": {"url": BACKEND, "ok": ok}, "db": {"path": DB_PATH, "exists": os.path.exists(DB_PATH)},
            "world": WORLD.status(), "sample": d.name if d else None, "ledgers": list(LEDGERS)}


# ----------------------------------------------------------------------------- HTTP
STATIC_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png"}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if os.environ.get("VERBOSE"):
            super().log_message(fmt, *args)

    def _send(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, rel: str):
        p = (UI_DIR / "static" / rel).resolve()
        if UI_DIR / "static" not in p.parents or not p.is_file():
            return self._send(404, {"error": "not found"})
        body = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", STATIC_TYPES.get(p.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        try:
            if u.path == "/health":
                try:
                    code, out = backend("/health", timeout=5.0)
                except BackendError as e:
                    code, out = e.code, e.body
                return self._send(code, out)
            if u.path in ("/", "/index.html"):
                return self._static("index.html")
            if u.path.startswith("/static/"):
                return self._static(u.path[len("/static/"):])
            if u.path == "/debug/state":
                return self._send(200, debug_state())
            if u.path == "/debug/turns":
                return self._send(200, {"epoch": STATE["run"] or 0, "turns": list(TURNS)})
            if u.path == "/debug/config":
                return self._send(200, debug_config())
            if u.path == "/debug/sample":
                n = parse_qs(u.query).get("n", [None])[0]
                return self._send(200, sample(int(n) if n else None))
            self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/reset":
                code, out = inspected("reset", "/reset", req, None)
                WORLD.forget_session()
                return self._send(code, out)
            if self.path == "/message":
                m = req.get("message")
                mid = str(m["id"]) if isinstance(m, dict) and m.get("id") else None
                return self._send(*inspected("message", "/message", req, m, msg_id=mid))
            if self.path == "/answer":
                return self._send(*inspected("answer", "/answer", req, {"question": req.get("question")}))
            if self.path == "/act":
                body = dict(req)
                ours = "mcp_url" not in body and "tools_url" not in body and bool(WORLD.url)
                if ours:             # the page sends only the request text; the tool URLs are added here
                    body.update(WORLD.urls())
                    # the world's clock is the memory's clock; with an empty memory, the persona's first day
                    note = WORLD.prepare(snapshot()["counters"]["latest_ts"] or _first_ts())
                    if note:
                        print(f"[ui] {note}", flush=True)
                try:
                    return self._send(*inspected("act", "/act", body, {"request": req.get("request")}))
                finally:
                    if ours:
                        WORLD.lock()   # as in the eval: tools only work during /act
            self._send(404, {"error": "not found"})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser(description="Memory Inspector UI proxy")
    ap.add_argument("--host", default=os.environ.get("UI_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("UI_PORT", "8080")))
    a = ap.parse_args()
    try:
        STATE["run"] = snapshot()["counters"]["run"]
    except Exception as e:
        print(f"[ui] cannot read the memory file yet: {e}", flush=True)
    print(f"Memory Inspector on http://{a.host}:{a.port}  (backend: {BACKEND}; memory file: {DB_PATH}; world: {WORLD.mode})", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
