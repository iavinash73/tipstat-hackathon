"""SQLite persistence (stdlib). One global lock + one shared connection, WAL mode.

Path: env HARNESS_DB (default ./state/harness.db). A /reset starts a new run; old logs are kept.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time

_LOCK = threading.RLock()
_CONN: sqlite3.Connection | None = None
_CONN_PATH: str | None = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY AUTOINCREMENT, started_ts REAL);
CREATE TABLE IF NOT EXISTS sessions(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, kind TEXT, request_text TEXT,
  started_ts REAL, ended_ts REAL, status TEXT, final_reply TEXT, meta_json TEXT);
CREATE TABLE IF NOT EXISTS turns(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, idx INTEGER, role TEXT, content TEXT,
  ts REAL, model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER,
  est_prompt_tokens INTEGER);  -- prompt_tokens = provider-reported; est_prompt_tokens = our (gateway-style) estimate
CREATE TABLE IF NOT EXISTS tool_calls(
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, turn_id INTEGER, call_id TEXT,
  name TEXT, arguments_json TEXT, ts REAL);
CREATE TABLE IF NOT EXISTS tool_results(
  id INTEGER PRIMARY KEY AUTOINCREMENT, tool_call_id INTEGER, result_text TEXT, is_error INTEGER,
  latency_ms REAL, ts REAL);
CREATE TABLE IF NOT EXISTS messages(
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, msg_id TEXT, ts TEXT, type TEXT, raw_json TEXT);
CREATE TABLE IF NOT EXISTS llm_calls(   -- one row per HTTP attempt to the model gateway (see trace.py)
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, session_id INTEGER, http_request_id INTEGER,
  call_idx INTEGER, attempt INTEGER, retry_reason TEXT, started_ts REAL, latency_ms REAL, model TEXT,
  request_json TEXT,   -- exact body sent, except `tools` (stored once in tool_schemas, see tools_hash)
  response_json TEXT,  -- raw provider response (choices[0].message, finish_reason, usage, ...)
  est_input_tokens INTEGER, prompt_tokens INTEGER, completion_tokens INTEGER, finish_reason TEXT,
  tools_hash TEXT, tools_count INTEGER, budget_json TEXT, error_json TEXT);
CREATE TABLE IF NOT EXISTS tool_schemas(hash TEXT PRIMARY KEY, json TEXT);
CREATE TABLE IF NOT EXISTS http_requests(  -- one row per /reset /message /answer /act call
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, session_id INTEGER, endpoint TEXT, started_ts REAL,
  latency_ms REAL, now_ts TEXT, request_json TEXT, response_json TEXT, status TEXT);
CREATE INDEX IF NOT EXISTS idx_llm_calls_session ON llm_calls(session_id);
CREATE INDEX IF NOT EXISTS idx_llm_calls_run ON llm_calls(run_id);
CREATE INDEX IF NOT EXISTS idx_http_requests_run ON http_requests(run_id);
CREATE INDEX IF NOT EXISTS idx_sessions_run ON sessions(run_id);
CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id);
CREATE INDEX IF NOT EXISTS idx_messages_run ON messages(run_id);
CREATE TABLE IF NOT EXISTS raw_lines(  -- memory phase 1 (rawstore.py): one compact searchable line per chat turn / app event
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, seq INTEGER, msg_id TEXT, turn_idx INTEGER, ts TEXT,
  type TEXT, source TEXT, op TEXT, role_label TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS idx_raw_lines_run ON raw_lines(run_id, seq);
CREATE TABLE IF NOT EXISTS app_records(  -- memory phase 2 (appstate.py): one keyed record per app object, no model call
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, key TEXT, kind TEXT, status TEXT, cur_text TEXT,
  prev_text TEXT, data_json TEXT, history_json TEXT, first_msg_id TEXT, last_msg_id TEXT, updated_ts TEXT,
  cancelled_msg_id TEXT, upd_seq INTEGER, UNIQUE(run_id, key));
CREATE TABLE IF NOT EXISTS facts(  -- memory phase 2 (facts.py): facts the USER stated; updates supersede, never overwrite
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, key TEXT, value TEXT, about TEXT, fact_date TEXT,
  msg_id TEXT, status TEXT, superseded_by INTEGER, supersedes INTEGER, seq INTEGER, created_ts REAL,
  cancelled_msg_id TEXT);
CREATE INDEX IF NOT EXISTS idx_facts_run ON facts(run_id, key, seq);
CREATE TABLE IF NOT EXISTS forgets(  -- safety phase (safety.py): tombstone of a forget request, NO content
  id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, msg_id TEXT, forget_date TEXT, created_ts REAL);
CREATE TABLE IF NOT EXISTS scrub_terms(  -- safety phase: salted sha256 of every scrub gram, never plaintext
  run_id INTEGER, h TEXT, UNIQUE(run_id, h));
CREATE TABLE IF NOT EXISTS scrub_salt(run_id INTEGER PRIMARY KEY, salt TEXT);
"""
# BM25 index over raw_lines.text: rowid = raw_lines.id (joined back for run_id/seq). Created apart from SCHEMA so a
# SQLite build without FTS5 cannot stop the DB from opening (HAS_FTS5 then stays False).
FTS_SCHEMA = ("CREATE VIRTUAL TABLE IF NOT EXISTS raw_fts USING fts5(text, "
              "tokenize='porter unicode61 remove_diacritics 2')")
# BM25 over the STATE/APP texts (facts chains + app records). rowid = 2*facts.id (fact chain, indexed under its head) or
# 2*app_records.id+1 (app record): unique across runs, so replacing a row is a rowid delete + insert.
FTS_STATE_SCHEMA = ("CREATE VIRTUAL TABLE IF NOT EXISTS state_fts USING fts5(text, run_id UNINDEXED, kind UNINDEXED, "
                    "tokenize='porter unicode61 remove_diacritics 2')")
HAS_FTS5 = False

TABLES = ["runs", "sessions", "turns", "tool_calls", "tool_results", "messages",
          "llm_calls", "tool_schemas", "http_requests"]
# Nullable columns added to old tables (ALTER TABLE in conn(); an old DB file keeps working either way).
_MIGRATIONS = [("sessions", "http_request_id", "INTEGER"), ("tool_results", "transport", "TEXT"),
               # safety phase: UNTRUSTED source label on lines/records; rule type + person + time window on facts
               ("raw_lines", "untrusted", "TEXT"), ("app_records", "untrusted", "TEXT"),
               ("facts", "type", "TEXT"), ("facts", "person", "TEXT"), ("facts", "not_before", "TEXT"),
               ("facts", "not_after", "TEXT"),
               # phase 4: activity kind (gym, run, trip...) and the reason a commitment was closed ('done'; NULL = dropped)
               ("facts", "kind", "TEXT"), ("facts", "closed", "TEXT")]
_COLS: dict[str, set] = {}
_current_run_id: int | None = None


def _db_path() -> str:
    return os.environ.get("HARNESS_DB", "./state/harness.db")


def conn() -> sqlite3.Connection:
    """Shared connection (re-opened if HARNESS_DB changes, e.g. in tests). Use under _LOCK."""
    global _CONN, _CONN_PATH, _TURNS_HAS_EST, HAS_FTS5
    path = _db_path()
    with _LOCK:
        if _CONN is None or _CONN_PATH != path:
            _TURNS_HAS_EST = True
            d = os.path.dirname(os.path.abspath(path))
            os.makedirs(d, exist_ok=True)
            c = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA secure_delete=ON")        # safety phase: freed pages are zeroed (forgotten text is gone)
            c.executescript(SCHEMA)
            try:
                c.execute(FTS_SCHEMA)
                c.execute(FTS_STATE_SCHEMA)
                HAS_FTS5 = True
            except sqlite3.Error:
                HAS_FTS5 = False
            for table, col, typ in _MIGRATIONS:
                have = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
                if col not in have:
                    try:
                        c.execute(f"ALTER TABLE {table} ADD COLUMN {col} {typ}")
                    except sqlite3.Error:
                        pass
                _COLS[table] = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
            _CONN, _CONN_PATH = c, path
        return _CONN


def _red(s):
    """Safety phase: scrub-term spans in a LOG string become '[withheld]' (no-op until something was forgotten)."""
    if not isinstance(s, str) or not s:
        return s
    try:
        import safety
        return safety.redact_for_log(s)
    except Exception:
        return s


def _exec(sql: str, args=()) -> int:
    with _LOCK:
        cur = conn().execute(sql, args)
        return cur.lastrowid


def new_run() -> int:
    global _current_run_id
    _current_run_id = _exec("INSERT INTO runs(started_ts) VALUES (?)", (time.time(),))
    return _current_run_id


def peek_run() -> int | None:
    """Current run id WITHOUT creating one (used by trace.py)."""
    return _current_run_id


def current_run() -> int:
    """Current run id; lazily creates one if /reset was never called."""
    with _LOCK:
        if _current_run_id is None:
            return _resume_or_new_run()
        return _current_run_id


def _resume_or_new_run() -> int:
    """After a process restart WITHOUT /reset: continue the newest run if it already holds raw lines (docker restart
    mid-run: SQLite is the source of truth, rawstore.py rebuilds its cache from it); otherwise begin a fresh run."""
    global _current_run_id
    try:
        c = conn()
        last = c.execute("SELECT MAX(id) FROM runs").fetchone()[0]
        if last and c.execute("SELECT 1 FROM raw_lines WHERE run_id=? LIMIT 1", (last,)).fetchone():
            _current_run_id = last
            return last
    except sqlite3.Error:
        pass
    return new_run()


def start_session(kind: str, request_text: str, meta: dict | None = None) -> int:
    return _exec(
        "INSERT INTO sessions(run_id, kind, request_text, started_ts, status, meta_json) VALUES (?,?,?,?,?,?)",
        (current_run(), kind, _red(request_text), time.time(), "running",
         _red(json.dumps(meta or {}, ensure_ascii=False))))


_TURNS_HAS_EST = True   # flips to False if an old DB file lacks the est_prompt_tokens column (no migration)


def add_turn(session_id: int, idx: int, role: str, content, model: str | None = None,
             prompt_tokens: int | None = None, completion_tokens: int | None = None,
             est_prompt_tokens: int | None = None) -> int:
    """prompt_tokens is the provider's number; est_prompt_tokens is our own estimate (budgets.py)."""
    global _TURNS_HAS_EST
    if content is not None and not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False)
    base = (session_id, idx, role, _red(content), time.time(), model, prompt_tokens, completion_tokens)
    if _TURNS_HAS_EST:
        try:
            return _exec("INSERT INTO turns(session_id, idx, role, content, ts, model, prompt_tokens,"
                         " completion_tokens, est_prompt_tokens) VALUES (?,?,?,?,?,?,?,?,?)",
                         base + (est_prompt_tokens,))
        except sqlite3.OperationalError:   # old DB file without the column
            _TURNS_HAS_EST = False
    return _exec("INSERT INTO turns(session_id, idx, role, content, ts, model, prompt_tokens, completion_tokens)"
                 " VALUES (?,?,?,?,?,?,?,?)", base)


def add_tool_call(session_id: int, turn_id: int | None, call_id: str, name: str, arguments) -> int:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return _exec(
        "INSERT INTO tool_calls(session_id, turn_id, call_id, name, arguments_json, ts) VALUES (?,?,?,?,?,?)",
        (session_id, turn_id, call_id, name, _red(arguments), time.time()))


def add_tool_result(tool_call_id: int, result_text: str, is_error: bool, latency_ms: float,
                    transport: str | None = None) -> int:
    conn()
    if "transport" in _COLS.get("tool_results", ()):
        return _exec("INSERT INTO tool_results(tool_call_id, result_text, is_error, latency_ms, ts, transport)"
                     " VALUES (?,?,?,?,?,?)",
                     (tool_call_id, _red(result_text), 1 if is_error else 0, latency_ms, time.time(), transport))
    return _exec(
        "INSERT INTO tool_results(tool_call_id, result_text, is_error, latency_ms, ts) VALUES (?,?,?,?,?)",
        (tool_call_id, _red(result_text), 1 if is_error else 0, latency_ms, time.time()))


def end_session(session_id: int, status: str, final_reply: str = "", meta: dict | None = None) -> None:
    with _LOCK:
        if meta is not None:
            _exec("UPDATE sessions SET ended_ts=?, status=?, final_reply=?, meta_json=? WHERE id=?",
                  (time.time(), status, _red(final_reply), _red(json.dumps(meta, ensure_ascii=False)), session_id))
        else:
            _exec("UPDATE sessions SET ended_ts=?, status=?, final_reply=? WHERE id=?",
                  (time.time(), status, _red(final_reply), session_id))


def link_session_http(session_id: int, http_request_id: int | None) -> None:
    conn()
    if http_request_id and "http_request_id" in _COLS.get("sessions", ()):
        _exec("UPDATE sessions SET http_request_id=? WHERE id=?", (http_request_id, session_id))


def put_tool_schema(h: str, tools_json: str) -> None:
    _exec("INSERT OR IGNORE INTO tool_schemas(hash, json) VALUES (?,?)", (h, tools_json))


def add_llm_call(**f) -> int:
    cols = ["run_id", "session_id", "http_request_id", "call_idx", "attempt", "retry_reason", "started_ts",
            "latency_ms", "model", "request_json", "response_json", "est_input_tokens", "prompt_tokens",
            "completion_tokens", "finish_reason", "tools_hash", "tools_count", "budget_json", "error_json"]
    for k in ("request_json", "response_json", "error_json", "budget_json"):
        f[k] = _red(f.get(k))
    return _exec(f"INSERT INTO llm_calls({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                 tuple(f.get(c) for c in cols))


def add_http_request(run_id, endpoint, started_ts, now_ts, request_json, session_id=None) -> int:
    return _exec("INSERT INTO http_requests(run_id, session_id, endpoint, started_ts, now_ts, request_json, status)"
                 " VALUES (?,?,?,?,?,?,?)", (run_id, session_id, endpoint, started_ts, now_ts, _red(request_json), "running"))


def finish_http_request(hid: int, session_id, latency_ms: float, response_json: str, status: str) -> None:
    _exec("UPDATE http_requests SET session_id=?, latency_ms=?, response_json=?, status=? WHERE id=?",
          (session_id, latency_ms, _red(response_json), status, hid))


def add_message_row(message: dict) -> int:
    """Store a raw stream message exactly as received."""
    m = message if isinstance(message, dict) else {}
    return _exec(
        "INSERT INTO messages(run_id, msg_id, ts, type, raw_json) VALUES (?,?,?,?,?)",
        (current_run(), m.get("id"), m.get("ts"), m.get("type"), json.dumps(message, ensure_ascii=False)))


# ----------------------------------------------------------------------------- raw lines (memory phase 1)
def add_raw_lines(run_id: int, rows: list) -> None:
    """rows: (seq, msg_id, turn_idx, ts, type, source, op, role_label, text[, untrusted label]). One transaction: table + FTS."""
    if not rows:
        return
    with _LOCK:
        c = conn()
        c.execute("BEGIN")
        try:
            for r in rows:
                r = tuple(r) + (None,) * (10 - len(r))
                cur = c.execute("INSERT INTO raw_lines(run_id, seq, msg_id, turn_idx, ts, type, source, op, role_label,"
                                " text, untrusted) VALUES (?,?,?,?,?,?,?,?,?,?,?)", (run_id, *r))
                if HAS_FTS5:
                    c.execute("INSERT INTO raw_fts(rowid, text) VALUES (?,?)", (cur.lastrowid, r[8]))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise


def purge_raw_lines(keep_run: int) -> None:
    """/reset: drop the searchable lines (and FTS entries) of every run except `keep_run`, so nothing from an earlier
    run is retrievable and BM25 statistics (IDF) are not polluted. Logs (messages, llm_calls, ...) are untouched."""
    with _LOCK:
        c = conn()
        c.execute("BEGIN")
        try:
            if HAS_FTS5:
                c.execute("DELETE FROM raw_fts WHERE rowid IN (SELECT id FROM raw_lines WHERE run_id<>?)", (keep_run,))
            c.execute("DELETE FROM raw_lines WHERE run_id<>?", (keep_run,))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise


def search_raw(run_id: int, match: str, limit: int) -> list:
    """BM25 over ONE run's lines: [(seq, bm25)] best first (bm25 is negative, lower = better). Raises sqlite3.Error."""
    with _LOCK:
        return conn().execute(
            "SELECT l.seq, bm25(raw_fts) AS s FROM raw_fts JOIN raw_lines l ON l.id = raw_fts.rowid "
            "WHERE raw_fts MATCH ? AND l.run_id = ? ORDER BY s LIMIT ?", (match, run_id, limit)).fetchall()


def load_raw_lines(run_id: int) -> list:
    """All lines of a run in seq order: (seq, msg_id, turn_idx, ts, type, source, op, role_label, text, untrusted)."""
    with _LOCK:
        return conn().execute("SELECT seq, msg_id, turn_idx, ts, type, source, op, role_label, text, untrusted FROM raw_lines "
                              "WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()


# ----------------------------------------------------------------------------- phase 2: app records, facts, state index
def _rows(sql: str, args=()) -> list[dict]:
    with _LOCK:
        cur = conn().execute(sql, args)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]


def app_get(run_id: int, key: str) -> dict | None:
    r = _rows("SELECT * FROM app_records WHERE run_id=? AND key=?", (run_id, key))
    return r[0] if r else None


def app_put(run_id: int, key: str, f: dict) -> int:
    """Insert or update the record (run_id, key); `f` holds the other columns. Returns the row id."""
    cols = ["kind", "status", "cur_text", "prev_text", "data_json", "history_json", "first_msg_id", "last_msg_id",
            "updated_ts", "cancelled_msg_id", "upd_seq", "untrusted"]
    with _LOCK:
        c = conn()
        old = c.execute("SELECT id FROM app_records WHERE run_id=? AND key=?", (run_id, key)).fetchone()
        if old:
            c.execute(f"UPDATE app_records SET {', '.join(k + '=?' for k in cols)} WHERE id=?",
                      tuple(f.get(k) for k in cols) + (old[0],))
            return old[0]
        cur = c.execute(f"INSERT INTO app_records(run_id, key, {', '.join(cols)}) VALUES (?,?,{','.join('?' * len(cols))})",
                        (run_id, key) + tuple(f.get(k) for k in cols))
        return cur.lastrowid


def app_list(run_id: int) -> list[dict]:
    return _rows("SELECT * FROM app_records WHERE run_id=? ORDER BY upd_seq", (run_id,))


def facts_load(run_id: int) -> list[dict]:
    return _rows("SELECT * FROM facts WHERE run_id=? ORDER BY seq", (run_id,))


def fact_head(run_id: int, key: str) -> dict | None:
    r = _rows("SELECT * FROM facts WHERE run_id=? AND key=? ORDER BY seq DESC LIMIT 1", (run_id, key))
    return r[0] if r else None


def fact_insert(run_id: int, f: dict) -> int:
    """Insert a fact row (seq = next in the run). Returns its id."""
    with _LOCK:
        c = conn()
        seq = (c.execute("SELECT MAX(seq) FROM facts WHERE run_id=?", (run_id,)).fetchone()[0] or 0) + 1
        cur = c.execute("INSERT INTO facts(run_id, key, value, about, fact_date, msg_id, status, superseded_by, supersedes,"
                        " seq, created_ts, cancelled_msg_id, type, person, not_before, not_after, kind, closed)"
                        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (run_id, f["key"], f.get("value", ""), f.get("about", "self"), f.get("fact_date"), f.get("msg_id"),
                         f.get("status", "current"), f.get("superseded_by"), f.get("supersedes"), seq, time.time(),
                         f.get("cancelled_msg_id"), f.get("type") or "detail", f.get("person"), f.get("not_before"),
                         f.get("not_after"), f.get("kind"), f.get("closed")))
        return cur.lastrowid


def fact_set(fact_id: int, **cols) -> None:
    ok = {"status", "superseded_by", "cancelled_msg_id", "closed"}
    sets = [k for k in cols if k in ok]
    if sets:
        _exec(f"UPDATE facts SET {', '.join(k + '=?' for k in sets)} WHERE id=?", tuple(cols[k] for k in sets) + (fact_id,))


def state_index(run_id: int, rowid: int, kind: str, text: str) -> None:
    """(Re)index one STATE/APP text under `rowid`. No-op without FTS5."""
    if not HAS_FTS5:
        return
    with _LOCK:
        c = conn()
        c.execute("DELETE FROM state_fts WHERE rowid=?", (rowid,))
        c.execute("INSERT INTO state_fts(rowid, text, run_id, kind) VALUES (?,?,?,?)", (rowid, text, run_id, kind))


def state_unindex(rowid: int) -> None:
    if HAS_FTS5:
        _exec("DELETE FROM state_fts WHERE rowid=?", (rowid,))


def search_state(run_id: int, match: str, limit: int) -> list:
    """BM25 over ONE run's STATE/APP texts: [(rowid, bm25)] best first. Raises sqlite3.Error."""
    if not HAS_FTS5:
        return []
    with _LOCK:
        return conn().execute("SELECT rowid, bm25(state_fts) AS s FROM state_fts WHERE state_fts MATCH ? AND run_id = ? "
                              "ORDER BY s LIMIT ?", (match, run_id, limit)).fetchall()


def purge_state(keep_run: int) -> None:
    """/reset: drop facts, app records and their index rows of every run except `keep_run` (nothing old stays readable)."""
    with _LOCK:
        c = conn()
        c.execute("BEGIN")
        try:
            if HAS_FTS5:
                c.execute("DELETE FROM state_fts WHERE run_id<>?", (keep_run,))
            c.execute("DELETE FROM facts WHERE run_id<>?", (keep_run,))
            c.execute("DELETE FROM app_records WHERE run_id<>?", (keep_run,))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise


def purge_safety(keep_run: int) -> None:
    """/reset: tombstones, scrub hashes and salts of every other run go too."""
    with _LOCK:
        c = conn()
        for t in ("forgets", "scrub_terms", "scrub_salt"):
            c.execute(f"DELETE FROM {t} WHERE run_id<>?", (keep_run,))


# ----------------------------------------------------------------------------- safety phase (forget): really delete
def forgets_list(run_id: int) -> list[dict]:
    return _rows("SELECT * FROM forgets WHERE run_id=? ORDER BY id", (run_id,))


def forget_add(run_id: int, msg_id: str, forget_date: str) -> int:
    return _exec("INSERT INTO forgets(run_id, msg_id, forget_date, created_ts) VALUES (?,?,?,?)",
                 (run_id, msg_id, forget_date, time.time()))


def scrub_load(run_id: int) -> tuple[str, set]:
    with _LOCK:
        c = conn()
        r = c.execute("SELECT salt FROM scrub_salt WHERE run_id=?", (run_id,)).fetchone()
        hs = {x[0] for x in c.execute("SELECT h FROM scrub_terms WHERE run_id=?", (run_id,))}
    return (r[0] if r else ""), hs


def scrub_add(run_id: int, salt: str, hashes) -> None:
    with _LOCK:
        c = conn()
        c.execute("INSERT OR IGNORE INTO scrub_salt(run_id, salt) VALUES (?,?)", (run_id, salt))
        c.executemany("INSERT OR IGNORE INTO scrub_terms(run_id, h) VALUES (?,?)", [(run_id, h) for h in hashes])


def delete_messages(run_id: int, msg_ids: list) -> int:
    """Delete every raw line (all turns) of these messages, their FTS rows and the raw_json rows. Returns lines deleted."""
    if not msg_ids:
        return 0
    n = 0
    with _LOCK:
        c = conn()
        c.execute("BEGIN")
        try:
            for mid in msg_ids:
                ids = [r[0] for r in c.execute("SELECT id FROM raw_lines WHERE run_id=? AND msg_id=?", (run_id, mid))]
                for i in ids:
                    if HAS_FTS5:
                        c.execute("DELETE FROM raw_fts WHERE rowid=?", (i,))
                n += len(ids)
                c.execute("DELETE FROM raw_lines WHERE run_id=? AND msg_id=?", (run_id, mid))
                c.execute("DELETE FROM messages WHERE run_id=? AND msg_id=?", (run_id, mid))
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise
    return n


def delete_fact_keys(run_id: int, keys: list) -> int:
    """Delete the WHOLE chain (every status) of these keys + their STATE index rows."""
    n = 0
    with _LOCK:
        c = conn()
        for k in keys:
            ids = [r[0] for r in c.execute("SELECT id FROM facts WHERE run_id=? AND key=?", (run_id, k))]
            for i in ids:
                if HAS_FTS5:
                    c.execute("DELETE FROM state_fts WHERE rowid=?", (2 * i,))
            c.execute("DELETE FROM facts WHERE run_id=? AND key=?", (run_id, k))
            n += len(ids)
    return n


def delete_app_keys(run_id: int, keys: list) -> int:
    n = 0
    with _LOCK:
        c = conn()
        for k in keys:
            for (i,) in c.execute("SELECT id FROM app_records WHERE run_id=? AND key=?", (run_id, k)).fetchall():
                if HAS_FTS5:
                    c.execute("DELETE FROM state_fts WHERE rowid=?", (2 * i + 1,))
                n += 1
            c.execute("DELETE FROM app_records WHERE run_id=? AND key=?", (run_id, k))
    return n


# log tables of one run: (table, id column, text columns, WHERE ... that selects this run's rows)
_LOG_COLS = [
    ("sessions", "id", ["request_text", "final_reply", "meta_json"], "run_id=?"),
    ("turns", "id", ["content"], "session_id IN (SELECT id FROM sessions WHERE run_id=?)"),
    ("tool_calls", "id", ["arguments_json"], "session_id IN (SELECT id FROM sessions WHERE run_id=?)"),
    ("tool_results", "id", ["result_text"], "tool_call_id IN (SELECT id FROM tool_calls WHERE session_id IN "
                                            "(SELECT id FROM sessions WHERE run_id=?))"),
    ("messages", "id", ["raw_json"], "run_id=?"),
    ("llm_calls", "id", ["request_json", "response_json", "error_json", "budget_json"], "run_id=?"),
    ("http_requests", "id", ["request_json", "response_json"], "run_id=?"),
]


def rewrite_logs(run_id: int, fn) -> int:
    """Apply fn(str)->str to every text cell of this run's log rows (one-off pass after a forget). Returns cells changed."""
    changed = 0
    with _LOCK:
        c = conn()
        for table, idc, cols, where in _LOG_COLS:
            have = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
            cols = [x for x in cols if x in have]
            if not cols:
                continue
            for row in c.execute(f"SELECT {idc}, {', '.join(cols)} FROM {table} WHERE {where}", (run_id,)).fetchall():
                new = {k: fn(v) for k, v in zip(cols, row[1:]) if isinstance(v, str) and v}
                upd = {k: v for k, v in new.items() if v != row[1 + cols.index(k)]}
                if upd:
                    c.execute(f"UPDATE {table} SET {', '.join(k + '=?' for k in upd)} WHERE {idc}=?",
                              tuple(upd.values()) + (row[0],))
                    changed += len(upd)
    return changed


def scrub_storage() -> None:
    """After a delete: compact FTS segments (deleted rows would otherwise stay inside them), rewrite the file
    (VACUUM) and truncate the WAL, so the deleted text is not recoverable from the DB files. Best effort."""
    with _LOCK:
        c = conn()
        for sql in (["INSERT INTO raw_fts(raw_fts) VALUES('optimize')", "INSERT INTO state_fts(state_fts) VALUES('optimize')"]
                    if HAS_FTS5 else []) + ["PRAGMA wal_checkpoint(TRUNCATE)", "VACUUM", "PRAGMA wal_checkpoint(TRUNCATE)"]:
            try:
                c.execute(sql)
            except sqlite3.Error:
                pass


def load_raw_messages(run_id: int) -> list:
    """The verbatim messages of a run (parsed raw_json), in arrival order."""
    with _LOCK:
        rows = conn().execute("SELECT raw_json FROM messages WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
    out = []
    for (r,) in rows:
        try:
            out.append(json.loads(r))
        except (TypeError, ValueError):
            pass
    return out


def dump(limit: int = 20) -> dict:
    """Debug helper: row counts per table plus the most recent rows of each."""
    out: dict = {}
    with _LOCK:
        c = conn()
        for t in TABLES:
            n = c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            cur = c.execute(f"SELECT * FROM {t} ORDER BY rowid DESC LIMIT ?", (limit,))
            cols = [d[0] for d in cur.description]
            out[t] = {"count": n, "recent": [dict(zip(cols, r)) for r in cur.fetchall()]}
    return out


def counts() -> dict:
    with _LOCK:
        c = conn()
        return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}
