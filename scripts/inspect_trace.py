#!/usr/bin/env python3
"""Inspect the harness trace DB (stdlib only). Works while the server runs, or on a copied DB (--db).

  python3 scripts/inspect_trace.py runs
  python3 scripts/inspect_trace.py list [--run N] [--kind act|answer] [--status S]
  python3 scripts/inspect_trace.py show <session_id> [--full] [--no-tools-schema]
  python3 scripts/inspect_trace.py summary [--run N]
  python3 scripts/inspect_trace.py join --graded runs/<name>/graded.jsonl [--run N]
  python3 scripts/inspect_trace.py export <session_id> --out file.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import quote

BAR = "=" * 100
SUB = "-" * 100


def connect(path: str) -> sqlite3.Connection:
    if not os.path.exists(path):
        sys.exit(f"no such DB: {path} (use --db or HARNESS_DB)")
    try:
        c = sqlite3.connect(f"file:{quote(os.path.abspath(path))}?mode=ro", uri=True, timeout=10)
        c.execute("SELECT 1 FROM sqlite_master LIMIT 1")
    except sqlite3.Error:
        c = sqlite3.connect(path, timeout=10)
    c.row_factory = sqlite3.Row
    return c


def has_table(c, t: str) -> bool:
    return c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (t,)).fetchone() is not None


def cols(c, t: str) -> set:
    return {r[1] for r in c.execute(f"PRAGMA table_info({t})")}


def js(s, default=None):
    try:
        return json.loads(s) if s else default
    except Exception:
        return default


def clip(s, n: int, full: bool = False) -> str:
    s = "" if s is None else str(s)
    return s if full or len(s) <= n else s[:n] + f"... [+{len(s) - n} chars; --full to see all]"


def one_line(s, n: int) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()[:n]


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else None


def f(x, nd=0):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def now_used(c, srow) -> str:
    """'now' given to the model: http_requests.now_ts, else the 'Current time:' line of the user turn."""
    if "http_request_id" in cols(c, "sessions") and srow["http_request_id"] and has_table(c, "http_requests"):
        r = c.execute("SELECT now_ts FROM http_requests WHERE id=?", (srow["http_request_id"],)).fetchone()
        if r and r[0]:
            return r[0]
    r = c.execute("SELECT content FROM turns WHERE session_id=? AND role='user' ORDER BY idx LIMIT 1", (srow["id"],)).fetchone()
    m = re.match(r"Current time: (\S+)", (r[0] if r else "") or "")
    return m.group(1) if m else "-"


def session_stats(c, sid: int) -> dict:
    d = {"calls": 0, "est": None, "prov": None, "tools": 0}
    if has_table(c, "llm_calls"):
        r = c.execute("SELECT COUNT(*), SUM(est_input_tokens), SUM(prompt_tokens) FROM llm_calls WHERE session_id=?", (sid,)).fetchone()
        d.update(calls=r[0], est=r[1], prov=r[2])
    if not d["calls"]:   # DB written before tracing existed: fall back to the older columns
        r = c.execute("SELECT SUM(prompt_tokens), SUM(est_prompt_tokens) , COUNT(*) FROM turns WHERE session_id=? AND role='assistant'"
                      if "est_prompt_tokens" in cols(c, "turns") else
                      "SELECT SUM(prompt_tokens), NULL, COUNT(*) FROM turns WHERE session_id=? AND role='assistant'", (sid,)).fetchone()
        d.update(calls=r[2], prov=r[0], est=r[1])
    d["tools"] = c.execute("SELECT COUNT(*) FROM tool_calls WHERE session_id=?", (sid,)).fetchone()[0]
    return d


# ----------------------------------------------------------------------------------------- commands
def cmd_runs(c, a):
    import time
    print(f"{'run':>4} {'started':19} {'sessions':>8} {'act':>4} {'answer':>6} {'messages':>8} {'http_req':>8} {'llm_calls':>9}")
    for r in c.execute("SELECT * FROM runs ORDER BY id"):
        def n(tb, extra=""):
            if not has_table(c, tb):
                return "-"
            return c.execute(f"SELECT COUNT(*) FROM {tb} WHERE run_id=?{extra}", (r["id"],)).fetchone()[0]
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r["started_ts"] or 0))
        print(f"{r['id']:>4} {ts:19} {n('sessions'):>8} {n('sessions', ' AND kind=' + chr(39) + 'act' + chr(39)):>4} "
              f"{n('sessions', ' AND kind=' + chr(39) + 'answer' + chr(39)):>6} {n('messages'):>8} "
              f"{n('http_requests'):>8} {n('llm_calls'):>9}")


def sessions(c, run=None, kind=None, status=None):
    sql, args = "SELECT * FROM sessions WHERE 1=1", []
    for col, v in (("run_id", run), ("kind", kind), ("status", status)):
        if v is not None:
            sql, args = sql + f" AND {col}=?", args + [v]
    return c.execute(sql + " ORDER BY id", args).fetchall()


def cmd_list(c, a):
    print(f"{'id':>5} {'run':>3} {'kind':6} {'status':26} {'llm':>3} {'tool':>4} {'in_tok est/prov':>16} {'wall_s':>6} "
          f"{'now':25} request")
    for s in sessions(c, a.run, a.kind, a.status):
        st = session_stats(c, s["id"])
        wall = (s["ended_ts"] - s["started_ts"]) if s["ended_ts"] else None
        print(f"{s['id']:>5} {s['run_id']:>3} {s['kind']:6} {(s['status'] or '')[:26]:26} {st['calls']:>3} {st['tools']:>4} "
              f"{f(st['est']) + '/' + f(st['prov']):>16} {f(wall, 1):>6} {now_used(c, s)[:25]:25} {one_line(s['request_text'], 50)}")


def fmt_budget(b) -> str:
    if not b:
        return "-"
    return (f"calls {b.get('calls_used')}/{b.get('max_calls')}  tokens {b.get('input_tokens_charged')}/"
            f"{b.get('token_limit', b.get('max_input_tokens'))}  seconds {b.get('elapsed_s')}/{b.get('deadline_s')}")


def fmt_msg(m: dict, full: bool) -> str:
    role, content = m.get("role", "?"), m.get("content")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    head = f"[{role}" + (f" call_id={m['tool_call_id']}" if m.get("tool_call_id") else "") + "]"
    out = head + " " + clip(content or "", 1500, full)
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") or {}
        out += f"\n    -> tool_call {fn.get('name')}({clip(fn.get('arguments'), 400, full)}) id={tc.get('id')}"
    return out


def render_show(c, sid: int, full: bool = False, no_tools: bool = False) -> str:
    s = c.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    if not s:
        return f"no session {sid}\n"
    L = []
    P = L.append
    st = session_stats(c, sid)
    P(BAR)
    P(f"SESSION {sid}  run={s['run_id']}  kind={s['kind']}  status={s['status']}  now={now_used(c, s)}")
    P(f"model calls={st['calls']}  tool calls={st['tools']}  input tokens est/provider={f(st['est'])}/{f(st['prov'])}")
    P(f"request: {s['request_text']}")
    P(f"meta: {s['meta_json']}")
    P(BAR)
    calls = c.execute("SELECT * FROM llm_calls WHERE session_id=? ORDER BY id", (sid,)).fetchall() if has_table(c, "llm_calls") else []
    schemas_shown = set()
    if not calls:
        P("(no llm_calls rows for this session: DB predates tracing; showing the older `turns` log)")
        for t in c.execute("SELECT * FROM turns WHERE session_id=? ORDER BY idx", (sid,)):
            P(f"[{t['role']}] {clip(t['content'], 1500, full)}")
    for k, call in enumerate(calls):
        req, resp = js(call["request_json"], {}), js(call["response_json"], {})
        err = js(call["error_json"])
        retry = f"  RETRY ({call['retry_reason']})" if (call["attempt"] or 1) > 1 else ""
        P(f"\n{SUB}\nMODEL CALL #{call['call_idx']} attempt {call['attempt']}{retry}   model={call['model']}  "
          f"latency={f(call['latency_ms'], 0)} ms")
        P(SUB)
        P(f">>> PROMPT AS SENT  (max_tokens={req.get('max_tokens')} temperature={req.get('temperature')} "
          f"reasoning={json.dumps(req.get('reasoning'))} tool_choice={req.get('tool_choice')})")
        for m in req.get("messages", []):
            P(fmt_msg(m, full))
        th = call["tools_hash"]
        schema = c.execute("SELECT json FROM tool_schemas WHERE hash=?", (th,)).fetchone() if th and has_table(c, "tool_schemas") else None
        tools = js(schema[0], []) if schema else []
        names = ", ".join((t.get("function") or {}).get("name", "?") for t in tools)
        P(f"[tools] count={call['tools_count']} hash={th}" + (f"  names: {clip(names, 600, full)}" if names else ""))
        if full and not no_tools and tools and th not in schemas_shown:
            schemas_shown.add(th)
            P(f"[tools schema {th}]\n" + json.dumps(tools, indent=1, ensure_ascii=False))
        P(f"\n<<< MODEL OUTPUT  finish_reason={call['finish_reason']}")
        if err:
            P(f"ERROR: {json.dumps(err, ensure_ascii=False)[:1500]}")
        msg = ((resp or {}).get("choices") or [{}])[0].get("message") or {}
        if resp:
            P(f"content: {clip(msg.get('content'), 1500, full)}" if msg.get("content") else "content: (empty)")
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                P(f"tool_call: {fn.get('name')}({clip(fn.get('arguments'), 800, full)})  id={tc.get('id')}")
            for key in ("reasoning", "reasoning_content", "reasoning_details"):
                if msg.get(key):
                    P(f"{key}: {clip(msg[key] if isinstance(msg[key], str) else json.dumps(msg[key], ensure_ascii=False), 1500, full)}")
        P(f"tokens: est_input={call['est_input_tokens']} provider_prompt={call['prompt_tokens']} "
          f"completion={call['completion_tokens']}")
        P(f"budget BEFORE call: {fmt_budget(js(call['budget_json']))}")
        # tool results produced by this call's tool_calls
        for tc in msg.get("tool_calls") or []:
            r = c.execute("SELECT r.* FROM tool_calls t JOIN tool_results r ON r.tool_call_id=t.id WHERE t.session_id=? AND t.call_id=?",
                          (sid, tc.get("id"))).fetchone()
            if r:
                tr = r["transport"] if "transport" in r.keys() else None
                P(f"  = TOOL RESULT {tc.get('function', {}).get('name')}  error={bool(r['is_error'])}  "
                  f"latency={f(r['latency_ms'], 0)} ms  transport={tr}\n    {clip(r['result_text'], 1500, full)}")
    P(f"\n{BAR}\nFINAL (status={s['status']}): {s['final_reply']}\n{BAR}")
    return "\n".join(L) + "\n"


def cmd_show(c, a):
    sys.stdout.write(render_show(c, a.session_id, a.full, a.no_tools_schema))


def cmd_export(c, a):
    text = render_show(c, a.session_id, True, a.no_tools_schema)
    Path(a.out).write_text(f"# Session {a.session_id}\n\n```text\n{text}```\n", encoding="utf-8")
    print(f"wrote {a.out} ({len(text)} chars)")


def hist(counter, indent="    ") -> str:
    return "\n".join(f"{indent}{k}: {v}" for k, v in sorted(counter.items(), key=lambda kv: -kv[1])) or f"{indent}(none)"


def cmd_summary(c, a):
    ss = sessions(c, a.run)
    ids = [s["id"] for s in ss]
    print(f"== SUMMARY (run={a.run if a.run is not None else 'all'}) ==  sessions={len(ss)}")
    for kind in sorted({s["kind"] for s in ss}):
        sub = [s for s in ss if s["kind"] == kind]
        print(f"\n[{kind}] sessions={len(sub)}\n  status:\n" + hist(Counter(s["status"] for s in sub), "    "))
    marks = ",".join("?" * len(ids)) or "NULL"
    llm = c.execute(f"SELECT * FROM llm_calls WHERE session_id IN ({marks})", ids).fetchall() if has_table(c, "llm_calls") else []
    per = Counter(r["session_id"] for r in llm)
    cnt = [per.get(i, 0) for i in ids]
    if cnt:
        print(f"\nmodel calls per session (HTTP attempts): avg {sum(cnt) / len(cnt):.2f} max {max(cnt)}")
    lat = [r["latency_ms"] for r in llm]
    tl = c.execute(f"SELECT r.latency_ms, r.transport, r.is_error, t.name FROM tool_results r JOIN tool_calls t ON t.id=r.tool_call_id "
                   f"WHERE t.session_id IN ({marks})" if "transport" in cols(c, "tool_results") else
                   f"SELECT r.latency_ms, NULL transport, r.is_error, t.name FROM tool_results r JOIN tool_calls t ON t.id=r.tool_call_id "
                   f"WHERE t.session_id IN ({marks})", ids).fetchall()
    print(f"llm latency ms: p50 {f(pct(lat, 50), 0)} p95 {f(pct(lat, 95), 0)} (n={len(lat)})")
    tlat = [r["latency_ms"] for r in tl]
    print(f"tool latency ms: p50 {f(pct(tlat, 50), 0)} p95 {f(pct(tlat, 95), 0)} (n={len(tlat)})")
    est = [r["est_input_tokens"] for r in llm if r["est_input_tokens"] is not None]
    prov = [r["prompt_tokens"] for r in llm if r["prompt_tokens"] is not None]
    ratios = [r["prompt_tokens"] / r["est_input_tokens"] for r in llm if r["prompt_tokens"] and r["est_input_tokens"]]
    if est:
        print(f"input tokens per call: est avg {sum(est) / len(est):.0f} max {max(est)} | provider avg "
              f"{f(sum(prov) / len(prov) if prov else None, 0)} max {f(max(prov) if prov else None)} | provider/est ratio "
              f"avg {f(sum(ratios) / len(ratios) if ratios else None, 2)} max {f(max(ratios) if ratios else None, 2)}")
    print("\ntool calls:\n" + hist(Counter(r["name"] for r in tl)))
    print(f"tool error rate: {sum(1 for r in tl if r['is_error'])}/{len(tl)}")
    print(f"retries (attempt>1): {sum(1 for r in llm if (r['attempt'] or 1) > 1)}   llm errors: {sum(1 for r in llm if r['error_json'])}")
    print(f"empty replies (status empty_reply): {sum(1 for s in ss if s['status'] == 'empty_reply')}")
    bud = Counter(s["status"] for s in ss if (s["status"] or "").startswith("budget_exhausted"))
    print("budget_exhausted:\n" + hist(bud))
    print("finish_reason:\n" + hist(Counter(r["finish_reason"] for r in llm)))
    modes = Counter(r["transport"] for r in tl if r["transport"])
    if not modes:   # DB without per-call transport: use the mode recorded at session start
        modes = Counter(js(s["meta_json"], {}).get("tool_mode") for s in ss if s["kind"] == "act")
    print("tool transport (MCP vs HTTP):\n" + hist(modes))


def load_texts() -> dict:
    """id -> text for eval items, from data/*/*/questions.jsonl + actions.jsonl (fallback when graded rows lack text)."""
    out = {}
    for fn in glob.glob("data/*/*/questions.jsonl") + glob.glob("data/*/*/actions.jsonl"):
        for line in open(fn, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                out[d["id"]] = d.get("question") or d.get("request")
    return out


def cmd_join(c, a):
    texts = None
    print(f"{'item':10} {'category':22} {'label':10} {'score':>6} {'sess':>5} {'llm':>3} {'tool':>4} {'status':24} reply")
    for line in open(a.graded, encoding="utf-8"):
        if not line.strip():
            continue
        g = json.loads(line)
        text = g.get("question") or g.get("request")
        if not text:
            texts = texts or load_texts()
            text = texts.get(g["id"])
        kind = "answer" if g.get("kind") == "question" else "act"
        sql, args = "SELECT * FROM sessions WHERE kind=? AND request_text=?", [kind, text]
        if a.run is not None:
            sql, args = sql + " AND run_id=?", args + [a.run]
        s = c.execute(sql + " ORDER BY id DESC LIMIT 1", args).fetchone()
        label, score = g.get("label", "-"), g.get("score")
        if not s:
            print(f"{g['id']:10} {g.get('category', '')[:22]:22} {label:10} {f(score, 2):>6} {'-':>5}   (no matching session)")
            continue
        st = session_stats(c, s["id"])
        print(f"{g['id']:10} {g.get('category', '')[:22]:22} {label:10} {f(score, 2):>6} {s['id']:>5} {st['calls']:>3} "
              f"{st['tools']:>4} {(s['status'] or '')[:24]:24} {one_line(s['final_reply'], 80)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=os.environ.get("HARNESS_DB", "./state/harness.db"))
    common = argparse.ArgumentParser(add_help=False)      # --db also accepted after the sub-command
    common.add_argument("--db", default=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("runs", parents=[common])
    p = sub.add_parser("list", parents=[common])
    p.add_argument("--run", type=int)
    p.add_argument("--kind", choices=["act", "answer"])
    p.add_argument("--status")
    for name in ("show", "export"):
        p = sub.add_parser(name, parents=[common])
        p.add_argument("session_id", type=int)
        p.add_argument("--no-tools-schema", action="store_true", help="never print the tools array")
        if name == "show":
            p.add_argument("--full", action="store_true", help="no truncation, print the tools schema once")
        else:
            p.add_argument("--out", required=True)
    p = sub.add_parser("summary", parents=[common])
    p.add_argument("--run", type=int)
    p = sub.add_parser("join", parents=[common])
    p.add_argument("--graded", required=True)
    p.add_argument("--run", type=int)
    a = ap.parse_args(argv)
    c = connect(a.db)
    {"runs": cmd_runs, "list": cmd_list, "show": cmd_show, "export": cmd_export, "summary": cmd_summary, "join": cmd_join}[a.cmd](c, a)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        pass
