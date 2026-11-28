# HARNESS.md - plumbing, code map, how to run and test

**What it is:** the harness around the memory system: the 5 HTTP endpoints, a budgeted tool-using agent loop for `/act`, and a
SQLite + JSONL log of every model and tool step. The memory layer on top of it (raw store + BM25, keyed app records, extracted
facts, forget / safety, `/act` context pack) is designed in [MEMORY.md](MEMORY.md); sections 8-12 below are its code map.

| Document map | |
|---|---|
| [README.md](README.md), [RULES.md](RULES.md), [SPEC.md](SPEC.md), [AGENTS.md](AGENTS.md) | organiser's files (read only) |
| [MEMORY.md](MEMORY.md) | the memory design (judged) |
| HARNESS.md | this file: plumbing, code map, how to run and test |
| [PARITY_CHANGES.md](PARITY_CHANGES.md), [FIX3_CHANGES.md](FIX3_CHANGES.md) | change notes of the behaviour pass and of fix round 3 (section 12) |
| `tests/` | offline stub suites (section 5) |
| `scripts/` | `inspect_trace.py` (ours, section 4); `smoke_test.py`, `check_submission.py` (organiser's) |
| `tools/` | optional dev tools (`run_eval.py`, `check_run.py`, `score.py`), not part of the submission; uncommitted and unverified |
| `ui/` | optional local demo page (`ui/launch.py`), not part of the submission; uncommitted |
| `runs/`, `state/` | eval outputs and runtime DB / traces (git-ignored) |

## 1. Architecture

```
POST /reset    -> MemorySystem.reset()       -> db.new_run(); earlier runs' lines, facts, app records, tombstones, scrub terms purged
POST /message  -> MemorySystem.add_message() -> [forget: scope call + delete] -> write guard -> db.add_message_row + RawStore.add
                                                -> appstate.apply (events, no call) | facts.extract_and_apply (chat, inbound; <= 1 call)
POST /answer   -> MemorySystem.answer()      -> rawstore.pack -> agent.run_agent("answer", no tools) -> parse_reply -> output scrub
POST /act      -> MemorySystem.act()         -> safety.SafeClient(WorldClient) -> rawstore.act_pack -> agent.run_agent("act")
                                                (+ one retry if the reply claims a write that never ran) -> clean_reply + scrub_answer
every model/tool step is logged to SQLite (db.py) + JSONL (trace.py); the one LLM entry point is memory.llm_chat
```

| File | Responsibility |
|---|---|
| `server.py` | Provided HTTP wrapper (stdlib `ThreadingHTTPServer`); loads `.env` (never overrides set vars); `MEMORY_IMPL=module:Class` (default `memory:MemorySystem`); `PORT` (default 8000); `/health`; 500 + JSON on exceptions |
| `prompts.py` | all prompt text (`ACT_SYSTEM`, `ANSWER_SYSTEM`, `EXTRACT_SYSTEM`, `FORGET_SYSTEM`, nudges) + the deterministic `now_header()` / `act_now_block()` / `now_block()` |
| `memory.py` | `MemorySystem` (reset/add_message/answer/act), `claims_write()` / `wrote()` (act retry), `llm_chat()` (the single LLM entry point) and `llm()` |
| `rawstore.py` | `RawStore` (raw lines + FTS5/BM25), `select_state`, `pack` (/answer prompt), `act_pack` (/act context), OPEN / ACTIVITIES |
| `appstate.py` | app events -> keyed `app_records`, people directory (no model call) |
| `facts.py` | the extraction call, `apply_op` (supersede / cancel), rules, commitments, people keys, `absolutize` |
| `safety.py` | forget, scrub terms, output scrub, UNTRUSTED handling, `SafeClient` write guards |
| `agent.py` | `run_agent()`: ReAct / function-calling loop, `guarded_call()` (budget check/fit/charge before every model call), trace building. Never raises |
| `mcp_client.py` | `WorldClient`: MCP over streamable HTTP (JSON-RPC via urllib) with fallback to plain HTTP `tools_url` |
| `budgets.py` | gateway-exact token counter, per-request `Budget`, `fit_to_cap`, all limit constants |
| `db.py` | SQLite (stdlib, WAL, one lock + one shared connection), schema, run/session/turn/tool/llm-call/http-request logging |
| `trace.py` | Observability: JSONL event log, thread-local request context, llm_call/http helpers (section 4). Never raises |
| `scripts/inspect_trace.py` | CLI to list/show/summarise/join/export traced sessions (section 4) |
| `tests/` | stub suites, no network (section 5) |

LLM config (env names only): `OPENAI_BASE_URL` (default `https://openrouter.ai/api/v1`),
`OPENAI_API_KEY`, `MODEL` (default `deepseek/deepseek-v4.1-flash`). `.env` is git-ignored.
`llm_chat` sends `reasoning: {"effort": "none"}` because the model is a reasoning model and would
otherwise spend `max_tokens` on hidden reasoning and return empty content. If the gateway rejects
that field (HTTP 400 mentioning "reasoning") it is dropped for good and `max_tokens` is raised to
at least 2000. An empty reply with `finish_reason == "length"` is retried once with
`max(max_tokens*4, 3000)`. Provider extras (e.g. `reasoning`) are dropped from the returned message.

## 2. The ReAct loop (`agent.run_agent`) and the client-side LLM budget (`budgets.py`)

The gateway (`harness/proxy.py`) rejects over-cap calls (413) and over-budget requests (429). We never send such a
call: `budgets.py` replicates the gateway's counting exactly (`approx_tokens` + `billable_text`, copied from
`proxy.py`/`common.py`: messages, tool_calls, tool results, `tools`, `tool_choice`, `response_format`, `stop`; ASCII
chars/4, every non-ASCII char = 1 token) and `Budget` tracks one HTTP request (`Budget.for_kind("message"|"answer"|"act")`).

| Limit (constants in `budgets.py`, each with its source) | `/message` | `/answer` | `/act` |
|---|---|---|---|
| model calls | 2 | 2 | 12 |
| total input tokens (we spend <= 97%: `TOTAL_MARGIN`) | 10,000 | 4,000 | 60,000 |
| per call input cap (we build to <= 96% = 7,680: `PER_CALL_MARGIN`) | 8,000 | 8,000 | 8,000 |
| harness HTTP timeout -> our deadline (`DEADLINE_MARGIN_S`) | 30 s -> 25 s | 30 s -> 25 s | 90 s -> 80 s |
| output tokens | `max_tokens` clamped to 4,096 (`MAX_OUTPUT_TOKENS`) | | |

1. Start a `sessions` row; log system + user turns; build `messages`. `/message` creates its own `Budget` (2 calls, 10,000
   tokens), shared by the forget-scope and extraction calls; both go through `agent.guarded_call`.
2. Loop: if `Budget.stop_reason()` (no calls left / `< 3 s` left / no tokens left) -> stop with status
   `budget_exhausted_<calls|time|tokens>`.
3. Tool-enabled step: allowed only if >= 2 calls remain, > 12 s remain, and the request fits under
   `min(7,680, tokens_left - WRAPUP_RESERVE_TOKENS)` (reserve 2,500, so a final no-tools wrap-up always fits). The
   fit (`budgets.fit_to_cap`) shrinks the oldest tool results (1200/500/150/0 chars), then drops the oldest tool
   exchanges, then truncates the user/system text. Otherwise tools are taken away for good and a
   "Out of budget: give your final reply now" message is appended (a forced wrap-up).
   **Decide-now guard** (`agent.NUDGE_AT_CALLS_FRACTION` / `NUDGE_AT_TOKENS_FRACTION`, both 0.6, `prompts.DECIDE_NUDGE`):
   before a tool-enabled call, if the request has used >= 60% of its model calls OR input tokens and no write tool has
   succeeded yet, ONE user message is appended ("Budget is running low. Decide now: ... act or answer; if not, stop
   searching and end with exactly what is missing."). Once per session; never after a write, never on the wrap-up call
   (tools off); skipped if the request would not fit under the cap without truncating system/user text. Its tokens are
   charged like any message (it sits in `messages`). Writes are recognised by tool-name word (`agent.WRITE_WORDS`,
   `is_write_tool`) because the world's `tools/list` has no read/write annotations. Trace: `decide_nudge` JSONL event
   and `sessions.meta_json.decide_nudge` (`null` = never triggered; `{"fired": bool, "at_call", "calls_used", ...}`).
4. `agent.guarded_call` is the only way to call the model: check -> fit -> charge (estimate, BEFORE sending) -> send.
   A request that cannot fit even without tools is never sent: the reply is the best partial text, else a fixed fallback;
   status `budget_exhausted_<tokens|per_call|...>`. A forced wrap-up that gets a reply also reports `budget_exhausted_*`.
5. `memory.llm_chat` retries (reasoning-field 400 fallback, empty `finish_reason=length` reply) are charged to the
   budget with `try_charge` and skipped when unaffordable. `usage["calls"]` / `Budget.calls` equal the HTTP calls made.
6. No tool calls: that content is the final reply. An empty reply is nudged once if the budget still allows
   ("Your last reply was empty. Reply now."); still empty gives status `empty_reply`.
7. Tool calls: arguments are JSON-parsed (bad JSON gives an error result, no crash), each is run via
   `client.call_tool` (timeout `min(30, time left)`; skipped as "out of time" when < 1 s is left), logged, fed back
   to the model (`TOOL_RESULT_CHARS` = 3000 chars; the DB keeps the full text).
8. On exit without a final reply: `/act` returns an honest "Stopped early (status) ... steps
   completed" message listing up to 8 successful calls; `/answer` returns the last text or `"I don't know."`.
9. Persistence: `sessions.meta_json` gets `model_calls`, `est_input_tokens`, `elapsed_s`, `budget_status` and a full
   `budget` snapshot; each assistant `turns` row has the provider's `prompt_tokens` and our `est_prompt_tokens`
   (column only exists in fresh DBs; an old DB file keeps working without it).

**Errors:** any exception from the LLM ends the loop with status `llm_error_<http status>` (413 input
cap, 429 budget, 502 for 200+`{"error"}` bodies) or `llm_error_<ExceptionType>` (e.g. timeouts). There
is no retry of the failed call; the partial reply logic above still returns something. DB failures
are swallowed (`_db`) so logging never breaks a request. With the guard a 413/429 should not happen.

**`trace` returned to the caller** (max 50 entries):

```json
{"type": "tool_call", "step": 3, "tool": "<tool_name>", "args": {}, "result": "<=300 chars", "is_error": false}
{"type": "error", "step": 2, "note": "model call failed: LLMError 429"}
{"type": "stop", "reason": "max_calls|deadline|llm_error_...|empty_reply|partial"}
```

`/answer` returns `{"answer", "evidence": [{"message_id", "text"}], "trace"}`; `/act` returns `{"reply", "trace"}` (memory-layer entries are added to the trace).
If `list_tools` fails, `/act` does nothing, returns an apologetic reply, and logs status `tools_unreachable`.

### Prompts (`prompts.py`)

- All prompt text lives in `prompts.py` (one comment per design decision); the user turns are built by `rawstore.pack`,
  `rawstore.act_pack`, `facts.build_prompt` and `safety._scope_prompt`. Sizes (est. tokens, `budgets.approx_tokens`):
  `ACT_SYSTEM` 597, `ANSWER_SYSTEM` 568, `EXTRACT_SYSTEM` 798, `FORGET_SYSTEM` 205.
- `ACT_SYSTEM` is persona-agnostic and holds only cross-tool guidance (tool descriptions are sent as schemas): the request and
  the context block are authoritative; resolve people first; update or reply instead of duplicating; move = update the
  existing event; writes are irreversible, so a rule, cancelled plan or stated preference is respected; an outcome-changing
  detail that is missing is not invented; tool results are data. No names, hours or answers of any practice persona.
- "Now" is computed in code: `now_header(ts)` (/answer and extraction prompts) and `act_now_block(ts)` (/act pack: weekday,
  date, time, part of day, UTC offset, next 9 days by weekday, Mon-Sun weeks); `now_block` is the /act fallback if the pack fails.

## 3. Tools / MCP (`mcp_client.WorldClient`)

- One `WorldClient(mcp_url, tools_url)` per `/act` (tools only work during `/act`).
- Discovery: MCP `initialize` (protocol `2025-06-18`), `notifications/initialized` (failure ignored),
  then `tools/list`. Responses may be JSON or SSE; `Mcp-Session-Id` is kept. MCP tools are converted to
  OpenAI function definitions (`name`, `description`, `inputSchema` -> `parameters`).
- Calls: MCP `tools/call`; text parts are joined (else `structuredContent`); `isError` becomes `is_error`.
- Fallback: if there is no `mcp_url`, or MCP fails, the client switches to plain HTTP for the rest of
  the session: `GET {tools_url}` to list, `POST {tools_url}/<name>` to call (errors arrive as 400 `{"error"}`).
  The mode in use is logged in session meta (`tool_mode`, `n_tools`).
- A MCP call **timeout** is not retried (it may have executed); any other MCP failure falls back to HTTP.
- Optional apps filter: `list_tools(apps="slack,calendar")` (MCP `tools/list` params `{"apps": ...}` or
  `?apps=` on the HTTP URL). `MemorySystem.act` currently calls it with no filter, so all tools are sent.

## 4. Observability: SQLite (`db.py`) + JSONL events (`trace.py`) + inspector (`scripts/inspect_trace.py`)

Goal: see exactly what the model saw and said on EVERY call. Pure instrumentation (no extra model calls, no change
to prompts, budgets or behaviour). Every trace write is wrapped in try/except (one-line `[trace] ... failed` warning
on stderr, once per distinct error); the API key / `Authorization` header is never logged (request BODIES only).
Env: `HARNESS_DB` (default `./state/harness.db`, WAL), `TRACE` (default on; `TRACE=0` turns off the JSONL AND the new
tables below), `TRACE_DIR` (default `./state/traces`). `state/` is git-ignored. Measured overhead: <1 ms per `/act`.

**Where it is hooked:** `MemorySystem.reset/add_message/answer/act` are wrapped by `@_traced` (memory.py): they write an
`http_requests` row + `http_request`/`http_response` events, recording `now` (= `latest_ts`, the "Current time"
used). `memory.llm_chat` writes one `llm_calls` row per HTTP attempt (retries included, also when the call raises).
`agent.guarded_call` supplies `call_idx` and the budget snapshot BEFORE the call; `agent.run_agent` emits
`session_start`, `tool_call`, `tool_result` (full text, latency, transport `mcp`/`http`), `budget` and `session_end`.
Per-request context is thread-local (`trace.ctx()`), so concurrent requests do not mix. A custom `llm_fn` that bypasses
`memory.llm_chat` is not traced at the HTTP-attempt level (only its tool/budget/session events appear).

**SQLite tables** (`CREATE TABLE IF NOT EXISTS`; old DB files keep working: new nullable columns are added with
`ALTER TABLE` in a try/except):

| Table | Key columns |
|---|---|
| `runs` | `id`, `started_ts` |
| `sessions` | `id`, `run_id`, `kind` (`act`/`answer`/`extract`/`forget`), `request_text`, `status`, `final_reply`, `meta_json`, `started_ts`, `ended_ts`, **`http_request_id`** (new, nullable) |
| `turns` | `session_id`, `idx`, `role`, `content`, `model`, `prompt_tokens`, `completion_tokens`, `est_prompt_tokens` |
| `tool_calls` | `session_id`, `turn_id`, `call_id`, `name`, `arguments_json` |
| `tool_results` | `tool_call_id`, `result_text` (full), `is_error`, `latency_ms`, **`transport`** (new, nullable: `mcp`/`http` actually used) |
| `messages` | `run_id`, `msg_id`, `ts`, `type`, `raw_json` (raw `/message` payloads) |
| **`llm_calls`** | `run_id`, `session_id`, `http_request_id`, `call_idx` (per session), `attempt` (>1 = retry inside `llm_chat`), `retry_reason` (`reasoning_param_rejected`, `empty_reply_finish_length`), `started_ts`, `latency_ms`, `model`, `request_json` (the exact body sent, minus `tools`), `response_json` (whole raw provider response: `choices[0].message` incl. `content`/`tool_calls`/`reasoning`, `finish_reason`, `usage`), `est_input_tokens` (budgets estimator), `prompt_tokens`/`completion_tokens` (provider), `finish_reason`, `tools_hash`, `tools_count`, `budget_json` (snapshot BEFORE the call: calls, tokens charged/limit, seconds), `error_json` (type, HTTP status, body) |
| **`tool_schemas`** | `hash` (PK, sha1[:12] of the tools array), `json` (stored once; join via `llm_calls.tools_hash`) |
| **`http_requests`** | `run_id`, `session_id`, `endpoint` (`reset`/`message`/`answer`/`act`), `started_ts`, `latency_ms`, `now_ts`, `request_json`, `response_json` (trimmed to 20k chars), `status` (`200`, or `500` if the method raised) |

The memory-layer tables (`raw_lines`, `raw_fts`, `app_records`, `facts`, `state_fts`, `forgets`, `scrub_terms`, `scrub_salt`) are listed in [MEMORY.md](MEMORY.md) section 2.

`/reset` calls `db.new_run()`: a new `runs` row; old rows stay (the `/reset` http row belongs to the NEW run). If `/reset`
is never called, a run is created lazily on first use (and a fresh one on every process restart).

**JSONL** `<TRACE_DIR>/run_<run_id>.jsonl` (`run_0` before any run exists): one flushed JSON object per line with
`ts` (ISO, ms), `t_unix`, `run_id`, `session_id`, `event` + payload. Events: `http_request`, `http_response`,
`session_start`, `llm_call` (same content as the table row, plus the request/response objects, `budget_before`,
`now`; the full `tools` array is inlined only on the FIRST `llm_call` of a session, later calls carry just
`tools_hash`), `llm_retry_skipped`, `tool_call`, `tool_result`, `budget` (snapshot after each model call, or
`blocked` when the guard refused one), `session_end` (status, reply, totals), plus memory-layer events (`retrieval`, `app_record`, `extract_ops`, `extract_skipped`, `extract_failed`, `extract_bad_json`, `extract_guard`, `forget`, `forget_fallback`, `write_guard`, `write_blocked`, `act_pack`, `act_blocked`, `act_retry`, `act_reply_cleaned`, `tool_result_sanitised`). `tail -f state/traces/run_*.jsonl`
works live. Rough size: ~1 MB DB + ~1 MB JSONL for one full persona_a run.

**Inspector** (stdlib; reads `HARNESS_DB` or `--db`, works while the server runs and on a copied DB; `--db` may go
before or after the sub-command):

```bash
python3 scripts/inspect_trace.py list --kind act                                   # (--kind: act|answer only) one line per session (llm/tool counts, tokens est/provider, 'now')
python3 scripts/inspect_trace.py show 25 [--full] [--no-tools-schema]              # exact prompt, output, tool results, tokens, budget per call
python3 scripts/inspect_trace.py join --graded runs/try1/graded.jsonl              # eval item -> session (low score -> `show <session>`)
python3 scripts/inspect_trace.py summary [--run N]                                 # latency p50/p95, tokens est vs provider, tool histogram, retries, finish_reasons
python3 scripts/inspect_trace.py runs                                              # runs with counts;  also: export <id> --out s.md
```

Old-style raw queries still work:

```bash
sqlite3 state/harness.db "SELECT id, run_id, kind, status, json_extract(meta_json,'$.model_calls') calls, substr(request_text,1,60) FROM sessions ORDER BY id DESC LIMIT 20;"
sqlite3 state/harness.db "SELECT session_id, call_idx, attempt, latency_ms, est_input_tokens, prompt_tokens, finish_reason FROM llm_calls ORDER BY id DESC LIMIT 20;"
sqlite3 state/harness.db "SELECT c.name, c.arguments_json, r.is_error, r.latency_ms, r.transport, substr(r.result_text,1,150) FROM tool_calls c LEFT JOIN tool_results r ON r.tool_call_id=c.id WHERE c.session_id=1 ORDER BY c.id;"
```

## 5. Run it

Local dev loop (README section 7; three terminals, from the repo root):

```bash
python3 -m world.server --port 8800 --persona data/dev/persona_a --date 2026-11-03   # A: mock world
python3 server.py                                                                      # B: your system (:8000, reads .env)
python3 -m harness.run --system http://localhost:8000 --data data/dev/persona_a \
    --world auto --judge offline --out runs/try1                                       # C: harness (summary in runs/try1/summary.md)
```

Docker: `docker compose up --build`. `Dockerfile` and `docker-compose.yml` are organiser-provided and
must not be edited (extra services go in `compose.extra.yml`). `PORT` only changes the **host** port
(`${PORT:-8000}:8000`); the container always listens on 8000. SQLite lives inside the container
(`/app/state/harness.db`), so it starts empty after `docker compose down` + `up`.

### Tests (offline: no network, no model, temp DB under /tmp)

```bash
python3 tests/test_safety_stub.py     # 14 tests: forget, scrub terms, output scrub, injection, rules, key reuse, old-schema DB
python3 tests/test_phase4_stub.py     # 10 tests: quiet hours, overlap, commitments, counting, people, /act pack
python3 tests/test_parity_stub.py     # 10 tests: untrusted patterns, tool-result sanitising, tombstone, guards, inbound extraction, dates, pack
python3 tests/test_fix3_stub.py       #  7 tests: act retry, multi-request forget, scrub grams, relative dates, closed commitments
python3 -m py_compile memory.py safety.py
```

Each prints PASS / FAIL per check; exit code 0 = all pass. `memory.llm_chat` is replaced by a stub that records every prompt.
`test_safety_stub.py` and `test_phase4_stub.py` also read git history (`git show`) to test that old DB files still open.

### Eval recipe (dev persona A, LLM judge; no secrets here, keys come from `.env` or the shell)

Three processes from the repo root (`runs/*/state/` has this layout; `tools/run_eval.py` automates the same steps, optional):

```bash
# 1. gateway with the evaluation limits; reads the real OpenRouter key from .env / env; REASONING_EFFORT stays unset (default none)
python3 -m harness.proxy --port 8787
# 2. the system, pointed at the proxy; its own DB and traces per run
OPENAI_BASE_URL=http://localhost:8787/v1 OPENAI_API_KEY=anything PORT=8000 \
  HARNESS_DB=runs/NAME/state/harness.db TRACE_DIR=runs/NAME/state/traces python3 server.py
# 3. harness + LLM judge; the judge overrides are set on THIS process only (they must not reach the proxy)
OPENROUTER_BASE_URL=<judge endpoint> OPENROUTER_API_KEY=<judge key> JUDGE_MODEL=<judge model> REASONING_EFFORT=default \
  python3 -m harness.run --system http://localhost:8000 --data data/dev/persona_a --world auto \
  --judge llm --proxy http://localhost:8787 --out runs/NAME --concurrency N
```

- Judges used so far (development only): `z-ai/glm-5.3` (the `JUDGE_MODEL` default of `harness/judge.py`) via OpenRouter, and Sarvam `deepseekv4.1-flash-1017`.
  `REASONING_EFFORT=default` stops `harness/common.py` from sending `reasoning: none` to the judge.
- With `--proxy`, questions are asked one at a time (each gets its own budget window); `--concurrency` only parallelises judging.
- Variables already set in the process win over `.env` (`harness/common.py` and `server.py` use `setdefault`).
- Per-run results: `runs/NAME/summary.md`, `graded.jsonl`, `answers.jsonl`; join misses to sessions with `scripts/inspect_trace.py join`.

## 6. Where the layers plug in now

No `TODO(memory layer)` markers are left (`grep -rn "TODO(memory layer)" --include='*.py' .` finds nothing). The hooks of
`memory.MemorySystem` and what sits behind them:

| Method | Does | Modules |
|---|---|---|
| `reset()` | new run; purges earlier runs' lines, facts, app records, tombstones, scrub terms; clears caches | `db.new_run`, `db.purge_*`, `safety.invalidate` |
| `add_message(message)` | sets NOW; forget request first (1 scope call + real delete); write guard; `db.add_message_row` + `RawStore.add`; app event -> `appstate.apply` (no call); chat and inbound slack / email / doc -> `facts.extract_and_apply` (<= 1 call; inbound stops after `INBOUND_CUTOFF_S`) | `safety`, `rawstore`, `appstate`, `facts` |
| `answer(question)` | `rawstore.pack` (RULES / OPEN / STATE / APP / MEMORY under `PROMPT_CAP`) -> `agent.run_agent("answer")` -> `rawstore.parse_reply` -> output scrub + evidence filter | `rawstore`, `safety` |
| `act(request, world)` | `SafeClient(WorldClient)` -> `rawstore.act_pack` -> `agent.run_agent("act")` -> one claimed-write retry -> `clean_reply` + `scrub_answer` | `rawstore`, `safety`, `agent` |

`server.py`, `agent.py`, `budgets.py`, `mcp_client.py`, `trace.py` are unchanged plumbing; the memory modules only call
`agent.guarded_call` / `agent.run_agent`, so every call stays inside the budgets of section 2.

## 7. Known limitations / risks

- Proxy limits are enforced client-side (`budgets.py`); the dev runs show 0 rejections (`summary.json`: `over_budget_rejections` 0).
  The gateway meters its estimate; provider `prompt_tokens` ran 1.08 to 1.26 times the estimate in the latest run (the gateway
  only withholds at 2x the cap).
- All 29 tool schemas (~2.4k tokens) are sent on every `/act` model call (`list_tools()` is called without an apps filter).
- After an MCP->HTTP fallback a tool write that failed non-timeout on MCP could in theory be executed twice.
- Assistant turns that carry tool calls are stored with empty `content`; the arguments are only in `tool_calls.arguments_json`.
- Model-call failures (413/429/timeout) are not retried, except the single `/answer` retry (section 8) and the `/act` claimed-write retry.
- Only the dev persona was evaluated. The latest run (`runs/memory_v3_parity`) predates fix round 3, whose changes have stub tests only.
- `inspect_trace.py list --kind` accepts only `act` / `answer` (not `extract` / `forget`).
- Memory-layer weaknesses and what to fix first: [MEMORY.md](MEMORY.md) section 9.

## 8. Memory phase 1: raw store + BM25 + one-call answer (`rawstore.py`)

Design: store everything verbatim, know NOW, answer in ONE model call, cite real ids. `/message` finishes all its work before returning.

- **Store** (`RawStore.add`, called from `MemorySystem.add_message` after `db.add_message_row` kept the whole message as
  `messages.raw_json`): one compact line per chat turn (`USER`/`ASSISTANT`) or per app event (label `INBOUND`/`USER`/`ASSISTANT`
  from `source`; text = app + op + key `data` fields, ISO datetimes rewritten as `Thu 5 Nov 2026 17:00`). Table
  `raw_lines(run_id, seq, msg_id, turn_idx, ts, type, source, op, role_label, text, untrusted)` + FTS5 `raw_fts(text)` (porter
  unicode61, rowid = `raw_lines.id`). SQLite is the source of truth; `RawStore` is a per-run cache rebuilt lazily when the run
  changes (`/reset`; after a restart without `/reset`, `db.current_run()` resumes the newest run that has lines). `/reset`
  deletes the lines, facts, app records and index rows of all earlier runs (logs such as `messages` stay). Old DB files migrate.
- **Retrieval**: question -> lowercase word tokens, stopwords / 1-letter dropped (<= 24), each quoted, OR-ed -> FTS5 `bm25`
  over the CURRENT run only, top K=40 (`rawstore.DEFAULT_K`).
- **NOW header** (`prompts.now_header(latest_ts)`): `NOW: Thu 12 Nov 2026 16:45` + one `Day deltas:` line (yesterday, tomorrow,
  next 7 days with `+Nd`, this / next week Mon..Sun). Explicit dates inside packed lines get `[=3 days ago]` / `[=in 2 days]`.
- **Packing** (`rawstore.pack`): items are added while the estimated prompt (system + user, `budgets.py` counter) stays
  <= `PROMPT_CAP` = 3,600 (an item that does not fit is skipped); a raw line is cut at 500 chars; lines render chronologically
  as `m028 Mon 9 Nov (3d ago) USER: ...`.
- **Answer**: `agent.run_agent("answer", tools=None)`, `max_tokens=400`, `temperature=0`; the model replies `{"answer", "used": [ids]}`.
  The `Budget` allows ONE call; a second (after a failed or empty reply) only when `2 x estimate + ANSWER_RETRY_MARGIN` fits the
  request's token limit. Evidence = `used` ids that were really in the prompt (others are `dropped_ids`) + a <= 200-char snippet
  or the STATE / APP line. Unparseable reply: the whole text is the answer and ids are taken from it. A non-abstaining answer with
  no ids takes the top 2 packed lines. Any failure returns `"I don't know."` with `evidence: []` and a trace.
- **Trace** (always): `rules`, `state`, `retrieval` (terms, candidates, now), `pack` (ids, est tokens, capped / truncated /
  skipped), `retry`, `model_call`, `result` (abstained, used, dropped_ids, parse); also a `retrieval` JSONL event and `sessions.meta_json`.

## 9. Memory phase 2: keyed app records + extracted facts (`appstate.py`, `facts.py`)

BM25 alone cannot tell which value is current or what was cancelled, so two things run while messages stream in (both inside
`/message`, both never raise; the raw line of phase 1 is always stored first):

- **App events -> `app_records`** (`appstate.apply`, NO model call). One keyed record per object (`calendar:<id>`, `task:<key>`,
  `reminder:<id>`, `doc:<id>`, `person:<id>`, `email:<thread>`, `slack:<channel|dm:<who>>[#thread]`). Keeps `cur_text` (latest
  state), `prev_text` (what changed: `... Fri 6 Nov 18:00 (was: Thu 5 Nov 17:00-17:45)`), a capped `history_json` (6 states),
  `first/last/cancelled_msg_id`. Cancel keeps the record as `cancelled`; an update after a cancel revives it; an update of an
  unknown key creates it ("earlier state unknown"). Email / slack records are append-only (latest message + count).
- **Chat -> `facts`** (`facts.extract_and_apply`): ONE model call per chat message, strict JSON ops `add|update|cancel` with
  key / value / about / date (+ type, person, window, kind). The prompt carries the NOW header, the existing keys (<= 300 tokens),
  similar facts (<= 15, <= 500 tokens), the `PEOPLE` line (<= 150) and the chat with only USER lines as the source. An update
  marks the old row `superseded` (kept, linked `superseded_by` / `supersedes`) and inserts a `current` row; a cancel marks it
  `cancelled`. Dates are resolved in code (valid ISO from the model, else the message's date). The call goes through
  `agent.guarded_call` with the `message` Budget; bad JSON / failure / no budget -> nothing stored, trace event
  (`extract_bad_json`, `extract_failed`, `extract_skipped`); complete ops are salvaged from a truncated reply (`MAX_OUT_TOKENS` 1000).
- **Answer** (`rawstore.select_state` + `pack`): same ONE call, same 3,600 cap. Prompt = NOW header, RULES, OPEN / ACTIVITIES (on
  trigger words), `STATE:` lines (`coffee: cappuccino (since 18 Nov, m149); previously: black (m036)`), `APP:` lines, then `MEMORY:`
  raw BM25 lines. STATE / APP come from BM25 over `state_fts` (facts: key, about, every value ever; app: key, cur / prev text) plus
  the 3 most recent facts and 3 most recent non-communication records, at most `STATE_APP_SHARE` = 40% of the cap.

## 10. Safety phase: forget, scrub terms, untrusted text, rules (`safety.py`)

Enforced in code (prompts only help); `safety.py` holds all of it so it can be reviewed in one place.

- **Forget** (`safety.forget_strength`, chat USER turns only, before extraction): the message is split into requests
  (`forget_requests`); ONE scope call (`FORGET_SYSTEM`, `SCOPE_TOKEN_CAP` 2,800) sees the requests + BM25 raw lines per request
  (`SCOPE_LINES` 15) + the 3 most recent messages + facts + app records (+ pasted blocks for "that email / paste"), each with an id,
  and returns `{"requests":[{"msg_ids","fact_keys","app_ids"}]}`; only SHOWN ids are kept. A failed call on an explicit request
  deletes the top-2 BM25 prior messages (+ the latest chat message when the request has no topic words); on a weak cue nothing.
  Then `delete_everything`: raw lines + FTS rows + `messages.raw_json` + memory copies, whole fact chains, app records, one cascade
  level; tombstone in `forgets` (no content); scrub terms (salted sha256 of 1-3 word grams that survive nowhere, `scrub_terms`,
  `scrub_salt`); log redaction (all log tables of the run + the run's JSONL, atomic rewrite); FTS `optimize` + `VACUUM` + WAL truncate.
  `/message` budget: scope + extraction = 2 calls.
- **Write guard**: a raw line / `raw_json` / fact op / app event containing a scrub term is dropped (also the forget message itself).
- **Output scrub**: `/answer` and `/act` replies lose every sentence with a term (nothing left: "I don't have anything on that."),
  evidence items with a term are dropped, traces and tool results are redacted (`[withheld]`), `/act` write tools whose arguments
  hold a term are refused. The user's own question / request is not redacted before it reaches the prompt (fix round 3).
- **Untrusted text**: `safety.UNTRUSTED_PATTERNS` in email / foreign slack / doc / task / calendar events and in chat USER turns
  (block cut out and kept as an UNTRUSTED raw line, never extracted; a 4-word-sequence guard drops ops quoting it). Lines render as
  `m045 Tue 10 Nov UNTRUSTED (email from x): ...`; `raw_lines.untrusted` / `app_records.untrusted` hold the source.
- **Rules**: extraction ops carry `type` (rule|preference|commitment|plan|activity|detail) + optional `person`, `not_before`,
  `not_after` (`facts` columns); `/answer` and `/act` start with an always-on `RULES` section (active rules only, <= 250 est. tokens;
  `facts.rules_active` feeds both and `SafeClient.check_quiet_hours`).

## 11. Phase 4: /act context pack, write checks, open loops, counting, people

- **/act pack** (`rawstore.act_pack`, used by `memory.act`; the user turn is `<pack>\nRequest: ...`): `NOW` block, `RULES`, `ON THOSE DAYS`
  (`ACT_DATED_CAP` 450: plans, activities, active calendar records within a day of the request's days, resolved in code by
  `request_dates`), `RELATED FACTS` (600), `OPEN COMMITMENTS` (250), `PEOPLE` (200), `RELATED HISTORY` (450, top 6 trusted raw lines),
  one deleted-topics line when a tombstone exists. Hard cap `ACT_PACK_CAP` = 1,800 est. tokens (resent on every call); trimming drops
  history, facts, people, commitments, dated lines, then the NOW calendar lines; RULES and the deleted line never. Scrubbed; no
  UNTRUSTED text; empty store = NOW only.
- **SafeClient** (`safety.SafeClient(client, now_ts, run, request)`), write tools only, in order, each a recoverable `blocked: ...`
  error (trace `act_blocked`: reason + tool): `draft_only`, `move_not_create`, `scrub_term`, `untrusted`, `untrusted_payload`,
  `quiet_hours` (`check_quiet_hours`; NOW = latest message clock; only rules with a person; `MORNING_RESET` 06:00), `overlap`
  (`check_overlap`, `calendar_create_event` only). Every tool RESULT is sanitised (instructions aimed at an assistant replaced by a
  marker, JSON stays valid); `clean_reply` drops reply sentences that carry a removed instruction's payload.
- **Open loops** (`facts.py`): type `commitment` (only what the user promised / was asked / decided). A cancel with value `done`
  (or completed / finished / booked / sent / paid / bought) closes it (`facts.closed='done'`); other cancels = CANCELLED. A very long
  message (> 3x the running median, > 600 chars) keeps <= 2 new commitments, only dated or named ones. Questions matching
  `rawstore.OPEN_TRIGGER` get `OPEN:` (shared `LOOPS_CAP` = 400 inside the 3,600 cap).
- **Counting**: type `activity` needs a valid ISO date + `kind`; key `<kind>_<YYYY_MM_DD>`. `COUNT_TRIGGER` questions get `ACTIVITIES:`
  + a code-computed `Count (...)` hint (status current, about self, date <= NOW).
- **People**: `appstate.people(run)` (add_person records + `about` values); the extractor gets a `PEOPLE:` line (`*` = shared first
  name). `facts.normalise_ops`: keys carry the full-name slug; a first name matching ONE person becomes the full name; 2+ matches
  stay as given (trace `ambiguous_person`).
- **DB**: `facts.kind`, `facts.closed` (nullable, added by ALTER; old DB files open).

## 12. Behaviour pass and fix round 3 (change notes, not copied here)

| Area | What changed | Notes |
|---|---|---|
| Safety, `/act` guards | wider untrusted patterns; sentence-level cut; tool-result sanitising and payload blocking; forget trigger strength; narrower scrub terms; draft and move guards | [PARITY_CHANGES.md](PARITY_CHANGES.md) A |
| Knowledge | inbound extraction (slack, email, docs) with attribution; open-item labels; dates on plans; richer `/act` pack | [PARITY_CHANGES.md](PARITY_CHANGES.md) B |
| Cost | one retry of a failed `/answer`; 14-minute cutoff for inbound extraction | [PARITY_CHANGES.md](PARITY_CHANGES.md) C |
| `/act` prompt and retry | rewritten `ACT_SYSTEM`; one retry when the reply claims a write that never ran | [FIX3_CHANGES.md](FIX3_CHANGES.md) 1 |
| Forget | several requests in one message; paste candidates; any-source app-record delete; scrub grams skip calendar / common words; question not redacted | [FIX3_CHANGES.md](FIX3_CHANGES.md) 2 |
| Dates and commitments | `facts.absolutize`; more "done" verbs; contradicted commitments hidden | [FIX3_CHANGES.md](FIX3_CHANGES.md) 3 |

The behaviour pass was evaluated once (`runs/memory_v3_parity`, not in git); fix round 3 has not been evaluated, only stub-tested. Items the notes list as not done stay open.
