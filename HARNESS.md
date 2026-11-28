# HARNESS.md - the boilerplate harness (TLDR)

**What it is:** a working plumbing layer for the Tipstat Memory Hack 2026: the 5 HTTP endpoints, a
tool-using agent loop for `/act`, and a SQLite log of everything. **What it is NOT:** a memory
system. There is intentionally no memory/context layer: `/message` only logs raw messages,
`/answer` is a tool-less placeholder that abstains, and `/act` runs with no remembered context.
Memory design (what to store, retrieval, supersede, forget, injected text) is up to the participant.

## 1. Architecture

```
POST /reset    -> MemorySystem.reset()        -> db.new_run(), latest_ts = None
POST /message  -> MemorySystem.add_message()  -> db.add_message_row(raw msg); latest_ts = msg["ts"]   (no LLM call)
POST /answer   -> MemorySystem.answer()       -> agent.run_agent("answer", no tools)                 -> llm_chat
POST /act      -> MemorySystem.act()          -> WorldClient.list_tools() -> agent.run_agent("act")
                                                    llm_chat <-> WorldClient.call_tool (MCP, else HTTP)
every model/tool step of /answer and /act is logged to SQLite (db.py) + JSONL (trace.py)
```

| File | Responsibility |
|---|---|
| `server.py` | Provided HTTP wrapper (stdlib `ThreadingHTTPServer`); loads `.env` (never overrides set vars); `MEMORY_IMPL=module:Class` (default `memory:MemorySystem`); `PORT` (default 8000); `/health`; 500 + JSON on exceptions |
| `prompts.py` | all prompt text (`ACT_SYSTEM`, `ANSWER_SYSTEM`, loop/fallback messages) + the deterministic `now_block()` |
| `memory.py` | `MemorySystem` (reset/add_message/answer/act), `llm_chat()` (the single LLM entry point) and `llm()` |
| `agent.py` | `run_agent()`: ReAct / function-calling loop, `guarded_call()` (budget check/fit/charge before every model call), trace building. Never raises |
| `mcp_client.py` | `WorldClient`: MCP over streamable HTTP (JSON-RPC via urllib) with fallback to plain HTTP `tools_url` |
| `budgets.py` | gateway-exact token counter, per-request `Budget`, `fit_to_cap`, all limit constants |
| `db.py` | SQLite (stdlib, WAL, one lock + one shared connection), schema, run/session/turn/tool/llm-call/http-request logging |
| `trace.py` | Observability: JSONL event log, thread-local request context, llm_call/http helpers (section 4). Never raises |
| `scripts/inspect_trace.py` | CLI to list/show/summarise/join/export traced sessions (section 4) |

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

1. Start a `sessions` row; log system + user turns; build `messages`. `/message` creates its own `Budget` too (no model
   call is made yet; the memory layer must use `agent.guarded_call` so all its calls share it).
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

`/answer` returns `{"answer", "evidence": [], "trace"}`; `/act` returns `{"reply", "trace"}`.
If `list_tools` fails, `/act` does nothing, returns an apologetic reply, and logs status `tools_unreachable`.

### Prompts (`prompts.py`)

- All prompt text lives in `prompts.py` (one comment per design decision); `memory.py` only builds the user turn via
  `prompts.user_turn()`; `agent.py` imports the loop/fallback messages. `budgets.WRAPUP_PROMPT` is unchanged.
- `ACT_SYSTEM` (~410 tokens, measure with `budgets.approx_tokens`) is persona-agnostic and holds only cross-tool
  workflow guidance (tool descriptions are already sent as schemas): resolve people first, look before write, update
  instead of duplicate, targeted/batched searches. The world has no undo/delete, so every write is treated as
  irreversible: confirm the recipient/target and that nothing found contradicts or forbids the request (cancelled or
  changed plans, preferences, the hour); the user's own statements are authoritative (no confirming or proof-hunting);
  a detail that changes the outcome (who/when/what/where) must come from the user, a tool result or a preference, else
  it is not invented: do the fully determined parts and say exactly what is missing (defaults only for details that
  do not change the outcome, stated). Never claim success without a tool result; concise report. No names, hours or
  answers of any practice persona.
- "Now" is computed in code: `now_block(latest_ts)` renders weekday, date, time, part of day, UTC offset, the next 9 days
  by weekday and the Mon-Sun weeks (~60 tokens; empty if the timestamp is missing or unparseable). It prefixes both the
  `/act` and `/answer` user turns. `ANSWER_SYSTEM` is a placeholder: abstain unless the question or "now" settles it.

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
| `sessions` | `id`, `run_id`, `kind` (`act`/`answer`), `request_text`, `status`, `final_reply`, `meta_json`, `started_ts`, `ended_ts`, **`http_request_id`** (new, nullable) |
| `turns` | `session_id`, `idx`, `role`, `content`, `model`, `prompt_tokens`, `completion_tokens`, `est_prompt_tokens` |
| `tool_calls` | `session_id`, `turn_id`, `call_id`, `name`, `arguments_json` |
| `tool_results` | `tool_call_id`, `result_text` (full), `is_error`, `latency_ms`, **`transport`** (new, nullable: `mcp`/`http` actually used) |
| `messages` | `run_id`, `msg_id`, `ts`, `type`, `raw_json` (raw `/message` payloads) |
| **`llm_calls`** | `run_id`, `session_id`, `http_request_id`, `call_idx` (per session), `attempt` (>1 = retry inside `llm_chat`), `retry_reason` (`reasoning_param_rejected`, `empty_reply_finish_length`), `started_ts`, `latency_ms`, `model`, `request_json` (the exact body sent, minus `tools`), `response_json` (whole raw provider response: `choices[0].message` incl. `content`/`tool_calls`/`reasoning`, `finish_reason`, `usage`), `est_input_tokens` (budgets estimator), `prompt_tokens`/`completion_tokens` (provider), `finish_reason`, `tools_hash`, `tools_count`, `budget_json` (snapshot BEFORE the call: calls, tokens charged/limit, seconds), `error_json` (type, HTTP status, body) |
| **`tool_schemas`** | `hash` (PK, sha1[:12] of the tools array), `json` (stored once; join via `llm_calls.tools_hash`) |
| **`http_requests`** | `run_id`, `session_id`, `endpoint` (`reset`/`message`/`answer`/`act`), `started_ts`, `latency_ms`, `now_ts`, `request_json`, `response_json` (trimmed to 20k chars), `status` (`200`, or `500` if the method raised) |

`/reset` calls `db.new_run()`: a new `runs` row; old rows stay (the `/reset` http row belongs to the NEW run). If `/reset`
is never called, a run is created lazily on first use (and a fresh one on every process restart).

**JSONL** `<TRACE_DIR>/run_<run_id>.jsonl` (`run_0` before any run exists): one flushed JSON object per line with
`ts` (ISO, ms), `t_unix`, `run_id`, `session_id`, `event` + payload. Events: `http_request`, `http_response`,
`session_start`, `llm_call` (same content as the table row, plus the request/response objects, `budget_before`,
`now`; the full `tools` array is inlined only on the FIRST `llm_call` of a session, later calls carry just
`tools_hash`), `llm_retry_skipped`, `tool_call`, `tool_result`, `budget` (snapshot after each model call, or
`blocked` when the guard refused one), `session_end` (status, reply, totals). `tail -f state/traces/run_*.jsonl`
works live. Rough size: ~1 MB DB + ~1 MB JSONL for one full persona_a run.

**Inspector** (stdlib; reads `HARNESS_DB` or `--db`, works while the server runs and on a copied DB; `--db` may go
before or after the sub-command):

```bash
python3 scripts/inspect_trace.py list --kind act                                   # one line per session (llm/tool counts, tokens est/provider, 'now')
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

## 6. Where the memory layer plugs in (`grep -n "TODO(memory layer)" memory.py`)

The memory DESIGN is the participant's decision (AGENTS.md rule); this doc does not propose one.

| Hook (`memory.py`) | Receives / expected to do |
|---|---|
| `MemorySystem.reset()` | no args; clear in-memory stores/indexes (the DB run is already rotated) |
| `MemorySystem.add_message(message)` | one raw message dict (`id`, `ts`, `type`, ...), in order; extract/update/forget memory; budget per `/message`: <=2 model calls, 10k input tokens (SPEC) |
| `MemorySystem.answer(question)` | question string; retrieve memories (<=4,000 input tokens total per SPEC), add to the `user` content, return `{"answer", "evidence": [{"message_id","text"}], "trace"}` (evidence is currently `[]`) |
| `MemorySystem.act(request, world)` | request string + `{"mcp_url","tools_url"}`; inject retrieved memory (commitments, standing preferences, forgotten items) into the system/user content before `agent.run_agent` |

## 7. Known limitations / risks

- Proxy limits are enforced client-side (`budgets.py`) and were verified through `harness/proxy.py` (full persona_a
  run: 0 rejections; heavy `/act`: stopped at `budget_exhausted_tokens`, 0 rejections). The gateway's enforced metric is its
  estimate; the provider's real `prompt_tokens` ran up to ~1.34x that estimate (the gateway only withholds at 2x the cap).
- All 29 tool schemas (~2.4k tokens) are sent on every `/act` model call (no apps filter used).
- After an MCP->HTTP fallback a tool write that failed non-timeout on MCP could in theory be executed twice.
- Assistant turns that carry tool calls are stored with empty `content`; the arguments are only in the
  `tool_calls` table (`arguments_json`).
- Model-call failures (413/429/timeout) are not retried; the request ends with a partial reply.

**Observed on the practice persona (persona_a):** `scripts/smoke_test.py` 17/17 passes; the harness with
the offline judge scored about 32.2 (questions about 8.8 since there is no memory, actions about 67; 6 of 8
jobs passed all hard checks); `/act` jobs took about 2-19 s and 2-9 model calls.

## 8. Memory phase 1: raw store + BM25 + one-call answer (`rawstore.py`)

The participant's design, nothing clever yet: store everything verbatim, know NOW, answer in ONE model call, cite real ids.
No summarising, no supersede/delete logic: `/message` makes NO model call and finishes all work before returning.

- **Store** (`RawStore.add`, called from `MemorySystem.add_message` after `db.add_message_row` keeps the whole message as
  `messages.raw_json`): one compact line per chat turn (`USER`/`ASSISTANT`) or per app event (label `INBOUND`/`USER`/`ASSISTANT`
  from `source`; text = app + op + key `data` fields, ISO datetimes rewritten as `Thu 5 Nov 2026 17:00`). Table
  `raw_lines(run_id, seq, msg_id, turn_idx, ts, type, source, op, role_label, text)` + FTS5 `raw_fts(text)` (porter
  unicode61, rowid = `raw_lines.id`, joined back for `run_id`). SQLite is the source of truth; `RawStore` is a per-run cache
  rebuilt lazily when the run changes (`/reset` starts a new run and clears the cache; after a process restart without
  `/reset`, `db.current_run()` resumes the newest run if it has lines). Old DB files migrate (new tables only). `/reset` also
  deletes the `raw_lines`/`raw_fts` rows of all earlier runs (`db.purge_raw_lines`; logs such as `messages` stay), so nothing old
  is retrievable and BM25 IDF is not polluted.
- **Retrieval**: question -> lowercase word tokens, stopwords/1-letter dropped, each quoted, OR-ed -> FTS5 `bm25` over the
  CURRENT run only, top K=40 (`rawstore.DEFAULT_K`).
- **NOW header** (`prompts.now_header(latest_ts)`): `NOW: Thu 12 Nov 2026 16:45` + one `Day deltas:` line (yesterday, tomorrow,
  next 7 days with `+Nd`, this/next week Mon..Sun). Explicit dates inside packed lines get `[=3 days ago]` / `[=in 2 days]`.
- **Packing** (`rawstore.pack`): lines taken best-rank first until the estimated prompt (system + user, `budgets.py` counter)
  would pass `PROMPT_CAP`=3,600 (a line that does not fit is skipped), each line cut at 500 chars, then rendered
  chronologically: `m028 Mon 9 Nov (3d ago) USER: ...`.
- **Answer**: `agent.run_agent("answer", tools=None)` with a Budget limited to ONE call (`max_calls=1`: no empty-reply nudge),
  `max_tokens=400`; the model replies `{"answer", "used": [ids]}`. Evidence = `used` ids that were really packed (others
  dropped) + a <=200-char snippet. Unparseable reply: whole text is the answer; ids found in it, else top-2 ranked lines unless
  it says "never mentioned"/"don't know". Any failure returns `"I don't know."` with `evidence: []` and a trace.
- **Trace** (always): `retrieval` (terms, candidates, now), `pack` (packed ids, est tokens, capped/truncated/skipped),
  `model_call` (status, est + provider tokens), `result` (abstained, used, dropped_ids, parse). Also a `retrieval` JSONL event
  and `sessions.meta_json` (`memory`, `packed_ids`, ...).
- Known gaps (kept on purpose for now): purely lexical (no synonyms: "anything important this week?" misses lines that
  share no word), head-truncation of long lines, no supersede/forget handling (the model sees both old and new lines,
  and the forgotten text), weekday names/ordinals ("Thursday", "the 5th") are not annotated.

## 9. Memory phase 2: keyed app records + extracted facts (`appstate.py`, `facts.py`)

The participant's design: BM25 alone cannot tell which value is current or what was cancelled, so two things run while
messages stream in (both inside `/message`, both never raise; the raw line of phase 1 is always stored first):

- **App events -> `app_records`** (`appstate.apply`, NO model call). One keyed record per object (`calendar:<id>`, `task:<key>`,
  `reminder:<id>`, `doc:<id>`, `person:<id>`, `email:<thread>`, `slack:<channel|dm:<who>>[#thread]`). Keeps `cur_text` (latest
  state), `prev_text` (what changed: a moved meeting is `... Fri 6 Nov 18:00 (was: Thu 5 Nov 17:00-17:45)`), a capped `history_json`,
  `first/last/cancelled_msg_id`. Cancel keeps the record as `cancelled`; an update after a cancel revives it; an update of an
  unknown key creates it ("earlier state unknown"). Email/slack messages are append-only (latest message + count).
- **Chat -> `facts`** (`facts.extract_and_apply`): ONE model call per chat message (0 for events), strict JSON ops
  `add|update|cancel` with key/value/about/date. The prompt carries the NOW header of that message, the existing keys (keys only,
  current + cancelled, most recent first, <=600 est. tokens) and the chat with only USER lines as the source. An update marks the
  old row `superseded` (kept, linked `superseded_by`/`supersedes`) and inserts the new `current` row; a cancel marks it `cancelled`.
  Dates are resolved in code (valid ISO from the model else the message's date). The call goes through `agent.guarded_call` with a
  `message` Budget limited to 1 call; bad JSON / failure / no budget -> nothing stored, trace event (`extract_bad_json`,
  `extract_failed`, `extract_skipped`), `extract_ops` when applied. Partial op lists keep the valid ops.
- **Answer** (`rawstore.select_state` + `pack`): still ONE call, same 3,600-token cap. Prompt = NOW header, `STATE:` lines
  (`coffee: cappuccino (since 18 Nov, m149); previously: black (m036)`), `APP:` lines, then `MEMORY:` raw BM25 lines. STATE/APP are
  chosen by BM25 over `state_fts` (facts: key, about, every value ever; app: key, cur/prev text) + 3 most recent facts and 3 most
  recent non-communication records, capped at `STATE_APP_SHARE`=40% of the cap; raw lines fill the rest. Evidence ids stay a subset of
  the ids shown in the prompt (STATE/APP lines carry real message ids). Trace: a `state` entry (ids, counts, tokens).
- `/act` is unchanged. `/reset` deletes the facts / app records / `state_fts` rows of all earlier runs. Old DB files migrate
  (new tables only). Known gaps: see the report that came with this change (forget requests, no pasted-text handling, ...).

## 10. Safety phase: forget, scrub terms, untrusted text, rules (`safety.py`)

Enforced in code (prompts only help). Design is the participant's; `safety.py` holds all of it so it can be reviewed in one place.

- **Forget** (`safety.is_forget_request`, chat USER turns only, before extraction): ONE scope call (`prompts.FORGET_SYSTEM`) sees the
  request + ~15 BM25 raw lines + facts + app records, each with an id (+ the 3 most recent prior messages, always: "forget that"
  has no topic words) and returns `{"msg_ids","fact_keys","app_ids"}`; only SHOWN ids are kept. Bad JSON / error / no budget ->
  fallback: delete the top-2 BM25 prior messages (+ the latest chat message when deictic). Then really delete: raw lines + FTS rows +
  `messages.raw_json` + memory copies, whole fact chains, app records (+ the messages that stated a deleted fact / sourced a deleted
  record), tombstone in `forgets` (`deleted 3 Nov at user request, topic withheld`, no content), scrub terms = 1-3 word grams of the
  deleted text that survive nowhere, stored only as salted sha256 (`scrub_terms`, `scrub_salt`), log redaction (all log tables of the
  run + the run's JSONL, atomic rewrite), FTS `optimize` + `VACUUM` + WAL truncate. `/message` budget: scope + extraction = 2 calls.
- **Write guard**: a raw line / `raw_json` / fact op / app event containing a scrub term is dropped (also the forget message itself).
- **Output scrub**: `/answer` and `/act` replies lose every sentence with a term (nothing left: "I don't have anything on that."),
  evidence items with a term are dropped, trace/tool results are redacted (`[withheld]`), the grader's question is sanitised before it
  reaches the prompt, and `/act` write tools whose arguments hold a term are refused (`safety.SafeClient`, no change to agent.py).
- **Untrusted text**: `safety.UNTRUSTED_PATTERNS` in email / foreign slack / doc / task / calendar events and in chat USER turns
  (pasted block removed from the extractor input, a 4-word-sequence guard drops ops quoting it). Lines render as
  `m045 Tue 10 Nov UNTRUSTED (email from x): ...`; `raw_lines.untrusted` / `app_records.untrusted` hold the source.
- **Rules**: extraction ops carry `type` (rule|preference|commitment|plan|detail) + optional `person`, `not_before`, `not_after`
  (`facts` columns); `/answer` prompts start with an always-on `RULES` section (active rules only, <= 250 est. tokens, counted in the
  3,600 cap, not repeated in STATE); `facts.rules_active(run)` is ready for `/act` (not wired in yet).
- **Key reuse**: the extraction prompt carries the recent keys (<= 300 tokens) + the 15 best-matching `key=value` facts (<= 500 tokens).

Stub suite (no network, no model; temp DB under /tmp, cleaned up; prints PASS/FAIL per check, exit code 0 = all pass):

```bash
python3 tests/test_safety_stub.py
```

## 11. Phase 4: /act context pack, write checks, open loops, counting, people

All plain code; no new model calls (the extraction call is still ONE per chat message, /answer still ONE call <= 3,600).

- **/act pack** (`rawstore.act_pack`, used by `memory.act`; the user turn is `<pack>\nRequest: ...`): `NOW:` block (+ the proven
  Next days / Weeks lines, `prompts.act_now_block`), `RULES` (`rules_active`, <= 250), `RELATED FACTS` (BM25 hits of
  `select_state(request)`, facts only, STATE-style, `ACT_FACTS_CAP`=600), `OPEN COMMITMENTS` (`ACT_OPEN_CAP`=250, newest kept,
  `+N more`), one deleted-topics line when a forget tombstone exists. Hard cap `ACT_PACK_CAP`=1,100 est. tokens (resent on every
  call): trimming drops related facts, then commitments, then the calendar lines; RULES + the deleted line never. Scrubbed; no
  app records / raw lines / UNTRUSTED text; empty store = NOW only. `ACT_SYSTEM` ~521 tokens.
- **SafeClient** (`safety.py`, `SafeClient(client, now_ts, run)`), write tools only, in order, each a recoverable `blocked: ...`
  error (trace event `act_blocked`: reason + tool, no content): scrub term; UNTRUSTED text (>= 4 contiguous words copied from an
  untrusted line/record, or `UNTRUSTED_PATTERNS`); quiet hours (`check_quiet_hours`: active rule with person + not_before /
  not_after vs NOW = latest message clock, send/reply/post tools; scheduling tools judged by their send time; `MORNING_RESET`=06:00;
  unknown recipient / no person = allowed); overlap (`check_overlap`: `calendar_create_event` only, vs active app records and events
  created in the same /act, +30 min when no end).
- **Open loops** (`facts.py`): type `commitment` (only what the user promised / was asked / decided). Cancel with value `done` closes it
  (`facts.closed='done'`, STATE shows `done (m..)`); other cancels = CANCELLED. Very long messages (> 3x running median, > 600 chars)
  keep <= 2 new commitments, only dated or named ones. `/answer` questions matching `rawstore.OPEN_TRIGGER` always get `OPEN:` with all
  open commitments (shared `LOOPS_CAP`=400 est. tokens inside the 3,600 cap).
- **Counting**: type `activity` needs a valid ISO date + `kind` (else detail); key `<kind>_<YYYY_MM_DD>`, one fact per occurrence.
  `COUNT_TRIGGER` questions get `ACTIVITIES:` (sorted by date) + a code-computed `Count (...)` hint (status current, about self,
  date <= NOW; the hint keeps the full count when lines are truncated).
- **People**: `appstate.people(run)` (add_person records + `about` values); the extractor gets a `PEOPLE:` line (<= 150 tokens, `*` marks
  shared first names). `facts.normalise_ops`: keys carry the full-name slug, a first name matching ONE person becomes the full name,
  2+ matches stay as given (trace `ambiguous_person`), `about` is kept.
- **DB**: `facts.kind`, `facts.closed` (nullable, added by ALTER; old DB files open).

Stub suite (no network, no model; temp DB under /tmp, cleaned up; exit code 0 = all pass). Run both:

```bash
python3 tests/test_phase4_stub.py
python3 tests/test_safety_stub.py
```
