# MEMORY.md

Design of the memory and agent behind the five endpoints. Everything below describes what the code does
(`memory.py`, `rawstore.py`, `appstate.py`, `facts.py`, `safety.py`, `agent.py`, `budgets.py`, `db.py`). The only
runtime dependencies are the Python standard library and SQLite FTS5 (no embeddings, no model download, runs offline).

```mermaid
flowchart LR
  H["Harness or grader"] --> S["server.py endpoints"]
  S --> M["MemorySystem in memory.py"]
  M --> R["RawStore - raw lines and FTS5 BM25"]
  M --> A["appstate - keyed app records"]
  M --> F["facts - extracted fact chains"]
  M --> SF["safety - forget, scrub, guards"]
  R --> DB["SQLite harness.db"]
  A --> DB
  F --> DB
  SF --> DB
  M --> AG["agent.py and budgets.py"]
  F --> AG
  SF --> AG
  AG --> LLM["LLM gateway - deepseek-v4.1-flash"]
  AG --> W["Mock world tools via MCP"]
```

Notice: every model call, from extraction to the tool loop, goes through `agent.guarded_call` and `budgets.py`; nothing else talks to the gateway.

## 1. What I store, and what I throw away

| Kept | Where | Provenance |
|---|---|---|
| Every message verbatim (chat turns and app events) | `messages.raw_json`; one searchable line per chat turn / app event in `raw_lines` | label `USER`, `ASSISTANT` or `INBOUND` on each line |
| Facts the user stated in chat: plan, preference, rule, commitment, activity, detail | `facts` | `msg_id` of the message that said it |
| Latest state and previous state of each app object (event, task, reminder, doc, person, email thread, slack channel) | `app_records` (no model call) | first / last / cancelled message ids |
| From inbound slack, email and docs only: an ask of the user, a promise to the user, a change to an existing key | `facts` with `kind` = `asked` / `owed`, `person` = sender | sender and message id |

Thrown away or never stored:

- Not extracted into facts: assistant turns (context only), other people's words, anything pasted, forwarded or quoted, chit-chat. `EXTRACT_SYSTEM` says "never infer or guess".
- Inbound items never create a rule or preference and never change one (`facts._inbound_ops`). A new key from an inbound item must be a commitment.
- A very long chat message keeps at most 2 new commitments, only dated or named ones (`facts.normalise_ops`).
- Text aimed at an assistant (`safety.UNTRUSTED_PATTERNS`, a regex list) is cut out. It stays only as a separate raw line labelled `UNTRUSTED (<source>)`, is never extracted, and is not shown to `/act`.
- Forgotten material (section 5). At `/reset`, all rows of earlier runs.
- Raw text is never summarised or consolidated, so nothing can drift from what was said.

| Kind | How it is kept apart |
|---|---|
| SAID by the user | Only `USER` turns reach the extractor. Code checks: a rule must share a word with the user's text (else demoted to `detail`); an op that quotes a removed pasted block (4-word sequence) is dropped. For ordinary facts "only what the user said" rests on the prompt, not on code. |
| INFERRED | No model-inferred fact is written. Code derives only: app records, the people directory, the user's own ids (from DMs and emails, for "tasks assigned to you"), and ISO dates. |
| PASTED / forwarded / from others | Label `INBOUND` or `UNTRUSTED`; inbound facts carry the sender in `person`. A chat paste is split: the user's own words stay `USER`, the block becomes an `UNTRUSTED` line. |

## 2. How it is stored

| Table | Key columns | Why |
|---|---|---|
| `raw_lines` + FTS5 `raw_fts` | `run_id, seq, msg_id, turn_idx, ts, type, source, op, role_label, text, untrusted`; tokenizer `porter unicode61` | verbatim lines, BM25 recall, a provenance label per line |
| `messages` | `run_id, msg_id, ts, type, raw_json` | the message exactly as received; rebuild source and delete target |
| `facts` | `key, value, about, fact_date, msg_id, status` (current / superseded / cancelled), `supersedes, superseded_by, cancelled_msg_id, seq`, `type` (rule / preference / commitment / plan / activity / detail), `person, not_before, not_after, kind, closed` | one row per version; the chain of a key is its history |
| `app_records` | `key` (`calendar:id`, `task:KEY`, `reminder:id`, `doc:id`, `person:id`, `email:thread`, `slack:channel`), `kind, status` (active / cancelled / done), `cur_text, prev_text, data_json, history_json` (<= 6 states), `first/last/cancelled_msg_id, untrusted` | latest state plus "was:" without a model call |
| `state_fts` | `text, run_id, kind`; rowid = 2 x fact id (chain, indexed under its head with every value ever) or 2 x record id + 1 | BM25 over STATE / APP, so an old value still finds its chain |
| `forgets` | `run_id, msg_id, forget_date` | tombstone, no content |
| `scrub_terms`, `scrub_salt` | `run_id, h` / `salt` | salted sha256 of forgotten grams, never plaintext |

Log tables for debugging only (`runs, sessions, turns, tool_calls, tool_results, llm_calls, http_requests, tool_schemas`) plus a JSONL trace per run; both are redacted on a forget.

Why this shape: one SQLite file is the source of truth (`RawStore` is a cache rebuilt from it after a restart or `/reset`), so delete is one place. Versions are rows, never overwrites, so "what was it before" is answerable and a delete can drop a whole chain by key. Retrieval is lexical on purpose: no model call per question, deterministic, and deleting rows deletes the index entries. Every table is keyed by `run_id`; `/reset` starts a new run and purges the retrievable rows of earlier runs.

## 3. What happens at recall time

`/answer` is one model call over a prompt built in code. The question is used as typed; the answer, evidence and trace are scrubbed afterwards.

```mermaid
flowchart TD
  Q["Question"] --> RET["BM25 top 40 raw lines"]
  Q --> ST["STATE and APP candidates from state_fts"]
  RET --> PK["pack - estimate system plus user after every added item"]
  ST --> PK
  RU["RULES always on"] --> PK
  LP["OPEN and ACTIVITIES if trigger words"] --> PK
  PK --> CALL["ONE model call - retry only if two prompts fit the budget"]
  CALL --> PARSE["Parse JSON answer and used ids"]
  PARSE --> EV["Keep ids really shown - else top 2 lines"]
  EV --> SCR["Output scrub - sentences with scrub terms dropped"]
  SCR --> OUT["answer plus evidence"]
```

Notice: the cap is enforced while packing, before the call, with the gateway's own token estimator; the evidence is checked after the call against what was shown.

| Order | Section | Reserve / cap (estimated tokens) |
|---|---|---|
| 1 | `ANSWER_SYSTEM` | about 570 |
| 2 | NOW header: timestamp of the latest message, plus precomputed yesterday / tomorrow / next 7 days (+Nd) / this and next week | small, always |
| 3 | RULES: active rules only, newest win | <= 250 |
| 4 | OPEN (commitments still open, `[you owe]` / `[asked by X]` / `[owed to you by X]`) and ACTIVITIES (dated occurrences + a code-computed `Count` hint), only when the question has trigger words | shared <= 400 |
| 5 | STATE (latest value + `previously:`; `deleted ... topic withheld` lines first, only when the question contains a scrub term) and APP (latest + `was:`, CANCELLED / DONE) | STATE + APP <= 40% of 3,600 |
| 6 | MEMORY: raw lines, best BM25 rank first, rendered oldest to newest as `m028 Mon 9 Nov (3d ago) USER: ...`; explicit dates get `[=in 2 days]` | whatever room is left; a line is cut at 500 chars |
| 7 | Question (cut at 1,000 chars) | |

- **Retrieval:** question words (stopwords dropped, <= 24) quoted and OR-ed into FTS5 `bm25`, current run only. STATE / APP: BM25 over `state_fts` (top 60), plus plan facts and active calendar records of the next 21 days for forward-looking questions, plus the 3 most recent facts and 3 most recent non-communication records.
- **3,600 cap** (`rawstore.PROMPT_CAP`; the organiser's limit is 4,000): `rawstore.pack` re-estimates system + user after each candidate and skips what does not fit. RULES, OPEN / ACTIVITIES and tombstones are reserved first. The request `Budget` (`budgets.py`) is the second guard: 97% of 4,000 total, 7,680 per call.
- **Abstention:** the prompt tells the model to say "never mentioned" when no line supports an answer and to flag false presuppositions. In code, any failure (retrieval error, unusable model reply) returns `I don't know.` with empty evidence.
- **Evidence:** the model returns `used` ids; only ids that were actually in the prompt (raw, STATE, APP, RULES, OPEN lines) are kept; others are recorded as `dropped_ids`. A non-abstaining answer with no ids takes the top 2 packed lines. Evidence text is the raw-line snippet (<= 200 chars, with the `UNTRUSTED` label) or the STATE / APP line. Evidence containing a scrub term is dropped.

## 4. How a fact changes

One extraction call per chat message returns strict JSON ops `add | update | cancel` with `key, value, about, date, type` (+ `person, not_before, not_after, kind`). It sees the NOW header, the existing keys (<= 300 tokens, newest first), a `Similar existing facts` block (BM25 over `state_fts`, <= 15 `key=value`, <= 500 tokens) and a `PEOPLE` line (<= 150 tokens), so it reuses keys.

| Event | What `facts.apply_op` does |
|---|---|
| update on a current key | old row -> `superseded` (kept, linked both ways), new `current` row; same value = no-op |
| add on an existing key | treated as an update |
| cancel | row -> `cancelled` + `cancelled_msg_id`; unknown key still records a cancelled row |
| commitment cancelled with value `done` (also `completed`, `finished`, `booked`, `sent`, `paid`, `bought`) | `closed = 'done'`; rendered `done`, left out of OPEN |
| update after cancel | new current row ("revived"); the cancelled row stays |
| update that omits `type`, `kind` or the time window | inherits them (a rule stays a rule); `person` is inherited only by rules |

- **No drift:** values are the user's own short phrases (<= 300 chars); the model never rewrites an existing value (at most a resolved date is appended, see below). Old rows stay, so the answer shows the latest value with `previously:` and message ids; the raw line is still retrievable.
- **People:** `about` is always kept; the key carries the full-name slug. A first name matching exactly one known person becomes the full name; two or more matches stay as given (trace `ambiguous_person`).
- **Dates:** the model copies an ISO date from the NOW header, otherwise the message's own date; a plan with no stated day gets none; an activity needs a valid date and a kind (key `<kind>_<YYYY_MM_DD>`), else it is a `detail`. For `/act`, days in the request are resolved in code (`rawstore.request_dates`).
- **Relative words in a value:** `EXTRACT_SYSTEM` forbids them; as a code fallback `facts.absolutize` appends the date worked out from the message's own timestamp (`from next week [from Mon 9 Nov]`; recurring weekdays, rules and preferences are left alone). The user's words stay; the date is added.
- **Stale open items:** `facts.open_commitments` also hides a commitment when a later current fact says done / booked / sent / paid and shares 2 or more content words with its key.

## 5. What a delete removes

```mermaid
flowchart TD
  M["Chat message"] --> D{"Forget request in a USER turn"}
  D -->|"no"| X["Write guard then store then extract"]
  D -->|"yes"| SC["ONE scope call over shown candidate ids"]
  SC -->|"ok"| DEL["Delete chosen items and one cascade level"]
  SC -->|"failed, explicit request"| FB["Fallback - delete top 2 BM25 messages"]
  SC -->|"failed, weak cue"| NO["Delete nothing"]
  FB --> DEL
  DEL --> TS["Tombstone, scrub terms, log redaction, VACUUM"]
  TS --> X
```

Notice: the delete happens before the forget message itself is stored or extracted, and the new scrub terms already apply to it.

Detection is regex in code, on chat `USER` turns only (`safety.forget_strength`: request forms are "strong"; "and delete ..." or an imperative about an app object is "weak"). A message with several forget sentences is split into separate requests (`safety.forget_requests`); candidates are found per request. The ONE scope call (`FORGET_SYSTEM`, answer `{"requests": [...]}`) sees the requests, ~15 BM25 raw lines per request, the 3 latest messages, facts and app records (plus recent pasted blocks, long chat lines and app records when a request says "that email / paste / file"), each with an id; it may return only shown ids and the union is deleted.

| Removed | How |
|---|---|
| Raw lines (all turns of the message, so the assistant reply too), their FTS rows, `messages.raw_json`, the in-memory copy | `db.delete_messages`, `RawStore.drop_messages` |
| The whole fact chain (every status) of each chosen key, and of any fact built from a chosen message; their `state_fts` rows | `db.delete_fact_keys` |
| Chosen app records, and records with any source among the deleted messages (slack / email thread records only when all their sources are deleted) | `db.delete_app_keys` |
| Cascade, one level: the messages that stated a deleted fact or sourced a deleted record, and facts stated or cancelled by any message deleted that way | `safety.delete_everything` |
| Logs: every text cell of the run's log tables and the JSONL trace, rewritten with `[withheld]` | `safety.redact_logs` |
| Storage: FTS `optimize`, `VACUUM`, WAL truncate (`PRAGMA secure_delete=ON`) | `db.scrub_storage` |

Kept: a tombstone row (`forgets`: message id and date) and salted sha256 hashes of 1-3 word grams of the deleted text that appear in nothing that survives. A single word becomes a term only if it is capitalised or has a digit; a gram made only of common, weekday, month, day-part or clock-time words never does. Terms are used four ways: write guard (new raw lines, ops, app events with a term are dropped), output scrub (`/answer` and `/act` replies lose every sentence with a term; nothing left -> "I don't have anything on that."), `[withheld]` in prompts, traces and tool results, and refusal of `/act` writes. A question that contains a scrub term and gets an abstention returns the fixed "You asked me to delete that on <date>" sentence. The user's own question or request is not redacted before it reaches the prompt (their words stay readable); the term is still blocked from answers, evidence, stores, logs and tool arguments.

**Fallback and trade-off:** if the scope call fails (bad JSON, error, no budget, only unseen ids) on an explicit request, the top 2 BM25 prior messages (plus the latest chat message when the request has no topic words) are deleted: over-deleting beats leaking. A weak cue with a failed scope call deletes nothing. If the scope call succeeds but picks nothing, nothing is deleted and no tombstone is written.

## 6. The agent

```mermaid
flowchart TD
  REQ["POST act"] --> LT["list_tools - 29 schemas"]
  LT --> PACK["Context pack up to 1800 tokens"]
  PACK --> LOOP["ReAct loop - 12 calls, 60000 tokens, 80 s"]
  LOOP --> LLM["Model call"]
  LLM --> TC{"Tool call"}
  TC -->|"read"| WORLD["Mock world"]
  TC -->|"write"| SG["SafeClient guards in order"]
  SG -->|"pass"| WORLD
  SG -->|"blocked"| LOOP
  WORLD --> SAN["Sanitise result - instructions removed"]
  SAN --> LOOP
  LOOP -->|"final reply"| CHK{"Claims a write that never ran"}
  CHK -->|"yes and 3 or more calls left"| LOOP
  CHK -->|"no"| CL["Drop payload sentences then scrub_answer"]
  NU["Decide-now nudge at 60 percent"] --> LOOP
```

Notice: a blocked write comes back to the model as a recoverable error that says how to fix it; the model is never trusted to be the only guard.

**Context pack** (`rawstore.act_pack`, <= 1,800 est. tokens, resent on every call): NOW + calendar lines; RULES; ON THOSE DAYS (plans, activities, active calendar records within a day of the days named in the request, plus routine facts with a clock time or weekday); RELATED FACTS (BM25 over STATE / APP texts); OPEN COMMITMENTS (<= 250); PEOPLE (names in the request, with handles); RELATED HISTORY (top 6 trusted raw lines); one line if anything was deleted. Trimming order: history, facts, people, commitments, dated lines, NOW calendar; RULES and the deleted line are never dropped. No `UNTRUSTED` text enters it.

**Loop** (`agent.run_agent`, `ACT_SYSTEM` about 600 tokens): tools are discovered per `/act` (all 29, ~2.4k tokens, resent each call); a tool-enabled call is only made if a no-tools wrap-up (2,500 reserve) still fits; after 60% of calls or tokens with no write done, one "Decide now ... call the write tool now" message is added; at exhaustion the reply says honestly what was done. Writes are recognised by a word in the tool name (`agent.WRITE_WORDS`). If the final reply claims a write (`memory.claims_write`: sent, scheduled, created, "Done" ...; negated claims ignored) but no write tool succeeded, `act` runs the loop once more on the same budget with a note, only when 3 or more calls are left and the request is not a draft request.

**SafeClient guards**, write tools only, in this order (trace event `act_blocked`, reason + tool, no content):

| Reason | Blocks a write when |
|---|---|
| `draft_only` | the request says draft / don't send (not "send the draft"); reminders are exempt |
| `move_not_create` | the request says move / reschedule / shift / postpone and the call creates a calendar event |
| `scrub_term` | an argument contains a scrub term |
| `untrusted` | an argument has text aimed at an assistant, or copies >= 4 contiguous words of an `UNTRUSTED` line or record |
| `untrusted_payload` | an argument repeats an id, amount, phone number, address or 4-word sequence of an instruction removed from a tool result or stored item, or the recipient appears only there |
| `quiet_hours` | an active rule with a person and `not_before` / `not_after` covers the recipient and NOW (latest message clock, not wall clock); the error names the next 09:00 `send_at` |
| `overlap` | `calendar_create_event` overlaps an active calendar record (cancelled and declined ignored) or an event created earlier in the same `/act` |

| Risk | What stops it |
|---|---|
| Cancelled | Pack and STATE show `CANCELLED (m..)` and `was:`; the dated section lists only current plans and active calendar records; the overlap check ignores cancelled events. Prompt-level only: skipping a cancelled plan is not enforced in code. |
| Deleted | Rows are gone; pack has the "deleted topics" line; scrub terms block writes and scrub the reply. |
| Unconfirmed | `ACT_SYSTEM`: a detail that changes the outcome must come from the request, the context block or a tool result, else do the rest and say what is missing. Inbound asks are stored only as `asked by X` commitments, never as rules. Prompt-level. |
| Untrusted | Tool results are sanitised (instruction replaced by a marker, JSON stays valid); guards above; the reply drops sentences carrying the removed payload. |

## 7. Cost

Measured on the dev persona (43 messages, 20 questions, 8 jobs), run `runs/memory_v3_parity` (read from its SQLite log, tables `llm_calls` / `http_requests`; token figures are the gateway-style estimate unless marked provider). This run predates fix round 3 (section 9): the `/act` retry, longer `ACT_SYSTEM` and multi-request forget scope are not in these numbers.

| Request | Model calls | Input tokens per call (est.) | Wall time |
|---|---|---|---|
| `/message` chat (23) | 1 (extraction) | avg 1,019, max 1,190 | avg 0.81 s, max 1.41 s |
| `/message` inbound slack / email (17) | 1 (extraction) | avg 1,008, max 1,176 | avg 0.70 s |
| `/message` other app event (2) | 0 | - | ~0 s |
| `/message` with a forget request (1) | 2 (scope 559 + extraction 997) | max 997 | 2.42 s |
| `/answer` (21 in the log, 20 graded) | 1 (21 of 21; 0 retries) | avg 1,154, min 558, max 1,695; provider avg 1,324, max 1,958 | avg 0.96 s, max 1.9 s |
| `/act` (8) | avg 2.6 (2 to 3) | per call max 5,232; per job avg 10,643, max 13,374 of 60,000; provider per job avg 11,975, max 15,960 | avg 3.4 s, max 4.9 s |

- Whole stream: 42 `/message` calls, 42,118 est. tokens, 33.2 s for 43 messages (`summary.json`, `ingest_seconds`); 0 requests rejected by the proxy; $0.0191 for the whole run.
- No `/answer` hit the cap (0 of 20 packed prompts were `capped`); `/act` pack was 577 to 910 tokens; the decide-now nudge and every SafeClient guard stayed silent in this run, so they are tested only by the stub suites.
- Real provider tokens ran 1.08 to 1.26 times the estimate on every kind of call; the gateway meters the estimate and withholds only above 2x the cap.
- How cost is kept down: no model call for app events (except inbound slack / email / docs, which get one extraction call); one extraction call per chat message with its prompt parts capped (`KEYS_TOKEN_CAP`, `SIMILAR_TOKEN_CAP`, `PEOPLE_TOKEN_CAP`); one call per answer; retrieval is BM25 only; a 14-minute cumulative cutoff on inbound extraction (`memory.INBOUND_CUTOFF_S`) protects the 20-minute ingest budget. A longer history than the dev persona was not run.

## 8. Tools I coded with

- Coded with T3 Code (Cursor harness) using claude-sonnet-5-5 as the parent agent, with sub-agents on claude-sonnet-5-5-high. No other coding assistant was used.
- Runtime model of the system: `deepseek/deepseek-v4.1-flash` via OpenRouter (`OPENAI_BASE_URL` / `OPENAI_API_KEY`) only.
- Local eval judge (development only, not part of the system): `z-ai/glm-5.3` via OpenRouter and Sarvam `deepseekv4.1-flash-1017`.
- The memory design (what to store, supersede and cancel rules, forget semantics, safety rules, answer packing and caps, guards) was specified by the author phase by phase; the assistants implemented it.
- Raw sessions are exported to `prompt_history/` by the author.

## 9. With another day

Status: the observations below come from the last eval run (`runs/memory_v3_parity`, dev persona only). Fix round 3 (`FIX3_CHANGES.md`) changed code after that run and is covered by stub tests only; no eval has been run since, so its effect is unmeasured.

Fix first, in this order:

1. **Relative phrases in a value.** Dev item a-q03: "shifting gym to evenings at 7 pm from next week" was stored as a rule dated 9 Nov; asked on 10 Nov, the model read "from next week" as still future. Round 3 appends the resolved date and tells the extractor not to store relative words; the regex covers only today / tomorrow / tonight / next week / in N days / weekday names.
2. **Stale commitments.** Dev item a-q19: after the user said the flight was booked, the extractor opened a new key (`flight_jaipur_...`) instead of closing `book_tickets_priya_engagement`, so the open item stayed. Near-duplicate keys have no merge step; only the key list and the similar-facts block push reuse. Round 3 adds a heuristic (a later "done" fact with 2 shared content words hides the commitment) that can hide one wrongly.
3. **`/act` regression.** Dev item a-act05: the agent refused to send a plain update because it found no verifiable content; average tool calls fell from 6.9 to 3.1 between the last two dev runs. The cause was not isolated. Round 3 rewrote `ACT_SYSTEM` and added the claimed-write retry; the refusal logic still lives in a prompt, not in code.
4. **Forget recall.** The scope call only sees lexical candidates, so a paraphrase with no shared word is missed (round 3 adds per-request search and paste candidates, not synonyms). A bare lowercase common word from a deleted line is not a scrub term, and neither is a gram made only of calendar or common words: collateral damage was traded for a gap. An empty scope result leaves no tombstone.
5. **Rules without a person never block** (`check_quiet_hours`); an unknown recipient never blocks; a clock-time fallback for rules was not built.
6. **Retrieval is lexical only.** No synonyms ("anything important this week?" misses lines that share no word); long raw lines are cut at the head, not around the match.
7. **Injection detection is a regex list** (`UNTRUSTED_PATTERNS`) plus the extractor prompt; a pasted block phrased outside the patterns would be read as the user's words. Guards can also over-block (`draft` or `move` in another sense; the claimed-write retry fires on any reply that opens with "Done").
8. **Not done** (`PARITY_CHANGES.md`): cancel-becomes-decline in code, keep-duration on a start-only update, "this month" in the NOW header, the read limit.
9. **Budgets.** The 8,000 cap is metered on an estimate that real tokens exceed by 1.1 to 1.3 times; our prompts stay far below it. Not measured or reduced: inbound extraction cost on a 175-message history (one call per inbound item), the 2.4k tokens of tool schemas per `/act` call (no `apps` filter), and the cost of the new `/act` retry. Only persona A was run.
