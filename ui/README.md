# Memory Inspector

A small web page for talking to the memory service and watching what it stores. You type (or play the sample
persona one message at a time); the page sends each message to the real `/message`, `/answer` or `/act`
endpoint and shows, next to the conversation, what the memory holds and what each call changed.

![screenshot](screenshot.png)

Nothing in the backend is changed or imported. The page's server is a proxy in front of the unmodified
`server.py` and reads the backend's SQLite file read-only.

## Quick start

```bash
python ui/launch.py            # then open http://127.0.0.1:8080
```

That one command starts, in this order:

1. `server.py` (the real backend) as its own process on a free port, with its SQLite file in `ui/.state/`
   so the repo's `state/` is left alone. It reads `.env` itself.
2. waits for `GET /health`.
3. `ui/ui_proxy.py`, which serves the page, forwards the five endpoints to the backend, and runs the kit's mock
   world inside itself for `/act`.

Ctrl-C stops both. Other ports: `python ui/launch.py --port 8123 --backend-port 8124`.

## What has to be there

| Needed | Details |
|---|---|
| Python 3.11+ | Standard library only; nothing to install. |
| A model gateway | `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `MODEL` in `.env` at the repo root (or in the environment). It must be reachable from where the backend runs, e.g. OpenRouter or your proxy. |
| The backend | `server.py`, its own process and port. `launch.py` starts it; or run it yourself and set `BACKEND_URL`. |
| The mock world (for "do") | Started inside the page's server by default, filled from `data/dev/persona_a/world`. Or point `WORLD_URL` at one you run (`python -m world.server --port 8800`, then `WORLD_URL=http://127.0.0.1:8800`). |
| The SQLite file | The page's server needs read access to the same file the backend writes (`HARNESS_DB`). |

Start order when you run the parts yourself: gateway reachable, then backend, then (optional) world, then the page:

```bash
HARNESS_DB=/tmp/demo/harness.db TRACE_DIR=/tmp/demo/traces PORT=8000 python server.py
BACKEND_URL=http://127.0.0.1:8000 HARNESS_DB=/tmp/demo/harness.db python ui/launch.py
```

With `BACKEND_URL` set, `launch.py` starts only the page and insists on `HARNESS_DB`, because it cannot know
which file that backend writes.

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `MODEL` | from `.env` | Model gateway, used by the backend only |
| `UI_PORT`, `UI_HOST` | `8080`, `127.0.0.1` | Where the page listens (`--port`, `--host`) |
| `BACKEND_PORT` | a free port | Port for the `server.py` that `launch.py` starts (`--backend-port`) |
| `BACKEND_URL` | unset | Use a backend that is already running; needs `HARNESS_DB` |
| `HARNESS_DB` | `ui/.state/harness.db` | The SQLite file the backend writes and the page reads |
| `UI_STATE_DIR` | `ui/.state` | Folder for that file and the backend's traces (`--state-dir`) |
| `WORLD_URL` | unset | Use an external mock world instead of the built-in one |
| `UI_SAMPLE_DIR` | `data/dev/persona_a` | Persona used by "Play next message" and the built-in world |

| Port | What |
|---|---|
| 8080 | The page and the forwarded endpoints (the only port you open) |
| free port, printed at start | `server.py` |
| free local port | The built-in mock world, reached only by the backend |

## Docker

```bash
docker compose -f docker-compose.ui.yml up --build        # http://localhost:8080
# or
docker build -f Dockerfile.ui -t memory-ui .
docker run --rm -p 8080:8080 -e OPENAI_BASE_URL -e OPENAI_API_KEY -e MODEL -v memory-ui-state:/data memory-ui
```

One container runs `ui/launch.py` (backend, page and mock world). The key is passed at run time and `.env` is
not copied into the image (`Dockerfile.ui.dockerignore`). The SQLite file lives in the `/data` volume.
The submission's `Dockerfile` and `docker-compose.yml` are not used or changed.

## Using the page

- **Text box.** What you type goes one of three ways, shown under the box before you send: **remember**
  (`/message`: statements, and requests to forget something), **ask** (`/answer`: questions about what you
  said), **do** (`/act`: requests to act in the apps, and lookups only the apps can answer such as "What is on
  my calendar next week?"). Click one of the three words to overrule the choice for the next message.
- **Play next message** sends the next message of persona A (43 messages: chat, Slack, email, calendar)
  through `/message`, with its own id and time. "Start over" calls `/reset` and rewinds it.
- **Under each message** one line says what the memory did with it ("Updated: ... → ...", "Cancelled: ...",
  "Forgot it. Nothing about it is kept.").
- **Under a "do" reply**, "What I did" lists the changes made in the apps, one collapsed line for lookups, and
  failed tool calls. If the reply says "Sent" but this block says "Nothing was changed in your apps", nothing
  was sent.
- **What I remember** (right, top): the current memory as sentences: facts about you, plans and commitments,
  standing instructions, people, app records; superseded values struck through.
- **Exactly as stored** (right, below): every record with its fields, by kind, and "How it changed": per
  call, the rows added, changed (old → new) or removed.

## How the page reads the memory

`ui/ui_proxy.py` forwards `/health`, `/reset`, `/message`, `/answer`, `/act` to the backend and returns its
JSON and status code as they are. Before and after each call it opens the SQLite file read-only, selects the
current run's rows (the newest `runs.id`) and compares the two copies:

| Shown as | Table | Meaning |
|---|---|---|
| Facts | `facts` | What the user stated, typed (rule, preference, commitment, plan, activity, detail). An update adds a version and marks the old one superseded. |
| Calendar events, Tasks, Reminders, Docs, People, Email threads, Slack conversations | `app_records` | One keyed record per app object, with its earlier states. |
| Forget markers | `forgets`, `scrub_terms` | A forget leaves the request id and day only; scrub terms are salted hashes and are only counted. |
| Message log | `messages`, `raw_lines` | Each stored message and its searchable lines. A forgotten message is listed by id and time only. |

For "do", the proxy adds the mock world's tool URLs to the request itself, so the page only sends the text. The
world is loaded at the first request after a start or "Start over" and then kept, so an event created by one
request is there for the next; before each later request only its clock moves to the memory's clock. Its tools
are locked between requests, as in the kit.

When you ask it to forget something, the page's own history drops it too: the forgotten message, any answer the
backend has since redacted in its log, and any recorded change that still held the removed text.

To show another table: add a reader function to `LEDGERS` in `ui/ui_proxy.py` (it returns `{row id: row}` for
the current run) and an entry to `LEDGERS` in `ui/static/index.html` (`[id, title, name in /debug/state]`).

`python ui/smoke_test.py http://127.0.0.1:8080 --backend http://127.0.0.1:<backend port> --db ui/.state/harness.db`
runs tell, update, cancel, forget, pasted instruction, question and a job, checks the recorded changes, and
compares the proxy's replies with the backend's. It ends with a `/reset`.

## Limits and troubleshooting

- **Memory and apps are separate.** A "do" request changes the mock apps, not the memory, so "ask" still
  answers from what you said.
- **Start over = a new run.** `/reset` starts a new `run_id`; the backend keeps old logs in the file but drops
  old facts, records and lines. The page shows the newest run only.
- **Restarting the page's server** keeps the memory (it is in the file) but empties the conversation column,
  because the per-call changes are held in that process.
- **"Port 8080 is already in use"**: `python ui/launch.py --port 8123`.
- **"The memory service did not accept it" / answers of "I don't know"**: usually the model call failed. A 401
  means the key in `.env` is wrong for `OPENAI_BASE_URL`; a 429 means the gateway is rate-limiting. The
  backend prints the error in the terminal where `launch.py` runs.
- **"do" says it could not reach the tools**: the mock world is not reachable. With `WORLD_URL` set, check
  that server; without it, look for "could not start the embedded mock world" at start-up.
- **The right side stays empty while the chat works**: the page is reading a different file than the backend
  writes. `GET /debug/config` shows the path in use; make `HARNESS_DB` the same for both.
- One process, one memory, no sign-in: for local demos only.
