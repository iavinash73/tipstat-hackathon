"""One command for a local demo: the real memory service + the Memory Inspector page. Standard library only.

  python ui/launch.py                       # backend on a free port, page on http://127.0.0.1:8080
  python ui/launch.py --port 8123           # page on another port
  BACKEND_URL=http://127.0.0.1:8000 HARNESS_DB=./state/harness.db python ui/launch.py
                                            # use a backend that is already running (only the page is started)

What it starts, in order
  1. server.py (unchanged) as a child process: PORT=<backend port>, HARNESS_DB and TRACE_DIR under the state
     folder (UI_STATE_DIR, default ui/.state), so the repo's own state/ is not touched. It reads .env itself.
  2. waits for GET /health
  3. ui/ui_proxy.py as a child process: serves the page, forwards the five endpoints, reads the same SQLite file
     read-only, and runs the kit's mock world inside itself for /act (or uses WORLD_URL).
Ctrl-C stops both.
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
ROOT = UI_DIR.parent


def free_port(host: str = "127.0.0.1") -> int:
    s = socket.socket()
    s.bind((host, 0))
    port = s.getsockname()[1]
    s.close()
    return port


def port_taken(host: str, port: int) -> bool:
    s = socket.socket()
    s.settimeout(0.5)
    try:
        return s.connect_ex(("127.0.0.1" if host in ("0.0.0.0", "") else host, port)) == 0
    finally:
        s.close()


def healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Start the memory service and the Memory Inspector page")
    ap.add_argument("--host", default=os.environ.get("UI_HOST", "127.0.0.1"), help="address the page listens on")
    ap.add_argument("--port", type=int, default=int(os.environ.get("UI_PORT", "8080")), help="port of the page")
    ap.add_argument("--backend-port", type=int, default=int(os.environ.get("BACKEND_PORT", "0")),
                    help="port for server.py (default: any free port)")
    ap.add_argument("--state-dir", default=os.environ.get("UI_STATE_DIR", str(UI_DIR / ".state")),
                    help="where the demo's SQLite file and traces go (default ui/.state)")
    a = ap.parse_args()

    if port_taken(a.host, a.port):
        print(f"Port {a.port} is already in use. Choose another: python ui/launch.py --port <n>", file=sys.stderr)
        return 2
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    children: list[subprocess.Popen] = []

    def stop(*_):
        for p in reversed(children):
            if p.poll() is None:
                p.terminate()
        for p in children:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()

    signal.signal(signal.SIGTERM, lambda *_: (stop(), sys.exit(0)))
    try:
        backend_url = os.environ.get("BACKEND_URL", "").rstrip("/")
        if backend_url:
            if not os.environ.get("HARNESS_DB"):
                print("BACKEND_URL is set, so HARNESS_DB must point at the SQLite file that backend writes "
                      "(the page reads it).", file=sys.stderr)
                return 2
            env["HARNESS_DB"] = os.path.abspath(os.environ["HARNESS_DB"])
            if not healthy(backend_url):
                print(f"No memory service answers at {backend_url}/health.", file=sys.stderr)
                return 2
            print(f"Using the memory service already running at {backend_url}")
        else:
            state = Path(a.state_dir).resolve()
            state.mkdir(parents=True, exist_ok=True)
            env["HARNESS_DB"] = os.environ.get("HARNESS_DB") and os.path.abspath(os.environ["HARNESS_DB"]) or str(state / "harness.db")
            env.setdefault("TRACE_DIR", str(state / "traces"))
            port = a.backend_port or free_port()
            if port_taken("127.0.0.1", port):
                print(f"Backend port {port} is already in use.", file=sys.stderr)
                return 2
            backend_url = f"http://127.0.0.1:{port}"
            # server.py reads .env from its working directory (the repo root) by itself; nothing is printed here.
            children.append(subprocess.Popen([sys.executable, "server.py"], cwd=str(ROOT), env={**env, "PORT": str(port)}))
            for _ in range(120):
                if healthy(backend_url):
                    break
                if children[0].poll() is not None:
                    print("server.py stopped while starting; see its output above.", file=sys.stderr)
                    return 1
                time.sleep(0.25)
            else:
                print("server.py did not answer /health within 30 s.", file=sys.stderr)
                stop()
                return 1
            print(f"Memory service: {backend_url}   (memory file: {env['HARNESS_DB']})")
        if not (os.environ.get("OPENAI_API_KEY") or (ROOT / ".env").exists()):
            print("Note: no OPENAI_API_KEY in the environment and no .env file; model calls will fail.")
        children.append(subprocess.Popen([sys.executable, str(UI_DIR / "ui_proxy.py"), "--host", a.host, "--port", str(a.port)],
                                         cwd=str(ROOT), env={**env, "BACKEND_URL": backend_url}))
        shown = "localhost" if a.host in ("0.0.0.0", "") else a.host
        print(f"Open http://{shown}:{a.port}   (Ctrl-C to stop)", flush=True)
        while all(p.poll() is None for p in children):
            time.sleep(0.5)
        print("A process stopped; shutting down.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        stop()


if __name__ == "__main__":
    sys.exit(main())
