"""Tiny client for the mock-world tools (stdlib only).

Primary: MCP over Streamable HTTP (plain JSON-RPC via urllib).
Fallback: plain HTTP (GET {tools_url}, POST {tools_url}/<name>).
Tools only work during /act, so create one WorldClient per /act.
"""
from __future__ import annotations

import json
import socket
import sys
import urllib.error
import urllib.request
from urllib.parse import urlencode

PROTOCOL_VERSION = "2025-06-18"


def _log(msg: str) -> None:
    print(f"[mcp_client] {msg}", file=sys.stderr, flush=True)


def _to_openai(tool: dict) -> dict:
    """MCP tool (name, description, inputSchema) -> OpenAI function-calling definition."""
    if tool.get("type") == "function":  # already OpenAI format
        return tool
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool.get("description", ""),
        "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}}}}


class WorldClient:
    def __init__(self, mcp_url: str | None, tools_url: str | None, timeout: float = 30.0) -> None:
        self.mcp_url = (mcp_url or "").rstrip("/") or None
        self.tools_url = (tools_url or "").rstrip("/") or None
        self.timeout = timeout
        self.mode = "mcp" if self.mcp_url else "http"   # which path is currently in use
        self._session_id: str | None = None
        self._initialized = False
        self._rpc_id = 0

    # ------------------------------------------------------------------ MCP
    def _post_json(self, url: str, body: dict, timeout: float, extra_headers: dict | None = None):
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        headers.update(extra_headers or {})
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            return r.headers, raw

    @staticmethod
    def _parse_rpc(raw: str, ctype: str, want_id) -> dict | None:
        raw = raw.strip()
        if not raw:
            return None
        msgs: list = []
        if "text/event-stream" in ctype or raw.startswith(("event:", "data:", "id:")):
            for block in raw.replace("\r\n", "\n").split("\n\n"):
                data = "\n".join(l[5:].lstrip() for l in block.split("\n") if l.startswith("data:"))
                if data.strip():
                    try:
                        msgs.append(json.loads(data))
                    except json.JSONDecodeError:
                        pass
        else:
            parsed = json.loads(raw)
            msgs = parsed if isinstance(parsed, list) else [parsed]
        for m in msgs:
            if isinstance(m, dict) and m.get("id") == want_id and ("result" in m or "error" in m):
                return m
        return None

    def _rpc(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        self._rpc_id += 1
        rid = self._rpc_id
        body = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        hdrs, raw = self._post_json(self.mcp_url, body, timeout or self.timeout)
        if method == "initialize" and hdrs.get("Mcp-Session-Id"):
            self._session_id = hdrs.get("Mcp-Session-Id")
        resp = self._parse_rpc(raw, hdrs.get("Content-Type", ""), rid)
        if resp is None:
            raise RuntimeError(f"no JSON-RPC response for {method}")
        if "error" in resp:
            raise RuntimeError(f"MCP error on {method}: {resp['error']}")
        return resp["result"]

    def _mcp_init(self) -> None:
        if self._initialized:
            return
        self._rpc("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                 "clientInfo": {"name": "hack-agent", "version": "0.1"}})
        try:  # notification: no id, server answers 202 with empty body
            self._post_json(self.mcp_url, {"jsonrpc": "2.0", "method": "notifications/initialized"}, self.timeout)
        except Exception as e:  # not fatal
            _log(f"notifications/initialized failed (ignored): {e}")
        self._initialized = True

    def _mcp_list(self, apps: str | None) -> list[dict]:
        self._mcp_init()
        res = self._rpc("tools/list", {"apps": apps} if apps else {})
        return [_to_openai(t) for t in res.get("tools", [])]

    def _mcp_call(self, name: str, args: dict, timeout: float) -> tuple[str, bool]:
        self._mcp_init()
        res = self._rpc("tools/call", {"name": name, "arguments": args or {}}, timeout=timeout)
        parts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
        text = "\n".join(parts) if parts else json.dumps(res.get("structuredContent", res), ensure_ascii=False)
        return text, bool(res.get("isError"))

    # ----------------------------------------------------------- plain HTTP
    def _http_list(self, apps: str | None) -> list[dict]:
        url = self.tools_url + (("?" + urlencode({"apps": apps})) if apps else "")
        with urllib.request.urlopen(url, timeout=self.timeout) as r:
            data = json.loads(r.read())
        return [_to_openai(t) for t in data.get("tools", [])]

    def _http_call(self, name: str, args: dict, timeout: float) -> tuple[str, bool]:
        req = urllib.request.Request(f"{self.tools_url}/{name}", data=json.dumps(args or {}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:  # tool errors come back as 400 {"error": ...}
            try:
                data = json.loads(e.read())
            except Exception:
                return f"Error: HTTP {e.code}", True
            if "error" in data:
                return f"Error: {data['error']}", True
            return f"Error: HTTP {e.code}", True
        if "error" in data:
            return f"Error: {data['error']}", True
        res = data.get("result")
        return (res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)), False

    # --------------------------------------------------------------- public
    def list_tools(self, apps: str | None = None) -> list[dict]:
        """OpenAI function-calling tool definitions. `apps` e.g. "slack,calendar" (default: all)."""
        if self.mode == "mcp":
            try:
                tools = self._mcp_list(apps)
                _log(f"list_tools via MCP: {len(tools)} tools")
                return tools
            except Exception as e:
                _log(f"MCP list_tools failed ({type(e).__name__}: {e}); falling back to HTTP")
                self.mode = "http"
        if not self.tools_url:
            raise RuntimeError("no working tools endpoint (mcp failed, no tools_url)")
        tools = self._http_list(apps)
        _log(f"list_tools via HTTP: {len(tools)} tools")
        return tools

    def call_tool(self, name: str, args: dict | None = None, timeout: float | None = None) -> tuple[str, bool]:
        """Returns (text, is_error). Never raises for tool-level failures."""
        args = args or {}
        timeout = timeout or self.timeout
        if self.mode == "mcp":
            try:
                return self._mcp_call(name, args, timeout)
            except (socket.timeout, TimeoutError):
                # Might have executed already; don't retry a possible write.
                return f"Error: tool call timed out after {timeout:.0f}s", True
            except Exception as e:
                _log(f"MCP call_tool({name}) failed ({type(e).__name__}: {e}); falling back to HTTP")
                self.mode = "http"
        if not self.tools_url:
            return "Error: no working tools endpoint", True
        try:
            _log(f"call_tool({name}) via HTTP")
            return self._http_call(name, args, timeout)
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}", True
