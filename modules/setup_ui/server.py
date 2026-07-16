"""HTTP server for the local-llm-starter setup UI."""

from __future__ import annotations

import http.client
import json
import mimetypes
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from core.config import server_option_defaults
from core.gpu import probe_gpu_backends
from core.models.catalog import list_model_files

from modules.launch import get_status, launch, resolve_agent_port, save_draft

from .config import ui_host, ui_port
from .telemetry import get_runtime_telemetry

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
_STATIC_FILES = {
    "/static/app.js": "app.js",
    "/static/style.css": "style.css",
    "/static/runtime.js": "runtime.js",
    "/static/runtime.css": "runtime.css",
}


class SetupUIHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


class SetupUIHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: object) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body_raw(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        return self.rfile.read(length) if length else b"{}"

    def _read_body_json(self) -> dict[str, Any]:
        raw = self._read_body_raw()
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    def _serve_static(self, rel_name: str) -> None:
        path = os.path.join(_STATIC_DIR, rel_name)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        mime, _ = mimetypes.guess_type(path)
        with open(path, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy_runtime_chat(self) -> None:
        status = get_status()
        body_raw = self._read_body_raw()
        agent_id = None
        forward_body = body_raw
        try:
            parsed = json.loads(body_raw.decode("utf-8"))
            if isinstance(parsed, dict):
                agent_id = parsed.pop("agent_id", None) or parsed.pop("agentId", None)
                if agent_id is not None:
                    forward_body = json.dumps(parsed).encode("utf-8")
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

        port, err = resolve_agent_port(status, str(agent_id) if agent_id else None)
        if port is None:
            self._send_json(503, {"ok": False, "error": err or "llama-server is not ready"})
            return

        conn = http.client.HTTPConnection("127.0.0.1", int(port), timeout=600)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=forward_body,
                headers={"Content-Type": "application/json"},
            )
            upstream = conn.getresponse()
            skip_headers = {"transfer-encoding", "connection", "content-length"}
            self.send_response(upstream.status)
            for key, value in upstream.getheaders():
                if key.lower() in skip_headers:
                    continue
                self.send_header(key, value)
            self.end_headers()
            while True:
                chunk = upstream.read(4096)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, TimeoutError, ValueError) as exc:
            self._send_json(502, {"ok": False, "error": str(exc)})
        finally:
            conn.close()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in _STATIC_FILES:
            self._serve_static(_STATIC_FILES[path])
            return

        if path == "/":
            self._serve_static("index.html")
            return

        if path == "/runtime":
            self._serve_static("runtime.html")
            return

        if path == "/api/models":
            self._send_json(200, list_model_files())
            return

        if path == "/api/config/defaults":
            self._send_json(200, server_option_defaults())
            return

        if path == "/api/config/gpu-backends":
            self._send_json(200, probe_gpu_backends())
            return

        if path == "/api/status":
            self._send_json(200, get_status())
            return

        if path == "/api/runtime/telemetry":
            query = parse_qs(parsed.query)
            agent_id = (query.get("agent_id") or [None])[0]
            code, payload = get_runtime_telemetry(agent_id=agent_id)
            self._send_json(code, payload)
            return

        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/configure":
            ok, err = save_draft(self._read_body_json())
            if not ok:
                self._send_json(400, {"ok": False, "error": err})
                return
            self._send_json(200, {"ok": True})
            return

        if path == "/api/run":
            ok, message = launch(self._read_body_json())
            if not ok:
                self._send_json(400, {"ok": False, "error": message})
                return
            self._send_json(200, {"ok": True, "message": message, "status": get_status()})
            return

        if path == "/api/runtime/chat":
            self._proxy_runtime_chat()
            return

        self.send_error(404)


def _port_available(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
        return True
    except OSError:
        return False


def resolve_bind_port(*, host: str, port: int, max_tries: int = 20) -> int:
    for candidate in range(port, port + max_tries):
        if _port_available(host, candidate):
            if candidate != port:
                print(
                    f"Port {port} is in use; using {candidate} instead.",
                    flush=True,
                )
            return candidate
    raise OSError(
        f"No available port found in range {port}-{port + max_tries - 1}. "
        f"Stop the process using port {port} or set LOCAL_LLM_UI_PORT."
    )


def run_server(*, host: str | None = None, port: int | None = None) -> None:
    bind_host = host or ui_host()
    bind_port = port if port is not None else ui_port()
    httpd = SetupUIHTTPServer((bind_host, bind_port), SetupUIHandler)
    print(f"local-llm-starter setup UI: http://{bind_host}:{bind_port}/", flush=True)
    httpd.serve_forever()
