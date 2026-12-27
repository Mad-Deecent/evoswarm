"""Host-side zero-secret LLM auth & token-budget proxy for local and Docker sandboxes.

Keeps API keys strictly on the host: sandboxed agents talk to the proxy with
`apiKey: EMPTY`, while the proxy injects `Authorization: Bearer <key>` on the
host, tracks cumulative token usage, and enforces an optional hard budget cap.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

import httpx


class HostLLMProxy:
    """Thread-safe OpenAI-compatible loopback proxy injecting auth and enforcing budgets."""

    def __init__(
        self,
        *,
        upstream_base_url: str,
        api_key: str = "",
        host: str = "127.0.0.1",
        port: int = 0,
        max_tokens_budget: int | None = None,
        timeout_s: float = 180.0,
    ) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self._api_key = api_key
        self.host = host
        self.port = int(port)
        self.max_tokens_budget = max_tokens_budget
        self.timeout_s = float(timeout_s)

        self._lock = threading.Lock()
        self._requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._blocked = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("HostLLMProxy is not started")
        bound_port = int(self._server.server_address[1])
        display_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display_host}:{bound_port}/v1"

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "requests": self._requests,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "total_tokens": self._total_tokens,
                "blocked": self._blocked,
            }

    def _target_url(self, request_path: str) -> str:
        base = self.upstream_base_url
        if base.endswith("/v1") and request_path.startswith("/v1/"):
            return f"{base}{request_path[3:]}"
        return f"{base}{request_path}"

    def _budget_exceeded(self) -> bool:
        if self.max_tokens_budget is None:
            return False
        with self._lock:
            return self._total_tokens >= self.max_tokens_budget

    def _record_usage(self, data: bytes) -> None:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        usage = parsed.get("usage") if isinstance(parsed, dict) else None
        if not isinstance(usage, dict):
            return
        p = int(usage.get("prompt_tokens", 0) or 0)
        c = int(usage.get("completion_tokens", 0) or 0)
        t = int(usage.get("total_tokens", p + c) or (p + c))
        with self._lock:
            self._prompt_tokens += p
            self._completion_tokens += c
            self._total_tokens += t

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        proxy = self

        class _Handler(BaseHTTPRequestHandler):
            def _write_json(self, code: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _forward(self, method: str) -> None:
                if proxy._budget_exceeded():
                    with proxy._lock:
                        proxy._blocked += 1
                    self._write_json(
                        429,
                        {
                            "error": {
                                "message": "evoswarm token budget exceeded",
                                "type": "budget_exceeded",
                            }
                        },
                    )
                    return

                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length > 0 else None
                headers = {
                    "Content-Type": self.headers.get("Content-Type", "application/json"),
                }
                if proxy._api_key and proxy._api_key != "EMPTY":
                    headers["Authorization"] = f"Bearer {proxy._api_key}"

                target = proxy._target_url(self.path)
                with proxy._lock:
                    proxy._requests += 1
                try:
                    with httpx.Client(timeout=proxy.timeout_s) as client:
                        resp = client.request(method, target, headers=headers, content=body)
                except httpx.HTTPError as exc:
                    self._write_json(502, {"error": {"message": str(exc), "type": "proxy_error"}})
                    return

                content = resp.content
                if 200 <= resp.status_code < 300 and "json" in resp.headers.get("content-type", ""):
                    proxy._record_usage(content)
                self.send_response(resp.status_code)
                self.send_header(
                    "Content-Type", resp.headers.get("content-type", "application/json")
                )
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self) -> None:
                self._forward("GET")

            def do_POST(self) -> None:
                self._forward("POST")

            def log_message(self, format: str, *args: object) -> None:
                return None

        return _Handler

    def __enter__(self) -> Self:
        self._server = ThreadingHTTPServer((self.host, self.port), self._make_handler())
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="evoswarm-llm-proxy", daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        del exc
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None
