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
        default_reservation: int = 4096,
        timeout_s: float = 180.0,
        route_upstreams: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        self.upstream_base_url = upstream_base_url.rstrip("/")
        self._api_key = api_key
        self._route_upstreams: dict[str, tuple[str, str]] = {
            name: (url.rstrip("/"), key)
            for name, (url, key) in (route_upstreams or {}).items()
        }
        self.host = host
        self.port = int(port)
        self.max_tokens_budget = max_tokens_budget
        self.default_reservation = max(1, int(default_reservation))
        self.timeout_s = float(timeout_s)

        self._lock = threading.Lock()
        self._requests = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._reserved_tokens = 0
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

    def url_for(self, route: str) -> str:
        if self._server is None:
            raise RuntimeError("HostLLMProxy is not started")
        bound_port = int(self._server.server_address[1])
        display_host = "127.0.0.1" if self.host == "0.0.0.0" else self.host
        return f"http://{display_host}:{bound_port}/route/{route}/v1"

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
        url, _key = self._resolve_upstream(request_path)
        return url

    def _resolve_upstream(self, request_path: str) -> tuple[str, str]:
        base = self.upstream_base_url
        key = self._api_key
        effective_path = request_path
        if request_path.startswith("/route/"):
            parts = request_path.split("/", 3)
            if len(parts) >= 3 and parts[2] in self._route_upstreams:
                route_name = parts[2]
                base, key = self._route_upstreams[route_name]
                rest = parts[3] if len(parts) == 4 else ""
                effective_path = f"/{rest}" if rest else "/"
        if base.endswith("/v1") and effective_path.startswith("/v1/"):
            return f"{base}{effective_path[3:]}", key
        return f"{base}{effective_path}", key

    @staticmethod
    def _estimate_prompt_tokens(parsed: dict[str, Any] | None, raw_body: bytes | None) -> int:
        """Conservative prompt token estimate (~3 chars/token) before admitting a request."""
        if isinstance(parsed, dict):
            if "messages" in parsed:
                text = json.dumps(parsed["messages"], ensure_ascii=False)
                return max(1, len(text) // 3)
            if "prompt" in parsed:
                text = json.dumps(parsed["prompt"], ensure_ascii=False)
                return max(1, len(text) // 3)
        if raw_body:
            return max(1, len(raw_body) // 3)
        return 1

    def _reserve_tokens(
        self, *, est_prompt: int, requested_max: int | None
    ) -> tuple[int, int | None] | None:
        if self.max_tokens_budget is None:
            return 0, None
        with self._lock:
            remaining = self.max_tokens_budget - (self._total_tokens + self._reserved_tokens)
            if remaining <= est_prompt:
                self._blocked += 1
                return None
            avail_completion = remaining - est_prompt
            req = (
                int(requested_max)
                if requested_max is not None and requested_max > 0
                else self.default_reservation
            )
            clamped_max = min(req, avail_completion)
            reserved = est_prompt + clamped_max
            self._reserved_tokens += reserved
            return reserved, clamped_max

    def _release_and_record(self, reserved: int, usage: dict[str, Any] | None) -> None:
        with self._lock:
            if reserved > 0:
                self._reserved_tokens = max(0, self._reserved_tokens - reserved)
            if isinstance(usage, dict):
                p = int(usage.get("prompt_tokens", 0) or 0)
                c = int(usage.get("completion_tokens", 0) or 0)
                t = int(usage.get("total_tokens", p + c) or (p + c))
                self._prompt_tokens += p
                self._completion_tokens += c
                self._total_tokens += t

    @staticmethod
    def _extract_usage_json(data: bytes) -> dict[str, Any] | None:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        usage = parsed.get("usage") if isinstance(parsed, dict) else None
        return usage if isinstance(usage, dict) else None

    @staticmethod
    def _parse_sse_usage(line: str) -> dict[str, Any] | None:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return None
        payload = stripped[5:].strip()
        if not payload or payload == "[DONE]":
            return None
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return None
        usage = parsed.get("usage") if isinstance(parsed, dict) else None
        return usage if isinstance(usage, dict) and usage else None

    @staticmethod
    def _extract_sse_delta_chars(line: str) -> int:
        stripped = line.strip()
        if not stripped.startswith("data:"):
            return 0
        payload = stripped[5:].strip()
        if not payload or payload == "[DONE]":
            return 0
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            return 0
        if not isinstance(parsed, dict):
            return 0
        total = 0
        for choice in parsed.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                for key in ("content", "reasoning_content"):
                    val = delta.get(key)
                    if isinstance(val, str):
                        total += len(val)
                tool_calls = delta.get("tool_calls")
                if tool_calls:
                    total += len(json.dumps(tool_calls, ensure_ascii=False))
            elif isinstance(choice.get("text"), str):
                total += len(choice["text"])
        return total

    @staticmethod
    def _estimate_completion_tokens_json(data: bytes) -> int:
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return max(1, len(data) // 4)
        if not isinstance(parsed, dict):
            return max(1, len(data) // 4)
        total_chars = 0
        for choice in parsed.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message")
            if isinstance(msg, dict):
                for key in ("content", "reasoning_content"):
                    val = msg.get(key)
                    if isinstance(val, str):
                        total_chars += len(val)
                tool_calls = msg.get("tool_calls")
                if tool_calls:
                    total_chars += len(json.dumps(tool_calls, ensure_ascii=False))
            elif isinstance(choice.get("text"), str):
                total_chars += len(choice["text"])
        if total_chars > 0:
            return max(1, total_chars // 3)
        return max(1, len(data) // 4)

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
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length > 0 else None
                parsed: dict[str, Any] | None = None
                requested_max: int | None = None
                body_modified = False
                if method == "POST" and body:
                    try:
                        raw_parsed = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        raw_parsed = None
                    if isinstance(raw_parsed, dict):
                        parsed = raw_parsed
                        raw_max = parsed.get("max_completion_tokens")
                        if raw_max is None:
                            raw_max = parsed.get("max_tokens")
                        if isinstance(raw_max, (int, float)) and not isinstance(raw_max, bool):
                            requested_max = int(raw_max)
                        if parsed.get("stream") is True and "stream_options" not in parsed:
                            parsed["stream_options"] = {"include_usage": True}
                            body_modified = True

                reserved = 0
                est_prompt = 0
                if method == "POST":
                    est_prompt = proxy._estimate_prompt_tokens(parsed, body)
                    maybe_res = proxy._reserve_tokens(
                        est_prompt=est_prompt, requested_max=requested_max
                    )
                    if maybe_res is None:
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
                    reserved, clamped_max = maybe_res
                    if clamped_max is not None and isinstance(parsed, dict):
                        if "max_completion_tokens" in parsed:
                            parsed["max_completion_tokens"] = clamped_max
                        else:
                            parsed["max_tokens"] = clamped_max
                        body_modified = True

                if body_modified and isinstance(parsed, dict):
                    body = json.dumps(parsed).encode("utf-8")

                target, upstream_key = proxy._resolve_upstream(self.path)
                headers = {
                    "Content-Type": self.headers.get("Content-Type", "application/json"),
                }
                if upstream_key and upstream_key != "EMPTY":
                    headers["Authorization"] = f"Bearer {upstream_key}"

                with proxy._lock:
                    proxy._requests += 1

                usage: dict[str, Any] | None = None
                resp_status = 0
                sse_completion_chars = 0
                sse_raw_bytes = 0
                json_content = b""
                headers_sent = False
                try:
                    with (
                        httpx.Client(timeout=proxy.timeout_s) as client,
                        client.stream(method, target, headers=headers, content=body) as resp,
                    ):
                        resp_status = resp.status_code
                        content_type = resp.headers.get("content-type", "application/json")
                        if "text/event-stream" in content_type.lower():
                            self.send_response(resp.status_code)
                            self.send_header("Content-Type", content_type)
                            self.end_headers()
                            headers_sent = True
                            for line in resp.iter_lines():
                                sse_raw_bytes += len(line.encode("utf-8"))
                                sse_completion_chars += proxy._extract_sse_delta_chars(line)
                                chunk_usage = proxy._parse_sse_usage(line)
                                if chunk_usage is not None:
                                    usage = chunk_usage
                                self.wfile.write((line + "\n").encode("utf-8"))
                                self.wfile.flush()
                        else:
                            content = resp.read()
                            json_content = content
                            if 200 <= resp.status_code < 300 and "json" in content_type.lower():
                                usage = proxy._extract_usage_json(content)
                            self.send_response(resp.status_code)
                            self.send_header("Content-Type", content_type)
                            self.send_header("Content-Length", str(len(content)))
                            self.end_headers()
                            headers_sent = True
                            self.wfile.write(content)
                except httpx.HTTPError as exc:
                    if not headers_sent:
                        self._write_json(
                            502, {"error": {"message": str(exc), "type": "proxy_error"}}
                        )
                finally:
                    if method == "POST":
                        if usage is None and 200 <= resp_status < 300:
                            if sse_raw_bytes > 0:
                                est_comp = (
                                    max(1, sse_completion_chars // 3)
                                    if sse_completion_chars > 0
                                    else max(1, sse_raw_bytes // 6)
                                )
                            else:
                                est_comp = proxy._estimate_completion_tokens_json(json_content)
                            usage = {
                                "prompt_tokens": est_prompt,
                                "completion_tokens": est_comp,
                                "total_tokens": est_prompt + est_comp,
                            }
                        proxy._release_and_record(reserved, usage)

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
