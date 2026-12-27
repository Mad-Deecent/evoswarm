"""Unit tests for HostLLMProxy (auth injection + budget enforcement) and compose.yaml."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import yaml

from evoswarm.proxy import HostLLMProxy


def test_host_llm_proxy_injects_key_and_enforces_budget() -> None:
    seen_auth: list[str | None] = []

    class _Upstream(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            seen_auth.append(self.headers.get("Authorization"))
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    u_port = upstream.server_address[1]
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    try:
        with HostLLMProxy(
            upstream_base_url=f"http://127.0.0.1:{u_port}/v1",
            api_key="sk-real-secret",
            max_tokens_budget=50,
        ) as proxy:
            # First request succeeds: proxy replaces EMPTY with real host secret.
            r1 = httpx.post(
                f"{proxy.url}/chat/completions",
                headers={"Authorization": "Bearer EMPTY"},
                json={"model": "test", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.status_code == 200
            assert seen_auth == ["Bearer sk-real-secret"]

            # Second request is blocked locally once cumulative tokens hit 50.
            r2 = httpx.post(
                f"{proxy.url}/chat/completions",
                headers={"Authorization": "Bearer EMPTY"},
                json={"model": "test", "messages": [{"role": "user", "content": "again"}]},
            )
            assert r2.status_code == 429
            assert r2.json()["error"]["type"] == "budget_exceeded"
            assert proxy.stats() == {
                "requests": 1,
                "prompt_tokens": 30,
                "completion_tokens": 20,
                "total_tokens": 50,
                "blocked": 1,
            }
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join(timeout=5)


def test_compose_yaml_and_dockerfile_are_valid() -> None:
    root = Path(__file__).resolve().parents[1]
    compose = yaml.safe_load((root / "compose.yaml").read_text(encoding="utf-8"))
    assert "sandbox" in compose["services"]
    assert compose["services"]["sandbox"]["build"]["dockerfile"] == "Dockerfile.sandbox"
    assert "msgboard" in compose["services"]
    dockerfile = (root / "Dockerfile.sandbox").read_text(encoding="utf-8")
    assert "FROM node:24-slim" in dockerfile
    assert 'org.opencontainers.image.source="https://github.com/Mad-Deecent/evoswarm"' in dockerfile
    assert "@earendil-works/pi-coding-agent" in dockerfile
