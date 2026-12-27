"""Unit tests for language-agnostic generators (vllm, pi, swarm) and factories."""

from __future__ import annotations

import dataclasses
import json
import pickle
from typing import Any

import httpx
import pytest
import respx
from openevolve.llm.base import LLMInterface

from evoswarm.board import BoardEndpoint
from evoswarm.generators.pi_agent import (
    PiAgentFactory,
    PiAgentLLM,
    build_models_json,
    extract_parent_code,
    language_for_filename,
    parse_pi_jsonl_usage,
    parse_terse_note,
)
from evoswarm.generators.swarm import SwarmFactory, SwarmLLM
from evoswarm.generators.vllm_openai import VLLMOpenAIFactory, VLLMOpenAILLM
from evoswarm.sandboxes import SandboxExecResult


class _FakeBoard:
    url = "http://127.0.0.1:9999"
    general_channel_id = 1

    def __init__(self) -> None:
        self.findings: list[tuple[str, str]] = []

    def mint_agent_token(self, agent_name: str) -> str:
        return f"tok-{agent_name}"

    def post_finding(self, label: str, text: str) -> bool:
        self.findings.append((label, text))
        return True

    def read_findings(self, limit: int = 8, max_chars: int = 1200) -> str:
        del max_chars
        return "\n".join(f"- [{k}] {v}" for k, v in self.findings[-limit:])


class _FakeSandbox:
    supports_host_loopback = True

    def __init__(self, final_code: str, note: str = "") -> None:
        self.workdir = "/workspace"
        self.final_code = final_code
        self.note = note
        self.stopped = False
        self.commands: list[str] = []

    def host_url(self, url: str) -> str:
        return url

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        self.stopped = True

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> SandboxExecResult:
        del cwd, env, timeout_sec
        self.commands.append(command)
        if "PI_OFFLINE=1" in command:
            out = json.dumps(
                {
                    "type": "message_end",
                    "message": {
                        "role": "assistant",
                        "content": [{"type": "text", "text": "done"}],
                        "usage": {"input": 100, "output": 25},
                        "stopReason": "stop",
                    },
                }
            )
            return SandboxExecResult(0, out + "\n", "")
        if command.startswith("cat ") and "note.txt" not in command:
            return SandboxExecResult(0, self.final_code, "")
        if "note.txt" in command:
            return SandboxExecResult(0, self.note, "")
        return SandboxExecResult(0, "", "")


class _StubLLM(LLMInterface):
    def __init__(self, response: str, p: int = 40, c: int = 15) -> None:
        self.response = response
        self.calls: list[str] = []
        self.last_usage = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        del kwargs
        self.calls.append(prompt)
        return self.response

    async def generate_with_context(
        self, system_message: str, messages: list[dict[str, str]], **kwargs: Any
    ) -> str:
        del system_message, kwargs
        self.calls.append(messages[-1]["content"])
        return self.response


def test_factories_are_picklable_and_survive_asdict() -> None:
    @dataclasses.dataclass
    class _Holder:
        f: object

    ep = BoardEndpoint("http://127.0.0.1:9000", "tok", 1)
    for fac in (
        VLLMOpenAIFactory(enable_thinking=False, board=ep),
        PiAgentFactory(program_filename="sort.rs", sandbox_backend="local", board=ep),
        SwarmFactory(program_filename="sort.rs", sandbox_backend="docker", board=ep),
    ):
        assert callable(dataclasses.asdict(_Holder(f=fac))["f"])
        assert pickle.loads(pickle.dumps(fac)) == fac


@pytest.mark.asyncio
async def test_vllm_openai_llm_thinking_and_usage() -> None:
    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://router.local/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            )
        )
        llm = VLLMOpenAILLM(
            model="test-model", api_base="http://router.local/v1", enable_thinking=False
        )
        assert await llm.generate("hi") == "ok"
        assert llm.last_usage == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
        sent = json.loads(route.calls[0].request.content.decode("utf-8"))
        assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_pi_helpers_language_agnostic() -> None:
    assert language_for_filename("sort.rs") == "rust"
    assert language_for_filename("algo.py") == "python"
    cfg = build_models_json("test-model", "http://localhost:8000", enable_thinking=False)
    assert cfg["providers"]["local"]["baseUrl"] == "http://localhost:8000/v1"
    p, c, turns, text, stop = parse_pi_jsonl_usage(
        json.dumps(
            {
                "type": "message_end",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hi"}],
                    "usage": {"input": 10, "cacheRead": 5, "output": 7},
                    "stopReason": "stop",
                },
            }
        )
    )
    assert (p, c, turns, text, stop) == (15, 7, 1, "hi", "stop")
    assert "fn sort" in extract_parent_code("```rust\nfn sort() {\n}\n```", "")
    assert "HYPOTHESIS:" in parse_terse_note("HYPOTHESIS: try heap\nCHANGE: swapped loop")


@pytest.mark.asyncio
async def test_pi_fallback_and_swarm_peer_board_injection() -> None:
    board = _FakeBoard()
    seed = "fn solve() -> i32 {\n    1\n}\n"

    # Unchanged Pi exit triggers single-shot fallback and sums token usage.
    fb = _StubLLM("```rust\nfn solve() -> i32 {\n    42\n}\n```", p=40, c=15)
    pi_llm = PiAgentLLM(
        model="test-model",
        program_filename="solve.rs",
        seed_code=seed,
        sandbox_backend="local",
        board=board,  # type: ignore[arg-type]
        sandbox_factory=lambda _sid: _FakeSandbox(seed, "HYPOTHESIS: tried loop\nCHANGE: none"),
        fallback_llm=fb,
    )
    out = await pi_llm.generate("improve solve.rs")
    assert "42" in out
    assert len(fb.calls) == 1
    assert pi_llm.last_usage == {"prompt_tokens": 140, "completion_tokens": 40, "total_tokens": 180}

    # Swarm runs parallel specialists with board CLI injected and synthesizes.
    synth = _StubLLM("```rust\nfn solve() -> i32 {\n    99\n}\n```")
    created: list[_FakeSandbox] = []

    def _sb_factory(sid: str) -> _FakeSandbox:
        sb = _FakeSandbox(
            f"fn solve() -> i32 {{\n    {2 if 'refiner' in sid else 3}\n}}\n",
            f"HYPOTHESIS: {sid}\nCHANGE: updated value",
        )
        created.append(sb)
        return sb

    swarm = SwarmLLM(
        model="test-model",
        api_base="http://router.local/v1",
        program_filename="solve.rs",
        seed_code=seed,
        sandbox_backend="local",
        swarm_agents=2,
        board=board,  # type: ignore[arg-type]
        sandbox_factory=_sb_factory,
        synthesizer=synth,
    )
    out2 = await swarm.generate("improve solve.rs")
    assert "99" in out2
    assert len(created) == 2
    assert all(sb.stopped for sb in created)
    assert all("board.py" in "\n".join(sb.commands) for sb in created)
