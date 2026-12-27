"""Thin stdio MCP server exposing evoswarm's Legion & OpenEvolve functions.

Imports `mcp` lazily so base installs without `evoswarm[mcp]` stay lightweight.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from evoswarm.evolve_bridge import EvolveMode, run_evolve
from evoswarm.legion_bridge import (
    LegionBackend,
    Tier,
    recommend_evolve_config,
    recommend_legion_spec,
    run_legion_spec,
)
from evoswarm.legion_bridge import validate_legion_spec as _validate_legion_spec
from evoswarm.sandboxes import SandboxKind


@dataclass
class RunRecord:
    """In-memory handle for a background MCP-launched swarm or evolution run."""

    run_id: str
    kind: Literal["swarm", "evolve"]
    status: str = "running"
    out_dir: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    task: asyncio.Task[None] | None = None


_RUNS: dict[str, RunRecord] = {}


def _read_board_messages(out_dir: str, limit: int = 20) -> list[dict[str, Any]]:
    board_dir = Path(out_dir) / "msgboard"
    if not board_dir.exists():
        return []
    from evoswarm.board import EvoSwarmBoard

    with EvoSwarmBoard(board_dir) as endpoint:
        return endpoint.read_messages(limit=limit)


def build_mcp_server() -> Any:
    """Build the `MCPServer` instance with all evoswarm tools registered."""
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError as exc:
        raise ImportError(
            "Install evoswarm[mcp] to run `evoswarm mcp` (missing `mcp>=2.0`)."
        ) from exc

    server = MCPServer("evoswarm")

    @server.tool()
    def recommend_config(
        task: str,
        kind: str = "legion",
        backend: str = "docker",
        tier: str = "standard",
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        thinking: bool = False,
    ) -> str:
        """Recommend a ready-to-run 1:1 Legion `spec.yaml` or OpenEvolve `config.yaml`."""
        resolved_tier: Tier = tier if tier in ("quick", "standard", "deep") else "standard"  # type: ignore[assignment]
        if kind == "evolve":
            return recommend_evolve_config(
                task=task, model=model, base_url=base_url, tier=resolved_tier
            )
        resolved_backend: LegionBackend = (
            backend if backend in ("docker", "podman", "substrate") else "docker"  # type: ignore[assignment]
        )
        return recommend_legion_spec(
            task=task,
            backend=resolved_backend,
            model=model,
            base_url=base_url,
            tier=resolved_tier,
            thinking=thinking,
        )

    @server.tool()
    def validate_legion_spec(spec_path: str) -> str:
        """Validate a 1:1 Legion `spec.yaml` and return a concise summary."""
        return json.dumps(_validate_legion_spec(spec_path), indent=2)

    @server.tool()
    async def start_swarm(spec_path: str, prompt: str = "", until: str = "idle") -> str:
        """Launch a Legion `spec.yaml` swarm in the background and return its `run_id`."""
        run_id = f"swarm-{uuid.uuid4().hex[:8]}"
        rec = RunRecord(run_id=run_id, kind="swarm", out_dir=str(Path(spec_path).parent))
        _RUNS[run_id] = rec

        async def _job() -> None:
            try:
                proc = await asyncio.to_thread(
                    run_legion_spec, spec_path, prompt=prompt or None, until=until
                )
                rec.summary = {"returncode": proc.returncode, "spec_path": spec_path}
                rec.status = "completed" if proc.returncode == 0 else "failed"
            except asyncio.CancelledError:
                rec.status = "cancelled"
            except Exception as exc:  # noqa: BLE001
                rec.status = "failed"
                rec.error = str(exc)

        rec.task = asyncio.create_task(_job())
        return json.dumps({"run_id": run_id, "status": rec.status})

    @server.tool()
    async def start_evolve(
        initial_program: str,
        evaluator: str,
        config_path: str = "",
        mode: str = "vllm",
        sandbox: str = "local",
        iterations: int = 10,
        msgboard: bool = False,
        out_dir: str = "",
    ) -> str:
        """Launch an OpenEvolve run in the background and return its `run_id`."""
        run_id = f"evolve-{uuid.uuid4().hex[:8]}"
        target_out = out_dir or str(Path("runs") / run_id)
        rec = RunRecord(run_id=run_id, kind="evolve", out_dir=target_out)
        _RUNS[run_id] = rec
        resolved_mode: EvolveMode = mode if mode in ("vllm", "pi", "swarm") else "vllm"  # type: ignore[assignment]
        resolved_sandbox: SandboxKind = (
            sandbox if sandbox in ("local", "docker", "substrate") else "local"  # type: ignore[assignment]
        )

        async def _job() -> None:
            try:
                summary = await asyncio.to_thread(
                    run_evolve,
                    initial_program,
                    evaluator,
                    config_path=config_path or None,
                    mode=resolved_mode,
                    sandbox=resolved_sandbox,
                    iterations=iterations,
                    msgboard=msgboard,
                    out_dir=target_out,
                )
                rec.summary = summary
                rec.status = "completed"
            except asyncio.CancelledError:
                rec.status = "cancelled"
            except Exception as exc:  # noqa: BLE001
                rec.status = "failed"
                rec.error = str(exc)

        rec.task = asyncio.create_task(_job())
        return json.dumps({"run_id": run_id, "status": rec.status, "out_dir": target_out})

    @server.tool()
    def read_board(run_id: str, limit: int = 20) -> str:
        """Read recent Msgboard messages from a run's shared channel."""
        rec = _RUNS.get(run_id)
        if rec is None:
            return json.dumps({"error": f"unknown run_id: {run_id}"})
        msgs = _read_board_messages(rec.out_dir, limit=limit)
        return json.dumps({"run_id": run_id, "messages": msgs}, indent=2)

    @server.tool()
    def run_status(run_id: str) -> str:
        """Return current status and summary for a background run."""
        rec = _RUNS.get(run_id)
        if rec is None:
            return json.dumps({"error": f"unknown run_id: {run_id}"})
        return json.dumps(
            {
                "run_id": rec.run_id,
                "kind": rec.kind,
                "status": rec.status,
                "out_dir": rec.out_dir,
                "summary": rec.summary,
                "error": rec.error,
            },
            indent=2,
        )

    @server.tool()
    def stop_run(run_id: str) -> str:
        """Cancel a running background task cleanly."""
        rec = _RUNS.get(run_id)
        if rec is None:
            return json.dumps({"error": f"unknown run_id: {run_id}"})
        if rec.task is not None and not rec.task.done():
            rec.task.cancel()
            rec.status = "cancelling"
        return json.dumps({"run_id": run_id, "status": rec.status})

    return server


def run_stdio_server() -> None:
    """Run the evoswarm MCP server over stdio."""
    server = build_mcp_server()
    server.run()
