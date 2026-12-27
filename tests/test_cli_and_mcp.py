"""Tests for the thin CLI and optional stdio MCP server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evoswarm.cli import app
from evoswarm.evaluators.sandboxed import run_evaluator_local
from evoswarm.evolve_bridge import extract_usage_totals

runner = CliRunner()


def test_cli_init_and_recommend(tmp_path: Path) -> None:
    for tpl, expected in (
        ("evolve-quickstart", "initial_program.py"),
        ("legion-docker", "spec.yaml"),
        ("legion-substrate", "spec.yaml"),
    ):
        dest = tmp_path / tpl
        res = runner.invoke(app, ["init", str(dest), "--template", tpl])
        assert res.exit_code == 0, res.output
        assert (dest / expected).exists()

    rec = runner.invoke(app, ["recommend", "optimize cache", "--kind", "evolve", "--tier", "quick"])
    assert rec.exit_code == 0
    assert "max_iterations:" in rec.output

    # Verify quickstart evaluator runs cleanly locally.
    qs = tmp_path / "evolve-quickstart"
    ev_res = run_evaluator_local(qs / "evaluator.py", qs / "initial_program.py")
    assert "combined_score" in ev_res.metrics


def test_extract_usage_totals_prefers_log_and_numeric_checkpoints(tmp_path: Path) -> None:
    ckpt5 = tmp_path / "checkpoints" / "checkpoint_5"
    ckpt10 = tmp_path / "checkpoints" / "checkpoint_10"
    (ckpt5 / "programs").mkdir(parents=True)
    (ckpt10 / "programs").mkdir(parents=True)
    (ckpt10 / "programs" / "a.json").write_text("{}", encoding="utf-8")
    (ckpt5 / "metadata.json").write_text(
        '{"token_usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}',
        encoding="utf-8",
    )
    (ckpt10 / "metadata.json").write_text(
        '{"token_usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}',
        encoding="utf-8",
    )
    assert extract_usage_totals(tmp_path)["total_tokens"] == 120

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "openevolve_x.log").write_text(
        "INFO - Total LLM Token Usage (4 calls): total_tokens=500 (prompt_tokens=400, completion_tokens=100)\n",
        encoding="utf-8",
    )
    assert extract_usage_totals(tmp_path)["total_tokens"] == 500


@pytest.mark.asyncio
async def test_mcp_server_registers_tools_and_recommends() -> None:
    pytest.importorskip("mcp")
    from evoswarm.mcp_server import build_mcp_server

    server = build_mcp_server()
    tools = await server.list_tools()
    names = {t.name for t in tools}
    assert {
        "recommend_config",
        "validate_legion_spec",
        "start_swarm",
        "start_evolve",
        "read_board",
        "run_status",
        "stop_run",
    } <= names

    res = await server.call_tool("run_status", {"run_id": "missing"})
    assert "unknown run_id" in json.dumps(res, default=str)
