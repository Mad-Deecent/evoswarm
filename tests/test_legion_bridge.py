"""Tests validating 1:1 Legion `spec.yaml` and OpenEvolve `config.yaml` generation."""

from __future__ import annotations

from pathlib import Path

import pytest
from openevolve.config import Config as OpenEvolveConfig

from evoswarm.legion_bridge import (
    recommend_evolve_config,
    recommend_legion_spec,
    validate_legion_spec,
)


def test_recommend_evolve_config_loads_in_upstream_openevolve(tmp_path: Path) -> None:
    for tier in ("quick", "standard", "deep"):
        text = recommend_evolve_config(task="optimize sorting", tier=tier)  # type: ignore[arg-type]
        cfg_file = tmp_path / f"oe-{tier}.yaml"
        cfg_file.write_text(text, encoding="utf-8")
        oe = OpenEvolveConfig.from_yaml(cfg_file)
        assert oe.max_iterations > 0
        assert len(oe.llm.models) == 1


def test_recommend_legion_spec_and_example_load_in_upstream_legion(tmp_path: Path) -> None:
    pytest.importorskip("legion")
    for tier in ("quick", "standard", "deep"):
        text = recommend_legion_spec(task="solve math problems", backend="docker", tier=tier)  # type: ignore[arg-type]
        spec_file = tmp_path / f"legion-{tier}.yaml"
        spec_file.write_text(text, encoding="utf-8")
        info = validate_legion_spec(spec_file)
        assert info["backend"] == "docker"
        assert info["has_board"] is True
        assert info["agent_count"] >= 2

    starter = Path(__file__).resolve().parents[1] / "examples" / "legion-starter" / "spec.yaml"
    info = validate_legion_spec(starter)
    assert info["name"] == "starter-team"
    assert info["roles"] == ["planner", "solver"]
    assert info["agent_count"] == 3
