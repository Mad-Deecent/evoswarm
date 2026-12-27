"""evoswarm — declarative entryway to Legion, Msgboard, and sandboxes, with OpenEvolve bolt-on."""

from evoswarm.board import BoardEndpoint, EvoSwarmBoard
from evoswarm.evaluators.sandboxed import SandboxedEvaluator, check_evaluator_parity
from evoswarm.evolve_bridge import build_openevolve_config, run_evolve
from evoswarm.generators.pi_agent import PiAgentFactory, PiAgentLLM
from evoswarm.generators.swarm import SwarmFactory, SwarmLLM
from evoswarm.generators.vllm_openai import VLLMOpenAIFactory, VLLMOpenAILLM
from evoswarm.legion_bridge import (
    recommend_evolve_config,
    recommend_legion_spec,
    run_legion_spec,
    validate_legion_spec,
)
from evoswarm.proxy import HostLLMProxy
from evoswarm.sandboxes import (
    DockerSandbox,
    LocalSandbox,
    SandboxBackend,
    SandboxExecResult,
    SubstrateSandbox,
    make_sandbox,
)

__all__ = [
    "BoardEndpoint",
    "DockerSandbox",
    "EvoSwarmBoard",
    "HostLLMProxy",
    "LocalSandbox",
    "PiAgentFactory",
    "PiAgentLLM",
    "SandboxBackend",
    "SandboxExecResult",
    "SandboxedEvaluator",
    "SubstrateSandbox",
    "SwarmFactory",
    "SwarmLLM",
    "VLLMOpenAIFactory",
    "VLLMOpenAILLM",
    "build_openevolve_config",
    "check_evaluator_parity",
    "make_sandbox",
    "recommend_evolve_config",
    "recommend_legion_spec",
    "run_evolve",
    "run_legion_spec",
    "validate_legion_spec",
]
