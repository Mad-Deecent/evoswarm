# evoswarm

A clean entryway to **[Legion](https://github.com/huggingface/legion)**, **[Msgboard](https://github.com/huggingface/msgboard)**, and sandboxed coding-agent swarms — with **[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)** as a first-class bolt-on and an optional **MCP server**.

It does **not** invent a new swarm schema or reimplement OpenEvolve:
- Swarms use **Legion's native `spec.yaml`** 1:1 (including per-role overrides for models, endpoints, limits, and environments).
- Evolution uses **OpenEvolve's native `initial_program` + `evaluator.py` + `config.yaml`** 1:1, so your own code and all upstream OpenEvolve examples work out of the box.

> [!WARNING]
> **Upstream stability:** `evoswarm` pins git commits of **[huggingface/legion](https://github.com/huggingface/legion)** (`0a195b7c`) and **[openevolve](https://github.com/algorithmicsuperintelligence/openevolve)** (`d3061981`). Both — especially Legion — are fast-moving, pre-1.0 projects whose config schemas and internal APIs change frequently. Expect breaking changes in this repo as upstream evolves.

## Getting Started

**Prerequisites:** Python 3.12+, [`uv`](https://docs.astral.sh/uv/), Docker Desktop (for `--sandbox docker` and Legion swarms), and either a local OpenAI-compatible model server or an API key.

### 1. Clone and install

```bash
git clone https://github.com/Mad-Deecent/evoswarm.git && cd evoswarm
uv sync --extra dev --extra legion --extra mcp
```

*(If you only want the OpenEvolve bolt-on without Legion, Msgboard, or MCP, `uv sync --extra dev` is enough.)*

### 2. Pull (or build) the sandbox image

The image is multi-arch (`amd64` + Apple Silicon `arm64`) with Node 24, Pi `1.5.0`, Python 3, and `git`:

```bash
docker pull ghcr.io/mad-deecent/evoswarm-sandbox:latest
# Or build locally:
docker compose build sandbox
```

### 3. Start a local model (example: SmolSwarm-9B)

[SmolSwarm-9B](https://huggingface.co/HuggingFaceSwarms/SmolSwarm-9B-GGUF) is trained specifically for multi-agent swarms and runs comfortably on a MacBook with `llama.cpp` (`Q4_K_M`, ~6 GB):

```bash
llama-server -hf HuggingFaceSwarms/SmolSwarm-9B-GGUF:Q4_K_M \
  --alias smolswarm-9b --jinja --ctx-size 32768 --port 8000
```

Prefer another backend? Point `--base-url` at Ollama (`http://localhost:11434/v1`), LM Studio, vLLM, OpenRouter, or `https://api.openai.com/v1` with `OPENAI_API_KEY`.

### 4. Run your first sandboxed evolution

```bash
uv run evoswarm init ./demo --template evolve-quickstart
uv run evoswarm evolve demo/initial_program.py demo/evaluator.py \
  --config demo/config.yaml \
  --mode pi --sandbox docker --msgboard \
  --base-url http://localhost:8000/v1 \
  --model smolswarm-9b --no-thinking \
  --iterations 6 --max-token-budget 100000 \
  --out-dir runs/demo
```

- **Outputs:** `runs/demo/summary.json` (score, tokens, wall time), `runs/demo/best/best_program.py` (winning code), and `runs/demo/logs/` (full run log).
- **Zero-secret sandboxes & hard budgets:** On `local` and `docker` (or whenever `--max-token-budget` is set), `evoswarm` starts a host-side proxy (`HostLLMProxy`) and routes all `vllm`, `pi`, fallback, and swarm synthesizer calls through it. API keys never enter containers (they only see `EMPTY`), and `--max-token-budget` enforces atomic reservations across both JSON and SSE streaming responses.
- **Evaluator isolation:** `--eval-sandbox` defaults to `auto`, automatically mirroring `--sandbox` (`docker` runs evaluators in `--network none` containers; `substrate` runs in gVisor sandboxes; `local` runs on the host).
- **Tip — persistent board:** If you want a long-lived Msgboard across runs, run `docker compose --profile board up -d msgboard` (serves on `http://127.0.0.1:8765`).

## 3 Ways to Use It

### 1. Run a Legion Agent Swarm (1:1 `spec.yaml`)

Point at OpenAI, OpenRouter, Ollama, or any local OpenAI-compatible server:

```bash
# Generate a starter Legion spec.yaml for your task and budget tier (quick | standard | deep)
evoswarm recommend "solve and cross-check competition math problems" \
  --kind legion --backend docker --tier standard > spec.yaml

evoswarm swarm validate spec.yaml
evoswarm swarm run spec.yaml --prompt "Start collaborating on #general."
```

Switch `environment.backend` between `docker`, `podman`, or `substrate` (for Agent Substrate gVisor sandboxes).

### 2. Evolve Your Own Algorithm (1:1 OpenEvolve)

```bash
evoswarm init ./my-problem --template evolve-quickstart
evoswarm evolve my-problem/initial_program.py my-problem/evaluator.py \
  --config my-problem/config.yaml \
  --mode vllm            # or: pi | swarm
  --sandbox local        # or: docker | substrate
  --msgboard
```

| Mode | What it does |
| --- | --- |
| `vllm` | Fast single-shot code generation (OpenAI-compatible / vLLM, with `--enable-thinking` / `--no-thinking`). |
| `pi` | Multi-turn Pi coding agent that edits and verifies your file inside a sandbox (falls back to a single-shot rewrite if it exits without editing). |
| `swarm` | Parallel Pi specialists (`refiner`, `explorer`, `critic` by default) collaborating over `msgboard`, synthesized with optional `--synthesizer-model` and competitive selection (`--select-best`) so the best verified candidate wins. |

You can also import the factories directly into existing OpenEvolve Python code:

```python
from openevolve.api import run_evolution
from openevolve.config import Config
from evoswarm import PiAgentFactory

cfg = Config.from_yaml("config.yaml")
cfg.llm.models[0].init_client = PiAgentFactory(
    program_filename="initial_program.py",
    sandbox_backend="local",
)
result = run_evolution("initial_program.py", "evaluator.py", config=cfg)
```

### 3. Connect via MCP

Run `evoswarm mcp` (requires `evoswarm[mcp]`) from your IDE or coordinator agent to expose:
- `recommend_config` — generate a starter Legion `spec.yaml` or OpenEvolve `config.yaml`
- `validate_legion_spec` — check a Legion spec before running
- `start_swarm` / `start_evolve` — launch runs in the background
- `read_board` / `run_status` / `stop_run` — monitor Msgboard notes, inspect status, or cancel

Example MCP client config (Claude Code, Cursor, Codex, Antigravity):

```json
{
  "mcpServers": {
    "evoswarm": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/evoswarm", "evoswarm", "mcp"]
    }
  }
}
```

## Sandbox Backends

| Backend | Best for | Setup |
| --- | --- | --- |
| `local` | Fast iteration on trusted code only | None (temp dir with sanitized env; no filesystem/network boundary) |
| `docker` | Safer container isolation | Docker Desktop or Podman |
| `substrate` | Large-scale gVisor sandboxes with actor JWTs | Set `EVOSWARM_ATESPACE` and `EVOSWARM_ACTOR_ROUTER_HOST` |

`evoswarm evolve --sandbox substrate` works standalone out of the box. Using `environment.backend: substrate` inside `legion launch` currently requires the `Mad-Deecent/legion` fork (`feat/substrate-environment`) until upstream Legion adds third-party environment entry points.

## Upstream Benchmarks

Instead of hardcoding toy puzzles, `scripts/upstream_battery.py` fetches pinned examples straight from upstream OpenEvolve (`function_minimization`, `circle_packing`, `algotune/*`, `alphaevolve_math_problems/*`, `rust_adaptive_sort`) and upstream Legion (`smallmath`, `s3-maze`, `aops-math`, `programbench`):

```bash
python scripts/upstream_battery.py list
python scripts/upstream_battery.py fetch openevolve function_minimization
python scripts/upstream_battery.py fetch legion smallmath
```

## Credits

- **[Hugging Face Legion](https://github.com/huggingface/legion)** & **[Msgboard](https://github.com/huggingface/msgboard)** — multi-agent spec, harnesses, and peer message board.
- **[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)** (`Apache-2.0`) — the evolutionary engine behind `evoswarm evolve`.
- **[SwarmEvolve](https://arxiv.org/abs/2611.08483)** — inspiration for specialist roles and concise note synthesis.
- **[Pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent)** — coding agent running inside sandboxes.

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). Applies to `evoswarm`'s bridge code only; upstream projects keep their own licenses.
