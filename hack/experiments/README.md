# Experimental Harnesses (`hack/experiments/`)

This directory tracks the exact Python drivers used for our benchmark and optimization experiments under version control so every positive, negative, and null result is auditable and tied to a git commit.

## What Uses Core `evoswarm` vs. What Is Experimental Harness Glue

Transparency matters — do not confuse these scripts with the core `evoswarm` search loop:

- **Core `evoswarm` components actually exercised by these runs:**
  - `evoswarm.evaluators.binary_fuse.BinaryFuseEvaluator` (official `binary-fuse-eval-v1` sandbox grading)
- **Experimental glue living here in `hack/experiments/` (not yet consolidated into core):**
  - `run_bff_swarm.py` — parallel `ThreadPoolExecutor` C99 patch loop with interleaved paired side-by-side profiling and `BinaryFuseEvaluator` promotion checks.
  - `verify_bff_head_to_head.py` — sequential head-to-head `BinaryFuseEvaluator` re-verification CLI comparing reference, parent, and candidate headers on `train` (and optional `final` when enabled by the evaluator).
  - `run_caveman_ab.py` — self-contained single-variable prompt compression A/B runner (`standard` vs. terse `"caveman style"` thinking instructions) on unmodified `circle_packing`.
  - `test_caveman_ab.py` — offline unit tests for schedule reproducibility, single-variable prompt diff, summary math, and exact paired sign-flip p-values.

## Environment Variables (No Hardcoded Cluster Addresses)

| Variable | Default | Purpose |
| --- | --- | --- |
| `ATE_ATESPACE` | `"default"` | Sandbox namespace passed to `kubectl-ate` |
| `EVOSWARM_TASK_DIR` | `./circle_packing` | Path to unmodified benchmark task (`initial_program.py`, `evaluator.py`) |

## Offline Tests

```bash
uv run pytest hack/experiments/test_caveman_ab.py -v
```
