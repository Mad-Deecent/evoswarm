"""Local temporary-directory sandbox backend (zero Docker or cluster setup)."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import tempfile
from pathlib import Path

from evoswarm.sandboxes.base import SandboxExecResult


class LocalSandbox:
    """Isolated temp workspace running commands in a subprocess group."""

    supports_host_loopback = True

    def __init__(self, *, session_id: str, workdir: str = "") -> None:
        self.session_id = session_id
        self._explicit_workdir = workdir
        self.workdir = workdir
        self._tmpdir: str | None = None

    def host_url(self, url: str) -> str:
        return url

    async def start(self) -> None:
        if self._explicit_workdir:
            Path(self._explicit_workdir).mkdir(parents=True, exist_ok=True)
            self.workdir = self._explicit_workdir
            return
        self._tmpdir = tempfile.mkdtemp(prefix="evoswarm-")
        self.workdir = self._tmpdir

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> SandboxExecResult:
        if not self.workdir:
            raise RuntimeError("LocalSandbox is not started")
        target_cwd = cwd or self.workdir
        Path(target_cwd).mkdir(parents=True, exist_ok=True)
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=target_cwd,
            env=run_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=float(timeout_sec) if timeout_sec is not None else None,
            )
            return SandboxExecResult(
                return_code=int(proc.returncode or 0),
                stdout=stdout_b.decode("utf-8", errors="replace"),
                stderr=stderr_b.decode("utf-8", errors="replace"),
            )
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            return SandboxExecResult(return_code=124, stdout="", stderr="command timed out")

    async def stop(self) -> None:
        if self._tmpdir is not None:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
            self._tmpdir = None
