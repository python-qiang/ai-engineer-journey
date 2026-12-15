"""Shared fixtures: services on the scripted model (codebase_intel.testing), in-process or as a real uvicorn process.

No test calls a model. The built-in httpx repository needs its clone (CODEBASE_INTEL_REPOS_DIR); the call graph
is built from it once per process.
"""

import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from codebase_intel.api.http import create_app
from codebase_intel.api.security import (
    Accounts,
    KeyStore,
    RateLimiter,
    Security,
    StreamTokens,
    UsageStore,
)
from codebase_intel.runtime.actions import CommentStore
from codebase_intel.runtime.harness import TaskStore
from codebase_intel.runtime.repos import RepoService, RepoStore
from codebase_intel.runtime.service import ProductService
from codebase_intel.runtime.tasks import TaskService
from codebase_intel.testing import scripted_agent
from fastapi.testclient import TestClient

APP_ROOT = Path(__file__).resolve().parents[1]
COMMENT_QUESTION = "分析 Client.send 的影响, 然后发一条评论"
IMPACT_QUESTION = "改了 Client.send 会影响什么?"


class Env:
    """A service on the scripted model in a temporary directory, called in-process (TestClient).
    auth=True: three keys (alice, bob: user; ops: admin)."""

    def __init__(
        self,
        data: Path,
        auth=True,
        model_delay=0.2,
        daily_tokens=10**9,
        max_running=5,
        burst=1000,
        ttl=60,
        cors=("http://localhost:3000",),
        workers=8,
        max_queue=64,
        session_ttl=3600,
        login_burst=5,
    ):
        self.dir = data
        self.comments = CommentStore(data / "comments.sqlite")
        agent = scripted_agent(self.comments, model_delay=model_delay)
        self.security = (
            Security(
                keys=KeyStore(data / "keys.sqlite"),
                limiter=RateLimiter(per_minute=60, burst=burst),
                usage=UsageStore(data / "usage.sqlite"),
                streams=StreamTokens(secrets.token_bytes(32), ttl=ttl),
                daily_tokens=daily_tokens,
                max_running=max_running,
                accounts=Accounts(data / "accounts.sqlite", session_ttl=session_ttl),
                login_limiter=RateLimiter(per_minute=10, burst=login_burst),
            )
            if auth
            else None
        )
        self.repos = RepoService(RepoStore(data / "repos.sqlite"), agent)
        self.tasks = TaskService(
            TaskStore(data / "tasks.sqlite", wal=True),
            data / "checkpoints.sqlite",
            self.repos,
            agent,
            workers=workers,
            max_queue=max_queue,
            usage_hook=self.security.usage.add if auth else None,
        )
        self.app = create_app(
            ProductService(lambda: None, "unused"),
            self.repos,
            self.tasks,
            security=self.security,
            cors_origins=cors,
            max_body_size=64 * 1024,
        )
        self.client = TestClient(self.app, raise_server_exceptions=False)
        if auth:
            self.alice = self.security.keys.issue("alice")
            self.bob = self.security.keys.issue("bob")
            self.admin = self.security.keys.issue("ops", "admin")

    @staticmethod
    def h(key):
        return {"Authorization": f"Bearer {key}"}

    def submit(self, key=None, question=COMMENT_QUESTION) -> str:
        r = self.client.post(
            "/v1/repos/httpx/tasks",
            json={"question": question},
            headers=self.h(key) if key else {},
        )
        assert r.status_code == 202, r.text
        return r.json()["id"]

    def wait(
        self,
        task_id,
        statuses=("succeeded", "failed", "cancelled", "awaiting_input"),
        timeout=60,
    ):
        deadline = time.monotonic() + timeout
        while self.tasks.get(task_id)["status"] not in statuses:
            assert time.monotonic() < deadline, self.tasks.get(task_id)["status"]
            time.sleep(0.05)
        return self.tasks.get(task_id)

    def close(self):
        self.tasks.executor.shutdown(wait=True)
        self.repos.executor.shutdown(wait=True)


@pytest.fixture
def env_factory(tmp_path):
    made = []

    def make(**kwargs):
        data = tmp_path / f"env{len(made)}"
        data.mkdir()
        e = Env(data, **kwargs)
        made.append(e)
        return e

    yield make
    for e in made:
        e.close()


# ---------- a real uvicorn process ----------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """`uvicorn codebase_intel.testing:fake_app --factory` in a subprocess, auth off unless SERVICE_AUTH=on."""

    def __init__(self, data: Path, port: int | None = None, args=(), **env):
        self.data, self.port, self.args = data, port or free_port(), tuple(args)
        self.env = {
            "SERVICE_AUTH": "off",
            "SERVICE_DATA_DIR": str(data),
            **{k: str(v) for k, v in env.items()},
        }
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc = None
        self.start()

    def start(self):
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "codebase_intel.testing:fake_app",
            "--factory",
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            *self.args,
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=APP_ROOT,
            env={**os.environ, "PYTHONPATH": str(APP_ROOT), **self.env},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(self.proc.stderr.read().decode()[-2000:])
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def kill(self):
        self.proc.send_signal(signal.SIGKILL)
        self.proc.wait()

    def stop(self, timeout=30) -> float:
        """SIGTERM and wait; returns the seconds the process took to exit."""
        if self.proc.poll() is not None:
            return 0.0
        start = time.monotonic()
        self.proc.terminate()
        try:
            self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return time.monotonic() - start

    def submit(self, question=IMPACT_QUESTION, repo="httpx") -> str:
        r = httpx.post(
            f"{self.url}/v1/repos/{repo}/tasks", json={"question": question}, timeout=30
        )
        r.raise_for_status()
        return r.json()["id"]


@pytest.fixture
def server_factory(tmp_path):
    servers = []

    def make(args=(), **env):
        s = Server(tmp_path / f"server{len(servers)}", args=args, **env)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.stop()


def read_sse(url: str, headers=None, stop_after=None, timeout=120) -> list[dict]:
    """Minimal SSE parser: a blank line ends an event; `:` lines are comments (keep-alive pings)."""
    events, current = [], {}
    with httpx.stream("GET", url, headers=headers or {}, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line == "":
                if "event" in current or "data" in current:
                    if "data" in current:
                        current["data"] = json.loads(current["data"])
                    events.append(current)
                    if current.get("event") == "end" or (
                        stop_after and len(events) >= stop_after
                    ):
                        break
                current = {}
                continue
            if line.startswith(":"):
                continue
            name, _, value = line.partition(":")
            current[name] = value.removeprefix(" ")
    return events
