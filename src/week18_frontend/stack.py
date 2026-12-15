"""The product stack for the week 18 experiments: scripted-model backend (uvicorn) + Next.js production server.

Both run as real processes on fixed local ports. The backend can be killed (-9) and restarted on the same data,
like a crash; `browser(script, config)` runs one of the Playwright measurement scripts in apps/web/e2e/measure/.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "apps" / "web"
APP = ROOT / "apps" / "codebase-intel"
RESULTS = ROOT / "devenv_temp" / "test_results" / "week18"
API_PORT, WEB_PORT = 18117, 18100
CHROME = Path.home() / ".cache/ms-playwright/chromium-1223/chrome-linux64/chrome"
USER, PASSWORD = "web", "stack-only password"
# the signed-in Stack's cookies, passed to every browser script (19a)
SESSION_COOKIES: list[dict] = []


def wait_http(url: str, proc, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(
                proc.stderr.read().decode()[-2000:]
                if proc.stderr
                else "exited, see the log"
            )
        time.sleep(0.1)
    raise RuntimeError(f"{url} did not come up")


def stop(proc, sig=signal.SIGTERM):
    if proc and proc.poll() is None:
        os.killpg(proc.pid, sig)
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def build_web(**env) -> None:
    r = subprocess.run(
        ["npm", "run", "build"],
        cwd=WEB,
        env={
            **os.environ,
            "NEXT_PUBLIC_BACKEND_URL": f"http://127.0.0.1:{API_PORT}",
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    if r.returncode:
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-2000:])


class Stack:
    """real=True: the real composition root (codebase_intel.main:app, PRODUCT_MODEL) instead of the scripted model."""

    def __init__(self, name: str, auth=True, real=False, **fake_env):
        self.data = ROOT / "devenv_temp" / f"service-{name}"
        self.auth = auth
        self.real = real
        self.fake_env = {k: str(v) for k, v in fake_env.items()}
        self.api = f"http://127.0.0.1:{API_PORT}"
        self.web = f"http://127.0.0.1:{WEB_PORT}"
        self.backend = self.next = None

    def _env(self):
        return {
            **os.environ,
            "PYTHONPATH": str(APP),
            "SERVICE_DATA_DIR": str(self.data),
        }

    def start_backend(self):
        self.backend = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                *(
                    ["codebase_intel.main:app"]
                    if self.real
                    else ["codebase_intel.testing:fake_app", "--factory"]
                ),
                "--host",
                "127.0.0.1",
                "--port",
                str(API_PORT),
            ],
            cwd=APP,
            env={
                **self._env(),
                "SERVICE_AUTH": "on" if self.auth else "off",
                "SERVICE_CORS_ORIGINS": self.web,
                **self.fake_env,
            },
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        wait_http(self.api + "/health", self.backend)

    def kill_backend(self):
        stop(self.backend, signal.SIGKILL)

    def __enter__(self):
        if self.data.exists():
            shutil.rmtree(self.data)
        self.data.mkdir(parents=True)
        # 19a: the BFF holds no key any more; a web user is created and signed in, and its session cookie is used
        # by submit() and handed to the browser scripts (browser() reads SESSION_COOKIES)
        if self.auth:
            subprocess.run(
                [sys.executable, "-m", "codebase_intel.main", "add-user", USER],
                cwd=APP,
                env=self._env(),
                input=PASSWORD + "\n",
                capture_output=True,
                text=True,
                check=True,
            )
        self.start_backend()
        RESULTS.mkdir(parents=True, exist_ok=True)
        # the Next.js server log (server component errors land here); one file per stack name
        self.next_log = open(RESULTS / f"next-{self.data.name}.log", "w")
        self.next = subprocess.Popen(
            ["npm", "run", "start:standalone"],
            cwd=WEB,
            env={
                **os.environ,
                "NEXT_TELEMETRY_DISABLED": "1",
                # 19c: the standalone server the Docker image runs
                "HOSTNAME": "127.0.0.1",
                "PORT": str(WEB_PORT),
                "BACKEND_URL": self.api,
                # Python's cookie jar sends a Secure cookie only over https; the browser accepts it on 127.0.0.1
                "SESSION_COOKIE_SECURE": "0",
            },
            stdout=self.next_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        wait_http(self.web + "/login", self.next)
        self.client = httpx.Client(
            base_url=self.web, headers={"origin": self.web}, timeout=30
        )
        if self.auth:
            self.client.post(
                "/api/auth/login", json={"username": USER, "password": PASSWORD}
            ).raise_for_status()
            SESSION_COOKIES[:] = [
                {"name": c.name, "value": c.value, "url": self.web}
                for c in self.client.cookies.jar
            ]
        return self

    def __exit__(self, *exc):
        SESSION_COOKIES.clear()
        self.client.close()
        stop(self.next)
        self.next_log.close()
        stop(self.backend)
        shutil.rmtree(self.data, ignore_errors=True)

    def submit(self, question="改了 Client.send 会影响什么?") -> str:
        """429 (the per-user limit of running tasks) is waited out: earlier scenario tasks may still be finishing."""
        for _ in range(60):
            r = self.client.post(
                "/api/v1/repos/httpx/tasks",
                json={"question": question},
            )
            if r.status_code != 429:
                break
            time.sleep(0.5)
        r.raise_for_status()
        return r.json()["id"]

    def stored_events(self, task_id) -> list[dict]:
        sys.path.insert(0, str(APP))
        from codebase_intel.runtime.harness import TaskStore
        from codebase_intel.runtime.tasks import PUBLIC_EVENTS

        store = TaskStore(self.data / "tasks.sqlite")
        events = [
            e
            for e in store.events_after(task_id, limit=None)
            if e["type"] in PUBLIC_EVENTS
        ]
        store.conn.close()
        return events


def browser(script: str, config: dict, timeout=600) -> dict:
    """Runs apps/web/e2e/measure/<script>.mjs with the config as JSON; the script prints one JSON line."""
    r = subprocess.run(
        [
            "node",
            f"e2e/measure/{script}.mjs",
            json.dumps({"chrome": str(CHROME), "cookies": SESSION_COOKIES, **config}),
        ],
        cwd=WEB,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if r.returncode:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-3000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def browser_start(script: str, config: dict) -> subprocess.Popen:
    """Like browser(), but returns at once so the caller can break things while the page is open."""
    return subprocess.Popen(
        [
            "node",
            f"e2e/measure/{script}.mjs",
            json.dumps({"chrome": str(CHROME), "cookies": SESSION_COOKIES, **config}),
        ],
        cwd=WEB,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def browser_result(proc: subprocess.Popen, timeout=600) -> dict:
    out, err = proc.communicate(timeout=timeout)
    if proc.returncode:
        raise RuntimeError(out[-2000:] + err[-3000:])
    return json.loads(out.strip().splitlines()[-1])
