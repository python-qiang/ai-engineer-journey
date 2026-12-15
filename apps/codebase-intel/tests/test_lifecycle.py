"""Process lifecycle on a real uvicorn process: kill -9 and restart, graceful shutdown with an SSE client connected,
bounded queue and readiness."""

import sqlite3
import threading
import time

import httpx
import pytest
from codebase_intel.runtime.harness import TaskStore
from codebase_intel.runtime.tasks import PUBLIC_EVENTS
from conftest import COMMENT_QUESTION, read_sse


def stored_events(server, task_id) -> list[dict]:
    store = TaskStore(server.data / "tasks.sqlite")
    events = store.events_after(task_id, limit=None)
    store.conn.close()
    return events


def comment_count(server, task_id) -> int:
    conn = sqlite3.connect(server.data / "comments.sqlite")
    n = conn.execute(
        "SELECT COUNT(*) FROM comments WHERE task_id = ?", (task_id,)
    ).fetchone()[0]
    conn.close()
    return n


class Collector:
    """SSE reader in a thread that keeps what arrived before the server died."""

    def __init__(self, url, last_id=None):
        self.events = []
        self.thread = threading.Thread(
            target=self._read, args=(url, last_id), daemon=True
        )
        self.thread.start()

    def _read(self, url, last_id):
        current = {}
        try:
            headers = {"Last-Event-ID": last_id} if last_id else {}
            with httpx.stream("GET", url, headers=headers, timeout=120) as r:
                for line in r.iter_lines():
                    if line == "":
                        if "event" in current:
                            self.events.append(current)
                            if current["event"] == "end":
                                return
                        current = {}
                    elif not line.startswith(":"):
                        k, _, v = line.partition(":")
                        current[k] = v.removeprefix(" ")
        except httpx.HTTPError:
            pass


@pytest.mark.parametrize("kill_at", [0.4, 1.2, 2.0])
def test_kill_9_and_restart(server_factory, kill_at):
    s = server_factory(FAKE_MODEL_DELAY=0.5, FAKE_TOKEN_DELAY=0.01)
    task = s.submit()
    first = Collector(f"{s.url}/v1/tasks/{task}/events")
    time.sleep(kill_at)
    s.kill()
    first.thread.join(5)
    s.start()
    last = first.events[-1]["id"] if first.events else None
    second = Collector(f"{s.url}/v1/tasks/{task}/events", last)
    second.thread.join(60)
    events = stored_events(s, task)
    public = [str(e["id"]) for e in events if e["type"] in PUBLIC_EVENTS]
    got = [e["id"] for e in first.events + second.events]
    assert events[-1]["type"] == "end" and events[-1]["status"] == "succeeded"
    assert len(got) == len(set(got)), "no duplicates across the restart"
    assert set(public) == set(got), "nothing missing across the restart"


def test_kill_after_approval_posts_the_comment_once(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=1.0, FAKE_TOKEN_DELAY=0.0)
    task = s.submit(COMMENT_QUESTION)
    deadline = time.monotonic() + 30
    while httpx.get(f"{s.url}/v1/tasks/{task}").json()["status"] != "awaiting_input":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    httpx.post(
        f"{s.url}/v1/tasks/{task}/decision", json={"decisions": [{"type": "approve"}]}
    )
    time.sleep(0.5)  # the tool has run; the next model call (1 s) is in flight
    s.kill()
    s.start()
    events = read_sse(f"{s.url}/v1/tasks/{task}/events")
    assert events[-1]["data"]["status"] == "succeeded"
    assert comment_count(s, task) == 1


def test_sigterm_with_sse_client_exits_promptly(server_factory):
    s = server_factory(
        args=("--timeout-graceful-shutdown", "5"),
        FAKE_MODEL_DELAY=3.0,
        SERVICE_SHUTDOWN_GRACE=10,
    )
    task = s.submit()
    Collector(f"{s.url}/v1/tasks/{task}/events")
    time.sleep(1.0)
    seconds = s.stop()
    status = next(
        e["to"] for e in reversed(stored_events(s, task)) if e["type"] == "status"
    )
    assert seconds < 5, "the open SSE stream must not hold the shutdown"
    assert status == "interrupted", "stopped between steps, resumable"
    s.start()
    events = read_sse(f"{s.url}/v1/tasks/{task}/events")
    assert events[-1]["data"]["status"] == "succeeded"


def test_full_queue_is_503_and_not_ready(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=2.0, SERVICE_WORKERS=2, SERVICE_MAX_QUEUE=2)
    assert httpx.get(f"{s.url}/ready").status_code == 200
    codes = [
        httpx.post(f"{s.url}/v1/repos/httpx/tasks", json={"question": "q"}).status_code
        for _ in range(6)
    ]
    assert codes.count(202) == 4 and codes.count(503) == 2
    assert httpx.get(f"{s.url}/ready").status_code == 503
    assert httpx.get(f"{s.url}/health").status_code == 200
