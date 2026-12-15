"""Human approval of the side-effect tool (post_review_comment), over REST + SSE and over WebSocket.
A comment is written exactly once on approve / edit, never on reject; a second decision is refused."""

import json
import sqlite3
import threading
import time

import httpx
import pytest
from codebase_intel.testing import COMMENT
from conftest import COMMENT_QUESTION, read_sse
from websockets.sync.client import connect

DECISIONS = {
    "approve": ([{"type": "approve"}], COMMENT),
    "edit": (
        [
            {
                "type": "edit",
                "args": {"change": "12345", "comment": "[已人工修改] " + COMMENT},
            }
        ],
        "[已人工修改] " + COMMENT,
    ),
    "reject": ([{"type": "reject", "message": "这个 change 已经合入"}], None),
}


def comments(server, task_id) -> list[str]:
    conn = sqlite3.connect(server.data / "comments.sqlite")
    rows = conn.execute(
        "SELECT comment FROM comments WHERE task_id = ?", (task_id,)
    ).fetchall()
    conn.close()
    return [r[0] for r in rows]


def wait_status(server, task_id, status, timeout=30):
    deadline = time.monotonic() + timeout
    while httpx.get(f"{server.url}/v1/tasks/{task_id}").json()["status"] != status:
        assert time.monotonic() < deadline
        time.sleep(0.05)


@pytest.mark.parametrize("name", list(DECISIONS))
def test_rest_decision(server_factory, name):
    s = server_factory(FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.0)
    decisions, expected = DECISIONS[name]
    task = s.submit(COMMENT_QUESTION)
    events = []
    listener = threading.Thread(
        target=lambda: events.extend(read_sse(f"{s.url}/v1/tasks/{task}/events"))
    )
    listener.start()
    wait_status(s, task, "awaiting_input")
    r = httpx.post(f"{s.url}/v1/tasks/{task}/decision", json={"decisions": decisions})
    listener.join(60)
    again = httpx.post(
        f"{s.url}/v1/tasks/{task}/decision", json={"decisions": decisions}
    )
    kinds = [e["event"] for e in events]
    assert r.status_code == 202
    assert "interrupt" in kinds and "decision" in kinds
    assert events[-1]["data"]["status"] == "succeeded"
    assert comments(s, task) == ([expected] if expected else [])
    assert again.status_code == 409


def test_websocket_approve_twice_resumes_once(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.0)
    task = s.submit(COMMENT_QUESTION)
    command = {"type": "decision", "decisions": [{"type": "approve"}]}
    frames = []
    url = s.url.replace("http://", "ws://") + f"/v1/tasks/{task}/ws?after=0"
    with connect(url, open_timeout=10) as ws:
        deadline = time.time() + 60
        while time.time() < deadline:
            frame = json.loads(ws.recv(timeout=deadline - time.time()))
            frames.append(frame)
            if frame.get("event") == "interrupt":
                ws.send(json.dumps(command))
                ws.send(json.dumps(command))
            if frame.get("event") == "end":
                break
    kinds = [f.get("event") for f in frames]
    assert kinds[-1] == "end" and frames[-1]["data"]["status"] == "succeeded"
    assert kinds.count("command_error") == 1
    assert comments(s, task) == [COMMENT]


def test_task_without_comment_request_never_waits(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.0)
    task = s.submit("改了 Client.send 会影响什么?")
    events = read_sse(f"{s.url}/v1/tasks/{task}/events")
    assert "interrupt" not in [e["event"] for e in events]
    assert comments(s, task) == []
