"""Long tasks over SSE against a real uvicorn process: event shape, reconnect without loss or duplicates,
classified failures, cooperative cancel."""

import itertools
import json
import threading
import time

import httpx
from conftest import read_sse


def test_event_stream_shape(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=0.2, FAKE_TOKEN_DELAY=0.0)
    task = s.submit()
    events = read_sse(f"{s.url}/v1/tasks/{task}/events")
    kinds = [e["event"] for e in events]
    ids = [int(e["id"]) for e in events]
    tokens = "".join(e["data"]["text"] for e in events if e["event"] == "token")
    result = next(e["data"] for e in events if e["event"] == "result")
    assert kinds[-1] == "end" and events[-1]["data"]["status"] == "succeeded"
    assert all(a < b for a, b in itertools.pairwise(ids))
    assert {"status", "model_start", "tool_start", "step", "token", "result"} <= set(
        kinds
    )
    assert kinds.index("result") < kinds.index("end")
    assert tokens == result["answer"]
    assert len(result["evidence"]) == 1
    assert "error" not in kinds


def test_reconnect_with_last_event_id_loses_nothing(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=0.3, FAKE_TOKEN_DELAY=0.01)
    task = s.submit()
    url = f"{s.url}/v1/tasks/{task}/events"
    first = read_sse(url, stop_after=20)
    time.sleep(1)
    second = read_sse(url, headers={"Last-Event-ID": first[-1]["id"]})
    replay = read_sse(url)
    got = [e["id"] for e in first + second]
    assert len(got) == len(set(got)), "no duplicates"
    assert got == [e["id"] for e in replay], "nothing missing, same order"
    after = read_sse(f"{url}?after={first[9]['id']}")
    assert after[0]["id"] == first[10]["id"]


def test_model_failure_is_a_classified_failure_event(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.0, FAKE_ERROR_AT=2)
    task = s.submit()
    events = read_sse(f"{s.url}/v1/tasks/{task}/events")
    failure = next(e["data"] for e in events if e["event"] == "failure")
    assert events[-1]["event"] == "end" and events[-1]["data"]["status"] == "failed"
    assert failure["error_type"] == "model-quota-exhausted"
    assert not any(e["event"] == "error" for e in events), "raw errors stay internal"
    assert "usage limit" not in str(events), "exception text is not pushed"
    r = httpx.get(f"{s.url}/v1/tasks/nope/events")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/problem+json")


def test_cancel_while_the_answer_streams(server_factory):
    """Stop during the last model call: it is abandoned, not streamed (and paid for) to the end."""
    s = server_factory(FAKE_MODEL_DELAY=0.1, FAKE_TOKEN_DELAY=0.05)
    task = s.submit()
    url = f"{s.url}/v1/tasks/{task}/events"
    kinds, start, status = [], None, None
    with httpx.stream("GET", url, timeout=60) as r:
        for line in r.iter_lines():
            if line.startswith("event: "):
                kinds.append(line[7:])
                if kinds[-1] == "token" and start is None:
                    start = time.monotonic()
                    httpx.post(f"{s.url}/v1/tasks/{task}/cancel")
            elif line.startswith("data: ") and kinds and kinds[-1] == "end":
                status = json.loads(line[6:])["status"]
                break
    assert status == "cancelled"
    assert time.monotonic() - start < 3, (
        "a 240-token answer at 50 ms each would take 12 s"
    )
    assert kinds.count("token") < 100


def test_cancel_stops_between_steps(server_factory):
    s = server_factory(FAKE_MODEL_DELAY=1.0, FAKE_TOKEN_DELAY=0.01)
    task = s.submit()
    timer = {}

    def cancel_soon():
        time.sleep(1.5)
        timer["t"] = time.monotonic()
        timer["status"] = httpx.post(f"{s.url}/v1/tasks/{task}/cancel").json()["status"]

    threading.Thread(target=cancel_soon).start()
    events = read_sse(f"{s.url}/v1/tasks/{task}/events")
    statuses = [e["data"]["to"] for e in events if e["event"] == "status"]
    assert timer["status"] == "cancelling"
    assert statuses[-1] == "cancelled"
    assert events[-1]["data"]["status"] == "cancelled"
    assert time.monotonic() - timer["t"] < 5, "waits for the step in flight, not longer"
    again = httpx.post(f"{s.url}/v1/tasks/{task}/cancel").json()["status"]
    assert again == "cancelled"
