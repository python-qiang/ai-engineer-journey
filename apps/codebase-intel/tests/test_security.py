"""Authentication, object-level authorization (BOLA), roles, body size, stream tokens, rate and usage limits, CORS."""

import time

import pytest
from conftest import COMMENT_QUESTION


def stream_status(client, task_id, token) -> int:
    with client.stream("GET", f"/v1/tasks/{task_id}/events?stream_token={token}") as r:
        return r.status_code


def ws_close_code(client, path, headers=None):
    try:
        with client.websocket_connect(path, headers=headers or {}) as ws:
            ws.receive_json()
    except Exception as e:  # noqa: BLE001 - the close code is what the test reads
        return getattr(e, "code", repr(e))
    return None


@pytest.fixture
def env(env_factory):
    return env_factory()


def test_authentication(env):
    c, h = env.client, env.h
    revoked = env.security.keys.issue("carol")
    env.security.keys.revoke(revoked.split("_")[1])
    bad_secret = env.alice.rsplit("_", 1)[0] + "_" + "x" * 43
    assert c.get("/v1/repos").status_code == 401
    assert c.get("/v1/repos", headers=h("abc")).status_code == 401
    assert c.get("/v1/repos", headers=h(bad_secret)).status_code == 401
    assert c.get("/v1/repos", headers=h(revoked)).status_code == 401
    assert c.get("/v1/repos", headers={"X-API-Key": env.alice}).status_code == 200


def test_other_users_tasks_look_like_missing_ones(env):
    c, h = env.client, env.h
    task = env.submit(env.alice)
    env.wait(task, ("awaiting_input",))
    assert c.get(f"/v1/tasks/{task}", headers=h(env.alice)).status_code == 200
    bob = h(env.bob)
    assert c.get(f"/v1/tasks/{task}", headers=bob).status_code == 404
    assert c.get(f"/v1/tasks/{task}/events", headers=bob).status_code == 404
    assert c.post(f"/v1/tasks/{task}/cancel", headers=bob).status_code == 404
    assert (
        c.post(
            f"/v1/tasks/{task}/decision",
            json={"decisions": [{"type": "approve"}]},
            headers=bob,
        ).status_code
        == 404
    )
    assert c.post(f"/v1/tasks/{task}/stream-token", headers=bob).status_code == 404
    assert c.get("/v1/tasks/0123456789abcdef", headers=bob).status_code == 404
    assert ws_close_code(c, f"/v1/tasks/{task}/ws", bob) == 4404
    assert ws_close_code(c, f"/v1/tasks/{task}/ws") == 4401


def test_local_import_needs_admin(env, tmp_path, monkeypatch):
    from codebase_intel.runtime import repos

    (tmp_path / "r" / "pkg").mkdir(parents=True)
    (tmp_path / "r" / "pkg" / "m.py").write_text("def f():\n    return 1\n")
    monkeypatch.setattr(repos, "ALLOWED_ROOTS", (tmp_path,))
    body = {"source": {"type": "local", "path": str(tmp_path / "r")}, "package": "pkg"}
    c = env.client
    assert c.post("/v1/repos", json=body, headers=env.h(env.alice)).status_code == 403
    assert c.post("/v1/repos", json=body, headers=env.h(env.admin)).status_code == 202


def test_body_over_limit_is_413(env):
    r = env.client.post(
        "/v1/repos/httpx/tasks",
        json={"question": "x" * (1024 * 1024)},
        headers=env.h(env.alice),
    )
    assert r.status_code == 413


def test_stream_tokens(env, env_factory):
    c = env.client
    task = env.submit(env.alice)
    other = env.submit(env.bob)
    token = c.post(f"/v1/tasks/{task}/stream-token", headers=env.h(env.alice)).json()[
        "token"
    ]
    forged = token[:-4] + ("0000" if not token.endswith("0000") else "1111")
    assert stream_status(c, task, token) == 200
    assert stream_status(c, task, forged) == 401
    assert stream_status(c, other, token) == 401
    short = env_factory(ttl=1)
    t2 = short.submit(short.alice)
    tok2 = short.client.post(
        f"/v1/tasks/{t2}/stream-token", headers=short.h(short.alice)
    ).json()["token"]
    time.sleep(2.2)
    assert stream_status(short.client, t2, tok2) == 401


def test_keys_are_stored_hashed(env):
    raw = (env.dir / "keys.sqlite").read_bytes()
    assert env.alice.split("_", 2)[2].encode() not in raw
    assert env.alice.split("_")[1].encode() in raw


def test_request_rate_limit_is_per_key(env_factory):
    env = env_factory(burst=20)
    codes = [
        env.client.get("/v1/repos", headers=env.h(env.alice)).status_code
        for _ in range(30)
    ]
    assert codes.count(429) > 0 and codes.index(429) >= 20
    assert env.client.get("/v1/repos", headers=env.h(env.bob)).status_code == 200


def test_daily_token_quota(env_factory):
    env = env_factory(daily_tokens=1000)
    env.security.usage.add("alice", 1000)
    q = {"question": COMMENT_QUESTION}
    r = env.client.post("/v1/repos/httpx/tasks", json=q, headers=env.h(env.alice))
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    ok = env.client.post("/v1/repos/httpx/tasks", json=q, headers=env.h(env.bob))
    assert ok.status_code == 202


def test_running_task_limit(env_factory):
    env = env_factory(model_delay=2.0, max_running=2)
    first = [env.submit(env.alice) for _ in range(2)]
    q = {"question": COMMENT_QUESTION}
    r = env.client.post("/v1/repos/httpx/tasks", json=q, headers=env.h(env.alice))
    assert r.status_code == 429
    for t in first:
        env.wait(t, ("awaiting_input",))
    r = env.client.post("/v1/repos/httpx/tasks", json=q, headers=env.h(env.alice))
    assert r.status_code == 202, "tasks waiting for a human do not count as running"


def test_cors_is_not_authorization(env):
    c = env.client
    allowed = c.get(
        "/v1/repos",
        headers={**env.h(env.alice), "Origin": "http://localhost:3000"},
    )
    other = c.get(
        "/v1/repos", headers={**env.h(env.alice), "Origin": "https://evil.example"}
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert other.status_code == 200, "the server still answers"
    assert "access-control-allow-origin" not in other.headers, "the browser hides it"
