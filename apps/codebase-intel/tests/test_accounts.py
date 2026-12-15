"""19a: password login and per-user sessions (what the BFF stores in its cookie)."""

import time

import pytest
from codebase_intel.api.security import check_password, hash_password
from conftest import COMMENT_QUESTION

PASSWORD = "correct horse battery"


@pytest.fixture
def env(env_factory):
    e = env_factory()
    e.security.accounts.add_user("alice", PASSWORD)
    e.security.accounts.add_user("bob", PASSWORD + " 2")
    return e


def login(env, username="alice", password=PASSWORD):
    return env.client.post(
        "/v1/auth/login", json={"username": username, "password": password}
    )


def test_password_is_stored_as_a_salted_scrypt_hash(env):
    raw = (env.dir / "accounts.sqlite").read_bytes()
    assert PASSWORD.encode() not in raw
    assert hash_password(PASSWORD) != hash_password(PASSWORD), "a new salt each time"
    assert check_password(PASSWORD, hash_password(PASSWORD))
    assert not check_password(PASSWORD + "x", hash_password(PASSWORD))


def test_short_password_is_refused(env):
    with pytest.raises(ValueError):
        env.security.accounts.add_user("carol", "short")


def test_login_gives_a_session_that_works_like_a_key(env):
    r = login(env)
    assert r.status_code == 200
    body = r.json()
    assert body["token"].startswith("cis_") and body["user"]["username"] == "alice"
    h = env.h(body["token"])
    assert env.client.get("/v1/auth/me", headers=h).json() == {
        "username": "alice",
        "role": "user",
    }
    assert env.client.get("/v1/repos", headers=h).status_code == 200
    raw = (env.dir / "accounts.sqlite").read_bytes()
    assert body["token"].split("_", 2)[2].encode() not in raw, "only the hash is stored"


def test_unknown_user_and_wrong_password_look_the_same(env):
    wrong = login(env, password="wrong password here")
    unknown = login(env, username="nobody")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"]


def test_logout_ends_the_session(env):
    token = login(env).json()["token"]
    assert env.client.post("/v1/auth/logout", headers=env.h(token)).status_code == 204
    assert env.client.get("/v1/repos", headers=env.h(token)).status_code == 401
    other = login(env).json()["token"]
    assert env.client.get("/v1/repos", headers=env.h(other)).status_code == 200


def test_session_expires(env_factory):
    env = env_factory(session_ttl=1)
    env.security.accounts.add_user("alice", PASSWORD)
    token = login(env).json()["token"]
    assert env.client.get("/v1/repos", headers=env.h(token)).status_code == 200
    time.sleep(1.5)
    r = env.client.get("/v1/repos", headers=env.h(token))
    assert r.status_code == 401 and "expired" in r.json()["detail"]


def test_forged_session_is_refused(env):
    token = login(env).json()["token"]
    forged = token.rsplit("_", 1)[0] + "_" + "x" * 43
    assert env.client.get("/v1/repos", headers=env.h(forged)).status_code == 401


def test_sessions_see_only_their_own_tasks(env):
    alice = env.h(login(env).json()["token"])
    bob = env.h(login(env, "bob", PASSWORD + " 2").json()["token"])
    r = env.client.post(
        "/v1/repos/httpx/tasks", json={"question": COMMENT_QUESTION}, headers=alice
    )
    task = r.json()["id"]
    assert env.client.get(f"/v1/tasks/{task}", headers=alice).status_code == 200
    assert env.client.get(f"/v1/tasks/{task}", headers=bob).status_code == 404
    assert [t["id"] for t in env.client.get("/v1/tasks", headers=bob).json()] == []


def test_login_is_rate_limited_per_username(env):
    codes = [login(env, password=f"guess number {i}").status_code for i in range(8)]
    assert codes[:5] == [401] * 5 and 429 in codes[5:]
    assert login(env, "bob", PASSWORD + " 2").status_code == 200, (
        "other users unaffected"
    )


def test_request_limit_is_per_user_not_per_bff(env_factory):
    """The week 18 problem: through one shared key, one busy user pushed everyone into 429."""
    env = env_factory(burst=20)
    env.security.accounts.add_user("alice", PASSWORD)
    env.security.accounts.add_user("bob", PASSWORD)
    alice = env.h(login(env).json()["token"])
    alice2 = env.h(login(env).json()["token"])
    bob = env.h(login(env, "bob").json()["token"])
    codes = [env.client.get("/v1/repos", headers=alice).status_code for _ in range(25)]
    assert 429 in codes
    assert env.client.get("/v1/repos", headers=alice2).status_code == 429, (
        "a second browser of the same user shares the bucket"
    )
    assert env.client.get("/v1/repos", headers=bob).status_code == 200
