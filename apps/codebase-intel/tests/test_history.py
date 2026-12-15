"""Task history and versions: the list is per owner and newest first; a regenerated / edited task points at its parent,
which must be the same owner's."""

from conftest import IMPACT_QUESTION


def test_list_is_per_owner_newest_first(env_factory):
    env = env_factory()
    a1 = env.submit(env.alice, IMPACT_QUESTION)
    b1 = env.submit(env.bob, IMPACT_QUESTION)
    a2 = env.submit(env.alice, IMPACT_QUESTION)
    mine = env.client.get("/v1/tasks", headers=env.h(env.alice)).json()
    assert [t["id"] for t in mine] == [a2, a1]
    assert b1 not in [t["id"] for t in mine]


def test_parent_link(env_factory):
    env = env_factory()
    first = env.submit(env.alice, IMPACT_QUESTION)
    r = env.client.post(
        "/v1/repos/httpx/tasks",
        json={"question": IMPACT_QUESTION + " 只看 1 跳", "parent_id": first},
        headers=env.h(env.alice),
    )
    assert r.status_code == 202 and r.json()["parent_id"] == first
    child = env.client.get(f"/v1/tasks/{r.json()['id']}", headers=env.h(env.alice))
    assert child.json()["parent_id"] == first


def test_parent_must_be_your_own_task(env_factory):
    env = env_factory()
    bobs = env.submit(env.bob, IMPACT_QUESTION)
    for parent in (bobs, "0123456789abcdef"):
        r = env.client.post(
            "/v1/repos/httpx/tasks",
            json={"question": IMPACT_QUESTION, "parent_id": parent},
            headers=env.h(env.alice),
        )
        assert r.status_code == 404, "someone else's task looks like a missing one"
