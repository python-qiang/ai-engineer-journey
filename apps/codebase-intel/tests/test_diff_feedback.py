"""Diff upload -> changed definitions (no model) -> an impact task; feedback and its export."""

import difflib

import pytest
from codebase_intel.domain.corpus import HTTPX_DIR
from codebase_intel.domain.diffs import (
    DiffRejected,
    changed_definitions,
    parse_unified_diff,
)


def make_diff(
    edits: dict[int, str], path="httpx/_client.py", insert_after: int | None = None
) -> str:
    old = (HTTPX_DIR / path).read_text().splitlines(keepends=True)
    new = list(old)
    for n, text in edits.items():
        new[n - 1] = text + "\n"
    if insert_after:
        new.insert(insert_after, "        # inserted\n")
    return "".join(difflib.unified_diff(old, new, f"a/{path}", f"b/{path}"))


@pytest.fixture
def graph(env_factory):
    return env_factory(auth=False).repos.index("httpx").graph


def find_line(graph, qualname, offset):
    return graph.defs[qualname].lineno + offset


def test_changed_lines_map_to_their_definitions(graph):
    send = find_line(graph, "httpx._client.Client.send", 5)
    request = find_line(graph, "httpx._client.Client.request", 3)
    changed, ignored = changed_definitions(
        graph,
        parse_unified_diff(make_diff({send: "        pass", request: "        pass"})),
    )
    assert sorted(d.qualname for d in changed) == [
        "httpx._client.Client.request",
        "httpx._client.Client.send",
    ]
    assert ignored == []


def test_an_insertion_counts_for_the_code_before_it(graph):
    line = find_line(graph, "httpx._client.Client.send", 4)
    changed, _ = changed_definitions(
        graph, parse_unified_diff(make_diff({}, insert_after=line))
    )
    assert [d.qualname for d in changed] == ["httpx._client.Client.send"]


def test_files_outside_the_repository_are_reported(graph):
    diff = make_diff({1: "# x"}).replace("httpx/_client.py", "other/thing.py")
    changed, ignored = changed_definitions(graph, parse_unified_diff(diff))
    assert changed == [] and ignored == ["other/thing.py"]


@pytest.mark.parametrize(
    "text", ["", "hello world", "--- a/x\n+++ b/x\nno hunks", "x" * 70_000]
)
def test_not_a_diff(text):
    with pytest.raises(DiffRejected):
        parse_unified_diff(text)


def test_upload_creates_an_impact_task(env_factory, graph):
    env = env_factory()
    line = find_line(graph, "httpx._client.Client.send", 5)
    r = env.client.post(
        "/v1/repos/httpx/diff",
        files={
            "diff": ("change.patch", make_diff({line: "        pass"}), "text/x-diff")
        },
        data={"depth": "1"},
        headers=env.h(env.alice),
    )
    body = r.json()
    assert r.status_code == 202
    assert [c["qualname"] for c in body["changed"]] == ["httpx._client.Client.send"]
    assert (
        "`Client.send`" in body["task"]["question"]
        and "1 跳以内" in body["task"]["question"]
    )


@pytest.mark.parametrize(
    "name,content,status",
    [
        ("change.exe", "--- a/x\n", 422),
        ("change.patch", b"\xff\xfe\x00", 422),
        ("change.patch", "not a diff", 422),
        ("change.patch", "x" * 70_000, 413),
    ],
    ids=["wrong_suffix", "not_utf8", "not_a_diff", "too_big"],
)
def test_upload_rejections(env_factory, name, content, status):
    env = env_factory()
    r = env.client.post(
        "/v1/repos/httpx/diff",
        files={"diff": (name, content)},
        headers=env.h(env.alice),
    )
    assert r.status_code == status


def test_feedback_is_per_owner_and_exported_for_admins(env_factory):
    env = env_factory()
    task = env.submit(env.alice, "改了 Client.send 会影响什么?")
    env.wait(task, ("succeeded",))
    c, h = env.client, env.h
    assert (
        c.post(
            f"/v1/tasks/{task}/feedback", json={"rating": "down"}, headers=h(env.bob)
        ).status_code
        == 404
    )
    r = c.post(
        f"/v1/tasks/{task}/feedback",
        json={"rating": "down", "comment": "漏了 AsyncClient"},
        headers=h(env.alice),
    )
    assert r.status_code == 200 and r.json()["rating"] == "down"
    assert (
        c.get(f"/v1/tasks/{task}/feedback", headers=h(env.alice)).json()["comment"]
        == "漏了 AsyncClient"
    )
    assert c.get("/v1/feedback/export", headers=h(env.alice)).status_code == 403
    exported = c.get("/v1/feedback/export", headers=h(env.admin)).json()
    assert [e["id"] for e in exported] == [f"feedback:{task}"]
    assert exported[0]["expected"] is None and exported[0]["answer_then"]
    c.post(f"/v1/tasks/{task}/feedback", json={"rating": "up"}, headers=h(env.alice))
    assert c.get("/v1/feedback/export", headers=h(env.admin)).json() == []
