"""GET /v1/repos/{id}/source: the code behind an evidence row, and nothing outside the repository."""

import pytest


@pytest.fixture
def env(env_factory):
    return env_factory()


def get(env, path, line=1):
    return env.client.get(
        "/v1/repos/httpx/source",
        params={"path": path, "line": line},
        headers=env.h(env.alice),
    )


def test_cited_line_and_its_neighbours(env):
    r = get(env, "httpx/_client.py", 879)
    body = r.json()
    assert r.status_code == 200
    assert body["start"] == 859 and body["end"] == 899
    assert "def send" in body["lines"][879 - body["start"]]


def test_docs_are_readable(env):
    assert get(env, "docs/advanced/timeouts.md", 1).status_code == 200


@pytest.mark.parametrize(
    "path,line",
    [
        ("../../../../etc/passwd", 1),
        ("/etc/passwd", 1),
        ("httpx/../../../.env.dev", 1),
        ("httpx/_client.py\x00.md", 1),
        ("pyproject.toml", 1),
        (".git/config", 1),
        ("httpx/nope.py", 1),
        ("httpx/_client.py", 999999),
        ("", 1),
    ],
    ids=[
        "dotdot",
        "absolute",
        "dotdot_after_package",
        "nul_byte",
        "not_py_or_md",
        "git_dir",
        "missing_file",
        "line_out_of_range",
        "empty",
    ],
)
def test_outside_or_missing_is_404(env, path, line):
    r = get(env, path, line)
    assert r.status_code == 404
    assert "root" not in r.text and "/local" not in r.text, (
        "no server paths in the error"
    )


def test_needs_a_key(env):
    r = env.client.get("/v1/repos/httpx/source", params={"path": "httpx/_client.py"})
    assert r.status_code == 401
