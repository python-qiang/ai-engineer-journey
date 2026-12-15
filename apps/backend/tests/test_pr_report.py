"""19f: the deterministic PR impact report (no model)."""

import json

import pytest
from changewitness import pr_report as cli
from changewitness.domain.callgraph import CallGraph
from changewitness.domain.pr_report import build_report, pytest_ids, render_markdown
from changewitness.domain.testmap import coverage_map, with_tests

PACKAGE = {
    "__init__.py": "from .api import *\n",
    "api.py": (
        '__all__ = ["fetch"]\n'
        "from ._core import _send\n"
        "\n"
        "def fetch(url):\n"
        "    return _send(url)\n"
    ),
    "_core.py": (
        "def _send(url):\n"
        "    return _encode(url)\n"
        "\n"
        "def _encode(url):\n"
        "    return url.encode()\n"
    ),
    "auth.py": "def check_token(token):\n    return token == 'x'\n",
}
TESTS = {
    "__init__.py": "",
    "test_api.py": (
        "import pkg\n\ndef test_fetch():\n    assert pkg.fetch('a') == b'a'\n"
    ),
}


@pytest.fixture
def repo(tmp_path):
    for folder, files in (("pkg", PACKAGE), ("tests", TESTS)):
        (tmp_path / folder).mkdir()
        for name, text in files.items():
            (tmp_path / folder / name).write_text(text)
    return tmp_path


def diff(path, old_line, old, new):
    return f"--- a/{path}\n+++ b/{path}\n@@ -{old_line},1 +{old_line},1 @@\n-{old}\n+{new}\n"


def test_private_change_with_a_static_test_path(repo):
    graph = CallGraph(repo / "pkg")
    static = with_tests(graph, repo / "tests").tests_reaching()
    r = build_report(
        diff(
            "pkg/_core.py",
            5,
            "    return url.encode()",
            "    return url.encode('utf-8')",
        ),
        graph,
        static_tests=static,
    )
    (c,) = r.changed
    assert c.qualname == "pkg._core._encode" and not c.public
    assert set(c.callers_confirmed) == {"pkg._core._send", "pkg.api.fetch"}
    assert r.tests == ["tests.test_api.test_fetch"], (
        "via the star re-export pkg.fetch -> pkg.api.fetch"
    )
    assert r.risk == "low"
    md = render_markdown(r)
    assert "python -m pytest tests/test_api.py::test_fetch" in md
    assert "没列出来不代表没有测试" in md


def test_public_signature_change_is_high(repo):
    graph = CallGraph(repo / "pkg")
    r = build_report(
        diff("pkg/api.py", 4, "def fetch(url):", "def fetch(url, timeout):"), graph
    )
    assert r.risk == "high" and any("签名" in x for x in r.reasons)
    assert r.changed[0].public


def test_removed_function_and_sensitive_code(repo):
    graph = CallGraph(repo / "pkg")
    removal = "--- a/pkg/_core.py\n+++ b/pkg/_core.py\n@@ -4,2 +4,0 @@\n-def _encode(url):\n-    return url.encode()\n"
    assert build_report(removal, graph).removed == ["pkg._core._encode"]
    sensitive = build_report(
        diff("pkg/auth.py", 2, "    return token == 'x'", "    return token != 'x'"),
        graph,
    )
    assert sensitive.risk == "high" and any("安全" in x for x in sensitive.reasons)


def test_coverage_decides_untested(repo):
    graph = CallGraph(repo / "pkg")
    executed = {"pkg/_core.py": {"2": ["tests.test_api.test_fetch"]}}
    cov = coverage_map(graph, executed)
    covered = build_report(
        diff(
            "pkg/_core.py",
            2,
            "    return _encode(url)",
            "    return _encode(url) or b''",
        ),
        graph,
        coverage=cov,
    )
    assert (
        covered.changed[0].tests == ["tests.test_api.test_fetch"]
        and not covered.untested
    )
    auth = build_report(
        diff("pkg/auth.py", 2, "    return token == 'x'", "    return token != 'x'"),
        graph,
        coverage=cov,
    )
    assert auth.untested == ["pkg.auth.check_token"]
    assert "**没有测试执行到**" in render_markdown(auth)


def test_pytest_ids():
    assert pytest_ids(
        ["tests.client.test_auth.test_sync_auth", "tests.test_x.TestY.test_z"]
    ) == [
        "tests/client/test_auth.py::test_sync_auth",
        "tests/test_x.py::TestY::test_z",
    ]


def test_cli_json(repo, tmp_path, capsys):
    path = tmp_path / "c.diff"
    path.write_text(
        diff(
            "pkg/_core.py",
            5,
            "    return url.encode()",
            "    return url.encode('utf-8')",
        )
    )
    assert (
        cli.main(
            ["--repo", str(repo), "--package", "pkg", "--diff", str(path), "--json"]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["risk"] == "low" and out["tests_source"] == "static"


def test_api_report_for_the_builtin_repo(env_factory):
    env = env_factory(auth=False)
    text = diff(
        "httpx/_client.py",
        885,
        "        if self._state == ClientState.CLOSED:",
        "        if self._state is ClientState.CLOSED:",
    )
    r = env.client.post(
        "/v1/repos/httpx/pr-report", files={"diff": ("c.diff", text, "text/x-diff")}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["risk"] == "medium"
    assert body["report"]["changed"][0]["qualname"] == "httpx._client.Client.send"
    assert body["report"]["tests_source"] == "static" and body["report"]["tests"]
    assert body["markdown"].startswith("## ChangeWitness 影响报告")


def test_inner_functions_are_their_own_definitions(tmp_path):
    """19g found it on PR #1: routes defined inside create_app made create_app 'affected' by anything they used."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "__init__.py").write_text("")
    (tmp_path / "app" / "web.py").write_text(
        "def parse(text):\n"
        "    return text.split()\n"
        "\n"
        "def create_app(router):\n"
        "    @router.post('/x')\n"
        "    def submit(text):\n"
        "        return parse(text)\n"
        "\n"
        "    def helper():\n"
        "        return 1\n"
        "\n"
        "    return helper()\n"
    )
    graph = CallGraph(tmp_path / "app")
    assert "app.web.create_app.submit" in graph.defs
    r = build_report(
        diff("app/web.py", 2, "    return text.split()", "    return text.split(' ')"),
        graph,
    )
    (c,) = r.changed
    assert set(c.callers_confirmed) == {"app.web.create_app.submit"}, (
        "the route, not the factory"
    )
    assert graph.impact("app.web.create_app.helper", 1) == {"app.web.create_app": 1}, (
        "called by name: confirmed"
    )
    edges = {
        (e.caller, e.label)
        for e in graph.edges
        if "app.web.create_app.submit" in e.callees
    }
    assert edges == {("app.web.create_app", "inferred")}, "registered, not called"
