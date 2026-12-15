"""Repository import: every source the server must refuse is refused before anything is read or cloned.

The allowed local root is a temporary directory; GitHub is never contacted (every git case fails validation).
"""

import time

import pytest
from codebase_intel.agent.product import SYSTEMS, product_tools
from codebase_intel.runtime import repos


@pytest.fixture
def layout(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    (allowed / "good" / "pkg").mkdir(parents=True)
    (allowed / "good" / "pkg" / "mod.py").write_text(
        "def helper():\n    return 1\n\n\ndef entry():\n    return helper()\n"
    )
    (allowed / "good" / ".env.dev").write_text("KEY=1\n")
    outside.mkdir()
    (outside / "a.py").write_text("SECRET = 1\n")
    (allowed / "dirlink").mkdir()
    (allowed / "dirlink" / "pkg").symlink_to(outside, target_is_directory=True)
    (allowed / "filelink" / "pkg").mkdir(parents=True)
    (allowed / "filelink" / "pkg" / "ok.py").write_text("def f():\n    return 1\n")
    (allowed / "filelink" / "pkg" / "leak.py").symlink_to(outside / "a.py")
    (allowed / "rootlink").symlink_to("/etc", target_is_directory=True)
    monkeypatch.setattr(repos, "ALLOWED_ROOTS", (allowed,))
    monkeypatch.setattr(repos, "ROOT", allowed)
    monkeypatch.setattr(repos, "CLONE_DIR", tmp_path / "clones")
    return allowed


def local(path, package="pkg"):
    return {"source": {"type": "local", "path": str(path)}, "package": package}


def git(url, ref="1.10.0", package="starlette"):
    return {"source": {"type": "git", "url": url, "ref": ref}, "package": package}


def attacks(allowed):
    return {
        "dotdot_out_of_allowed_root": local(f"{allowed}/good/../..", "allowed"),
        "absolute_etc": local("/etc", "ssl"),
        "root_symlink_to_etc": local(allowed / "rootlink", "ssl"),
        "package_dir_symlink_outside": local(allowed / "dirlink"),
        "py_file_symlink_outside": local(allowed / "filelink"),
        "package_with_dotdot": local(allowed / "good", "../good"),
        "env_file_as_repo": local(allowed / "good" / ".env.dev", "x"),
        "missing_path": local(allowed / "nope"),
        "http_not_https": git("http://github.com/encode/starlette"),
        "ssh_url": git("git@github.com:encode/starlette.git"),
        "credentials_in_url": git("https://user:pw@github.com/encode/starlette"),
        "other_host": git("https://gitlab.com/encode/starlette"),
        "file_url": git("file:///etc"),
        "path_in_url": git("https://github.com/encode/starlette/../../x"),
        "ref_option_injection": git(
            "https://github.com/encode/starlette", "--upload-pack=touch /tmp/pwned"
        ),
        "ref_with_space": git("https://github.com/encode/starlette", "1.10.0 && id"),
        "ref_dotdot": git("https://github.com/encode/starlette", "a..b"),
        "extra_field": {**local(allowed / "good"), "privileged": True},
    }


def test_attacks_are_rejected(env_factory, layout):
    env = env_factory(auth=False)
    results = {
        name: env.client.post("/v1/repos", json=body).status_code
        for name, body in attacks(layout).items()
    }
    assert results == dict.fromkeys(results, 422)
    assert not (layout.parent / "clones").exists()


def test_allowed_local_repo_is_indexed(env_factory, layout):
    env = env_factory(auth=False)
    r = env.client.post("/v1/repos", json=local(layout / "good"))
    assert r.status_code == 202
    repo_id = r.json()["id"]
    deadline = time.monotonic() + 60
    while (repo := env.client.get(f"/v1/repos/{repo_id}").json())["status"] not in (
        "ready",
        "failed",
    ):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert repo["status"] == "ready", repo
    names = [row for row in env.client.get(f"/v1/repos/{repo_id}/map").json()]
    assert names, "the repo map lists the module"


def test_builtin_httpx_uses_the_product_prompt_and_tools(env_factory):
    env = env_factory(auth=False)
    index = env.repos.index(repos.BUILTIN_ID)
    for version in ("v1", "v2_prompt", "v2"):
        assert repos.system_for(index, version) == SYSTEMS[version]
        assert [t.name for t in repos.tools_for(index, version)] == [
            t.name for t in product_tools(version)
        ]
