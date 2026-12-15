"""19g: the Action's comment step against a fake GitHub API (create once, then update the same comment)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import pytest
from codebase_intel.github_comment import MARKER, upsert


class FakeGitHub(BaseHTTPRequestHandler):
    comments: ClassVar[list[dict]] = []
    calls: ClassVar[list[tuple]] = []
    forbid = False

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        return json.loads(self.rfile.read(int(self.headers["content-length"])))

    def do_GET(self):
        FakeGitHub.calls.append(("GET", self.path, self.headers["Authorization"]))
        self._send(200, FakeGitHub.comments)

    def do_POST(self):
        FakeGitHub.calls.append(("POST", self.path))
        if FakeGitHub.forbid:
            return self._send(
                403, {"message": "Resource not accessible by integration"}
            )
        c = {"id": len(FakeGitHub.comments) + 1, "body": self._body()["body"]}
        FakeGitHub.comments.append(c)
        self._send(201, c)

    def do_PATCH(self):
        FakeGitHub.calls.append(("PATCH", self.path))
        cid = int(self.path.rsplit("/", 1)[1])
        c = next(c for c in FakeGitHub.comments if c["id"] == cid)
        c["body"] = self._body()["body"]
        self._send(200, c)

    def log_message(self, *args):
        pass


@pytest.fixture
def github(tmp_path):
    FakeGitHub.comments = [{"id": 99, "body": "an unrelated review comment"}]
    FakeGitHub.calls, FakeGitHub.forbid = [], False
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGitHub)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    event = tmp_path / "event.json"
    event.write_text(json.dumps({"pull_request": {"number": 7}}))
    env = {
        "GITHUB_TOKEN": "t0ken",
        "GITHUB_REPOSITORY": "owner/repo",
        "GITHUB_EVENT_PATH": str(event),
        "GITHUB_API_URL": f"http://127.0.0.1:{server.server_port}",
        "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
    }
    yield env
    server.shutdown()


def test_creates_then_updates_one_comment(github, tmp_path):
    assert upsert("## report v1", github) == "created"
    assert upsert("## report v2", github) == "updated"
    ours = [c for c in FakeGitHub.comments if MARKER in c["body"]]
    assert len(ours) == 1 and "report v2" in ours[0]["body"]
    assert (
        "GET",
        "/repos/owner/repo/issues/7/comments?per_page=100&page=1",
        "Bearer t0ken",
    ) in FakeGitHub.calls
    assert (tmp_path / "summary.md").read_text().count("## report") == 2, (
        "the job summary always gets it"
    )


def test_a_read_only_token_is_a_warning_not_a_failure(github):
    FakeGitHub.forbid = True
    assert upsert("## report", github).startswith("skipped: HTTP 403")


def test_long_reports_are_cut_below_githubs_limit(github):
    upsert("x" * 70_000, github)
    assert len(FakeGitHub.comments[-1]["body"]) < 65_536
