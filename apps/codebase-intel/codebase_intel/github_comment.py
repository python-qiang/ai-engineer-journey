"""
github_comment.py - put the PR impact report on the pull request, as one comment that later pushes update (19g)

    python -m codebase_intel.github_comment report.md

Inside a GitHub Actions job: GITHUB_TOKEN (needs pull-requests: write), GITHUB_REPOSITORY, GITHUB_EVENT_PATH
(the pull_request event) and GITHUB_API_URL come from the runner. The report is always written to the job summary
($GITHUB_STEP_SUMMARY) first; when commenting is not allowed (a pull request from a fork gets a read-only token)
it warns and still exits 0, so the report is never lost and the job is not failed by a permission.
Only the standard library: the Action runs without installing anything.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

MARKER = "<!-- changewitness-report -->"
# GitHub rejects comments over 65536 characters
LIMIT = 60_000


def _request(method: str, url: str, token: str, body: dict | None = None):
    req = urllib.request.Request(
        url,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read() or b"null"), resp.headers


def upsert(text: str, env=os.environ) -> str:
    """Returns "created", "updated" or "skipped: <why>"."""
    body = (
        MARKER + "\n" + (text if len(text) <= LIMIT else text[:LIMIT] + "\n\n…(截断)")
    )
    summary = env.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    token = env.get("GITHUB_TOKEN")
    event_path = env.get("GITHUB_EVENT_PATH")
    if not token or not event_path:
        return "skipped: no GITHUB_TOKEN / GITHUB_EVENT_PATH"
    event = json.loads(Path(event_path).read_text())
    number = (event.get("pull_request") or {}).get("number")
    if number is None:
        return "skipped: not a pull_request event"
    api = env.get("GITHUB_API_URL", "https://api.github.com").rstrip("/")
    repo = env["GITHUB_REPOSITORY"]
    try:
        page, existing = 1, None
        while existing is None:
            comments, _ = _request(
                "GET",
                f"{api}/repos/{repo}/issues/{number}/comments?per_page=100&page={page}",
                token,
            )
            existing = next(
                (c for c in comments if MARKER in (c.get("body") or "")), None
            )
            if len(comments) < 100:
                break
            page += 1
        if existing:
            _request(
                "PATCH",
                f"{api}/repos/{repo}/issues/comments/{existing['id']}",
                token,
                {"body": body},
            )
            return "updated"
        _request(
            "POST",
            f"{api}/repos/{repo}/issues/{number}/comments",
            token,
            {"body": body},
        )
        return "created"
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return f"skipped: HTTP {e.code} (a pull request from a fork has a read-only token)"
        raise


if __name__ == "__main__":
    result = upsert(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if result.startswith("skipped"):
        print(
            f"::warning::ChangeWitness did not comment: {result}; the report is in the job summary"
        )
    else:
        print(f"ChangeWitness comment {result}")
