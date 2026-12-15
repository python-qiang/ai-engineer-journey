"""
19c 部署: docker compose 形态下的验收(任务说明见 19c_deploy.md)

    cd apps && cp .env.example .env && (填好模型和 key) && docker compose up -d --build
    cd src && python week19_integration/19c_compose.py [flow|crash|down|all]

    flow   在 compose 里加一个用户, 经过前端(BFF)登录、提一个真实模型的影响分析任务, 收完 SSE 事件流;
           再用真浏览器登录一次, 看页面有没有 CSP 违规
    crash  任务跑到一半时在容器里 kill -9 uvicorn(模拟崩溃): Docker 按 restart 策略拉起容器, 任务从 checkpoint 接着跑,
           客户端用 Last-Event-ID 重连, 统计丢失 / 重复的事件
    down   docker compose down 再 up(容器删掉重建): 用户、任务、索引都在数据卷里, 登录后能看到之前的任务
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
APPS = ROOT / "apps"
RESULTS = ROOT / "devenv_temp" / "test_results" / "week19"
WEB = "http://127.0.0.1:3000"
USER, PASSWORD = "alice", "compose-test password"
CHROME = Path.home() / ".cache/ms-playwright/chromium-1223/chrome-linux64/chrome"
QUESTION = "改了 Client.send 会影响哪些方法? 只算静态分析确认的调用, 2 跳以内。"


def compose(*args, stdin=None, check=True) -> str:
    r = subprocess.run(
        ["docker", "compose", *args],
        cwd=APPS,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return r.stdout


def wait_healthy(timeout=180):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        states = compose("ps", "--format", "{{.Service}} {{.Health}}").split("\n")
        if sum(s.endswith(" healthy") for s in states) == 2:
            return
        time.sleep(2)
    raise RuntimeError(f"not healthy: {states}")


class Session:
    """A signed-in client of the BFF. The cookie is Secure, which Python's cookie jar keeps off plain http,
    so it is sent by hand (a browser sends it on http://127.0.0.1)."""

    def __init__(self):
        self.http = httpx.Client(base_url=WEB, headers={"origin": WEB}, timeout=60)
        r = self.http.post(
            "/api/auth/login", json={"username": USER, "password": PASSWORD}
        )
        r.raise_for_status()
        cookie = r.headers["set-cookie"].split(";", 1)[0]
        self.http.headers["cookie"] = cookie
        self.cookie_value = cookie.split("=", 1)[1]
        self.set_cookie = r.headers["set-cookie"]

    def submit(self, question=QUESTION) -> str:
        r = self.http.post("/api/v1/repos/httpx/tasks", json={"question": question})
        r.raise_for_status()
        return r.json()["id"]

    def events(self, task_id, after=None, stop_after=None) -> list[dict]:
        """SSE through the BFF; stops at `end` (or after `stop_after` events). Connection errors end the read."""
        headers = {"last-event-id": str(after)} if after is not None else {}
        out, current = [], {}
        try:
            with self.http.stream(
                "GET",
                f"/api/v1/tasks/{task_id}/events",
                headers=headers,
                timeout=httpx.Timeout(600, connect=10),
            ) as r:
                if r.status_code != 200:
                    return [{"event": "http", "data": r.status_code}]
                for line in r.iter_lines():
                    if line == "":
                        if current.get("event"):
                            out.append(current)
                            if current["event"] == "end" or (
                                stop_after and len(out) >= stop_after
                            ):
                                return out
                        current = {}
                    elif not line.startswith(":"):
                        name, _, value = line.partition(":")
                        current[name] = value.removeprefix(" ")
        except httpx.HTTPError as e:
            out.append({"event": "disconnected", "data": type(e).__name__})
        return out


def add_user():
    out = compose(
        "exec",
        "-T",
        "api",
        "python",
        "-m",
        "codebase_intel.main",
        "add-user",
        USER,
        stdin=PASSWORD + "\n",
        check=False,
    )
    return out.strip() or "exists"


def browser_check(cookie: str) -> dict:
    script = f"""
import {{ chromium }} from "@playwright/test";
const b = await chromium.launch({{ executablePath: {json.dumps(str(CHROME))} }});
const page = await b.newPage();
await page.addInitScript(() => {{
  window.__csp = [];
  document.addEventListener("securitypolicyviolation", (e) => window.__csp.push(e.effectiveDirective + " " + e.blockedURI));
}});
await page.goto("{WEB}/login");
await page.getByLabel("用户名").fill({json.dumps(USER)});
await page.getByLabel("密码").fill({json.dumps(PASSWORD)});
await page.getByRole("button", {{ name: "登录" }}).click();
await page.waitForURL((u) => u.pathname === "/");
const home = {{ url: page.url(), user: await page.locator(".userbar").textContent(), csp: await page.evaluate(() => window.__csp) }};
const cookies = (await page.context().cookies()).filter((c) => c.name === "ci_session").map((c) => ({{ secure: c.secure, httpOnly: c.httpOnly }}));
console.log(JSON.stringify({{ home, cookies }}));
await b.close();
"""
    path = ROOT / "apps" / "web" / "e2e" / "measure" / ".compose-check.mjs"
    path.write_text(script)
    try:
        r = subprocess.run(
            ["node", str(path)],
            cwd=ROOT / "apps" / "web",
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    finally:
        path.unlink()
    if r.returncode:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def summary(events: list[dict]) -> dict:
    types = [e["event"] for e in events]
    end = next((json.loads(e["data"]) for e in events if e["event"] == "end"), None)
    return {"events": len(events), "types": sorted(set(types)), "end": end}


def flow() -> dict:
    wait_healthy()
    created = add_user()
    s = Session()
    start = time.perf_counter()
    task = s.submit()
    events = s.events(task)
    seconds = round(time.perf_counter() - start, 1)
    detail = s.http.get(f"/api/v1/tasks/{task}").json()
    return {
        "user": created,
        "task": task,
        "seconds": seconds,
        **summary(events),
        "status": detail["status"],
        "answer_tail": ((detail.get("result") or {}).get("answer") or "")[-600:],
        "browser": browser_check(s.cookie_value),
    }


def api_pid() -> int:
    """uvicorn's pid inside the container (pid 1 is tini, which a kill from inside the namespace cannot SIGKILL)."""
    out = compose(
        "exec",
        "-T",
        "api",
        "python",
        "-c",
        "import os; print(next(p for p in os.listdir('/proc') if p.isdigit() and p != '1' and "
        "b'uvicorn' in open(f'/proc/{p}/cmdline','rb').read()))",
    )
    return int(out.strip())


def crash() -> dict:
    wait_healthy()
    s = Session()
    task = s.submit()
    first = s.events(task, stop_after=6)
    last_id = int(first[-1]["id"])
    pid = api_pid()
    compose(
        "exec",
        "-T",
        "api",
        "python",
        "-c",
        f"import os; os.kill({pid}, 9)",
        check=False,
    )
    killed_at = time.perf_counter()
    time.sleep(1)
    restarts = compose("ps", "-a", "--format", "{{.Service}} {{.Status}}")
    wait_healthy()
    back = round(time.perf_counter() - killed_at, 1)
    rest = s.events(task, after=last_id)
    ids = [int(e["id"]) for e in first + rest if e.get("id")]
    stored = json.loads(
        compose(
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            "import json, sys; from codebase_intel.runtime.harness import TaskStore; "
            "from pathlib import Path; "
            "from codebase_intel.runtime.tasks import PUBLIC_EVENTS; "
            "s = TaskStore(Path('/app/.data/tasks.sqlite')); "
            f"print(json.dumps([e['id'] for e in s.events_after({task!r}, limit=None) if e['type'] in PUBLIC_EVENTS]))",
        )
    )
    return {
        "task": task,
        "events_before_kill": len(first),
        "status_after_kill": restarts.strip(),
        "seconds_until_healthy": back,
        "duplicates": len(ids) - len(set(ids)),
        # public events stored on the server that the client never received (ids are not contiguous: internal
        # events share the sequence)
        "missing": sorted(set(stored) - set(ids)),
        "stored_public": len(stored),
        **summary(first + rest),
    }


def down() -> dict:
    s = Session()
    before = [t["id"] for t in s.http.get("/api/v1/tasks").json()]
    compose("down")
    compose("up", "-d")
    wait_healthy()
    s2 = Session()
    after = [t["id"] for t in s2.http.get("/api/v1/tasks").json()]
    repos = s2.http.get("/api/v1/repos").json()
    return {
        "tasks_before": len(before),
        "tasks_after": len(after),
        "same": before == after,
        "repos": [(r["id"], r["status"]) for r in repos],
    }


PARTS = {"flow": flow, "crash": crash, "down": down}


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = list(PARTS) if part == "all" else [part]
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name in names:
        out = PARTS[name]()
        print(name, json.dumps(out, ensure_ascii=False, indent=1), flush=True)
        (RESULTS / f"19c_compose_{name}.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1)
        )


if __name__ == "__main__":
    main()
