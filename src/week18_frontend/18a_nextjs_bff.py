"""
18a Next.js 骨架 + BFF + 类型契约: 实验脚本(任务说明见 18a_nextjs_bff.md), 不调用模型

    cd src && python week18_frontend/18a_nextjs_bff.py [key|bff|contract|all]

后端用 apps/codebase-intel 的假模型服务(auth 打开, 签发一个 key), 前端用 `next build` + `next start`(生产形态)。
    key       key 只在 Next 的服务端进程里: 构建产物、页面 HTML、浏览器能下载的 JS 里都没有; 对照组演示两种泄露方式
              (客户端组件 import 服务端模块 -> 构建失败; 用 NEXT_PUBLIC_ 前缀 -> 值被写进浏览器 JS)
    bff       BFF 只转发白名单里的路由; 请求体上限; SSE 经过 BFF 是边收边转发(不是攒完再发), Last-Event-ID 也转发
    contract  后端改了一个字段名 -> 重新生成类型 -> 前端 typecheck 报错
"""

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "apps" / "web"
APP = ROOT / "apps" / "codebase-intel"
RESULTS = ROOT / "devenv_temp" / "test_results" / "week18"
DATA = ROOT / "devenv_temp" / "service-18a"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, proc, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code < 500:
                return
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode()[-2000:])
        time.sleep(0.2)
    raise RuntimeError(f"{url} did not come up")


def stop(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


class Stack:
    """Fake-model backend (auth on) + `next start` pointed at it with the key in the server env only."""

    def __enter__(self):
        if DATA.exists():
            shutil.rmtree(DATA)
        DATA.mkdir(parents=True)
        env = {**os.environ, "PYTHONPATH": str(APP), "SERVICE_DATA_DIR": str(DATA)}
        self.key = (
            subprocess.run(
                [sys.executable, "-m", "codebase_intel.main", "issue-key", "web"],
                cwd=APP,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            .stdout.strip()
            .splitlines()[-1]
        )
        self.api_port, self.web_port = free_port(), free_port()
        self.api = f"http://127.0.0.1:{self.api_port}"
        self.web = f"http://127.0.0.1:{self.web_port}"
        self.backend = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "codebase_intel.testing:fake_app",
                "--factory",
                "--host",
                "127.0.0.1",
                "--port",
                str(self.api_port),
            ],
            cwd=APP,
            env={**env, "SERVICE_AUTH": "on", "FAKE_MODEL_DELAY": "0.4"},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        wait_http(self.api + "/health", self.backend)
        self.next = subprocess.Popen(
            ["npx", "next", "start", "-H", "127.0.0.1", "-p", str(self.web_port)],
            cwd=WEB,
            env={
                **os.environ,
                "NEXT_TELEMETRY_DISABLED": "1",
                "BACKEND_URL": self.api,
                "CODEBASE_INTEL_API_KEY": self.key,
            },
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        wait_http(self.web + "/", self.next)
        return self

    def __exit__(self, *exc):
        stop(self.next)
        stop(self.backend)
        shutil.rmtree(DATA, ignore_errors=True)


def build(extra_env=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["npm", "run", "build"],
        cwd=WEB,
        env={**os.environ, **(extra_env or {})},
        capture_output=True,
        text=True,
        check=False,
    )


def files_containing(folder: Path, needle: str) -> list[str]:
    hits = []
    for p in folder.rglob("*"):
        if p.is_file() and needle.encode() in p.read_bytes():
            hits.append(str(p.relative_to(WEB)))
    return hits


# ---------- Part A: where the key is ----------


def key() -> dict:
    assert build().returncode == 0
    with Stack() as s:
        html = httpx.get(s.web + "/").text
        scripts = sorted(set(re.findall(r'src="(/_next/static/[^"]+\.js)"', html)))
        js = "".join(httpx.get(s.web + src).text for src in scripts)
        repos = httpx.get(s.web + "/api/v1/repos")
        out = {
            "page_lists_httpx": "httpx 0.29.0" in html,
            "key_in_html": s.key in html,
            "browser_js_files": len(scripts),
            "key_in_browser_js": s.key in js,
            "key_in_build_output": files_containing(WEB / ".next", s.key),
            "bff_repos_status": repos.status_code,
            "bff_response_has_key": s.key in repos.text,
            "backend_without_key": httpx.get(s.api + "/v1/repos").status_code,
        }

    # control 1: a client component that imports the server-only module
    leak = WEB / "components" / "LeakClient.tsx"
    page = WEB / "app" / "leak" / "page.tsx"
    page.parent.mkdir(exist_ok=True)
    leak.write_text(
        '"use client";\nimport { backendFetch } from "@/lib/backend";\n'
        "export default function LeakClient() {\n"
        "  return <button onClick={() => backendFetch('/v1/repos')}>x</button>;\n}\n"
    )
    page.write_text(
        'import LeakClient from "@/components/LeakClient";\n'
        "export default function Page() {\n  return <LeakClient />;\n}\n"
    )
    try:
        r = build()
        out["client_imports_server_only"] = {
            "build_exit": r.returncode,
            "message": next(
                (
                    line.strip()
                    for line in (r.stdout + r.stderr).splitlines()
                    if "server-only" in line
                ),
                (r.stdout + r.stderr)[-300:],
            )[:240],
        }
        # control 2: the same value under a NEXT_PUBLIC_ name is inlined into the browser bundle at build time
        leak.write_text(
            '"use client";\n'
            "export default function LeakClient() {\n"
            "  return <span>{process.env.NEXT_PUBLIC_DEMO_KEY}</span>;\n}\n"
        )
        marker = "cik_demo_" + "f" * 24
        r = build({"NEXT_PUBLIC_DEMO_KEY": marker})
        out["next_public_prefix"] = {
            "build_exit": r.returncode,
            "files_in_static": [
                f for f in files_containing(WEB / ".next" / "static", marker)
            ][:3],
        }
    finally:
        leak.unlink(missing_ok=True)
        shutil.rmtree(page.parent, ignore_errors=True)
        assert build().returncode == 0
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ---------- Part B: the BFF ----------


def bff() -> dict:
    with Stack() as s:
        probes = {
            "mcp": ("POST", "/api/mcp/", {}),
            "sync_ask": ("POST", "/api/v1/ask", {"question": "q"}),
            "import_repo": ("POST", "/api/v1/repos", {}),
            "stream_token": ("POST", "/api/v1/tasks/abc/stream-token", None),
            "health": ("GET", "/api/health", None),
            "dotdot_encoded": ("GET", "/api/v1/repos/%2e%2e%2fhealth", None),
            "wrong_method": ("POST", "/api/v1/repos/httpx", {}),
        }
        statuses = {
            name: httpx.request(m, s.web + p, json=b, follow_redirects=True).status_code
            for name, (m, p, b) in probes.items()
        }
        big = httpx.post(
            s.web + "/api/v1/repos/httpx/tasks", json={"question": "x" * 70_000}
        ).status_code
        task = httpx.post(
            s.web + "/api/v1/repos/httpx/tasks",
            json={"question": "改了 Client.send 会影响什么?"},
        ).json()["id"]
        start, arrivals = time.monotonic(), []
        with httpx.stream(
            "GET", f"{s.web}/api/v1/tasks/{task}/events", timeout=60
        ) as r:
            ctype = r.headers.get("content-type")
            for line in r.iter_lines():
                if line.startswith("event:"):
                    arrivals.append(
                        (line[6:].strip(), round(time.monotonic() - start, 2))
                    )
                    if line == "event: end":
                        break
        ids = []
        with httpx.stream(
            "GET",
            f"{s.web}/api/v1/tasks/{task}/events",
            headers={"Last-Event-ID": "5"},
            timeout=60,
        ) as r:
            for line in r.iter_lines():
                if line.startswith("id:"):
                    ids.append(int(line[3:]))
                if line.startswith("event: end"):
                    break
        out = {
            "not_allowlisted": statuses,
            "body_70kb": big,
            "sse_content_type": ctype,
            "first_event_s": arrivals[0][1],
            "end_s": arrivals[-1][1],
            "events": len(arrivals),
            "resume_first_id": ids[0] if ids else None,
        }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ---------- Part C: the contract ----------


def contract() -> dict:
    spec = json.loads((APP / "openapi.json").read_text(encoding="utf-8"))
    repo = spec["components"]["schemas"]["RepoOut"]
    repo["properties"]["name"] = repo["properties"].pop("label")
    repo["required"] = ["name" if f == "label" else f for f in repo["required"]]
    changed = RESULTS / "openapi_renamed.json"
    RESULTS.mkdir(parents=True, exist_ok=True)
    changed.write_text(json.dumps(spec), encoding="utf-8")
    types = WEB / "lib" / "api-types.ts"
    original = types.read_text(encoding="utf-8")
    try:
        subprocess.run(
            ["npx", "openapi-typescript", str(changed), "-o", str(types)],
            cwd=WEB,
            check=True,
            capture_output=True,
        )
        r = subprocess.run(
            ["npm", "run", "typecheck"],
            cwd=WEB,
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        types.write_text(original, encoding="utf-8")
        changed.unlink()
    errors = [line for line in r.stdout.splitlines() if "error TS" in line]
    ok = subprocess.run(
        ["npm", "run", "typecheck"],
        cwd=WEB,
        capture_output=True,
        text=True,
        check=False,
    )
    out = {
        "typecheck_exit_after_rename": r.returncode,
        "errors": errors,
        "typecheck_exit_restored": ok.returncode,
    }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


PARTS = {"key": key, "bff": bff, "contract": contract}


def main():
    part = sys.argv[1] if len(sys.argv) > 1 else "all"
    names = list(PARTS) if part == "all" else [part]
    results = {}
    for name in names:
        print(f"== {name}")
        results[name] = PARTS[name]()
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"18a_{part}.json"
    path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
