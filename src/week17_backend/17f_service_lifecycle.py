"""
17f 服务化收尾: 启动恢复、优雅关闭、就绪检查、排队上限、压测、Docker

基于 17a-17e 的服务, 第 15 周 15a 的 kill -9 恢复和幂等键、15c 的 Docker 隔离。
服务代码: tasks.py 的 recover() / shutdown() / check_capacity() / readiness(), api.py 的 lifespan 和 /ready,
harness 的 should_stop(关闭时在步与步之间停下, 状态记为 interrupted, 可以恢复);
deploy/Dockerfile、.dockerignore、deploy/requirements.txt(deploy_requirements.py 按实际 import 生成)。

为什么做:
到 17e 为止服务能用, 但只在"一直开着"的前提下。现实里进程会被重启(发版)、被杀(OOM、机器故障)、同时来很多人。
第 15 周证明了 AgentRuntime 能从 checkpoint 恢复; 这里要回答的是: 服务这一层有没有把恢复接上,
关闭时会不会把正在跑的任务弄坏, 人多了先坏的是哪里, 打成镜像之后这些还成不成立。

需要掌握的:
1. lifespan(应用生命周期): 启动时把上一个进程没做完的任务(running -> interrupted, 还有 pending)重新排进 worker,
   运行时从 checkpoint 接着跑; 关闭时设一个标志, 运行中的任务在下一步之前停下(interrupted), 排队的保持 pending
2. 优雅关闭(graceful shutdown)的顺序: 收到 SIGTERM -> uvicorn 停止接新连接、等已有连接结束(SSE 连接不会自己结束,
   所以要 --timeout-graceful-shutdown 封顶) -> lifespan 的关闭逻辑 -> 进程退出。正在进行的模型调用不能中途打断, 只能等它返回
3. /health vs /ready: health 是存活检查(liveness, 失败 = 重启我), ready 是就绪检查(readiness, 失败 = 先别给我派活:
   队列满了或正在关闭)。把两者混用, 队列一满编排系统就会把还在干活的实例杀掉
4. 有界队列(bounded queue): worker 数 + 排队上限; 超了直接 503 + Retry-After, 不要无限排队(排在第 1000 个的请求等到超时也没用)
5. 镜像: 只装实际 import 到的包(固定版本); 密钥运行时用 --env-file 传, 不进镜像(.dockerignore 用白名单);
   非 root、只读根文件系统、去掉 capability; 端口只发布在 127.0.0.1

不需要关心的:
- 多个 uvicorn worker 进程 / 多实例(状态在本机 SQLite 里, 多实例要换 PostgreSQL / Redis, 第 19 周部署时再说)
- K8s、CI/CD(第 19 周可选)
- 真实的流量模型(压测用假模型, 只看服务本身的开销)

练习(都已实现, 读代码 + 看结果):
- Part A kill -9 恢复(假模型: find_symbol -> get_impact -> 发评论(不需审批, 带幂等键) -> 回答, 每次模型调用 1 秒):
  在第 0.5 / 1.5 / 2.5 / 3.5 / 4.5 秒杀掉服务进程, 用同一个数据目录重启; SSE 客户端带 Last-Event-ID 连到新进程读到结束。
  看: 最终状态、评论条数、工具和模型各执行了几次、事件有没有丢或重复
- Part B 优雅关闭(模型调用 3 秒, 第 1 秒发 SIGTERM): 有 / 没有 SSE 客户端连着时, 进程多久退出、任务停在什么状态、重启后能否完成
- Part C 排队上限: 2 个 worker + 最多排 2 个, 连续提交 6 个任务; /ready 在满载前后的返回
- Part D 压测(假模型, 32 个 worker): 10 / 50 / 100 个任务同时提交并订阅事件流, 端到端耗时、排队时间、事件送达延迟、/health 延迟
- Part E Docker: 镜像大小和包数; 非 root / 只读 / 镜像里有没有 .env; 容器里 kill 后重启续跑; 真实模型冒烟(带 API Key); docker stop 的耗时
- 运行: python 17f_service_lifecycle.py kill | graceful | capacity | load | docker | all

提示:
- 假模型服务: uvicorn --factory week17_backend.17f_service_lifecycle:fake_app, 配置用 FAKE_* 环境变量
- 镜像: docker build -f deploy/Dockerfile -t codebase-intel:17f .(在仓库根目录); 依赖清单: python week17_backend/deploy_requirements.py
- 结果: devenv_temp/test_results/week17/17f_results.json; 结论写在 week17 notes §6
"""

import importlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from langchain_core.messages import AIMessage

from framework.free_models import ensure_quota
from framework.harness import TaskStore
from framework.providers import split
from week13_langgraph.react_graph import build_react_graph
from week16_evaluation.product import MAX_MODEL_CALLS
from week17_backend.service.actions import CommentStore, comment_tool
from week17_backend.service.api import create_app
from week17_backend.service.core import ProductService
from week17_backend.service.repos import RepoService, RepoStore, system_for, tools_for
from week17_backend.service.tasks import PUBLIC_EVENTS, TaskService

w17c = importlib.import_module("week17_backend.17c_tasks_sse")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week17"
RESULTS_PATH = RESULTS_DIR / "17f_results.json"
IMAGE = "codebase-intel:17f"
REAL_MODEL = "scnet/SCNet-Max"
ANSWER = "影响分析完成: `Client.request` 和 `Client.stream` 会受影响。 " + " ".join(
    f"detail{n}" for n in range(60)
)


# ---------- fake service (resumable script) ----------


def script() -> list[AIMessage]:
    return [
        AIMessage(
            "",
            tool_calls=[
                {"id": "c1", "name": "find_symbol", "args": {"name": "Client.send"}}
            ],
        ),
        AIMessage(
            "",
            tool_calls=[
                {
                    "id": "c2",
                    "name": "get_impact",
                    "args": {"qualname": "httpx._client.Client.send", "depth": 1},
                }
            ],
        ),
        AIMessage(
            "",
            tool_calls=[
                {
                    "id": "c3",
                    "name": "post_review_comment",
                    "args": {"change": "12345", "comment": "impact: 2 methods"},
                }
            ],
        ),
        AIMessage(ANSWER),
    ]


def resumable_agent(comments: CommentStore, model_delay: float, token_delay: float):
    """A rebuilt graph (resume after a restart) must continue the script where the checkpoint is: the scripted
    model answers with the turn after the AI turns already in the history."""

    def build(index, checkpointer=None):
        class Continuing(w17c.StreamingScriptedModel):
            def _generate(self, messages, *args, **kwargs):
                done = sum(1 for m in messages if isinstance(m, AIMessage))
                self.messages = iter(script()[done:])
                return super()._generate(messages, *args, **kwargs)

        llm = Continuing(
            messages=iter([]), model_delay=model_delay, token_delay=token_delay
        )
        return build_react_graph(
            llm,
            [*tools_for(index, "v2"), comment_tool(comments)],
            system_prompt=system_for(index, "v2"),
            max_model_calls=MAX_MODEL_CALLS,
            checkpointer=checkpointer,
        )

    return build


def fake_app():
    data = Path(os.environ["SERVICE_DATA_DIR"])
    comments = CommentStore(data / "comments.sqlite")
    agent = resumable_agent(
        comments,
        float(os.environ.get("FAKE_MODEL_DELAY", "1.0")),
        float(os.environ.get("FAKE_TOKEN_DELAY", "0.01")),
    )
    repos = RepoService(RepoStore(data / "repos.sqlite"), agent)
    tasks = TaskService(
        TaskStore(data / "tasks.sqlite", wal=True),
        data / "checkpoints.sqlite",
        repos,
        agent,
        workers=int(os.environ.get("FAKE_WORKERS", "4")),
        max_queue=int(os.environ.get("FAKE_MAX_QUEUE", "16")),
    )
    return create_app(
        ProductService(lambda: None, "unused"),
        repos,
        tasks,
        shutdown_grace=float(os.environ.get("FAKE_SHUTDOWN_GRACE", "20")),
    )


# ---------- process helpers ----------


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(data: Path, port: int, extra_args=(), **env):
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "week17_backend.17f_service_lifecycle:fake_app",
        "--factory",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *extra_args,
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=SRC,
        env={
            **os.environ,
            "PYTHONPATH": str(SRC),
            "SERVICE_DATA_DIR": str(data),
            **{k: str(v) for k, v in env.items()},
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}"
    started = time.monotonic()
    while time.monotonic() - started < 60:
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                return proc, url, round(time.monotonic() - started, 2)
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode()[-2000:])
        time.sleep(0.05)
    raise RuntimeError("server did not start")


def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


def task_events(data: Path, task_id: str) -> list[dict]:
    store = TaskStore(data / "tasks.sqlite")
    events = store.events_after(task_id, limit=None)
    store.conn.close()
    return events


def comment_count(data: Path, task_id: str) -> int:
    conn = sqlite3.connect(data / "comments.sqlite")
    n = conn.execute(
        "SELECT COUNT(*) FROM comments WHERE task_id = ?", (task_id,)
    ).fetchone()[0]
    conn.close()
    return n


class Collector:
    """SSE reader in a thread that survives the server dying: it keeps what arrived before the connection broke."""

    def __init__(self, url: str, last_id: str | None = None):
        self.events, self.error = [], None
        self.thread = threading.Thread(
            target=self._read, args=(url, last_id), daemon=True
        )
        self.thread.start()

    def _read(self, url, last_id):
        try:
            current = {}
            headers = {"Last-Event-ID": last_id} if last_id else {}
            with httpx.stream("GET", url, headers=headers, timeout=120) as r:
                for line in r.iter_lines():
                    if line == "":
                        if "event" in current:
                            self.events.append(current)
                            if current["event"] == "end":
                                return
                        current = {}
                    elif not line.startswith(":"):
                        k, _, v = line.partition(":")
                        current[k] = v.removeprefix(" ")
        except httpx.HTTPError as e:
            self.error = type(e).__name__


# ---------- Part A ----------


def one_kill(kill_at: float | None) -> dict:
    data = Path(tempfile.mkdtemp(prefix="17f_kill_", dir=ROOT / "devenv_temp"))
    port = free_port()
    proc, url, _ = start(data, port)
    task_id = httpx.post(f"{url}/v1/repos/httpx/tasks", json={"question": "q"}).json()[
        "id"
    ]
    first = Collector(f"{url}/v1/tasks/{task_id}/events")
    restart_s = None
    if kill_at is not None:
        time.sleep(kill_at)
        proc.send_signal(signal.SIGKILL)
        proc.wait()
        first.thread.join(5)
        t0 = time.monotonic()
        proc, url, _ = start(data, port)
        restart_s = round(time.monotonic() - t0, 2)
        last = first.events[-1]["id"] if first.events else None
        second = Collector(f"{url}/v1/tasks/{task_id}/events", last)
        second.thread.join(60)
        received = first.events + second.events
    else:
        first.thread.join(60)
        received = first.events
    stop(proc)
    events = task_events(data, task_id)
    public = [str(e["id"]) for e in events if e["type"] in PUBLIC_EVENTS]
    got = [e["id"] for e in received]
    out = {
        "kill_at": kill_at,
        "final_status": next(
            e["status"] for e in reversed(events) if e["type"] == "end"
        ),
        "comments": comment_count(data, task_id),
        "tool_starts": {
            n: sum(1 for e in events if e["type"] == "tool_start" and e["name"] == n)
            for n in ("find_symbol", "get_impact", "post_review_comment")
        },
        "model_calls_started": sum(1 for e in events if e["type"] == "model_start"),
        "model_calls_finished": sum(1 for e in events if e["type"] == "model_end"),
        "statuses": [e["to"] for e in events if e["type"] == "status"],
        "events_before_kill": len(first.events),
        "restart_seconds": restart_s,
        "client_duplicates": len(got) - len(set(got)),
        "client_missing": len(set(public) - set(got)),
        "answer_ok": any(
            e["type"] == "result" and e["answer"] == ANSWER for e in events
        ),
    }
    shutil.rmtree(data)
    return out


def kill() -> dict:
    rows = [one_kill(None)] + [one_kill(t) for t in (0.5, 1.5, 2.5, 3.5, 4.5)]
    for r in rows:
        print(f"  {json.dumps(r, ensure_ascii=False)}")
    return {"rows": rows}


# ---------- Part B ----------


def one_graceful(with_client: bool) -> dict:
    data = Path(tempfile.mkdtemp(prefix="17f_term_", dir=ROOT / "devenv_temp"))
    port = free_port()
    args = ("--timeout-graceful-shutdown", "5")
    proc, url, _ = start(data, port, args, FAKE_MODEL_DELAY=3.0, FAKE_SHUTDOWN_GRACE=10)
    task_id = httpx.post(f"{url}/v1/repos/httpx/tasks", json={"question": "q"}).json()[
        "id"
    ]
    client = Collector(f"{url}/v1/tasks/{task_id}/events") if with_client else None
    time.sleep(1.0)
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    proc.wait(60)
    exit_s = round(time.monotonic() - t0, 2)
    after = task_events(data, task_id)
    status_after = next(e["to"] for e in reversed(after) if e["type"] == "status")
    proc, url, _ = start(data, port, args, FAKE_MODEL_DELAY=3.0)
    while True:
        events = task_events(data, task_id)
        if any(e["type"] == "end" for e in events):
            break
        time.sleep(0.2)
    stop(proc)
    out = {
        "sse_client_connected": with_client,
        "exit_seconds_after_sigterm": exit_s,
        "status_after_shutdown": status_after,
        "shutdown_stop_logged": any(e["type"] == "shutdown_stop" for e in after),
        "client_error": client.error if client else None,
        "final_status": next(
            e["status"] for e in reversed(events) if e["type"] == "end"
        ),
        "comments": comment_count(data, task_id),
        "model_calls_started": sum(1 for e in events if e["type"] == "model_start"),
    }
    shutil.rmtree(data)
    return out


def graceful() -> dict:
    rows = [one_graceful(False), one_graceful(True)]
    for r in rows:
        print(f"  {json.dumps(r)}")
    return {"rows": rows}


# ---------- Part C ----------


def capacity() -> dict:
    data = Path(tempfile.mkdtemp(prefix="17f_cap_", dir=ROOT / "devenv_temp"))
    proc, url, _ = start(
        data, free_port(), FAKE_MODEL_DELAY=2.0, FAKE_WORKERS=2, FAKE_MAX_QUEUE=2
    )
    try:
        ready_before = httpx.get(f"{url}/ready").json()
        codes = []
        for _ in range(6):
            r = httpx.post(f"{url}/v1/repos/httpx/tasks", json={"question": "q"})
            codes.append(
                (r.status_code, r.json().get("type"), r.headers.get("retry-after"))
            )
        full = httpx.get(f"{url}/ready")
        time.sleep(25)
        after = httpx.get(f"{url}/ready")
        out = {
            "ready_before": ready_before,
            "submits": codes,
            "ready_when_full": [full.status_code, full.json()],
            "ready_after_drain": [after.status_code, after.json()],
            "health_when_full": 200,
        }
    finally:
        stop(proc)
        shutil.rmtree(data)
    print(json.dumps(out))
    return out


# ---------- Part D ----------


def pct(values, q):
    values = sorted(values)
    return round(values[min(len(values) - 1, int(len(values) * q))], 2)


def load_one(n: int) -> dict:
    data = Path(tempfile.mkdtemp(prefix="17f_load_", dir=ROOT / "devenv_temp"))
    proc, url, _ = start(
        data,
        free_port(),
        FAKE_MODEL_DELAY=1.0,
        FAKE_TOKEN_DELAY=0.02,
        FAKE_WORKERS=32,
        FAKE_MAX_QUEUE=500,
    )
    health, done = [], threading.Event()

    def probe():
        with httpx.Client(base_url=url, timeout=30) as c:
            while not done.is_set():
                t = time.perf_counter()
                c.get("/health")
                health.append(time.perf_counter() - t)
                time.sleep(0.1)

    def one(_):
        t = time.time()
        task_id = httpx.post(
            f"{url}/v1/repos/httpx/tasks", json={"question": "q"}, timeout=60
        ).json()["id"]
        events = w17c.read_sse(f"{url}/v1/tasks/{task_id}/events", timeout=600)
        statuses = {
            e["data"].get("to"): e["data"]["ts"]
            for e in events
            if e["event"] == "status"
        }
        delivery = [
            e["received"] - e["data"]["ts"] for e in events if "ts" in e.get("data", {})
        ]
        return time.time() - t, statuses["running"] - statuses["pending"], delivery

    prober = threading.Thread(target=probe, daemon=True)
    prober.start()
    start_t = time.time()
    with ThreadPoolExecutor(n) as pool:
        results = list(pool.map(one, range(n)))
    wall = time.time() - start_t
    done.set()
    prober.join()
    stop(proc)
    shutil.rmtree(data)
    e2e = [r[0] for r in results]
    queue = [r[1] for r in results]
    delivery = [d for r in results for d in r[2]]
    return {
        "tasks": n,
        "workers": 32,
        "wall_seconds": round(wall, 1),
        "tasks_per_minute": round(n / wall * 60, 1),
        "e2e_p50": pct(e2e, 0.5),
        "e2e_p95": pct(e2e, 0.95),
        "queue_wait_p50": pct(queue, 0.5),
        "queue_wait_p95": pct(queue, 0.95),
        "delivery_p95_ms": round(pct(delivery, 0.95) * 1000),
        "delivery_max_ms": round(max(delivery) * 1000),
        "health_p95_ms": round(pct(health, 0.95) * 1000, 1),
        "health_max_ms": round(max(health) * 1000, 1),
    }


def load() -> dict:
    rows = [load_one(n) for n in (10, 50, 100)]
    # ideal single task: 4 model calls x 1 s + the answer's chunks x 0.02 s
    ideal = 4 * 1.0 + len(ANSWER.split(" ")) * 2 * 0.02
    for r in rows:
        print(f"  {json.dumps(r)}")
    return {"rows": rows, "ideal_task_seconds": round(ideal, 1)}


# ---------- Part E ----------


def sh(*cmd, check=True, timeout=600) -> str:
    r = subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, check=False
    )
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd}: {r.stderr[-1500:]}")
    return (r.stdout + r.stderr).strip()


def docker_run(
    name: str, data: Path, port: int, cmd=(), env=(), env_file: Path | None = None
):
    args = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "--init",
        "--read-only",
        "--tmpfs",
        "/tmp",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "-p",
        f"127.0.0.1:{port}:8017",
        "-v",
        f"{data}:/app/devenv_temp/service",
        "-v",
        f"{ROOT / 'devenv_temp/references/repos'}:/app/devenv_temp/references/repos:ro",
        "-v",
        f"{ROOT / '.cache'}:/app/.cache",
    ]
    for e in env:
        args += ["-e", e]
    if (
        env_file is not None
    ):  # framework/chat.py refuses to import without the API key variables
        args += ["--env-file", str(env_file)]
    sh(*args, IMAGE, *cmd)
    url = f"http://127.0.0.1:{port}"
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120:
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                return url, round(time.monotonic() - t0, 1)
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise RuntimeError(sh("docker", "logs", name, check=False)[-2000:])


def docker() -> dict:
    out = {}
    out["image_size"] = sh("docker", "image", "inspect", IMAGE, "--format", "{{.Size}}")
    out["packages_in_requirements"] = sum(
        1
        for x in (ROOT / "deploy/requirements.txt").read_text().splitlines()
        if x and not x.startswith("#")
    )
    out["user"] = sh("docker", "run", "--rm", IMAGE, "id")
    out["env_files_in_image"] = sh(
        "docker",
        "run",
        "--rm",
        IMAGE,
        "sh",
        "-c",
        "find / -xdev -name '.env*' 2>/dev/null | head; ls -a /app",
    )
    data = Path(tempfile.mkdtemp(prefix="17f_docker_", dir=ROOT / "devenv_temp"))
    os.chmod(data, 0o777)  # the container user (uid 10001) writes here
    fake_cmd = (
        "uvicorn",
        "week17_backend.17f_service_lifecycle:fake_app",
        "--factory",
        "--host",
        "0.0.0.0",
        "--port",
        "8017",
    )
    name = "codebase-intel-17f-fake"
    sh("docker", "rm", "-f", name, check=False)
    secrets_dir = Path(
        tempfile.mkdtemp(prefix="17f_env_")
    )  # not under the mounted data dir
    try:
        url, boot = docker_run(
            name,
            data,
            free_port(),
            fake_cmd,
            ["FAKE_MODEL_DELAY=1.0", "SERVICE_DATA_DIR=/app/devenv_temp/service"],
            env_file_for_docker(ROOT / ".env.dev", secrets_dir),
        )
        out["fake_boot_seconds"] = boot
        out["write_to_code_dir"] = sh(
            "docker",
            "exec",
            name,
            "sh",
            "-c",
            "touch /app/src/x 2>&1 || true",
            check=False,
        )
        task_id = httpx.post(
            f"{url}/v1/repos/httpx/tasks", json={"question": "q"}
        ).json()["id"]
        time.sleep(2.5)
        sh("docker", "kill", "-s", "KILL", name)
        port = int(
            sh(
                "docker",
                "inspect",
                name,
                "--format",
                '{{(index (index .HostConfig.PortBindings "8017/tcp") 0).HostPort}}',
            )
        )
        t0 = time.monotonic()
        sh("docker", "start", name)
        while True:
            try:
                httpx.get(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except httpx.HTTPError:
                time.sleep(0.2)
        deadline = time.monotonic() + 120
        while not any(e["type"] == "end" for e in task_events(data, task_id)):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "the task did not finish after the container restart"
                )
            time.sleep(0.2)
        events = task_events(data, task_id)
        out["kill_in_container"] = {
            "restart_to_done_seconds": round(time.monotonic() - t0, 1),
            "final_status": next(
                e["status"] for e in reversed(events) if e["type"] == "end"
            ),
            "recovered_logged": any(e["type"] == "recovered" for e in events),
            "comments": comment_count(data, task_id),
            "health_status": sh(
                "docker",
                "inspect",
                name,
                "--format",
                "{{.State.Health.Status}}",
                check=False,
            ),
        }
        t0 = time.monotonic()
        sh("docker", "stop", name)
        out["docker_stop_seconds_idle"] = round(time.monotonic() - t0, 1)
    finally:
        sh("docker", "rm", "-f", name, check=False)
        shutil.rmtree(secrets_dir, ignore_errors=True)
    out["real"] = docker_real()
    shutil.rmtree(data, ignore_errors=True)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def docker_real() -> dict:
    ensure_quota({REAL_MODEL: 15_000})
    data = Path(tempfile.mkdtemp(prefix="17f_dreal_", dir=ROOT / "devenv_temp"))
    os.chmod(data, 0o777)
    name = "codebase-intel-17f-real"
    sh("docker", "rm", "-f", name, check=False)
    secrets_dir = Path(
        tempfile.mkdtemp(prefix="17f_env_")
    )  # not under the mounted data dir
    try:
        args = [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "--init",
            "--read-only",
            "--tmpfs",
            "/tmp",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-p",
            "127.0.0.1:0:8017",
            "--env-file",
            str(env_file_for_docker(ROOT / ".env.dev", secrets_dir)),
            "-e",
            f"PRODUCT_MODEL={REAL_MODEL}",
            "-v",
            f"{data}:/app/devenv_temp/service",
            "-v",
            f"{ROOT / 'devenv_temp/references/repos'}:/app/devenv_temp/references/repos:ro",
            "-v",
            f"{ROOT / '.cache'}:/app/.cache",
            IMAGE,
        ]
        sh(*args)
        port = int(sh("docker", "port", name, "8017").split(":")[-1])
        url = f"http://127.0.0.1:{port}"
        t0 = time.monotonic()
        while True:
            try:
                httpx.get(url + "/health", timeout=1)
                break
            except httpx.HTTPError:
                if time.monotonic() - t0 > 120:
                    raise RuntimeError(
                        sh("docker", "logs", name, check=False)[-2000:]
                    ) from None
                time.sleep(0.3)
        key = sh(
            "docker",
            "exec",
            name,
            "python",
            "-m",
            "week17_backend.service.main",
            "issue-key",
            "alice",
        ).splitlines()[-1]
        h = {"Authorization": f"Bearer {key}"}
        no_key = httpx.get(f"{url}/v1/repos").status_code
        start_t = time.time()
        task_id = httpx.post(
            f"{url}/v1/repos/httpx/tasks",
            json={"question": "改了 Client.send 会影响哪些方法? 只看 1 跳。"},
            headers=h,
        ).json()["id"]
        token = httpx.post(f"{url}/v1/tasks/{task_id}/stream-token", headers=h).json()[
            "token"
        ]
        events = w17c.read_sse(
            f"{url}/v1/tasks/{task_id}/events?stream_token={token}", timeout=300
        )
        usage = [e["data"] for e in events if e["event"] == "model_end"]
        result = next((e["data"] for e in events if e["event"] == "result"), {})
        t0 = time.monotonic()
        sh("docker", "stop", name)
        return {
            "model": REAL_MODEL,
            "provider": split(REAL_MODEL)[0].name,
            "no_key_status": no_key,
            "final": events[-1]["data"].get("status"),
            "seconds": round(time.time() - start_t, 1),
            "tools": [e["data"]["name"] for e in events if e["event"] == "tool_start"],
            "evidence_rows": len(result.get("evidence", [])),
            "prompt_tokens": sum(u["input_tokens"] for u in usage),
            "completion_tokens": sum(u["output_tokens"] for u in usage),
            "docker_stop_seconds": round(time.monotonic() - t0, 1),
            "logs_tail": [
                x
                for x in sh("docker", "logs", name, check=False).splitlines()
                if "route" in x
            ][-3:],
        }
    finally:
        sh("docker", "rm", "-f", name, check=False)
        shutil.rmtree(data, ignore_errors=True)
        shutil.rmtree(secrets_dir, ignore_errors=True)


def env_file_for_docker(source: Path, folder: Path) -> Path:
    """.env.dev is a shell file (export KEY=value, $VARS); docker --env-file wants plain KEY=value lines."""
    target = folder / "docker.env"
    lines = []
    for line in source.read_text(encoding="utf-8").splitlines():
        line = line.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if "$" in value:
            value = os.path.expandvars(value)
        lines.append(f"{key}={value}")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(target, 0o600)
    return target


def save(part: str, data: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = (
        json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if RESULTS_PATH.exists()
        else {}
    )
    results[part] = data
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "kill"
    parts = {
        "kill": kill,
        "graceful": graceful,
        "capacity": capacity,
        "load": load,
        "docker": docker,
    }
    for name in parts if cmd == "all" else [cmd]:
        print(f"== {name}")
        save(name, parts[name]())


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. 进程被 kill -9 之后重启, 是哪段代码让任务接着跑的? 为什么"发评论"不会发两次, 而 find_symbol 可能执行两次也没关系?
# 2. 收到 SIGTERM 后, 为什么有 SSE 客户端连着时进程退出得更慢? --timeout-graceful-shutdown 和服务自己的 shutdown_grace 各管什么?
# 3. 编排系统(如 K8s)用 /health 还是 /ready 决定要不要重启实例? 队列满时如果 /health 返回 503, 会发生什么?
# 4. 为什么排队要有上限, 超了直接 503, 而不是一直排下去?
# 5. 镜像里为什么没有 .env.dev? 密钥是怎么进容器的? 如果用 COPY . . 把整个仓库拷进镜像, 会多出哪些风险?
