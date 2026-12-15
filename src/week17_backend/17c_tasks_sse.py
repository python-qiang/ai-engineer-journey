"""
17c 长任务 + SSE: 提交影响分析任务, 用事件流看执行过程, 断线重连不丢不重

基于: 17a 的分层和错误映射、17b 的 RepoService, 第 15 周的 TaskStore / AgentRuntime(状态机、事件日志、取消、预算),
第 1 周 01c 手写的 SSE 解析(这里从客户端换到了服务端)。服务代码: service/tasks.py、api.py 新增的 /v1/tasks 路由。

为什么做:
17a 的同步接口一次要等 12-24 秒, 模型故障时最多约 150 秒, 期间用户什么都看不到; 网络一断, 整个回答就没了。
产品要的是: 提交后马上能看到 Agent 在做什么(查了哪个符号、调了哪个工具、回答一个字一个字出来), 断线重连后接着看。

需要掌握的:
1. 执行和连接分开: 任务在后台 worker 里跑(AgentRuntime), 每一步写进事件日志(SQLite); SSE 接口只是"从某个 id 之后读日志并推送"。
   客户端断开不影响任务; 重连带 Last-Event-ID(上次收到的事件编号), 从断点接着读
2. SSE 线格式: `id:` / `event:` / `data:` / `retry:` 几行加一个空行是一个事件; FastAPI 0.168 的 EventSourceResponse 负责编码,
   空闲 15 秒自动发 `: ping` 心跳(防止代理把连接当成空闲断掉)
3. 什么时候结束: 任务的最后一个事件永远是 end(带最终状态), 读到它才关连接; 只看"状态已结束"会漏掉之后才写入的 result
4. 出错时推送什么: 运行时内部的 error 事件(异常的 repr)不推送, 只推分类后的 failure(和 17a 的 problem type 一致);
   未知任务在开始推流之前就返回 404(依赖注入里校验), 不会变成一个只有 200 头的空流
5. 轮询事件日志的代价: 每个连接每 0.1 秒查一次 SQLite, 事件从写入到送达最多慢一个轮询间隔;
   单进程里可以换成内存通知(asyncio.Event), 多进程 / 多实例就需要 Redis pub/sub 一类的东西(本周不做)

不需要关心的:
- 浏览器端的 EventSource API 和"同一域名 6 个连接"的限制(第 18 周)
- 用 WebSocket 在同一连接上取消和审批(17d)
- 服务重启后接着跑任务(17f)

练习(都已实现, 读代码 + 看结果):
- Part A 事件流长什么样(假模型, 每个 token 间隔 20 ms): 一个任务的事件类型和数量、首个事件 / 首个工具 / 首个 token / 结果各在第几秒到达,
  事件 id 是否严格递增, 拼起来的 token 是否等于最终回答; 另外用 curl -N 抓一段原始线格式
- Part B 断线重连: 读到第 30 个事件时断开, 等 2 秒(任务继续跑), 带 Last-Event-ID 重连读到结束;
  和从头重放的完整日志对比: 有没有丢、有没有重复; 任务结束之后再从头重放一次
- Part C 出错和取消: 第 2 次模型调用时额度用完 / 未知任务 id / 中途取消(取消到收到 cancelled 状态花了多久)
- Part D 延迟和开销: 事件从写入到客户端收到的延迟(p50 / p95 / max), 一个任务写了多少个事件, 单次写入耗时;
  10 个任务同时推流时的延迟
- Part E 真实模型(SCNet-Max, v2): 在 starlette 上跑 1 道 2 跳影响分析和 1 道文档题, 记录事件时间线, 和 17a 同步接口的等待时间对比
- 运行: python 17c_tasks_sse.py shape | reconnect | errors | latency | real | all

提示:
- 假模型服务: uvicorn --factory week17_backend.17c_tasks_sse:fake_app, 配置用环境变量(FAKE_*), 每次实验用一个新的临时数据目录
- 事件时间戳是服务端写入时的 time.time(), 客户端和服务端在同一台机器上, 所以可以直接相减算送达延迟
- 结果: devenv_temp/test_results/week17/17c_results.json; 结论写在 week17 notes §3
"""

import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from langchain_core.exceptions import ModelRateLimitError
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from pydantic import ConfigDict

from framework.free_models import ensure_quota
from framework.harness import TaskStore
from framework.providers import split
from week12_agent_mcp.adapters import ScriptedModel
from week13_langgraph.react_graph import build_react_graph
from week16_evaluation.product import MAX_MODEL_CALLS
from week17_backend.service.api import create_app
from week17_backend.service.core import ProductService
from week17_backend.service.repos import RepoService, RepoStore, system_for, tools_for
from week17_backend.service.tasks import TaskService

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week17"
RESULTS_PATH = RESULTS_DIR / "17c_results.json"
FAKE_WORDS = 120
REAL_MODEL = "scnet/SCNet-Max"
STARLETTE = {
    "source": {
        "type": "git",
        "url": "https://github.com/encode/starlette",
        "ref": "1.10.0",
    },
    "package": "starlette",
}
REAL_QUESTIONS = {
    "impact_d2": "我要修改: `compile_path`(starlette.routing.compile_path)。2 跳以内(只算静态分析确认的调用)哪些方法会受影响? "
    "证据表里每个受影响方法一行, 证据写它定义所在的 文件:行号。",
    "doc": "Starlette 的 GZipMiddleware 默认对多大以上的响应才压缩? minimum_size 默认值是多少?",
}


# ---------- the fake agent ----------


class StreamingScriptedModel(ScriptedModel):
    """Replays a script; sleeps model_delay per call and token_delay per streamed chunk; raises on call error_at."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model_delay: float = 0.0
    token_delay: float = 0.0
    error_at: int = 0
    calls: int = 0

    def _generate(self, *args, **kwargs):
        self.calls += 1
        if self.error_at and self.calls == self.error_at:
            raise ModelRateLimitError(
                "Error code: 429 - usage limit reached, model paused"
            )
        time.sleep(self.model_delay)
        return super()._generate(*args, **kwargs)

    def _stream(self, *args, **kwargs):
        """GenericFakeChatModel streams content only and drops tool calls, so a tool-call turn is one chunk."""
        message = self._generate(*args, **kwargs).generations[0].message
        if message.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    id=message.id,
                    tool_call_chunks=[
                        {
                            "name": c["name"],
                            "args": json.dumps(c["args"]),
                            "id": c["id"],
                            "index": n,
                        }
                        for n, c in enumerate(message.tool_calls)
                    ],
                )
            )
            return
        for token in re.split(r"(\s)", message.content):
            time.sleep(self.token_delay)
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=token, id=message.id)
            )


def fake_answer() -> str:
    words = " ".join(f"word{n}" for n in range(FAKE_WORDS))
    return (
        f"`Client.send` 会被 `Client.request` 调用。 {words}\n\n"
        "| 结论 | 证据 | 可信程度 |\n|---|---|---|\n"
        "| `Client.request` 调用 `Client.send` | httpx/_client.py:771 | 确认 |\n"
    )


def fake_script() -> list[AIMessage]:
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
        AIMessage(fake_answer()),
    ]


def fake_agent(model_delay: float, token_delay: float, error_at: int = 0):
    def build(index, checkpointer=None):
        llm = StreamingScriptedModel(
            messages=iter(fake_script()),
            model_delay=model_delay,
            token_delay=token_delay,
            error_at=error_at,
        )
        return build_react_graph(
            llm,
            tools_for(index, "v2"),
            system_prompt=system_for(index, "v2"),
            max_model_calls=MAX_MODEL_CALLS,
            checkpointer=checkpointer,
        )

    return build


def fake_app():
    """uvicorn --factory entry; FAKE_* env vars configure the scripted model, SERVICE_DATA_DIR the state."""
    data = Path(os.environ["SERVICE_DATA_DIR"])
    agent = fake_agent(
        float(os.environ.get("FAKE_MODEL_DELAY", "0.5")),
        float(os.environ.get("FAKE_TOKEN_DELAY", "0.02")),
        int(os.environ.get("FAKE_ERROR_AT", "0")),
    )
    repos = RepoService(RepoStore(data / "repos.sqlite"), agent)
    tasks = TaskService(
        TaskStore(data / "tasks.sqlite", wal=os.environ.get("FAKE_WAL", "1") == "1"),
        data / "checkpoints.sqlite",
        repos,
        agent,
        workers=16,
    )
    return create_app(ProductService(lambda: None, "unused"), repos, tasks)


# ---------- server and SSE client helpers ----------


def start_server(target: str, env: dict, factory: bool = True):
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        target,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if factory:
        cmd.append("--factory")
    proc = subprocess.Popen(
        cmd,
        cwd=SRC,
        env={**os.environ, "PYTHONPATH": str(SRC), **env},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(900):
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                return proc, url
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode()[-2000:])
        time.sleep(0.1)
    raise RuntimeError("server did not start")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()


class Server:
    def __init__(
        self, target="week17_backend.17c_tasks_sse:fake_app", factory=True, **env
    ):
        self.dir = Path(tempfile.mkdtemp(prefix="17c_", dir=ROOT / "devenv_temp"))
        self.proc, self.url = start_server(
            target,
            {"SERVICE_DATA_DIR": str(self.dir), **{k: str(v) for k, v in env.items()}},
            factory,
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        stop_server(self.proc)
        shutil.rmtree(self.dir)


def read_sse(
    url: str, headers=None, stop_after: int | None = None, timeout: float = 600
) -> list[dict]:
    """Minimal SSE parser (week 1 01c, client side): blank line ends an event; `:` lines are comments."""
    events, current = [], {}
    with httpx.stream("GET", url, headers=headers or {}, timeout=timeout) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line == "":
                if "event" in current or "data" in current:
                    current["received"] = time.time()
                    if "data" in current:
                        current["data"] = json.loads(current["data"])
                    events.append(current)
                    if current.get("event") == "end" or (
                        stop_after and len(events) >= stop_after
                    ):
                        break
                current = {}
                continue
            if line.startswith(":"):
                continue
            name, _, value = line.partition(":")
            current[name] = value.removeprefix(" ")
    return events


def submit(
    url: str, question: str = "改了 Client.send 会影响什么?", repo: str = "httpx"
) -> str:
    r = httpx.post(
        f"{url}/v1/repos/{repo}/tasks", json={"question": question}, timeout=30
    )
    r.raise_for_status()
    return r.json()["id"]


def timeline(events: list[dict], start: float) -> dict:
    def first(pred):
        e = next((e for e in events if pred(e)), None)
        return round(e["received"] - start, 2) if e else None

    counts = {}
    for e in events:
        counts[e["event"]] = counts.get(e["event"], 0) + 1
    return {
        "events": len(events),
        "counts": counts,
        "first_event_s": first(lambda e: True),
        "first_tool_s": first(lambda e: e["event"] == "tool_start"),
        "first_token_s": first(lambda e: e["event"] == "token"),
        "result_s": first(lambda e: e["event"] == "result"),
        "end_s": first(lambda e: e["event"] == "end"),
    }


# ---------- Part A ----------


def shape() -> dict:
    with Server(FAKE_MODEL_DELAY=0.5, FAKE_TOKEN_DELAY=0.02) as s:
        start = time.time()
        task_id = submit(s.url)
        events = read_sse(f"{s.url}/v1/tasks/{task_id}/events")
        ids = [int(e["id"]) for e in events]
        tokens = "".join(e["data"]["text"] for e in events if e["event"] == "token")
        result = next(e["data"] for e in events if e["event"] == "result")
        raw_task = submit(s.url)
        raw = subprocess.run(
            ["curl", "-sN", "--max-time", "3", f"{s.url}/v1/tasks/{raw_task}/events"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.splitlines()[:24]
    out = {
        **timeline(events, start),
        "ids_strictly_increasing": all(a < b for a, b in itertools.pairwise(ids)),
        "tokens_equal_answer": tokens == result["answer"],
        "evidence_rows": len(result["evidence"]),
        "tool_start_example": next(
            e["data"] for e in events if e["event"] == "tool_start"
        ),
        "step_example": next(
            e["data"]
            for e in events
            if e["event"] == "step" and e["data"].get("tool_results")
        ),
        "raw_wire": raw,
    }
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "raw_wire"},
            ensure_ascii=False,
            indent=1,
        )[:1500]
    )
    print("\n".join(raw))
    return out


# ---------- Part B ----------


def reconnect() -> dict:
    with Server(FAKE_MODEL_DELAY=0.5, FAKE_TOKEN_DELAY=0.02) as s:
        task_id = submit(s.url)
        url = f"{s.url}/v1/tasks/{task_id}/events"
        first = read_sse(url, stop_after=30)
        last_id = first[-1]["id"]
        time.sleep(2)
        status_while_away = httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["status"]
        second = read_sse(url, headers={"Last-Event-ID": last_id})
        replay = read_sse(url)
        replay_query = read_sse(f"{url}?after={first[9]['id']}")
    got = [e["id"] for e in first + second]
    full = [e["id"] for e in replay]
    out = {
        "first_connection_events": len(first),
        "status_while_disconnected": status_while_away,
        "second_connection_events": len(second),
        "second_first_id": second[0]["id"],
        "last_id_before_disconnect": last_id,
        "duplicates": len(got) - len(set(got)),
        "missing": sorted(set(full) - set(got), key=int),
        "extra": sorted(set(got) - set(full), key=int),
        "replay_after_end_events": len(replay),
        "replay_with_after_param_events": len(replay_query),
        "replay_with_after_param_first_id": replay_query[0]["id"],
    }
    print(json.dumps(out, ensure_ascii=False))
    return out


# ---------- Part C ----------


def errors() -> dict:
    out = {}
    with Server(FAKE_MODEL_DELAY=0.2, FAKE_TOKEN_DELAY=0.0, FAKE_ERROR_AT=2) as s:
        task_id = submit(s.url)
        events = read_sse(f"{s.url}/v1/tasks/{task_id}/events")
        text = json.dumps(events, ensure_ascii=False)
        out["model_quota_exhausted"] = {
            "sequence": [
                e["event"]
                for e in events
                if e["event"] not in ("token", "model_start", "model_end")
            ],
            "failure": next(
                (e["data"] for e in events if e["event"] == "failure"), None
            ),
            "end": events[-1]["data"],
            "raw_error_event_pushed": any(e["event"] == "error" for e in events),
            "exception_text_leaked": "usage limit" in text,
            "task_status": httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["status"],
        }
        r = httpx.get(f"{s.url}/v1/tasks/nope/events")
        out["unknown_task"] = {
            "status": r.status_code,
            "content_type": r.headers["content-type"],
            "type": r.json()["type"],
        }
    with Server(FAKE_MODEL_DELAY=1.5, FAKE_TOKEN_DELAY=0.02) as s:
        task_id = submit(s.url)
        url = f"{s.url}/v1/tasks/{task_id}/events"
        events, cancel_at = [], {}

        def cancel_soon():
            time.sleep(2.0)
            cancel_at["t"] = time.time()
            cancel_at["response"] = httpx.post(
                f"{s.url}/v1/tasks/{task_id}/cancel"
            ).json()["status"]

        threading.Thread(target=cancel_soon).start()
        events = read_sse(url)
        cancelled = next(
            (
                e
                for e in events
                if e["event"] == "status" and e["data"]["to"] == "cancelled"
            ),
            None,
        )
        out["cancel"] = {
            "cancel_response_status": cancel_at["response"],
            "statuses": [e["data"]["to"] for e in events if e["event"] == "status"],
            "seconds_cancel_to_cancelled_event": round(
                cancelled["received"] - cancel_at["t"], 2
            )
            if cancelled
            else None,
            "tool_calls_not_done": len(
                (httpx.get(f"{s.url}/v1/tasks/{task_id}").json()["result"] or {}).get(
                    "tool_calls_not_done", []
                )
            ),
            "end": events[-1]["data"],
            "cancel_after_end": httpx.post(f"{s.url}/v1/tasks/{task_id}/cancel").json()[
                "status"
            ],
        }
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ---------- Part D ----------


def delays(events: list[dict]) -> dict:
    d = sorted(
        e["received"] - e["data"]["ts"] for e in events if "ts" in e.get("data", {})
    )
    return {
        "n": len(d),
        "p50_ms": round(d[len(d) // 2] * 1000, 1),
        "p95_ms": round(d[int(len(d) * 0.95)] * 1000, 1),
        "max_ms": round(d[-1] * 1000, 1),
    }


def write_ms(wal: bool, n: int = 1000) -> float:
    folder = Path(tempfile.mkdtemp(dir=ROOT / "devenv_temp"))
    store = TaskStore(folder / "bench.sqlite", wal=wal)
    store.create("bench", "q")
    start = time.perf_counter()
    for k in range(n):
        store.log("bench", "token", node="model", text=f"w{k}")
    elapsed = time.perf_counter() - start
    store.conn.close()
    shutil.rmtree(folder)
    return round(elapsed / n * 1000, 3)


def latency() -> dict:
    out = {
        "write_ms_default_journal": write_ms(False),
        "write_ms_wal_normal": write_ms(True),
    }
    for wal in (0, 1):
        with Server(FAKE_MODEL_DELAY=0.5, FAKE_TOKEN_DELAY=0.02, FAKE_WAL=wal) as s:
            start = time.time()
            events = read_sse(f"{s.url}/v1/tasks/{submit(s.url)}/events")
            row = {
                "one_stream": delays(events),
                "task_seconds": timeline(events, start)["end_s"],
            }
            start = time.time()
            ids = [submit(s.url) for _ in range(10)]
            with ThreadPoolExecutor(10) as pool:
                results = list(
                    pool.map(lambda i: read_sse(f"{s.url}/v1/tasks/{i}/events"), ids)
                )
            row["ten_streams"] = delays([e for r in results for e in r])
            row["ten_tasks_wall_seconds"] = round(time.time() - start, 2)
            row["events_per_task"] = len(events)
            out["wal" if wal else "default_journal"] = row
    # the ideal: 3 model calls x 0.5 s + the answer's chunks x 0.02 s, no I/O
    chunks = len(re.split(r"(\s)", fake_answer()))
    out["ideal_task_seconds"] = round(3 * 0.5 + chunks * 0.02, 2)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# ---------- Part E ----------


def real() -> dict:
    ensure_quota({REAL_MODEL: 30_000})
    data = Path(tempfile.mkdtemp(prefix="17c_real_", dir=ROOT / "devenv_temp"))
    proc, url = start_server(
        "week17_backend.service.main:app",
        {
            "SERVICE_DATA_DIR": str(data),
            "PRODUCT_MODEL": REAL_MODEL,
            "PRODUCT_VERSION": "v2",
            "SERVICE_AUTH": "off",
        },
        factory=False,
    )
    out = {}
    try:
        repo = httpx.post(f"{url}/v1/repos", json=STARLETTE, timeout=30).json()
        while (repo := httpx.get(f"{url}/v1/repos/{repo['id']}").json())[
            "status"
        ] not in ("ready", "failed"):
            time.sleep(1)
        for name, question in REAL_QUESTIONS.items():
            start = time.time()
            task_id = submit(url, question, repo["id"])
            events = read_sse(f"{url}/v1/tasks/{task_id}/events")
            result = next((e["data"] for e in events if e["event"] == "result"), {})
            usage = [e["data"] for e in events if e["event"] == "model_end"]
            out[name] = {
                "model": REAL_MODEL,
                "provider": split(REAL_MODEL)[0].name,
                **timeline(events, start),
                "tools": [
                    e["data"]["name"] for e in events if e["event"] == "tool_start"
                ],
                "model_calls": len(usage),
                "prompt_tokens": sum(u["input_tokens"] for u in usage),
                "completion_tokens": sum(u["output_tokens"] for u in usage),
                "evidence_rows": len(result.get("evidence", [])),
                "answer": result.get("answer"),
                "delivery": delays(events),
            }
            print(
                f"  {name}: {json.dumps({k: v for k, v in out[name].items() if k != 'answer'}, ensure_ascii=False)}"
            )
    finally:
        stop_server(proc)
        shutil.rmtree(data)
    return out


def save(part: str, data: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = (
        json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        if RESULTS_PATH.exists()
        else {}
    )
    results[part] = data
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "shape"
    parts = {
        "shape": shape,
        "reconnect": reconnect,
        "errors": errors,
        "latency": latency,
        "real": real,
    }
    for name in parts if cmd == "all" else [cmd]:
        print(f"== {name}")
        save(name, parts[name]())


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. 任务在 worker 里跑, SSE 只读事件日志。如果改成"在 SSE 的请求里直接跑 Agent、边跑边 yield", 浏览器刷新一下会发生什么?
# 2. 重连时客户端带的 Last-Event-ID 是什么? 服务端为什么从"大于这个 id"的事件开始发, 而不是"大于等于"?
# 3. 为什么要等读到 end 事件才关连接, 而不是看到 status 变成 succeeded 就关?
# 4. 模型额度用完时, 事件流里推送的是什么? 为什么不把运行时记下的异常原文直接推给前端?
# 5. Part D 里事件送达延迟主要由什么决定? 如果要降到几毫秒, 单进程和多进程部署分别该怎么改?
