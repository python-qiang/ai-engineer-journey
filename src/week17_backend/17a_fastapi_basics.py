"""
17a FastAPI 基础 + 分层: 把北极星产品接到 HTTP 上

基于: 第 16 周 16g 定下的产品 v2_prompt(week16_evaluation/product.py: 第 13 周 ReAct 图 + 第 12 周代码库工具 + 证据表 prompt),
第 12 周的 ScriptedModel(按脚本返回 tool call 的假模型), 第 3 周的 Pydantic。服务代码在 service/(第 18-19 周复用)。

为什么做:
到第 16 周为止, 产品只能在 Python 脚本里调用。前端(第 18 周)和别的系统要用它, 得有一个 HTTP 接口。
接口本身不难写, 难的是"接到 HTTP 上才出现"的问题: 同步的 Agent 代码会不会把服务堵住, 模型挂了客户端看到什么,
不调真模型怎么测接口。

需要掌握的:
1. 分层(小记《从零设计 Agent 后端》): core.py 是领域 + 应用(Answer / EvidenceRow / ModelUnavailable, ProductService.ask),
   不 import FastAPI; api.py 是 HTTP 适配层; main.py 是组装根(composition root: 唯一决定用哪个模型的地方)。
   换模型只改组装根, 测试时把 agent_factory 换成假模型
2. FastAPI 的三件套: Pydantic 请求模型(校验: 空问题、多余字段、超长都返回 422) / 返回类型注解当响应模型(response model,
   决定输出哪些字段, Swagger 从它生成) / 依赖注入(dependency injection: 路由声明"我要一个 ProductService", 由框架提供)
3. 错误映射: 模型连不上、请求频率限流(重试过后仍失败) -> 503 + Retry-After; 模型额度用完 -> 503 但不带 Retry-After(重试没用);
   参数不对 -> 422; 其他异常 -> 500, 不把异常内容返回给客户端。格式统一用 RFC 9457 problem details, 都带 request_id
4. 事件循环(event loop): FastAPI 跑在 asyncio 上, 一个线程轮流处理所有请求。`async def` 路由里直接调同步的 Agent,
   这段时间整个服务不处理任何别的请求; `def` 路由会被放进线程池(thread pool), 默认最多 40 个线程同时跑
5. 用 TestClient(进程内调用, 不起服务器)测接口契约; 测"会不会堵"必须起真的 uvicorn 进程, 进程内测不出并发问题

不需要关心的:
- 长任务、流式(17c)、鉴权和限流(17e): 本任务的 /v1/ask 只适合短问题, 而且没有鉴权, 所以只监听 127.0.0.1
- uvicorn 的多 worker 进程、gunicorn: 17f 讨论
- Pydantic 的高级用法: 第 3 周学过的够用

练习(都已实现, 读代码 + 看结果):
- Part A 接口契约: TestClient + 假模型, 8 个用例(正常回答且证据表解析成结构、空问题、多余字段、超长、
  模型额度用完、模型连不上、未预期异常不泄露内容、request_id 原样返回), 外加 OpenAPI 里有没有三个模型
- Part B 事件循环阻塞: 起一个 uvicorn 子进程, 同一个假 Agent(每次模型调用 sleep 1 秒, 共 2 次)挂成三种路由:
  async def 直接调用 / def / async def + run_in_threadpool。各发 4 个并发请求, 同时每 50 ms 探一次 /health,
  记 /health 的最大延迟和 4 个请求的总耗时; 再用 def 路由发 60 个并发请求(每个 1 秒), 看线程池上限 40 的影响
- Part C 真实模型端到端: 起 main.py 的真实服务(SCNet-Max, v2_prompt), 通过 HTTP 问 3 道 dev 题
  (impact / doc_qa / nonexistent 各 1), 用第 16 周的评分器判分
- 运行: python 17a_fastapi_basics.py contract | blocking | e2e | all

提示:
- 服务启动: 在 src 目录 `uvicorn week17_backend.service.main:app --host 127.0.0.1 --port 8017`, 浏览器开 /docs 看 Swagger
- 假模型的一次运行会真的执行工具(find_symbol 读本地调用图, 不花钱), 所以测的是完整的图, 不是空壳
- 生产里的重试策略是 react_graph.MODEL_RETRY(5 次, 间隔 10 秒起翻倍), 模型连不上时一个同步请求最多要等约 150 秒才返回 503;
  Part A 为了不等这么久, 测"连不上"时临时换成 0.1 秒的重试
- 结果: devenv_temp/test_results/week17/17a_results.json; 结论写在 week17 notes §1
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.testclient import TestClient
from langchain_core.exceptions import ModelConnectionError, ModelRateLimitError
from langchain_core.messages import AIMessage
from langgraph.types import RetryPolicy
from pydantic import ConfigDict

from framework.free_models import ensure_quota
from framework.lc import is_transient_model_error
from framework.providers import split
from week12_agent_mcp.adapters import ScriptedModel
from week13_langgraph import react_graph as rg
from week16_evaluation.eval_set import load_eval_set
from week16_evaluation.graders import grade
from week16_evaluation.product import MAX_MODEL_CALLS, PRODUCT_SYSTEM_V2, product_tools
from week17_backend.service.api import AskRequest, create_app
from week17_backend.service.core import ProductService

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
RESULTS_DIR = ROOT / "devenv_temp" / "test_results" / "week17"
RESULTS_PATH = RESULTS_DIR / "17a_results.json"

E2E_MODEL = "scnet/SCNet-Max"
E2E_IDS = ("imp11", "p01", "fake01")
E2E_TOKENS_PER_QUESTION = 15_000

FAKE_ANSWER = (
    "`Client.send` 定义在 httpx/_client.py, 会被 `Client.request` 调用。\n\n"
    "| 结论 | 证据 | 可信程度 |\n|---|---|---|\n"
    "| `Client.send` 的定义位置 | httpx/_client.py:879 | 确认 |\n"
    "| `Client.request` 调用 `Client.send` | httpx/_client.py:780 | 推测 |\n"
)


class SlowScriptedModel(ScriptedModel):
    """ScriptedModel that sleeps before every reply, standing in for a model call's latency."""

    delay: float = 0.0

    def _generate(self, *args, **kwargs):
        time.sleep(self.delay)
        return super()._generate(*args, **kwargs)


def script() -> list[AIMessage]:
    return [
        AIMessage(
            "",
            tool_calls=[
                {"id": "c1", "name": "find_symbol", "args": {"name": "Client.send"}}
            ],
        ),
        AIMessage(FAKE_ANSWER),
    ]


def fake_factory(
    delay: float = 0.0, model_calls: int = 2, error: Exception | None = None
):
    """A graph built exactly like the product (same tools, prompt, budget) but on a scripted model."""

    def build():
        if error is not None:
            llm = ErrorModel(messages=iter([]), error=error)
        else:
            llm = SlowScriptedModel(messages=iter(script()[-model_calls:]), delay=delay)
        return rg.build_react_graph(
            llm,
            product_tools("v2_prompt"),
            system_prompt=PRODUCT_SYSTEM_V2,
            max_model_calls=MAX_MODEL_CALLS,
        )

    return build


class ErrorModel(ScriptedModel):
    error: Exception

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _generate(self, *args, **kwargs):
        raise self.error


def fake_service(**kwargs) -> ProductService:
    return ProductService(fake_factory(**kwargs), name="scripted")


# ---------- Part A: contract ----------


def contract() -> dict:
    client = TestClient(create_app(fake_service()), raise_server_exceptions=False)
    cases = {}

    r = client.post("/v1/ask", json={"question": "改了 Client.send 会影响什么?"})
    body = r.json()
    cases["ok"] = {
        "status": r.status_code,
        "evidence": body.get("evidence"),
        "tool_calls": body.get("tool_calls"),
        "stop_reason": body.get("stop_reason"),
    }

    for name, payload in {
        "empty_question": {"question": ""},
        "extra_field": {"question": "x", "model": "gpt-9"},
        "too_long": {"question": "x" * 2001},
    }.items():
        r = client.post("/v1/ask", json=payload)
        cases[name] = {
            "status": r.status_code,
            "content_type": r.headers["content-type"],
            "detail": r.json()["detail"],
        }

    def with_error(error, short_retry=False):
        saved = rg.MODEL_RETRY
        if short_retry:
            rg.MODEL_RETRY = RetryPolicy(
                max_attempts=2, initial_interval=0.1, retry_on=is_transient_model_error
            )
        try:
            c = TestClient(
                create_app(fake_service(error=error)), raise_server_exceptions=False
            )
            start = time.perf_counter()
            r = c.post("/v1/ask", json={"question": "q"})
        finally:
            rg.MODEL_RETRY = saved
        return {
            "status": r.status_code,
            "type": r.json().get("type"),
            "retry_after": r.headers.get("retry-after"),
            "seconds": round(time.perf_counter() - start, 2),
        }

    quota = ModelRateLimitError(
        "Error code: 429 - SetLimitExceeded: usage limit reached, model paused"
    )
    cases["quota_exhausted"] = with_error(quota)
    cases["connection_error"] = with_error(
        ModelConnectionError("endpoint unreachable"), short_retry=True
    )

    secret = "/home/someone/.env.dev contains KEY=abc123"
    r = TestClient(
        create_app(fake_service(error=RuntimeError(secret))),
        raise_server_exceptions=False,
    ).post("/v1/ask", json={"question": "q"})
    cases["unexpected_error"] = {
        "status": r.status_code,
        "type": r.json().get("type"),
        "leaks_message": secret in r.text,
        "has_request_id": bool(r.json().get("request_id")),
    }

    r = client.post(
        "/v1/ask", json={"question": "q"}, headers={"x-request-id": "trace-123"}
    )
    cases["request_id_echo"] = {"header": r.headers.get("x-request-id")}

    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    cases["openapi_schemas"] = sorted(
        s for s in ("AskRequest", "Answer", "Problem", "EvidenceRow") if s in schemas
    )

    expected = {
        "ok": cases["ok"]["status"] == 200 and len(cases["ok"]["evidence"]) == 2,
        "empty_question": cases["empty_question"]["status"] == 422,
        "extra_field": cases["extra_field"]["status"] == 422,
        "too_long": cases["too_long"]["status"] == 422,
        "quota_exhausted": cases["quota_exhausted"]["status"] == 503
        and cases["quota_exhausted"]["retry_after"] is None,
        "connection_error": cases["connection_error"]["status"] == 503
        and cases["connection_error"]["retry_after"] is not None,
        "unexpected_error": cases["unexpected_error"]["status"] == 500
        and not cases["unexpected_error"]["leaks_message"],
        "request_id_echo": cases["request_id_echo"]["header"] == "trace-123",
        "openapi_schemas": len(cases["openapi_schemas"]) == 4,
    }
    for name, ok in expected.items():
        print(
            f"  {'PASS' if ok else 'FAIL'} {name}: {json.dumps(cases[name], ensure_ascii=False)[:160]}"
        )
    return {"cases": cases, "passed": sum(expected.values()), "total": len(expected)}


# ---------- Part B: event-loop blocking (needs a real uvicorn process) ----------

BLOCK_DELAY = 1.0


def blocking_app() -> FastAPI:
    """uvicorn --factory entry: the product app plus three ways to call the same synchronous agent."""
    service = fake_service(delay=BLOCK_DELAY)
    one_call = fake_service(delay=BLOCK_DELAY, model_calls=1)
    app = create_app(service)

    @app.post("/exp/async_direct")
    async def async_direct(body: AskRequest):
        return service.ask(body.question)

    @app.post("/exp/sync_def")
    def sync_def(body: AskRequest):
        return service.ask(body.question)

    @app.post("/exp/async_threadpool")
    async def async_threadpool(body: AskRequest):
        return await run_in_threadpool(service.ask, body.question)

    @app.post("/exp/sync_def_one_call")
    def sync_def_one_call(body: AskRequest):
        return one_call.ask(body.question)

    return app


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(target: str, factory: bool = False, env: dict | None = None):
    port = free_port()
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
        env={**os.environ, "PYTHONPATH": str(SRC), **(env or {})},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                return proc, url
        except httpx.HTTPError:
            pass
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode()[-2000:])
        time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("server did not start")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


async def load(url: str, path: str, n: int) -> dict:
    """n concurrent POSTs to path while probing /health every 50 ms."""
    async with httpx.AsyncClient(base_url=url, timeout=120) as client:
        done = asyncio.Event()
        health = []

        async def probe():
            while not done.is_set():
                start = time.perf_counter()
                await client.get("/health")
                health.append(time.perf_counter() - start)
                await asyncio.sleep(0.05)

        async def one():
            start = time.perf_counter()
            r = await client.post(path, json={"question": "q"})
            return r.status_code, time.perf_counter() - start

        prober = asyncio.create_task(probe())
        start = time.perf_counter()
        results = await asyncio.gather(*(one() for _ in range(n)))
        wall = time.perf_counter() - start
        done.set()
        await prober
    health.sort()
    latencies = sorted(s for _, s in results)
    return {
        "requests": n,
        "ok": sum(1 for code, _ in results if code == 200),
        "wall_seconds": round(wall, 2),
        "request_seconds_min_max": [round(latencies[0], 2), round(latencies[-1], 2)],
        "health_probes": len(health),
        "health_p50_ms": round(health[len(health) // 2] * 1000, 1),
        "health_max_ms": round(health[-1] * 1000, 1),
    }


def blocking() -> dict:
    proc, url = start_server(
        "week17_backend.17a_fastapi_basics:blocking_app", factory=True
    )
    try:
        httpx.post(url + "/exp/sync_def", json={"question": "warm up"}, timeout=120)
        out = {}
        for variant in ("async_direct", "sync_def", "async_threadpool"):
            out[variant] = asyncio.run(load(url, f"/exp/{variant}", 4))
            print(f"  {variant}: {out[variant]}")
        for n in (40, 60, 80):
            key = f"sync_def_one_call_x{n}"
            out[key] = asyncio.run(load(url, "/exp/sync_def_one_call", n))
            print(f"  {key}: {out[key]}")
    finally:
        stop_server(proc)
    return {"model_delay_seconds": BLOCK_DELAY, "variants": out}


# ---------- Part C: real model end to end ----------


def e2e() -> dict:
    items = {i["id"]: i for i in load_eval_set("dev")}
    chosen = [items[i] for i in E2E_IDS]
    ensure_quota({E2E_MODEL: E2E_TOKENS_PER_QUESTION * len(chosen)})
    proc, url = start_server(
        "week17_backend.service.main:app",
        env={
            "PRODUCT_MODEL": E2E_MODEL,
            "PRODUCT_VERSION": "v2_prompt",
            "SERVICE_AUTH": "off",
        },
    )
    rows = []
    try:
        for item in chosen:
            start = time.perf_counter()
            r = httpx.post(
                url + "/v1/ask", json={"question": item["question"]}, timeout=600
            )
            body = r.json()
            g = grade(item, body.get("answer", ""), len(body.get("tool_calls", [])))
            rows.append(
                {
                    "id": item["id"],
                    "kind": item["kind"],
                    "model": E2E_MODEL,
                    "provider": split(E2E_MODEL)[0].name,
                    "status": r.status_code,
                    "correct": g["correct"],
                    "evidence_rows": len(body.get("evidence", [])),
                    "evidence_confidence": [
                        e["confidence"] for e in body.get("evidence", [])
                    ],
                    "tool_calls": body.get("tool_calls"),
                    "prompt_tokens": body.get("prompt_tokens"),
                    "completion_tokens": body.get("completion_tokens"),
                    "service_seconds": body.get("seconds"),
                    "http_seconds": round(time.perf_counter() - start, 1),
                    "answer": body.get("answer"),
                }
            )
            print(
                f"  {item['id']} {item['kind']}: http {r.status_code} correct={g['correct']} "
                f"evidence={len(body.get('evidence', []))} tools={body.get('tool_calls')} {rows[-1]['http_seconds']}s"
            )
    finally:
        stop_server(proc)
    return {"rows": rows}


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
    cmd = sys.argv[1] if len(sys.argv) > 1 else "contract"
    parts = {"contract": contract, "blocking": blocking, "e2e": e2e}
    for name in parts if cmd == "all" else [cmd]:
        print(f"== {name}")
        save(name, parts[name]())


if __name__ == "__main__":
    main()


# 讲给我听(检查题):
# 1. core.py 里没有一行 FastAPI 代码, 这样分有什么好处? 如果第 18 周要再加一个命令行入口, 要改哪些文件?
# 2. 同一个 Agent, 写成 `async def` 路由直接调用和写成 `def` 路由, Part B 里 /health 的延迟差了多少? 为什么?
#    什么时候 `async def` 路由才是对的选择?
# 3. 模型额度用完和模型暂时连不上, 都返回 503, 为什么一个带 Retry-After、一个不带? 客户端应该怎么分别处理?
# 4. 500 错误为什么不把异常信息返回给客户端? 用户报障时, 开发怎么找到对应的那次错误?
# 5. Part A 用 TestClient 测, Part B 却要起真的 uvicorn 进程, 为什么 Part B 不能也用 TestClient?
